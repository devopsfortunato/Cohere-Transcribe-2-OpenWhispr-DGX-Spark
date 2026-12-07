"""OpenAI-compatible ASR & audio-chat server for Cohere Transcribe 2 (14 languages, 10 ms word timestamps) on DGX Spark.

Presets (selected by start.sh, which passes MODEL_DIR):
  nano  CohereLabs/cohere-transcribe-2.0-nano  450M  ~0.9 GiB of GPU memory (default)
  full  CohereLabs/cohere-transcribe-2.0       2.0B  ~4.2 GiB of GPU memory (opt-in)

Endpoints:
  POST /v1/audio/transcriptions  (OpenAI Whisper drop-in for OpenWhispr, LiteLLM, voxtype, meeting_notes.py)
  POST /v1/chat/completions      (audio_url / input_audio data URLs + chat_template_kwargs)
  GET  /v1/models
  GET  /health

Highlights:
  - Single-pass RAM decoding for short voice clips (push-to-talk dictation, 5 s meeting chunks).
  - Silence-aware chunking below the model's 35 s window plus GPU batching (BATCH_SIZE) for long recordings.
  - Native 10 ms word timestamps from the model's own alignment heads (verbose_json, srt, vtt, timestamp_granularities).
  - Language: the 14 trained languages by ISO code or English name, or automatic detection.
  - The transcript text is the model output, untouched: no hidden text mutation.
"""
import asyncio
import base64
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

PRESET = os.environ.get("PRESET", "nano")
MODEL_ID = os.environ.get("MODEL_ID", "CohereLabs/cohere-transcribe-2.0-nano")
MODEL_DIR = os.environ.get("MODEL_DIR") or os.environ.get("MODEL_PATH") or MODEL_ID
SERVED_NAME = os.environ.get("SERVED_NAME", "cohere-transcribe-2-nano")
DTYPE_STR = os.environ.get("DTYPE", "bf16").lower()
API_KEY = os.environ.get("API_KEY", "")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))

DEFAULT_BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
DEFAULT_CHUNK_SECONDS = float(os.environ.get("CHUNK_SECONDS", "30"))
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "").strip()
DEFAULT_TRANSCRIPT_MODE = os.environ.get("DEFAULT_TRANSCRIPT_MODE", "clean").strip().lower() or "clean"

SAMPLE_RATE = 16000
TRANSCRIPT_MODES = ("clean", "verbatim")

# The 14 languages Cohere Transcribe 2 is trained on: ISO code -> English name.
LANG_NAMES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fr": "French", "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "pl": "Polish", "pt": "Portuguese", "vi": "Vietnamese", "zh": "Chinese",
}
NAME_TO_ISO = {name.lower(): code for code, name in LANG_NAMES.items()}
NAME_TO_ISO.update({"mandarin": "zh", "chinese (mandarin)": "zh"})

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
SENTENCE_END = (".", "?", "!", "\u3002", "\uff1f", "\uff01")

app_state: dict[str, Any] = {
    "processor": None,
    "model": None,
    "loaded_s": None,
    "alignment_backend": None,
    "running": 0,
    "requests_total": 0,
}
# Requests queue on the asyncio lock (no thread is blocked while waiting) and the thread lock guards the GPU section itself.
gpu_lock = asyncio.Lock()
infer_lock = threading.Lock()


@dataclass
class _TokenSpan:
    token: int
    start: int
    end: int
    score: float


def _ctc_forced_align(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: Optional[torch.Tensor] = None,
    target_lengths: Optional[torch.Tensor] = None,
    blank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CTC Viterbi forced alignment matching torchaudio.functional.forced_align.

    Used automatically when torchaudio is absent (for example in NVIDIA NGC PyTorch containers).
    """
    if log_probs.ndim != 3 or targets.ndim != 2:
        raise ValueError("forced_align expects log_probs (B, T, C) and targets (B, L)")
    bsz, max_t, _ = log_probs.shape
    paths = torch.full((bsz, max_t), blank, dtype=torch.long)
    scores = torch.zeros((bsz, max_t), dtype=log_probs.dtype)
    neg_inf = float("-inf")

    for b in range(bsz):
        t_len = int(input_lengths[b].item()) if input_lengths is not None else max_t
        l_len = int(target_lengths[b].item()) if target_lengths is not None else targets.shape[1]
        lp = log_probs[b, :t_len].detach().to(device="cpu", dtype=torch.float32)
        if l_len == 0:
            scores[b, :t_len] = lp[:, blank].to(scores.dtype)
            continue
        tgt = targets[b, :l_len].detach().to(device="cpu", dtype=torch.long)
        m = 2 * l_len + 1
        state_tokens = torch.full((m,), blank, dtype=torch.long)
        state_tokens[1::2] = tgt
        can_skip = torch.zeros(m, dtype=torch.bool)
        if l_len > 1:
            can_skip[3::2] = tgt[1:] != tgt[:-1]

        dp = torch.full((m,), neg_inf, dtype=torch.float32)
        dp[0] = lp[0, blank]
        dp[1] = lp[0, tgt[0]]
        backptr = torch.zeros((t_len, m), dtype=torch.long)
        idx = torch.arange(m, dtype=torch.long)

        for t in range(1, t_len):
            stay = dp
            step1 = torch.full((m,), neg_inf, dtype=torch.float32)
            step1[1:] = dp[:-1]
            step2 = torch.full((m,), neg_inf, dtype=torch.float32)
            if m > 2:
                step2[2:] = torch.where(can_skip[2:], dp[:-2], neg_inf)

            best = stay
            move = torch.zeros(m, dtype=torch.long)
            better1 = step1 > best
            best = torch.where(better1, step1, best)
            move = torch.where(better1, torch.ones_like(move), move)
            better2 = step2 > best
            best = torch.where(better2, step2, best)
            move = torch.where(better2, torch.full_like(move, 2), move)

            backptr[t] = (idx - move).clamp_(min=0)
            dp = best + lp[t, state_tokens]

        cur = m - 1 if dp[m - 1] >= dp[m - 2] else m - 2
        if not torch.isfinite(dp[cur]):
            raise ValueError(f"targets (len={l_len}) cannot be force-aligned to {t_len} frames")

        aligned_states = [0] * t_len
        for t in range(t_len - 1, -1, -1):
            aligned_states[t] = cur
            cur = int(backptr[t, cur].item())
        state_idx = torch.tensor(aligned_states, dtype=torch.long)
        toks = state_tokens[state_idx]
        paths[b, :t_len] = toks
        scores[b, :t_len] = lp[torch.arange(t_len), toks].to(scores.dtype)

    return paths, scores


def _ctc_merge_tokens(tokens: torch.Tensor, scores: torch.Tensor, blank: int = 0) -> list[_TokenSpan]:
    """Collapses consecutive identical non-blank aligned frames into TokenSpan entries."""
    tok_list = tokens.detach().cpu().tolist()
    score_list = scores.detach().float().exp().cpu().tolist()
    spans: list[_TokenSpan] = []
    i, n = 0, len(tok_list)
    while i < n:
        tok = tok_list[i]
        if tok == blank:
            i += 1
            continue
        j = i + 1
        while j < n and tok_list[j] == tok:
            j += 1
        spans.append(_TokenSpan(token=int(tok), start=i, end=j, score=sum(score_list[i:j]) / (j - i)))
        i = j
    return spans


def ensure_alignment_backend() -> str:
    """Uses torchaudio when present; otherwise registers the built-in CTC forced aligner for CohereAsrV2Processor."""
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as mod
    from transformers.utils import is_torchaudio_available

    if is_torchaudio_available():
        return "torchaudio"
    mod.forced_align = _ctc_forced_align
    mod.merge_tokens = _ctc_merge_tokens
    wrapped = getattr(mod.CohereAsrV2Processor.align_word_timestamps, "__wrapped__", None)
    if wrapped is not None:
        mod.CohereAsrV2Processor.align_word_timestamps = wrapped
    return "pure-pytorch-ctc"


def torch_dtype() -> torch.dtype:
    return torch.float16 if DTYPE_STR in ("fp16", "float16") else torch.bfloat16


def load_model() -> None:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    try:  # fail at startup, not on every request, when the configured defaults are invalid
        resolve_language(DEFAULT_LANGUAGE)
        resolve_mode(None)
    except HTTPException as exc:
        raise SystemExit(f"invalid DEFAULT_LANGUAGE / DEFAULT_TRANSCRIPT_MODE: {exc.detail}")
    t0 = time.time()
    dtype = torch_dtype()
    alignment_backend = ensure_alignment_backend()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_DIR, dtype=dtype, use_kernels=False).to("cuda").eval()

    # Warm up CUDA kernels (decode and alignment) so the first live request does not pay the compilation latency.
    silent = np.zeros(SAMPLE_RATE, dtype=np.float32)
    for want_alignment in (False, True):
        try:
            with torch.inference_mode():
                inputs = processor.apply_transcription_request(silent, language="en").to(model.device, dtype=dtype)
                if want_alignment:
                    model.generate(**inputs, return_alignment_logits=True)
                else:
                    model.generate(**inputs)
        except Exception as exc:  # warmup must never keep the server from starting
            print(f"warmup (alignment={want_alignment}) skipped: {exc!r}", flush=True)
    torch.cuda.synchronize()
    app_state["processor"] = processor
    app_state["model"] = model
    app_state["loaded_s"] = round(time.time() - t0, 2)
    app_state["alignment_backend"] = alignment_backend
    print(f"loaded {MODEL_ID} (preset {PRESET}, align={alignment_backend}) in {app_state['loaded_s']}s", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="cohere-transcribe-2-spark", lifespan=lifespan)


def check_key(authorization: str = Header(default="")):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="bad or missing API key")


def resolve_language(lang: Optional[str]) -> Optional[str]:
    """Maps an ISO code or English name to one of the 14 language codes; empty or "auto" means auto-detect (None)."""
    if lang is None:
        return None
    cleaned = str(lang).strip()
    if not cleaned or cleaned.lower() in ("auto", "none", "null", "detect"):
        return None
    low = cleaned.lower()
    if low in NAME_TO_ISO:
        return NAME_TO_ISO[low]
    code = low.replace("_", "-").split("-")[0]
    if code in LANG_NAMES:
        return code
    supported = ", ".join(f"{c} ({n})" for c, n in LANG_NAMES.items())
    raise HTTPException(status_code=400, detail=f"unsupported language {cleaned!r}; use one of: {supported}, or leave it empty for auto-detect")


def resolve_mode(mode: Optional[str]) -> str:
    cleaned = (mode or "").strip().lower() or DEFAULT_TRANSCRIPT_MODE
    if cleaned not in TRANSCRIPT_MODES:
        raise HTTPException(status_code=400, detail=f"transcript_mode is 'clean' or 'verbatim', not {mode!r}")
    return cleaned


def guess_align_language(text: str) -> str:
    """Alignment needs a language code (Chinese and Japanese are timed per token, the rest per word); detect it from the script."""
    if KANA_RE.search(text):
        return "ja"
    if HANGUL_RE.search(text):
        return "ko"
    if CJK_RE.search(text):
        return "zh"
    return "en"


def decode_audio_16k(raw_bytes: bytes) -> np.ndarray:
    """Decodes any FFmpeg-supported audio to 16 kHz mono float32 in memory."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.bin")
        with open(src, "wb") as f:
            f.write(raw_bytes)
        proc = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", src, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
            check=True,
            stdout=subprocess.PIPE,
            timeout=600,
        )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def split_on_silence(audio: np.ndarray, chunk_seconds: float) -> list[tuple[float, float, np.ndarray]]:
    """Splits 16 kHz mono audio into chunks up to chunk_seconds, cutting at the lowest-energy 100 ms valley near the end."""
    total_samples = len(audio)
    max_chunk = int(chunk_seconds * SAMPLE_RATE)
    if total_samples <= max_chunk:
        return [(0.0, round(total_samples / SAMPLE_RATE, 3), audio)]

    search_window = min(int(4.0 * SAMPLE_RATE), max_chunk // 3)
    frame_len = int(0.1 * SAMPLE_RATE)
    chunks: list[tuple[float, float, np.ndarray]] = []
    pos = 0
    while pos < total_samples:
        remaining = total_samples - pos
        if remaining <= max_chunk:
            chunks.append((round(pos / SAMPLE_RATE, 3), round(total_samples / SAMPLE_RATE, 3), audio[pos:]))
            break
        target_end = pos + max_chunk
        win_start = max(pos + max_chunk - search_window, pos + frame_len)
        best_cut = target_end
        min_energy = float("inf")
        for idx in range(win_start, target_end - frame_len, frame_len // 2):
            frame = audio[idx: idx + frame_len]
            energy = float(np.dot(frame, frame))
            if energy < min_energy:
                min_energy = energy
                best_cut = idx + frame_len // 2
        chunks.append((round(pos / SAMPLE_RATE, 3), round(best_cut / SAMPLE_RATE, 3), audio[pos:best_cut]))
        pos = best_cut
    return chunks


def join_texts(parts: list[str]) -> str:
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if out and not (CJK_RE.match(out[-1]) and CJK_RE.match(part[0])):
            out += " "
        out += part
    return out


def word_entries(aligned: Any, offset: float) -> list[dict[str, Any]]:
    """Turns one processor.align_word_timestamps() result into [{"word", "start", "end"}] shifted by the chunk offset."""
    words: list[dict[str, Any]] = []
    for item in (aligned or {}).get("chunks") or []:
        text = str(item.get("text", "")).strip()
        stamp = item.get("timestamp") or (None, None)
        start, end = stamp[0], stamp[1]
        if not text or start is None:
            continue
        if end is None:
            end = start
        words.append({"word": text, "start": round(float(start) + offset, 3), "end": round(float(end) + offset, 3)})
    return words


def transcribe_sync(
    chunks: list[tuple[float, float, np.ndarray]],
    language: Optional[str],
    mode: str,
    want_words: bool,
    batch_size: int,
) -> dict[str, Any]:
    """Transcribes pre-split chunks in GPU batches; returns text, per-chunk segments and (optionally) native word timestamps."""
    processor = app_state["processor"]
    model = app_state["model"]
    dtype = torch_dtype()
    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    align_error: Optional[str] = None

    with infer_lock, torch.inference_mode():
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i: i + batch_size]
            waves = [c[2] for c in batch]
            inputs = processor.apply_transcription_request(
                waves[0] if len(waves) == 1 else waves, language=language, transcript_mode=mode
            ).to(model.device, dtype=dtype)

            if want_words:
                outputs = model.generate(**inputs, return_alignment_logits=True)
                sequences = outputs.sequences
            else:
                outputs = model.generate(**inputs)
                sequences = outputs
            texts = [t.strip() for t in processor.decode(sequences, skip_special_tokens=True)]

            batch_words: list[list[dict[str, Any]]] = [[] for _ in batch]
            if want_words and any(texts):
                align_lang = language or guess_align_language(" ".join(texts))
                try:
                    aligned = processor.align_word_timestamps(
                        texts,
                        outputs.alignment_logits,
                        inputs["attention_mask"],
                        language=align_lang,
                        audio_chunk_index=inputs.get("audio_chunk_index"),
                    )
                    if isinstance(aligned, dict):
                        aligned = [aligned]
                    for k, item in enumerate(aligned[: len(batch)]):
                        batch_words[k] = word_entries(item, batch[k][0])
                except Exception as exc:  # silent or degenerate audio: keep the text, drop the word times
                    align_error = repr(exc)
                    print(f"word alignment fallback: {align_error}", flush=True)

            for k, ((start_s, end_s, _), text) in enumerate(zip(batch, texts)):
                seg_words = batch_words[k]
                words.extend(seg_words)
                segments.append({
                    "id": i + k,
                    "start": seg_words[0]["start"] if seg_words else start_s,
                    "end": seg_words[-1]["end"] if seg_words else end_s,
                    "text": text,
                })

    return {
        "text": join_texts([s["text"] for s in segments]),
        "segments": segments,
        "words": words,
        "alignment_error": align_error,
    }


def cues_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Subtitle cues for SRT/VTT: grouped from the word timestamps when available, else one cue per chunk."""
    words = result["words"]
    if not words:
        return [s for s in result["segments"] if s["text"]]
    cjk = bool(CJK_RE.search(" ".join(w["word"] for w in words)))
    sep = "" if cjk else " "
    cues: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def flush():
        if cur:
            cues.append({"id": len(cues), "start": cur[0]["start"], "end": cur[-1]["end"], "text": sep.join(w["word"] for w in cur)})
            cur.clear()

    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > 1.0 or w["end"] - cur[0]["start"] > 6.0 or len(cur) >= (24 if cjk else 12)):
            flush()
        cur.append(w)
        if w["word"].endswith(SENTENCE_END):
            flush()
    flush()
    return cues


def format_timestamp_srt(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    return format_timestamp_srt(seconds).replace(",", ".")


def to_srt(cues: list[dict[str, Any]]) -> str:
    lines = []
    for i, cue in enumerate(cues, 1):
        lines.append(f"{i}\n{format_timestamp_srt(cue['start'])} --> {format_timestamp_srt(cue['end'])}\n{cue['text']}\n")
    return "\n".join(lines)


def to_vtt(cues: list[dict[str, Any]]) -> str:
    lines = ["WEBVTT\n"]
    for cue in cues:
        lines.append(f"{format_timestamp_vtt(cue['start'])} --> {format_timestamp_vtt(cue['end'])}\n{cue['text']}\n")
    return "\n".join(lines)


def parse_granularities(*groups: Any) -> set[str]:
    out: set[str] = set()
    for group in groups:
        for item in group or []:
            for part in str(item).replace("[", "").replace("]", "").replace('"', "").split(","):
                part = part.strip().lower()
                if part:
                    out.add(part)
    return out


async def run_transcription(audio: np.ndarray, lang: Optional[str], mode: str, want_words: bool, batch_size: int, chunk_seconds: float) -> dict[str, Any]:
    if len(audio) / SAMPLE_RATE < 0.1:
        return {"text": "", "segments": [], "words": [], "alignment_error": None}
    chunks = split_on_silence(audio, chunk_seconds)
    async with gpu_lock:
        return await asyncio.to_thread(transcribe_sync, chunks, lang, mode, want_words, batch_size)


@app.get("/health")
def health():
    if app_state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    return {
        "status": "ok",
        "preset": PRESET,
        "model": MODEL_ID,
        "served_name": SERVED_NAME,
        "dtype": DTYPE_STR,
        "alignment_backend": app_state["alignment_backend"],
        "load_seconds": app_state["loaded_s"],
        "running": app_state["running"],
        "requests_total": app_state["requests_total"],
        "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "cuda_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "defaults": {
            "language": DEFAULT_LANGUAGE or "auto",
            "transcript_mode": DEFAULT_TRANSCRIPT_MODE,
            "batch_size": DEFAULT_BATCH_SIZE,
            "chunk_seconds": DEFAULT_CHUNK_SECONDS,
        },
    }


@app.get("/v1/models", dependencies=[Depends(check_key)])
def models():
    return {
        "object": "list",
        "data": [
            {"id": SERVED_NAME, "object": "model", "owned_by": "cohere"},
            {"id": MODEL_ID, "object": "model", "owned_by": "cohere"},
        ],
    }


@app.post("/v1/audio/transcriptions", dependencies=[Depends(check_key)])
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=""),
    language: str = Form(default=""),
    response_format: str = Form(default="json"),
    prompt: str = Form(default=""),  # accepted for OpenAI client compatibility, ignored
    temperature: float = Form(default=0.0),  # accepted for OpenAI client compatibility, ignored (greedy decoding)
    transcript_mode: Optional[str] = Form(default=None),
    timestamp_granularities_br: list[str] = Form(default=[], alias="timestamp_granularities[]"),
    timestamp_granularities: list[str] = Form(default=[]),
    batch_size: Optional[int] = Form(default=None),
    chunk_seconds: Optional[float] = Form(default=None),
):
    if app_state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    if response_format not in ("json", "text", "srt", "vtt", "verbose_json"):
        raise HTTPException(status_code=400, detail=f"unsupported response_format {response_format!r}")
    lang = resolve_language(language or DEFAULT_LANGUAGE)
    mode = resolve_mode(transcript_mode)
    granularities = parse_granularities(timestamp_granularities_br, timestamp_granularities)
    want_words = response_format in ("verbose_json", "srt", "vtt") or "word" in granularities
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(status_code=413, detail=f"over {MAX_UPLOAD_MB} MB")

    app_state["running"] += 1
    app_state["requests_total"] += 1
    try:
        try:
            audio = await asyncio.to_thread(decode_audio_16k, data)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise HTTPException(status_code=400, detail="could not decode the audio")
        duration = len(audio) / SAMPLE_RATE
        bsize = max(1, min(64, batch_size or DEFAULT_BATCH_SIZE))
        csec = max(5.0, min(34.0, chunk_seconds or DEFAULT_CHUNK_SECONDS))
        t0 = time.time()
        result = await run_transcription(audio, lang, mode, want_words, bsize, csec)
        took = round(time.time() - t0, 3)
    finally:
        app_state["running"] -= 1

    if response_format == "text":
        return PlainTextResponse(result["text"])
    if response_format == "srt":
        return PlainTextResponse(to_srt(cues_from_result(result)))
    if response_format == "vtt":
        return PlainTextResponse(to_vtt(cues_from_result(result)))
    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": LANG_NAMES[lang].lower() if lang else None,
            "duration": round(duration, 3),
            "text": result["text"],
            "segments": result["segments"],
            "words": result["words"],
            "transcript_mode": mode,
            "processing_seconds": took,
            "rtfx": round(duration / max(0.001, took), 1),
        }
    body: dict[str, Any] = {"text": result["text"]}
    if "word" in granularities:
        body["words"] = result["words"]
    return body


@app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
async def chat_completions(request: Request):
    """OpenAI chat completions for audio_url / input_audio base64 data URLs; chat_template_kwargs carry language and transcript_mode."""
    if app_state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    body = await request.json()
    messages = body.get("messages") or []
    tpl_kwargs = body.get("chat_template_kwargs") or {}

    lang = resolve_language(tpl_kwargs.get("language") or body.get("language") or DEFAULT_LANGUAGE)
    mode = resolve_mode(tpl_kwargs.get("transcript_mode") or body.get("transcript_mode"))

    audio_bytes_list: list[bytes] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            ptype = part.get("type", "")
            if ptype == "audio_url":
                audio_url = part.get("audio_url")
                url = audio_url if isinstance(audio_url, str) else (audio_url or {}).get("url", "")
                if url.startswith("data:") and ";base64," in url:
                    audio_bytes_list.append(base64.b64decode(url.split(";base64,", 1)[1]))
            elif ptype == "input_audio":
                b64 = (part.get("input_audio") or {}).get("data", "")
                if b64:
                    audio_bytes_list.append(base64.b64decode(b64))

    app_state["running"] += 1
    app_state["requests_total"] += 1
    try:
        if not audio_bytes_list:
            reply_text = "OK"  # lightweight reply for text-only health probes
        else:
            texts = []
            for raw in audio_bytes_list:
                try:
                    audio = await asyncio.to_thread(decode_audio_16k, raw)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    raise HTTPException(status_code=400, detail="could not decode the audio")
                result = await run_transcription(audio, lang, mode, False, DEFAULT_BATCH_SIZE, DEFAULT_CHUNK_SECONDS)
                texts.append(result["text"])
            reply_text = "\n".join(texts).strip()
    finally:
        app_state["running"] -= 1

    tok_est = max(1, len(reply_text.split()))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model") or SERVED_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": tok_est,
            "total_tokens": 16 + tok_est,
        },
    }
