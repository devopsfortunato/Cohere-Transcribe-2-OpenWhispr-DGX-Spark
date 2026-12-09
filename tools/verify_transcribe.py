#!/usr/bin/env python3
"""End-to-end verifier for the Cohere Transcribe 2 server (direct :8105 primary; optional LiteLLM/proxy testing).

Checks:
  1. GET  /health                  (preset, model info & GPU MiB; skipped with --skip-health / --litellm)
  2. GET  /v1/models               (confirms the served model ID is listed)
  3. POST /v1/audio/transcriptions (json, verbose_json with native word timestamps, timestamp_granularities[]=word,
                                    srt, vtt and the clean / verbatim transcript modes)
  4. POST /v1/chat/completions     (base64 audio_url data URL + chat_template_kwargs; skipped with --litellm)

With the default synthetic tone the model correctly returns an empty transcript (no hallucination on non-speech) and the
word-timestamp checks only validate the response shape. Pass --wav with real speech to also validate the word times.

Usage:
  python3 tools/verify_transcribe.py                                 # http://127.0.0.1:8105 (env: STT_URL)
  python3 tools/verify_transcribe.py --url http://<server-ip>:8105   # direct, no auth unless the server sets API_KEY
  python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --model cohere-transcribe-2-nano   # when running PRESET=nano
  python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --api-key "$COHERE_API_KEY"
  python3 tools/verify_transcribe.py --url http://<proxy-host>:4000/v1 --api-key "$LITELLM_API_KEY" --litellm   # optional proxy test
  python3 tools/verify_transcribe.py --wav sample.wav --language en
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

Fields = list[tuple[str, str]]


def make_synthetic_wav(duration_s: float = 0.8, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    """Generates a deterministic 16 kHz 16-bit mono WAV sine tone in memory (stdlib only)."""
    n_samples = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def build_multipart(fields: Fields, filename: str, payload: bytes, mime: str = "audio/wav") -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields:
        if v not in (None, ""):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
            )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        + payload
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def normalize_urls(raw_url: str) -> tuple[str, str]:
    cleaned = raw_url.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3], cleaned
    return cleaned, f"{cleaned}/v1"


def request_raw(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, str, float]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, raw, time.perf_counter() - t0


def request_json(url: str, **kwargs: Any) -> tuple[int, dict, float]:
    code, raw, dt = request_raw(url, **kwargs)
    return code, json.loads(raw), dt


def check_words(words: Any, text: str, duration: float, real_audio: bool) -> tuple[bool, str]:
    """Validates the word-timestamp shape; with real speech the words must exist, be ordered and fit the audio."""
    if not isinstance(words, list):
        return False, "words is not a list"
    prev_start = 0.0
    for w in words:
        if not isinstance(w, dict) or not isinstance(w.get("word"), str):
            return False, f"bad word entry {w!r}"
        start, end = w.get("start"), w.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or end < start:
            return False, f"bad times in {w!r}"
        if start + 1e-6 < prev_start:
            return False, f"words out of order at {w!r}"
        if real_audio and end > duration + 0.5:
            return False, f"word {w!r} ends after the audio ({duration:.2f}s)"
        prev_start = start
    if text.strip() and not words:
        return False, "transcript has text but no word timestamps (alignment fell back)"
    if words:
        return True, f"{len(words)} word(s), first {words[0]['word']!r} {words[0]['start']:.2f}-{words[0]['end']:.2f}s"
    return True, "0 words (empty transcript)"


def main() -> int:
    default_key = (
        os.environ.get("COHERE_API_KEY")
        or os.environ.get("STT_API_KEY")
        or os.environ.get("API_KEY")
        or os.environ.get("LITELLM_API_KEY")
        or ""
    )
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("COHERE_STT_URL") or os.environ.get("STT_URL") or "http://127.0.0.1:8105", help="Server base URL, with or without /v1 (env: COHERE_STT_URL / STT_URL; default: http://127.0.0.1:8105)")
    ap.add_argument("--api-key", default=default_key, help="Optional Bearer token, only if the server sets API_KEY (env: COHERE_API_KEY / STT_API_KEY / API_KEY / LITELLM_API_KEY)")
    ap.add_argument("--model", default=os.environ.get("COHERE_STT_MODEL") or os.environ.get("STT_MODEL") or os.environ.get("SERVED_NAME") or "cohere-transcribe-2", help="Model ID to test (default: cohere-transcribe-2 for PRESET=q4-mixed/full; cohere-transcribe-2-nano for PRESET=nano)")
    ap.add_argument("--wav", default="", help="Optional path to a real audio file (default: synthetic 0.8s 16kHz tone)")
    ap.add_argument("--language", default="", help="Optional language for the transcription requests (ISO code or English name; default: auto-detect)")
    ap.add_argument("--skip-health", action="store_true", help="Skip GET /health (useful behind gateways)")
    ap.add_argument("--skip-chat", action="store_true", help="Skip POST /v1/chat/completions audio_url test")
    ap.add_argument("--litellm", action="store_true", help="Optional proxy/gateway preset (LiteLLM etc.): implies --skip-health and --skip-chat and relaxes the word-timestamp and transcript-mode checks")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    args = ap.parse_args()

    if args.litellm:
        args.skip_health = True
        args.skip_chat = True

    root_url, api_url = normalize_urls(args.url)
    auth = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    if args.wav:
        wav_path = Path(args.wav)
        if not wav_path.is_file():
            print(f"[FAIL] audio file not found: {wav_path}", file=sys.stderr)
            return 2
        wav_bytes = wav_path.read_bytes()
        wav_name = wav_path.name
    else:
        wav_bytes = make_synthetic_wav()
        wav_name = "smoke_440hz.wav"
    real_audio = bool(args.wav)

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        results.append((name, ok, detail))

    def transcribe(extra: Fields) -> tuple[int, str, float]:
        fields: Fields = [("model", args.model), ("language", args.language)] + extra
        body_bytes, ctype = build_multipart(fields, wav_name, wav_bytes)
        return request_raw(
            f"{api_url}/audio/transcriptions",
            method="POST",
            data=body_bytes,
            headers={"Content-Type": ctype, **auth},
            timeout=args.timeout,
        )

    # 1. GET /health
    if not args.skip_health:
        try:
            code, body, dt = request_json(f"{root_url}/health", timeout=args.timeout)
            ok = code == 200 and body.get("status") == "ok"
            detail = (
                f"status={body.get('status')} preset={body.get('preset')} model={body.get('served_name')} "
                f"gpu={body.get('cuda_allocated_mib')} MiB ({dt * 1000:.0f}ms)"
            )
            record("GET /health", ok, detail)
        except Exception as exc:
            record("GET /health", False, str(exc))

    # 2. GET /v1/models
    try:
        code, body, dt = request_json(f"{api_url}/models", headers=auth, timeout=args.timeout)
        ids = [item.get("id") for item in (body.get("data") or []) if isinstance(item, dict)]
        ok = code == 200 and args.model in ids
        detail = f"found {len(ids)} model(s) {ids}; '{args.model}' {'present' if args.model in ids else 'MISSING (pass --model with the served name)'} ({dt * 1000:.0f}ms)"
        record("GET /v1/models", ok, detail)
    except Exception as exc:
        record("GET /v1/models", False, str(exc))

    # 3a. json
    try:
        code, raw, dt = transcribe([("response_format", "json")])
        body = json.loads(raw)
        ok = code == 200 and isinstance(body.get("text"), str)
        record("POST /v1/audio/transcriptions (json)", ok, f"text={(body.get('text') or '')[:60]!r} ({dt * 1000:.0f}ms)")
    except Exception as exc:
        record("POST /v1/audio/transcriptions (json)", False, str(exc))

    # 3b. verbose_json with native word timestamps
    try:
        code, raw, dt = transcribe([("response_format", "verbose_json"), ("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment")])
        body = json.loads(raw)
        ok = code == 200 and isinstance(body.get("text"), str) and isinstance(body.get("segments"), list)
        detail = (
            f"duration={body.get('duration')}s proc={body.get('processing_seconds')}s "
            f"rtfx={body.get('rtfx')}x segments={len(body.get('segments') or [])} ({dt * 1000:.0f}ms)"
        )
        record("POST /v1/audio/transcriptions (verbose_json)", ok, detail)
        if not args.litellm:
            w_ok, w_detail = check_words(body.get("words"), body.get("text") or "", float(body.get("duration") or 0.0), real_audio)
            record("word timestamps (verbose_json.words)", w_ok, w_detail)
    except Exception as exc:
        record("POST /v1/audio/transcriptions (verbose_json)", False, str(exc))

    # 3c. json + timestamp_granularities[]=word
    if not args.litellm:
        try:
            code, raw, dt = transcribe([("response_format", "json"), ("timestamp_granularities[]", "word")])
            body = json.loads(raw)
            w_ok, w_detail = check_words(body.get("words"), body.get("text") or "", 1e9, False)
            record("POST /v1/audio/transcriptions (json + word granularity)", code == 200 and w_ok, f"{w_detail} ({dt * 1000:.0f}ms)")
        except Exception as exc:
            record("POST /v1/audio/transcriptions (json + word granularity)", False, str(exc))

    # 3d. srt / vtt
    for fmt in ("srt", "vtt"):
        try:
            code, raw, dt = transcribe([("response_format", fmt)])
            payload = raw
            if args.litellm and raw.lstrip().startswith("{"):
                try:
                    unwrapped = json.loads(raw).get("text")
                    if isinstance(unwrapped, str):
                        payload = unwrapped
                except json.JSONDecodeError:
                    pass
            if fmt == "vtt":
                ok = code == 200 and payload.startswith("WEBVTT")
            else:
                ok = code == 200 and (payload.strip() == "" or "-->" in payload)
            record(f"POST /v1/audio/transcriptions ({fmt})", ok, f"{len(raw)} bytes ({dt * 1000:.0f}ms)")
        except Exception as exc:
            record(f"POST /v1/audio/transcriptions ({fmt})", False, str(exc))

    # 3e. clean vs verbatim
    if not args.litellm:
        texts: dict[str, str] = {}
        for mode in ("clean", "verbatim"):
            try:
                code, raw, dt = transcribe([("response_format", "json"), ("transcript_mode", mode)])
                body = json.loads(raw)
                texts[mode] = body.get("text") or ""
                record(f"POST /v1/audio/transcriptions (transcript_mode={mode})", code == 200 and isinstance(body.get("text"), str), f"text={texts[mode][:60]!r} ({dt * 1000:.0f}ms)")
            except Exception as exc:
                record(f"POST /v1/audio/transcriptions (transcript_mode={mode})", False, str(exc))
        if real_audio and len(texts) == 2 and texts["clean"] != texts["verbatim"]:
            print(f"      note: clean and verbatim differ ({len(texts['clean'])} vs {len(texts['verbatim'])} chars), as expected for speech with fillers")

    # 4. POST /v1/chat/completions (audio_url)
    if not args.skip_chat:
        try:
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            kwargs: dict[str, str] = {"transcript_mode": "clean"}
            if args.language:
                kwargs["language"] = args.language
            payload = {
                "model": args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio_url",
                                "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"},
                            }
                        ],
                    }
                ],
                "chat_template_kwargs": kwargs,
            }
            code, body, dt = request_json(
                f"{api_url}/chat/completions",
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", **auth},
                timeout=args.timeout,
            )
            choices = body.get("choices") or []
            content = (choices[0].get("message") or {}).get("content") if choices else None
            ok = code == 200 and isinstance(content, str)
            record("POST /v1/chat/completions (audio_url)", ok, f"content={(content or '')[:60]!r} ({dt * 1000:.0f}ms)")
        except Exception as exc:
            record("POST /v1/chat/completions (audio_url)", False, str(exc))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
