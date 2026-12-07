<p align="center">
  <img src="assets/banner.png" alt="Cohere Transcribe 2 + OpenWhispr on DGX Spark" width="100%">
</p>

<h1 align="center">Cohere Transcribe 2 + OpenWhispr</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a></sub>
  <br>
  <sub><b>Cohere Transcribe 2</b> (Nano 450M, ~0.9 GiB VRAM · or 2.0B, ~4.2 GiB VRAM · 14 languages · 10 ms word timestamps) on a DGX Spark or any NVIDIA CUDA GPU · <b>OpenWhispr Desktop</b> 100% local voice &amp; live meetings</sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

Host **[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (`CohereAsrV2ForConditionalGeneration`, 14 languages, Apache 2.0) on an **NVIDIA DGX Spark** or **any NVIDIA CUDA GPU machine**, then point **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** on your desktop (Windows, macOS or Linux) straight at `http://<server-ip>:8105/v1` for **100% self-hosted dictation, file uploads and live meeting Note Recording**. No cloud calls and no gateway are required.

- **Two presets, one image (`PRESET=nano` is the default):**
  - **`PRESET=nano`** (`CohereLabs/cohere-transcribe-2.0-nano`, rev `5c711e69`, 450M, **~927 MiB VRAM**, served as `cohere-transcribe-2-nano`): the everyday choice. Fast and small enough to share a GPU with a local LLM server.
  - **`PRESET=full`** (`CohereLabs/cohere-transcribe-2.0`, rev `48365bd7`, 2.0B, **~4.17 GiB VRAM**, served as `cohere-transcribe-2`): opt-in with `PRESET=full ./start.sh restart`. Best for noisy and code-switched calls.
  - Switching presets downloads and verifies the other checkpoint but **never rebuilds the Docker image**.
- **Model features (both presets):**
  - 14 languages (`ar de el en es fr it ja ko nl pl pt vi zh`) with automatic language detection or a forced language.
  - `clean` (drops fillers and repeated words) and `verbatim` transcripts.
  - **Native 10 ms word timestamps** from the model's own alignment heads: real `words`, `segments`, SRT and WebVTT. The model returns an empty transcript on silence (0 silence hallucinations measured).
- **OpenAI-compatible API (`app/server.py`, port `8105`):**
  - `POST /v1/audio/transcriptions`: OpenAI Whisper drop-in (`json`, `verbose_json`, `text`, `srt`, `vtt`, `timestamp_granularities[]`, `transcript_mode`). Short clips (`<= 30s`) decode in RAM in a single pass. Long meetings split on the lowest-energy 100 ms silence valley near each 30 s window and transcribe in parallel GPU batches (`BATCH_SIZE=16`).
  - `POST /v1/chat/completions`: multimodal `audio_url` / `input_audio` data URLs + `chat_template_kwargs` (`language`, `transcript_mode`).
  - `GET /v1/models` and `GET /health` (preset, active request count and CUDA MiB telemetry).
- **OpenWhispr live meetings unlocked (two paths):**
  - **Option A (source build):** a `git format-patch` series in `patches/openwhispr/` plus `openwhispr/build-from-source.ps1` / `.sh` for `OpenWhispr/openwhispr` `main`.
  - **Option B (binary patcher):** `openwhispr/patch_openwhispr_meetings.py` for installed `v1.12.2`+ Windows releases.
- **One command on the server:** `./start.sh` builds the image, downloads and verifies the model, launches the server on port `8105` and runs an audio smoke test. `./stop.sh` stops it.

---

## Nano vs. Full: Measured on a DGX Spark (GB10)

| | Cohere Transcribe 2 Nano (`PRESET=nano`, default) | Cohere Transcribe 2.0 (`PRESET=full`, opt-in) |
| --- | --- | --- |
| Parameters / VRAM | 450M / **927 MiB** | 2.0B / **4,169 MiB** |
| English WER | **3.68%** | **3.34%** (auto language) / **3.25%** (forced `en`) |
| Italian WER | **3.27%** | **2.56%** |
| Median latency, English / Italian clip | **180 ms** / **366 ms** | 305 ms / 650 ms |
| Speed vs. real time, batch 1 | **32-46x** | 20-26x |
| Speed vs. real time, batch 16 | **122-204x** | 54-83x |
| Silence hallucinations | **0** | **0** |
| Word timestamps | 10 ms | 10 ms |
| Code-switching WER (SwitchLingua, 8 languages with English) | 14.91% | **7.05%** |

Pick **Nano** for dictation, uploads and meetings on a shared GPU. Pick **Full** (`PRESET=full ./start.sh restart`) when calls are noisy or switch languages mid-sentence. The code-switching figures are the published Cohere results; the rest were measured on our DGX Spark GB10 with this recipe.

---

## Architecture

```text
  Desktop (Windows / macOS / Linux)                 GPU server (DGX Spark or any NVIDIA CUDA GPU)
┌──────────────────────────────────────────┐      ┌──────────────────────────────────────────┐
│ OpenWhispr Desktop                       │      │ Cohere Transcribe 2 container            │
│  ├─ Push-to-talk Dictation ──────────────┤      │  PRESET=nano (~0.9 GiB) or full (~4 GiB) │
│  ├─ Live Note Recording (meetings) *     ├─────►│  POST /v1/audio/transcriptions           │
│  └─ File Uploads ────────────────────────┤ HTTP │  http://<server-ip>:8105/v1              │
│                                          │      └──────────────────────────────────────────┘
│  Note Formatting / Agents / Translation  │      ┌──────────────────────────────────────────┐
│   └─ optional local LLM ─────────────────┼─────►│ Any OpenAI-compatible local LLM          │
│      (built-in llama.cpp needs no server)│      │ Ollama, vLLM, llama-server, TensorFold,  │
│                                          │      │ LM Studio (optional)                     │
└──────────────────────────────────────────┘      └──────────────────────────────────────────┘
 * Live Note Recording needs Option A or Option B (see below).
```

All speech-to-text goes to Cohere Transcribe 2. The LLM branch is optional and independent: use OpenWhispr's built-in on-device `llama.cpp`, or any OpenAI-compatible server you already run. See [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json) for the client setup.

---

## Standard OpenWhispr vs. This Recipe

| Capability | Standard OpenWhispr | With this recipe |
| --- | --- | --- |
| On-device local models (`whisper.cpp`, Parakeet, `llama.cpp`) | **Supported** | Unchanged |
| Self-hosted LAN/GPU server (`:8105`) for **Dictation** and **File Uploads** | **Supported** (`self-hosted` mode) | Unchanged; this repo provides the server (Cohere Transcribe 2) |
| Self-hosted LAN/GPU server (`:8105`) for **Live Note Recording (Meetings)** | **Blocked** (`unsupportedSelfHosted` / "Coming Soon"), verified through `v1.12.2` and `main` `7d79a411` | **Unlocked** by Option A (source patch on `main`) or Option B (dynamic binary patcher for `v1.12.2`+) |
| Self-hosted or local LLM for Note Formatting, Agents and Translation | **Supported** | Unchanged; use any OpenAI-compatible server or the built-in `llama.cpp` |

In short: stock OpenWhispr already works with this server for dictation and uploads. You only need a patched OpenWhispr to record **live meetings** against a self-hosted server.

---

## Requirements

- **Server (DGX Spark or any NVIDIA CUDA GPU machine, `aarch64` or `x86_64`):**
  - Linux with Docker + NVIDIA Container Toolkit (user in the `docker` group).
  - `PRESET=nano`: about 1 GiB of free VRAM, ~3 GiB `MemAvailable` and ~5 GB free disk under `$HF_CACHE`.
  - `PRESET=full`: about 4.2 GiB of free VRAM, ~7 GiB `MemAvailable` and ~12 GB free disk under `$HF_CACHE`.
  - The default `BASE_IMAGE` is `nvcr.io/nvidia/pytorch:26.07-py3` (multi-arch). Any CUDA-enabled PyTorch image works via `BASE_IMAGE=...`. The image build installs `transformers` from the Hugging Face `main` branch (`pip install --no-deps`, so the CUDA PyTorch build stays intact) because Cohere ASR v2 is not in a `transformers` release yet.
- **Desktop (OpenWhispr client, Windows / macOS / Linux):**
  - OpenWhispr, either built via Option A or installed `v1.12.2`+ and patched via Option B (only needed for live meetings), with network access to the server over LAN, VPN or Tailscale.
  - Python 3.10+ for `tools/verify_transcribe.py`, `tools/meeting_notes.py` and Option B's patcher.

---

## Quick Start

On the GPU server:

```bash
git clone https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark.git
cd Cohere-Transcribe-2-OpenWhispr-DGX-Spark
./start.sh                      # PRESET=nano (450M, ~927 MiB VRAM)
# PRESET=full ./start.sh restart  # opt in to the 2.0B checkpoint (~4.17 GiB VRAM)
```

On first run, `./start.sh` executes five steps:
1. Builds the `cohere-transcribe-2:v1` image from `BASE_IMAGE` (`ffmpeg`, `libsndfile1`, `transformers` from `main`, FastAPI, Uvicorn) and verifies PyTorch CUDA + `CohereAsrV2ForConditionalGeneration`.
2. Downloads the pinned checkpoint of the active preset (`CohereLabs/cohere-transcribe-2.0-nano` at `5c711e69` by default) into `$HF_CACHE/hub` and verifies `config.json` (`model_type == cohere_asr_v2`) and `model.safetensors`.
3. Checks port availability and `MemAvailable` (without touching other running GPU containers).
4. Launches `cohere-transcribe-2` on `HOST:PORT` (default `0.0.0.0:8105`), warms CUDA kernels and reports GPU allocation.
5. Sends a synthetic WAV to `/v1/audio/transcriptions` to verify end-to-end serving.

Then, on your desktop, set OpenWhispr's self-hosted STT base URL to `http://<server-ip>:8105/v1` with model `cohere-transcribe-2-nano` (`cohere-transcribe-2` when running `PRESET=full`); see [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md).

> [!WARNING]
> The server binds to `0.0.0.0` by default so desktops can reach it. On networks you do not fully trust, set `API_KEY` (clients then send it as a Bearer token), bind to a private interface with `HOST=<private-ip>`, or reach the server over a VPN such as Tailscale.

Common lifecycle commands (override via environment or a `.env` copied from [`.env.example`](.env.example)):

```bash
./start.sh restart                               # stop and start again
PRESET=full ./start.sh restart                   # switch to the 2.0B checkpoint (downloads it once, reuses the image)
PRESET=nano ./start.sh restart                   # back to the 450M default
HOST=127.0.0.1 ./start.sh restart                # local only (e.g. behind a reverse proxy or gateway)
API_KEY=change-me ./start.sh restart             # require "Authorization: Bearer change-me" on /v1/*
DEFAULT_LANGUAGE=Italian ./start.sh restart      # force a default language instead of auto-detect
DEFAULT_TRANSCRIPT_MODE=verbatim ./start.sh      # keep fillers ("uh") and repeated words by default
BASE_IMAGE=<cuda-pytorch-image> ./start.sh       # use a different CUDA PyTorch base image
FOREGROUND=1 ./start.sh                          # stay attached to container logs
DRY_RUN=1 ./start.sh                             # print the docker run command and exit
./stop.sh                                        # stop container and free its GPU memory
docker logs -f cohere-transcribe-2               # follow server logs
```

---

## Dual API Usage

### 1. `POST /v1/audio/transcriptions` (OpenWhispr, `voxtype`, `meeting_notes.py`, any Whisper client)

```bash
# Simple JSON transcription (14-language auto-detect, clean transcript)
curl -s http://<server-ip>:8105/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=json

# Timestamped meeting JSON with a forced language, verbatim transcript and 10 ms word timestamps
curl -s http://<server-ip>:8105/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F language=it \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word" \
  -F transcript_mode=verbatim

# Direct SRT or WebVTT subtitles (cues grouped from the word timestamps)
curl -s http://<server-ip>:8105/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F response_format=srt

# With API_KEY set on the server, add: -H "Authorization: Bearer $COHERE_API_KEY"
```

`verbose_json` returns `text`, `segments`, `words` (`[{"word": ..., "start": ..., "end": ...}]`), `duration`, `processing_seconds` and `rtfx`. `language` takes an ISO code or English name (`it`, `Italian`); empty or `auto` detects it (pass the language on clips shorter than ~4 s when you know it). `prompt` and `temperature` are accepted for OpenAI client compatibility and ignored.

### 2. `POST /v1/chat/completions` (Multimodal `audio_url`)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://<server-ip>:8105/v1", api_key="EMPTY")  # api_key = your API_KEY if set
audio_b64 = base64.b64encode(open("audio.wav", "rb").read()).decode()

resp = client.chat.completions.create(
    model="cohere-transcribe-2-nano",  # cohere-transcribe-2 with PRESET=full
    messages=[{
        "role": "user",
        "content": [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"}}],
    }],
    extra_body={
        "chat_template_kwargs": {
            "language": "English",  # omit for auto-detect
            "transcript_mode": "clean",  # or "verbatim"
        }
    },
)
print(resp.choices[0].message.content)
```

---

## OpenWhispr Integration (Self-Hosted Live Note Recording)

Standard OpenWhispr supports `self-hosted` endpoints for Dictation and Uploads, but blocks `self-hosted` mode for **Live Note Recording (Meetings)** (`unsupportedSelfHosted`). If you only need dictation and uploads, skip this section and just configure OpenWhispr as in [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md). To record live meetings with OpenWhispr's local AEC and speaker separation against your own server, use one of two paths:

### Option A: Build from Source (`OpenWhispr/openwhispr` `main`) *(Recommended)*

Applies the patch series in `patches/openwhispr/*.patch` (verified on upstream `main` `7d79a411`) onto upstream `OpenWhispr/openwhispr` `main`. Note Recording then uses your saved OpenWhispr self-hosted base URL, model, custom headers and encrypted API key, with no hardcoded endpoints and no binary repackaging:

```powershell
# Windows (PowerShell)
.\openwhispr\build-from-source.ps1
```

```bash
# macOS / Linux
./openwhispr/build-from-source.sh
```

### Option B: Dynamic Binary Patcher (Installed `v1.12.2`+ on Windows)

If you prefer the official Windows installer (`C:\Program Files\OpenWhispr`), run `openwhispr/patch_openwhispr_meetings.py`. It leaves `C:\Program Files\OpenWhispr` untouched, discovers the hashed Vite bundles inside `resources/app.asar`, writes a patched side-by-side install into `%LOCALAPPDATA%\Programs\OpenWhispr`, and updates `OpenWhispr.exe`'s ASAR header SHA-256 integrity hash. Point it directly at the Cohere Transcribe 2 server:

```powershell
# Preview changes without writing files
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8105/v1 --model cohere-transcribe-2-nano --dry-run

# Apply the patch into %LOCALAPPDATA%\Programs\OpenWhispr, then verify ASAR + EXE integrity
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8105/v1 --model cohere-transcribe-2-nano
python openwhispr/patch_openwhispr_meetings.py --verify

# Same via environment variables (add --api-key only if the server sets API_KEY)
$env:COHERE_STT_URL   = "http://<server-ip>:8105/v1"
$env:COHERE_STT_MODEL = "cohere-transcribe-2-nano"   # cohere-transcribe-2 with PRESET=full
python openwhispr/patch_openwhispr_meetings.py
```

Omit `--api-key` when the server runs without `API_KEY`. Then configure OpenWhispr Settings following [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json). Disable auto-updates when using Option B so a later installer update does not switch you back to an unpatched `Program Files` launch.

---

## Companion Meeting CLI (`tools/meeting_notes.py`)

Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux), transcribe with Cohere Transcribe 2, optionally generate structured Markdown notes with a local LLM, save `notes.md` / `transcript.srt` / `transcript.json` under `~/Meetings/`, and push the result into OpenWhispr over its local CLI bridge (`~/.openwhispr/cli-bridge.json`, port `8200`):

```bash
# Speech-to-text (default http://127.0.0.1:8105/v1, model cohere-transcribe-2-nano)
export STT_URL="http://<server-ip>:8105/v1"          # alias: COHERE_STT_URL
# export STT_MODEL="cohere-transcribe-2"            # only with PRESET=full
# export STT_API_KEY="..."                          # only if the server sets API_KEY

# Optional note generation with any OpenAI-compatible local LLM
# (Ollama, vLLM, llama-server, TensorFold, LM Studio, or LiteLLM).
# Leave LLM_URL unset to run transcribe-only.
export LLM_URL="http://<llm-host>:11434/v1"
export LLM_MODEL="<your-model>"

python3 tools/meeting_notes.py record "Weekly Sync"
python3 tools/meeting_notes.py transcribe call.m4a "Customer Review" --language auto
python3 tools/meeting_notes.py export-openwhispr ~/Obsidian/OpenWhispr
```

---

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment or a local `.env` file (environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRESET` | `nano` | `nano` (450M, ~927 MiB VRAM) or `full` (2.0B, ~4.17 GiB VRAM). Anything else fails with a hint |
| `HOST` | `0.0.0.0` | Bind address (`127.0.0.1` for local-only, or a private/VPN IP) |
| `PORT` | `8105` | HTTP listen port |
| `SERVED_NAME` | `cohere-transcribe-2-nano` / `cohere-transcribe-2` | Model ID advertised by `/v1/models` (follows the preset) |
| `API_KEY` | *(empty)* | Optional Bearer token required on `/v1/*` |
| `MODEL_ID` | `CohereLabs/cohere-transcribe-2.0-nano` / `CohereLabs/cohere-transcribe-2.0` | Hugging Face model ID (follows the preset) |
| `MODEL_REVISION` | `5c711e69...` / `48365bd7...` | Pinned Hugging Face commit SHA (auto-cleared if `MODEL_ID` is overridden) |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | Base image (multi-arch `aarch64` + `x86_64`; override with any CUDA PyTorch image) |
| `IMAGE` | `cohere-transcribe-2:v1` | Name of the image built by `./start.sh` (shared by both presets) |
| `DTYPE` | `bf16` | Model weights precision (`bf16` or `fp16`) |
| `DEFAULT_LANGUAGE` | *(empty)* | Default language (empty = auto-detect across 14 languages, or `"English"`, `"Italian"`, `"en"`, `"it"`, ...) |
| `DEFAULT_TRANSCRIPT_MODE` | `clean` | `clean` drops fillers and repeated words, `verbatim` keeps the speech as spoken |
| `BATCH_SIZE` | `16` | Parallel GPU batch size for multi-chunk meeting audio (`1..64`) |
| `CHUNK_SECONDS` | `30` | Silence-aware target chunk duration in seconds for long audio (`5..34`) |
| `MAX_UPLOAD_MB` | `500` | Maximum upload file size in MiB |
| `HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache mounted read-only (an existing `~/.cache/speech-spark/hf` is reused when `HF_CACHE`/`HF_HOME` are unset) |
| `MEM_LIMIT` | `6g` / `12g` | Docker container memory cap (follows the preset) |
| `MEM_NEED_GIB` / `MEM_FLOOR_GIB` | `3` / `2` (nano), `7` / `5` (full) | Preflight / startup `MemAvailable` guards (`MEM_CHECK=0` overrides) |

---

## Verification

Run [`tools/verify_transcribe.py`](tools/verify_transcribe.py) against the server:

```bash
# Direct server (checks /health, /v1/models, json + verbose_json + word timestamps + srt/vtt + clean/verbatim, /v1/chat/completions)
python3 tools/verify_transcribe.py --url http://<server-ip>:8105

# PRESET=full serves the model under another name
python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --model cohere-transcribe-2

# With API_KEY set on the server
python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --api-key "$COHERE_API_KEY"

# Test with a real audio clip instead of the built-in synthetic 16 kHz tone (also validates the word times)
python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --wav sample.wav --language en
```

---

## Optional: Serving Behind LiteLLM

Cohere Transcribe 2 does not need a gateway. If you already run a [LiteLLM](https://github.com/BerriAI/litellm) proxy and want one endpoint for several backends, merge [`litellm/cohere-transcribe-entry.yaml`](litellm/cohere-transcribe-entry.yaml) under `model_list:` in your `litellm_config.yaml` (with `litellm_settings: { drop_params: true }`), then use `http://<litellm-host>:4000/v1` as the base URL with your LiteLLM key. To check it:

```bash
python3 tools/verify_transcribe.py --url http://<litellm-host>:4000/v1 --api-key "$LITELLM_API_KEY" --litellm
```
