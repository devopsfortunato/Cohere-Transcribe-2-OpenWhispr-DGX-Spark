<p align="center">
  <img src="assets/banner.png" alt="Cohere Transcribe 2 + OpenWhispr on DGX Spark" width="100%">
</p>

<h1 align="center">Cohere Transcribe 2 + OpenWhispr</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a></sub>
  <br>
  <sub><b>Cohere Transcribe 2.0</b> (Default: 2.15B <b>Q8_0-FFN-Q4_K GGUF</b>, 1.53 GiB via <code>transcribe.cpp</code> CUDA · plus <code>q4</code>, <code>q8</code>, <code>nano</code>, <code>full</code> presets · 14 languages · 10 ms word timestamps) on a DGX Spark or any NVIDIA CUDA GPU · <b>OpenWhispr Desktop</b> 100% local voice &amp; live meetings (merged upstream in <a href="https://github.com/OpenWhispr/openwhispr/pull/3668">OpenWhispr#3668</a>)</sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

Host **[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** (2.15B, 14 languages, Apache 2.0) on an **NVIDIA DGX Spark** or **any NVIDIA CUDA GPU machine**, then point **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** on your desktop (Windows, macOS or Linux) straight at `http://<server-ip>:8105/v1` for **100% self-hosted dictation, file uploads and live meeting Note Recording**. No cloud calls and no gateway are required.

- **Five presets, one image (`PRESET=q4-mixed` is the default):**
  - **`PRESET=q4-mixed` *(default)*** (`devopsfortunato/cohere-transcribe-2.0-GGUF` / `cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf`, 2.15B selective mixed-precision, **1.53 GiB** via `transcribe.cpp` CUDA, served as `cohere-transcribe-2`): full 2.15B BF16-equivalent WER and **0.0 / 0.0 ms** word-timestamp drift at 2.64x smaller size than BF16.
  - **`PRESET=q4`** (`cohere-transcribe-2.0-Q4_K_M.gguf`, **1.31 GiB**, served as `cohere-transcribe-2-q4`): standard `Q4_K_M` GGUF, saves another 229 MiB.
  - **`PRESET=q8`** (`cohere-transcribe-2.0-Q8_0.gguf`, **2.19 GiB**, served as `cohere-transcribe-2-q8`): uniform `Q8_0` GGUF.
  - **`PRESET=nano`** (`CohereLabs/cohere-transcribe-2.0-nano`, 450M BF16 PyTorch, **~927 MiB VRAM**, served as `cohere-transcribe-2-nano`): smallest footprint and fastest raw compute.
  - **`PRESET=full`** (`CohereLabs/cohere-transcribe-2.0`, 2.15B BF16 PyTorch, **~4.17 GiB VRAM**, served as `cohere-transcribe-2`): reference unquantized BF16 checkpoint.
  - Switching presets (`PRESET=q4 ./start.sh restart`, `PRESET=nano ./start.sh restart`, etc.) downloads and verifies only the selected checkpoint and **never rebuilds the Docker image**.
- **Model features (all presets):**
  - 14 languages (`ar de el en es fr it ja ko nl pl pt vi zh`) with automatic language detection or a forced language.
  - `clean` (drops fillers and repeated words) and `verbatim` transcripts.
  - **Native 10 ms word timestamps** from the model's own alignment heads: real `words`, `segments`, SRT and WebVTT. The model returns an empty transcript on silence (0 silence hallucinations measured).
- **OpenAI-compatible API (`app/server.py`, port `8105`):**
  - Runs `handy-computer/transcribe.cpp` CUDA in-process for GGUF presets (`q4-mixed`, `q4`, `q8`) without importing PyTorch (saves ~400 MiB VRAM and loads in ~4.6 s on DGX Spark), or PyTorch `transformers` for BF16 presets (`nano`, `full`).
  - `POST /v1/audio/transcriptions`: OpenAI Whisper drop-in (`json`, `verbose_json`, `text`, `srt`, `vtt`, `timestamp_granularities[]`, `transcript_mode`). Short clips (`<= 30s`) decode in RAM in a single pass. Long meetings split on the lowest-energy 100 ms silence valley near each 30 s window and transcribe in parallel GPU batches (`BATCH_SIZE=16`).
  - `POST /v1/chat/completions`: multimodal `audio_url` / `input_audio` data URLs + `chat_template_kwargs` (`language`, `transcript_mode`).
  - `GET /v1/models` and `GET /health` (preset, backend, active request count and CUDA MiB telemetry).
- **OpenWhispr live meetings merged upstream ([`OpenWhispr/openwhispr#3668`](https://github.com/OpenWhispr/openwhispr/pull/3668)):**
  - **Upstream `main` (`e66aa81`+, merged 2026-12-09):** self-hosted Live Note Recording is now built into OpenWhispr natively. `openwhispr/build-from-source.ps1` / `.sh` builds upstream `main` directly (and skips the legacy patch automatically).
  - **Legacy binary patcher (`v1.12.2`-`v1.12.5` on Windows):** `openwhispr/patch_openwhispr_meetings.py` remains available until the next tagged desktop release after `v1.12.5` ships.
- **One command on the server:** `./start.sh` builds the image, downloads and verifies the model, launches the server on port `8105` and runs an audio smoke test. `./stop.sh` stops it.

---

## Presets Measured on a DGX Spark (GB10)

| | 2.0 `Q8_0-FFN-Q4_K` (`PRESET=q4-mixed`, **default**) | 2.0 Nano (`PRESET=nano`, opt-in) | 2.0 BF16 (`PRESET=full`, opt-in) |
| --- | --- | --- | --- |
| Backend / Weights | `transcribe.cpp` CUDA (`sm_121`) / **1.53 GiB GGUF** | PyTorch BF16 / ~0.9 GiB | PyTorch BF16 / ~4.1 GiB |
| Parameters / Live GPU Memory | 2.15B / **1,886 MiB** (1,567 MiB weights) | 450M / **927 MiB** | 2.15B / **4,169 MiB** |
| Cold load time (GB10) | **4.59 s** | 13.67 s | ~18 s |
| 10 s speech latency, EN / IT (GB10, batch 1) | **276 ms** (`36.3x`) / **282 ms** (`35.5x`) | 180 ms / 366 ms (`32-46x`) | 305 ms / 650 ms (`20-26x`) |
| Accuracy vs. 2.0 BF16 (628-clip eval) | **Matches BF16** (+0.00 pp 14-lang & IT) | -0.24 to -0.91 pp worse WER | Reference |
| Silence hallucinations | **0** | **0** | **0** |
| Word timestamps (10 ms) | **0.0 / 0.0 ms** drift (`F32` heads) | 0.0 / 50.0 ms drift | Reference |
| Code-switching WER (SwitchLingua, 8 langs + EN) | **7.05%** (2.15B base) | 14.91% | **7.05%** |

**Why `q4-mixed` replaced `nano` as the default:** on live meetings, the 450M Nano checkpoint made noticeably more errors (especially in Italian, noisy audio, and code-switching). Selective mixed-precision `Q8_0-FFN-Q4_K` gives full 2.15B accuracy and exact 10 ms word timestamps at **1,886 MiB** GPU memory, loads 3x faster than PyTorch (`4.59 s`), and runs at **~36x real-time** on GB10 alongside a local LLM server. Switch presets anytime with `PRESET=q4|q8|nano|full ./start.sh restart`.

---

## GGUF Quantizations (`transcribe.cpp`)

<p align="center">
  <img src="assets/benchmarks-gguf-rtx6000.png" alt="Cohere Transcribe 2.0 Selective Mixed-Precision GGUF Benchmarks" width="100%">
</p>

All three quantized GGUFs (`Q8_0-FFN-Q4_K`, `Q4_K_M`, `Q8_0`), per-tensor audits, and reproduction scripts are published at **[`devopsfortunato/cohere-transcribe-2.0-GGUF`](https://huggingface.co/devopsfortunato/cohere-transcribe-2.0-GGUF)** (Apache-2.0) for [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) on NVIDIA CUDA GPUs, Apple Silicon, or CPU.

The headline **`cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf`** (`1,568.4 MiB / 1.532 GiB`, `6.127 bpw`) uses `Q8_0` as the base quantization and overrides only the 48 encoder Macaron SwiGLU FFN linear projections (`288` tensors, `1,415.6M` params) to `Q4_K`, keeping encoder self-attention (`314.6M`), Conformer pointwise conv (`235.9M`), and the 8-layer decoder + bridge + tied embeddings (`152.3M`) at `Q8_0`, and the 33 CTC + word-boundary alignment head tensors (`21.2M`) in `F32` (required by `transcribe.cpp`'s `cohere_v2` loader so 10 ms word timestamps do not drift):

```bash
transcribe-quantize \
  cohere-transcribe-2.0-BF16.gguf \
  cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf \
  --quant Q8_0 \
  --tensor-type '^enc\.blocks\.[0-9]+\.ff[12]\.(gate|up|down)_proj\.weight$=Q4_K'
```

### 5-Way Benchmark on NVIDIA RTX PRO 6000 Blackwell (`transcribe.cpp`, CUDA `sm_120a`, 628 clips / ~106.5 min)

| Arm | Size (GiB) | Official 14-lang WER (28 clips) | Word-TS Drift (med / p95 ms) | LibriSpeech `test-clean` (200) | LibriSpeech `test-other` (200) | FLEURS Italian (200) | Exact Match (14-lang / other / IT) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **2.0-BF16** (ref) | 4.045 | 10.33% (`90.7x`) | ref | 1.25% (`152.6x`) | 3.42% (`138.5x`) | 1.92% (`192.6x`) | 100% / 100% / 100% |
| **2.0-Q8_0** | 2.191 | 10.33% (`96.9x`) | **0.0 / 0.0** | 1.25% (`140.8x`) | 3.45% (`128.1x`) | 1.92% (`178.1x`) | 96.4% / 98.5% / 98.5% |
| **2.0-Q8_0-FFN-Q4_K** | **1.532** | **10.33%** (`94.1x`) | **0.0 / 0.0** | **1.32%** (`142.2x`) | **3.47%** (`129.1x`) | **1.92%** (`179.7x`) | **92.9% / 97.0% / 95.5%** |
| **2.0-Q4_K_M** | 1.308 | 10.23% (`91.8x`) | 0.0 / 10.0 | 1.25% (`140.5x`) | 3.40% (`129.0x`) | 1.88% (`178.9x`) | 89.3% / 96.5% / 94.5% |
| **2.0-nano-BF16** | 0.877 | 11.25% (`126.3x`) | 0.0 / 50.0 | 1.50% (`336.1x`) | 4.13% (`304.6x`) | 2.70% (`457.7x`) | 42.9% / 76.0% / 76.0% |

- **`2.0-Q8_0-FFN-Q4_K` vs `2.0-Q8_0`:** cuts 675 MiB (-30%) at identical speed with 0.0 / 0.0 ms word-timestamp drift and BF16-equivalent WER.
- **`2.0-Q8_0-FFN-Q4_K` vs `2.0-Q4_K_M`:** WER and speed are statistically tied across all four corpora; the extra 229 MiB buys 0.0 ms p95 word-timestamp drift (vs 10.0 ms) and higher exact transcript parity with `BF16` across 3 of 4 suites.
- **Both 2.15B Q4 quants vs `2.0-nano-BF16`:** 0.24 to 0.91 pp lower WER across every corpus and 93-99% vs 43-90% exact match (`nano` remains ~2.4x faster in compute when running on constrained CPUs).

---

## Architecture

```text
  Desktop (Windows / macOS / Linux)                 GPU server (DGX Spark or any NVIDIA CUDA GPU)
┌──────────────────────────────────────────┐      ┌──────────────────────────────────────────┐
│ OpenWhispr Desktop                       │      │ Cohere Transcribe 2 container            │
│  ├─ Push-to-talk Dictation ──────────────┤      │  PRESET=q4-mixed (1.53 GiB GGUF, default)│
│  ├─ Live Note Recording (meetings) *     ├─────►│  POST /v1/audio/transcriptions           │
│  └─ File Uploads ────────────────────────┤ HTTP │  http://<server-ip>:8105/v1              │
│                                          │      └──────────────────────────────────────────┘
│  Note Formatting / Agents / Translation  │      ┌──────────────────────────────────────────┐
│   └─ optional local LLM ─────────────────┼─────►│ Any OpenAI-compatible local LLM          │
│      (built-in llama.cpp needs no server)│      │ Ollama, vLLM, llama-server, TensorFold,  │
│                                          │      │ LM Studio (optional)                     │
└──────────────────────────────────────────┘      └──────────────────────────────────────────┘
 * Live Note Recording is merged in upstream OpenWhispr main (PR #3668); releases <= v1.12.5 need Option A or B.
```

All speech-to-text goes to Cohere Transcribe 2. The LLM branch is optional and independent: use OpenWhispr's built-in on-device `llama.cpp`, or any OpenAI-compatible server you already run. See [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json) for the client setup.

---

## Standard OpenWhispr vs. This Recipe

| Capability | Standard OpenWhispr | With this recipe |
| --- | --- | --- |
| On-device local models (`whisper.cpp`, Parakeet, `llama.cpp`) | **Supported** | Unchanged |
| Self-hosted LAN/GPU server (`:8105`) for **Dictation** and **File Uploads** | **Supported** (`self-hosted` mode) | Unchanged; this repo provides the server (Cohere Transcribe 2) |
| Self-hosted LAN/GPU server (`:8105`) for **Live Note Recording (Meetings)** | **Merged upstream** in `main` (`e66aa81`, [PR #3668](https://github.com/OpenWhispr/openwhispr/pull/3668)); blocked in older releases through `v1.12.5` (`unsupportedSelfHosted`) | Build upstream `main` with Option A (no patch needed), or use Option B on installed `v1.12.2`-`v1.12.5` Windows binaries |
| Self-hosted or local LLM for Note Formatting, Agents and Translation | **Supported** | Unchanged; use any OpenAI-compatible server or the built-in `llama.cpp` |

In short: stock OpenWhispr `main` (and releases after `v1.12.5`) now works out of the box with this server for dictation, file uploads, and live meetings thanks to [OpenWhispr/openwhispr#3668](https://github.com/OpenWhispr/openwhispr/pull/3668). You only need Option B if you are still running an installed `v1.12.2`-`v1.12.5` binary.

---

## Requirements

- **Server (DGX Spark or any NVIDIA CUDA GPU machine, `aarch64` or `x86_64`):**
  - Linux with Docker + NVIDIA Container Toolkit (user in the `docker` group).
  - `PRESET=q4-mixed` (default): ~1.9 GiB free VRAM, ~3 GiB `MemAvailable` and ~4 GB free disk under `$HF_CACHE`.
  - `PRESET=q4` / `q8`: ~1.7 GiB / ~2.6 GiB free VRAM and ~4-6 GB free disk.
  - `PRESET=nano` / `full` (PyTorch BF16): ~1 GiB / ~4.2 GiB free VRAM and ~5-12 GB free disk.
  - The default `BASE_IMAGE` is `nvcr.io/nvidia/pytorch:26.07-py3` (multi-arch). Any CUDA-enabled PyTorch image works via `BASE_IMAGE=...`. The image build compiles `handy-computer/transcribe.cpp` (`libtranscribe.so` CUDA + Python bindings, targeting the host GPU SM via `CUDA_ARCHS`) for the GGUF presets, and installs `transformers` from `main` (`--no-deps`) for the PyTorch BF16 presets.
- **Desktop (OpenWhispr client, Windows / macOS / Linux):**
  - OpenWhispr `main` (`e66aa81`+ / releases after `v1.12.5`) works natively for dictation, uploads, and live meetings. Older installed `v1.12.2`-`v1.12.5` Windows releases can still use Option B for live meetings. Requires network access to the server over LAN, VPN or Tailscale.
  - Python 3.10+ for `tools/verify_transcribe.py`, `tools/meeting_notes.py` and Option B's patcher.

---

## Quick Start

On the GPU server:

```bash
git clone https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark.git
cd Cohere-Transcribe-2-OpenWhispr-DGX-Spark
./start.sh                      # PRESET=q4-mixed (default: 2.15B Q8_0-FFN-Q4_K GGUF, 1.53 GiB)
# PRESET=q4 ./start.sh restart   # 2.15B standard Q4_K_M GGUF (1.31 GiB)
# PRESET=nano ./start.sh restart # 450M BF16 PyTorch (~0.9 GiB VRAM)
# PRESET=full ./start.sh restart # 2.15B BF16 PyTorch (~4.2 GiB VRAM)
```

On first run, `./start.sh` executes five steps:
1. Builds the `cohere-transcribe-2:v2` image from `BASE_IMAGE` (`ffmpeg`, `libsndfile1`, `transcribe.cpp` CUDA shared library + Python bindings, `transformers` from `main`, FastAPI, Uvicorn) and verifies both `transcribe_cpp` and PyTorch CUDA.
2. Downloads the pinned checkpoint of the active preset (`devopsfortunato/cohere-transcribe-2.0-GGUF` / `cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf` by default) into `$HF_CACHE/hub` and verifies the GGUF header (or `config.json` + `model.safetensors` for PyTorch presets).
3. Checks port availability and `MemAvailable` (without touching other running GPU containers).
4. Launches `cohere-transcribe-2` on `HOST:PORT` (default `0.0.0.0:8105`), warms CUDA kernels and reports GPU allocation.
5. Sends a synthetic WAV to `/v1/audio/transcriptions` to verify end-to-end serving.

Then, on your desktop, set OpenWhispr's self-hosted STT base URL to `http://<server-ip>:8105/v1` with model `cohere-transcribe-2` (or `cohere-transcribe-2-nano` when running `PRESET=nano`); see [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md).

> [!WARNING]
> The server binds to `0.0.0.0` by default so desktops can reach it. On networks you do not fully trust, set `API_KEY` (clients then send it as a Bearer token), bind to a private interface with `HOST=<private-ip>`, or reach the server over a VPN such as Tailscale.

Common lifecycle commands (override via environment or a `.env` copied from [`.env.example`](.env.example)):

```bash
./start.sh restart                               # stop and start again
PRESET=q4 ./start.sh restart                     # switch to standard Q4_K_M GGUF (1.31 GiB, reuses the image)
PRESET=q8 ./start.sh restart                     # switch to uniform Q8_0 GGUF (2.19 GiB)
PRESET=nano ./start.sh restart                   # switch to 450M BF16 PyTorch (~0.9 GiB VRAM)
PRESET=full ./start.sh restart                   # switch to 2.15B BF16 PyTorch (~4.2 GiB VRAM)
PRESET=q4-mixed ./start.sh restart               # back to the 1.53 GiB selective mixed-precision default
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
    model="cohere-transcribe-2",  # cohere-transcribe-2-nano with PRESET=nano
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

Our upstream PR **[`OpenWhispr/openwhispr#3668`](https://github.com/OpenWhispr/openwhispr/pull/3668)** (`feat(meetings): support self-hosted endpoints for live Note Recording`, commit `e66aa81`) was **merged into `OpenWhispr/openwhispr` `main` on 2026-12-09**.

- **If you run a release after `v1.12.5` (or build `main`):** no patch is needed. Configure OpenWhispr Settings following [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md).
- **If you want a build from upstream `main` right now (Option A):** run the source build script below. It detects that `#3668` is already in `main` and builds cleanly without applying `patches/openwhispr/*.patch` (if you pass an older pre-`e66aa81` `--ref`, it still applies the archived patch series):

```powershell
# Windows (PowerShell)
.\openwhispr\build-from-source.ps1
```

```bash
# macOS / Linux
./openwhispr/build-from-source.sh
```

### Option B: Legacy Binary Patcher (Installed `v1.12.2`-`v1.12.5` on Windows)

If you are on an installed pre-merge Windows release (`v1.12.2` through `v1.12.5` in `C:\Program Files\OpenWhispr`), run `openwhispr/patch_openwhispr_meetings.py`. It leaves `C:\Program Files\OpenWhispr` untouched, discovers the hashed Vite bundles inside `resources/app.asar`, writes a patched side-by-side install into `%LOCALAPPDATA%\Programs\OpenWhispr`, and updates `OpenWhispr.exe`'s ASAR header SHA-256 integrity hash. Point it directly at the Cohere Transcribe 2 server:

```powershell
# Preview changes without writing files
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8105/v1 --model cohere-transcribe-2 --dry-run

# Apply the patch into %LOCALAPPDATA%\Programs\OpenWhispr, then verify ASAR + EXE integrity
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8105/v1 --model cohere-transcribe-2
python openwhispr/patch_openwhispr_meetings.py --verify

# Same via environment variables (add --api-key only if the server sets API_KEY)
$env:COHERE_STT_URL   = "http://<server-ip>:8105/v1"
$env:COHERE_STT_MODEL = "cohere-transcribe-2"        # cohere-transcribe-2-nano with PRESET=nano
python openwhispr/patch_openwhispr_meetings.py
```

Omit `--api-key` when the server runs without `API_KEY`. Then configure OpenWhispr Settings following [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json). Disable auto-updates when using Option B so a later installer update does not switch you back to an unpatched `Program Files` launch.

---

## Companion Meeting CLI (`tools/meeting_notes.py`)

Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux), transcribe with Cohere Transcribe 2, optionally generate structured Markdown notes with a local LLM, save `notes.md` / `transcript.srt` / `transcript.json` under `~/Meetings/`, and push the result into OpenWhispr over its local CLI bridge (`~/.openwhispr/cli-bridge.json`, port `8200`):

```bash
# Speech-to-text (default http://127.0.0.1:8105/v1, model cohere-transcribe-2)
export STT_URL="http://<server-ip>:8105/v1"          # alias: COHERE_STT_URL
# export STT_MODEL="cohere-transcribe-2-nano"       # only with PRESET=nano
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
| `PRESET` | `q4-mixed` | `q4-mixed` (default, 1.53 GiB selective GGUF), `q4` (1.31 GiB GGUF), `q8` (2.19 GiB GGUF), `nano` (450M BF16), or `full` (2.15B BF16) |
| `BACKEND` | `gguf` / `pytorch` | `gguf` (`transcribe.cpp` CUDA) for `q4-mixed`/`q4`/`q8`, `pytorch` (`transformers`) for `nano`/`full` |
| `HOST` | `0.0.0.0` | Bind address (`127.0.0.1` for local-only, or a private/VPN IP) |
| `PORT` | `8105` | HTTP listen port |
| `SERVED_NAME` | `cohere-transcribe-2` (default) | Model ID advertised by `/v1/models` (`cohere-transcribe-2` for `q4-mixed`/`full`; `-q4`, `-q8`, `-nano` for the others) |
| `API_KEY` | *(empty)* | Optional Bearer token required on `/v1/*` |
| `MODEL_ID` | `devopsfortunato/cohere-transcribe-2.0-GGUF` | Hugging Face repo ID (follows the preset) |
| `GGUF_FILE` | `cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf` | Single GGUF file downloaded & served when `BACKEND=gguf` |
| `MODEL_REVISION` | `6116912e...` | Pinned Hugging Face commit SHA (auto-cleared if `MODEL_ID` is overridden) |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | Base image (multi-arch `aarch64` + `x86_64`; override with any CUDA PyTorch image) |
| `IMAGE` | `cohere-transcribe-2:v2` | Name of the image built by `./start.sh` (shared by all 5 presets) |
| `CUDA_ARCHS` | *(auto)* | Target CUDA SM list for `transcribe.cpp` build (auto-detected via `nvidia-smi`, fallback `80;86;89;90;120;121`) |
| `TRANSCRIBE_BACKEND` | `cuda` | `transcribe.cpp` compute backend (`cuda` or `cpu`) for GGUF presets |
| `DTYPE` | `q8_0-ffn-q4_k` / `bf16` | Quant label (GGUF) or PyTorch weights precision (`bf16` / `fp16`) |
| `DEFAULT_LANGUAGE` | *(empty)* | Default language (empty = auto-detect across 14 languages, or `"English"`, `"Italian"`, `"en"`, `"it"`, ...) |
| `DEFAULT_TRANSCRIPT_MODE` | `clean` | `clean` drops fillers and repeated words, `verbatim` keeps the speech as spoken |
| `BATCH_SIZE` | `16` | Parallel GPU batch size for multi-chunk meeting audio (`1..64`) |
| `CHUNK_SECONDS` | `30` | Silence-aware target chunk duration in seconds for long audio (`5..34`) |
| `MAX_UPLOAD_MB` | `500` | Maximum upload file size in MiB |
| `HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache mounted read-only (an existing `~/.cache/speech-spark/hf` is reused when `HF_CACHE`/`HF_HOME` are unset) |
| `MEM_LIMIT` | `6g` / `8g` / `12g` | Docker container memory cap (`6g` for `q4-mixed`/`q4`/`nano`, `8g` for `q8`, `12g` for `full`) |
| `MEM_NEED_GIB` / `MEM_FLOOR_GIB` | `3` / `2` (`q4-mixed`/`q4`/`nano`), `4` / `3` (`q8`), `7` / `5` (`full`) | Preflight / startup `MemAvailable` guards (`MEM_CHECK=0` overrides) |

---

## Verification

Run [`tools/verify_transcribe.py`](tools/verify_transcribe.py) against the server:

```bash
# Direct server (checks /health, /v1/models, json + verbose_json + word timestamps + srt/vtt + clean/verbatim, /v1/chat/completions)
python3 tools/verify_transcribe.py --url http://<server-ip>:8105

# PRESET=nano serves the model under cohere-transcribe-2-nano
python3 tools/verify_transcribe.py --url http://<server-ip>:8105 --model cohere-transcribe-2-nano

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
