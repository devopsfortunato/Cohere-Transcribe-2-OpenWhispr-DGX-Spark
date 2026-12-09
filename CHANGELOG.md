# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

### Added

- **Native `transcribe.cpp` CUDA GGUF backend & selective mixed-precision default (`scripts/config.sh`, `scripts/prepare.sh`, `start.sh`, `app/server.py`):**
  - Switched default `PRESET` to **`q4-mixed`** (`devopsfortunato/cohere-transcribe-2.0-GGUF` / `cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf`, 2.15B, 1.53 GiB GGUF, served as `cohere-transcribe-2`), running in-process via `handy-computer/transcribe.cpp` CUDA (`fcdf11ce`, zero PyTorch VRAM overhead) with native 10 ms word timestamps, `clean`/`verbatim` modes, and batched GPU chunk execution.
  - Added `PRESET=q4` (`Q4_K_M`, 1.31 GiB) and `PRESET=q8` (`Q8_0`, 2.19 GiB) alongside existing PyTorch BF16 presets (`PRESET=nano`, `PRESET=full`) in one shared Docker image (`cohere-transcribe-2:v2`).
  - Documented the 628-clip RTX PRO 6000 Blackwell (`sm_120a`) 5-way benchmark table across Official 14-lang, LibriSpeech `test-clean`, `test-other`, and FLEURS Italian (`README.md`, `CREDITS.md`).

### Changed

- **Default client model ID updated to `cohere-transcribe-2`** across `.env.example`, `openwhispr/config-template.json`, `openwhispr/WORKFLOW.md`, `openwhispr/patch_openwhispr_meetings.py`, `tools/meeting_notes.py`, `tools/verify_transcribe.py`, and `litellm/cohere-transcribe-entry.yaml`.
- **OpenWhispr self-hosted Live Note Recording merged upstream (`README.md`, `openwhispr/WORKFLOW.md`, `openwhispr/build-from-source.{sh,ps1}`):** updated docs for the upstream merge of [`OpenWhispr/openwhispr#3668`](https://github.com/OpenWhispr/openwhispr/pull/3668) (`e66aa81`, merged 2026-12-09), and updated `build-from-source.{sh,ps1}` to skip `patches/openwhispr/*.patch` automatically when building upstream `main` (`e66aa81`+) while preserving patch application for older pre-merge refs.

## [1.0.0] - 2026-12-07

### Added

- **Single-command Cohere Transcribe 2 serving recipe** (`start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/banner.sh`, `.env.example`) targeting an **NVIDIA DGX Spark or any NVIDIA CUDA GPU Linux machine** (`aarch64` or `x86_64`) with `HOST=0.0.0.0`, `PORT=8105`, and no gateway required:
  - `PRESET=nano` (default): [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (`5c711e69`, 450M, `bfloat16`, ~927 MiB GPU, served as `cohere-transcribe-2-nano`).
  - `PRESET=full` (opt-in): [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`48365bd7`, 2.0B, `bfloat16`, ~4.17 GiB GPU, served as `cohere-transcribe-2`).
  - `PRESET=full ./start.sh restart` downloads and verifies the 2.0B checkpoint and reuses the Docker image: the prepared-state marker records the preset and `MODEL_ID@revision`, the image hash does not.
- **OpenAI-compatible FastAPI server (`app/server.py`)**:
  - `POST /v1/audio/transcriptions` (OpenAI Whisper drop-in with `json`, `verbose_json`, `text`, `srt`, and `vtt` outputs, `clean` / `verbatim` transcript modes, 14 languages by ISO code or English name plus automatic detection, single-pass RAM decode for short dictation clips, silence-valley 30 s chunking + `BATCH_SIZE=16` GPU batching for long meetings).
  - Native 10 ms word timestamps from the model's alignment heads (`words`, `segments`, SRT/VTT cues; `timestamp_granularities[]` and `timestamp_granularities` accepted), with a safe fallback on silent audio.
  - `POST /v1/chat/completions` (`audio_url` / `input_audio` base64 data URLs + `chat_template_kwargs` with `language` and `transcript_mode`).
  - `GET /v1/models` and `GET /health` (preset, live request counter and CUDA MiB telemetry); requests queue behind a GPU lock so concurrent clients never cause CUDA OOM.
- **OpenWhispr self-hosted workflow & live meeting integration (`openwhispr/`, `patches/openwhispr/`)**:
  - **Standard OpenWhispr vs. This Recipe** matrix clarifying that standard OpenWhispr supports on-device models and self-hosted Dictation/Uploads, while self-hosted Live Note Recording is blocked upstream (`unsupportedSelfHosted`) and unlocked here.
  - **Option A: source build from latest `OpenWhispr/openwhispr` `main`** (`patches/openwhispr/0001-feat-meetings-support-self-hosted-endpoints-for-live.patch`, `openwhispr/build-from-source.ps1`, `openwhispr/build-from-source.sh`) unlocking native `self-hosted` Live Note Recording with local AEC and automatic speaker separation.
  - **Option B: version-agnostic Windows binary patcher** (`openwhispr/patch_openwhispr_meetings.py`) unlocking `self-hosted` Live Note Recording on installed releases into `%LOCALAPPDATA%\Programs\OpenWhispr` with dynamic Vite asset discovery, optional API key (`COHERE_API_KEY` / `STT_API_KEY`), and full ASAR + EXE SHA-256 verification.
  - Zero-cloud workflow guide (`openwhispr/WORKFLOW.md`) and model-agnostic configuration reference (`openwhispr/config-template.json`) connecting OpenWhispr directly to `http://<server-ip>:8105/v1` with optional local LLM choices (built-in `llama.cpp`, Ollama, vLLM, `llama-server`, TensorFold, LM Studio).
- **Companion tools (`tools/`)**:
  - `tools/meeting_notes.py`: cross-platform (Windows WASAPI loopback + Linux PulseAudio/PipeWire) meeting recorder, direct Cohere Transcribe 2 transcriber (`STT_URL` / `STT_MODEL`), optional independent local LLM Markdown summarizer (`LLM_URL` / `LLM_MODEL`), and OpenWhispr CLI bridge (`:8200`) sync & Markdown/Obsidian exporter.
  - `tools/verify_transcribe.py`: stdlib-only end-to-end health, `/v1/models`, synthetic 16 kHz WAV `/v1/audio/transcriptions` (`json`, `verbose_json`, word timestamps, `srt`, `vtt`, `clean` / `verbatim`), and `/v1/chat/completions` verifier, plus a `--litellm` mode.
- **Optional LiteLLM snippet (`litellm/cohere-transcribe-entry.yaml`)**: minimal `cohere-transcribe-2-nano` `audio_transcription` entry, a commented `cohere-transcribe-2` entry for `PRESET=full`, and a commented generic local-LLM placeholder.
- **Repository hygiene, CI & Release automation**: `.gitignore`, `.gitattributes` (strict LF), `.gitleaks.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/release.yml`, `LICENSE`, `NOTICE`, `CREDITS.md`, and `CONTRIBUTING.md`.

[Unreleased]: https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/devopsfortunato/Cohere-Transcribe-2-OpenWhispr-DGX-Spark/releases/tag/v1.0.0
