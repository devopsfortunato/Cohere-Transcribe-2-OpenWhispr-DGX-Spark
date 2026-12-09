# OpenWhispr + Cohere Transcribe 2: Local Voice & Meeting Workflow

This guide documents a **100% self-hosted, zero-cloud** OpenWhispr setup:

1. **Cohere Transcribe 2** (`:8105`) on a DGX Spark or any NVIDIA CUDA GPU machine, used for multilingual speech-to-text across dictation, uploads and live meeting recording. `PRESET=nano` (default, `CohereLabs/cohere-transcribe-2.0-nano`, 450M, ~927 MiB VRAM, model name `cohere-transcribe-2-nano`) is the everyday choice. `PRESET=full` (`CohereLabs/cohere-transcribe-2.0`, 2.0B, ~4.17 GiB VRAM, model name `cohere-transcribe-2`) is the opt-in upgrade for noisy and code-switched calls: `PRESET=full ./start.sh restart`.
2. **An optional local LLM** for Note Formatting, Agents and Translation: OpenWhispr's built-in on-device `llama.cpp`, or any self-hosted OpenAI-compatible server (Ollama, vLLM, llama-server, TensorFold, LM Studio).

OpenWhispr connects to Cohere Transcribe 2 directly. No gateway is required.

---

## Architecture

```text
 Desktop (Windows / macOS / Linux)                 GPU server (DGX Spark or any NVIDIA CUDA GPU)
┌──────────────────────────────────────────┐      ┌──────────────────────────────────────────┐
│ OpenWhispr Desktop                       │      │ Cohere Transcribe 2 (:8105, ~1 GiB nano) │
│  ├─ Push-to-talk Dictation ──────────────┤      │  POST /v1/audio/transcriptions           │
│  ├─ Live Note Recording (meetings) *     ├─────►│  http://<server-ip>:8105/v1              │
│  └─ File Uploads ────────────────────────┤      └──────────────────────────────────────────┘
│                                          │
│  Note Formatting / Agents / Translation  │      ┌──────────────────────────────────────────┐
│   ├─ built-in llama.cpp (on-device)      │      │ Optional OpenAI-compatible local LLM     │
│   └─ or self-hosted LLM ─────────────────┼─────►│ e.g. http://<llm-host>:11434/v1 (Ollama) │
│                                          │      └──────────────────────────────────────────┘
│  Local CLI Bridge (127.0.0.1:8200) ◄── tools/meeting_notes.py
└──────────────────────────────────────────┘
 * Merged upstream in OpenWhispr main (PR #3668, commit e66aa81); releases <= v1.12.5 need Option A or B.
```

No audio, transcript, screen context or note leaves your own network or VPN.

---

## Standard vs. Patched OpenWhispr

| Capability | Upstream OpenWhispr (`main` `e66aa81`+ / > `v1.12.5`) | Installed `v1.12.2`-`v1.12.5` |
| --- | --- | --- |
| On-device local models (`whisper.cpp`, Parakeet, `llama.cpp`) | Supported | Supported |
| Self-hosted server (`:8105`) for **Dictation** and **Uploads** | Supported | Supported |
| Self-hosted server (`:8105`) for **Live Note Recording (Meetings)** | **Supported natively** ([PR #3668](https://github.com/OpenWhispr/openwhispr/pull/3668), merged 2026-12-09) | Blocked (`unsupportedSelfHosted`); unlocked via Option B |
| Self-hosted or local LLM for Note Formatting, Agents, Translation | Supported | Supported |

Self-hosted Live Note Recording is now merged into upstream `OpenWhispr/openwhispr` `main` via [PR #3668](https://github.com/OpenWhispr/openwhispr/pull/3668) (`e66aa81`).

- **Option A: Build from latest `OpenWhispr/openwhispr` `main` (recommended until the next desktop release ships).** Runs `build-from-source.ps1` (Windows) or `build-from-source.sh` (macOS/Linux). The script detects that `#3668` is already merged in `main` and skips the legacy patch automatically (if you explicitly pass an older pre-`e66aa81` `--ref`, it still applies `patches/openwhispr/*.patch`).
- **Option B: Legacy binary patcher for installed Windows releases (`v1.12.2`-`v1.12.5`).** Finds the hashed renderer assets inside `resources/app.asar`, unlocks `self-hosted` Note Recording in a side-by-side user install (`%LOCALAPPDATA%\Programs\OpenWhispr`) and updates the `OpenWhispr.exe` ASAR header SHA-256 integrity hash, without touching `C:\Program Files\OpenWhispr`. See `patch_openwhispr_meetings.py`:

  ```powershell
  python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8105/v1 --model cohere-transcribe-2-nano
  python openwhispr/patch_openwhispr_meetings.py --verify
  # add --api-key <key> only if the server sets API_KEY; use --model cohere-transcribe-2 with PRESET=full
  ```

---

## 1. OpenWhispr Account & Privacy Baseline

Use [`config-template.json`](config-template.json) as your checklist when configuring OpenWhispr:

- **Account:** Skip sign-in (`skipAuth: true`, `isSignedIn: false`).
- **Auto-updates:** Disable auto-updates when running a patched binary (`autoUpdatesEnabled: false`) so an upstream update does not supersede your patched copy with an unpatched installer.
- **Encrypted keys:** If the Cohere Transcribe 2 server (or your LLM server) requires a key, enter it in the OpenWhispr Settings UI under the matching custom/self-hosted section. OpenWhispr stores credentials encrypted on disk (for example `AppData/Roaming/open-whispr/secure-keys/*.enc` on Windows). If the server runs without `API_KEY`, leave the key empty.

---

## 2. Speech-to-Text (STT) Settings

Start the server first (`./start.sh` on the GPU machine), then point all three STT surfaces at Cohere Transcribe 2:

| Surface | Mode | Provider | Base URL | Model |
| --- | --- | --- | --- | --- |
| **Dictation** | `self-hosted` | `custom` | `http://<server-ip>:8105/v1` | `cohere-transcribe-2-nano` |
| **Live Note Recording (Meetings)** * | `self-hosted` | `custom` | `http://<server-ip>:8105/v1` | `cohere-transcribe-2-nano` |
| **Uploads** | `self-hosted` | `custom` | `http://<server-ip>:8105/v1` | `cohere-transcribe-2-nano` |

\* Native on OpenWhispr `main` (`e66aa81`+) and releases after `v1.12.5`; older `v1.12.2`-`v1.12.5` installs require Option B. The API key is optional and only needed when the server sets `API_KEY`. With `PRESET=full` the model name is `cohere-transcribe-2`.

Recommended dictation ergonomics:
- **Hotkey:** `Shift+Tab` in `push` (push-to-talk) mode.
- **Language:** `auto` (Cohere Transcribe 2 auto-detects across its 14 languages: `ar de el en es fr it ja ko nl pl pt vi zh`; on clips shorter than ~4 s, pick the language when you know it). The server's default `clean` transcript mode drops `"um"`/`"uh"` fillers and repeated words; send `transcript_mode=verbatim` (or start the server with `DEFAULT_TRANSCRIPT_MODE=verbatim`) to keep them.
- **Custom dictionary:** Add domain terms (project names, acronyms, product names) and enable `autoLearnCorrections`.

---

## 3. Optional Local LLM (Zero Cloud)

LLM-backed features (Dictation Agent, Chat Agent, Note Formatting, Translation) are independent of the STT server. Pick one:

- **Built-in on-device `llama.cpp`:** choose a local model in OpenWhispr's settings. Nothing else to run.
- **Any self-hosted OpenAI-compatible server:** set the mode to `self-hosted` and the provider to `custom`, with a base URL such as:
  - Ollama: `http://<llm-host>:11434/v1`
  - vLLM, llama-server, TensorFold or LM Studio: `http://<llm-host>:<port>/v1`

| Surface | Mode | Provider | Model | Notes |
| --- | --- | --- | --- | --- |
| **Dictation Agent** | `self-hosted` or local | `custom` | `<your-llm-model-id>` | Enable screen context (`voiceAgentScreenContext`) if desired |
| **Chat Agent** | `self-hosted` or local | `custom` | `<your-llm-model-id>` | Queries your notes and transcripts locally |
| **Note Formatting** | `self-hosted` or local | `custom` | `<your-llm-model-id>` | Formats raw meeting transcripts into structured Markdown |
| **Translation** | `self-hosted` or local | `custom` | `<your-llm-model-id>` | Local multilingual translation |

A fast non-thinking model gives the best latency for formatting and dictation. Because Cohere Transcribe 2 already outputs punctuation and filler-free text in `clean` mode, you can leave the separate post-dictation cleanup model disabled (`useCleanupModel: false`) for the lowest push-to-talk latency.

---

## 4. Local Knowledge Base & CLI Bridge (`:8200`)

OpenWhispr indexes your notes locally with **ONNX `all-MiniLM-L6-v2` embeddings** stored in a local **Qdrant** collection (`~/.cache/openwhispr/qdrant-data`), and exposes a localhost-only bridge described in `~/.openwhispr/cli-bridge.json` (default port `8200`, bearer token generated per install).

The companion CLI [`../tools/meeting_notes.py`](../tools/meeting_notes.py) integrates directly with that bridge:

```bash
# Speech-to-text server (default http://127.0.0.1:8105/v1; alias COHERE_STT_URL)
export STT_URL="http://<server-ip>:8105/v1"
# export STT_MODEL="cohere-transcribe-2"   # only with PRESET=full (default: cohere-transcribe-2-nano)
# export STT_API_KEY="..."                 # only if the server sets API_KEY

# Optional note generation with any OpenAI-compatible local LLM
# (Ollama, vLLM, llama-server, TensorFold, LM Studio or LiteLLM).
# Leave LLM_URL unset to run transcribe-only.
export LLM_URL="http://<llm-host>:11434/v1"
export LLM_MODEL="<your-model>"

# Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux),
# transcribe with Cohere Transcribe 2, summarize with your local LLM, save to ~/Meetings/,
# and push the structured meeting note into OpenWhispr (:8200):
python3 tools/meeting_notes.py record "Architecture Review"

# Or run in background:
python3 tools/meeting_notes.py start "Architecture Review"
python3 tools/meeting_notes.py stop

# Transcribe & summarize any existing recording (.wav, .mp3, .m4a, .mp4, .webm):
python3 tools/meeting_notes.py transcribe recording.m4a "Customer Call"

# Export all OpenWhispr notes to a Markdown / Obsidian folder:
python3 tools/meeting_notes.py export-openwhispr ~/Obsidian/OpenWhispr
```

---

## 5. Windows Side-by-Side Autostart Note (Option B)

If you use the binary patcher (Option B), Windows auto-updates install unpatched releases into `C:\Program Files\OpenWhispr\OpenWhispr.exe`, while the patcher writes the patched copy to `%LOCALAPPDATA%\Programs\OpenWhispr\OpenWhispr.exe`.

To make sure your patched copy launches at login:
1. Disable auto-updates inside OpenWhispr Settings.
2. Quit the running `Program Files` instance from the system tray.
3. Launch `%LOCALAPPDATA%\Programs\OpenWhispr\OpenWhispr.exe` and update your Start Menu / Startup shortcut to point there (or switch to Option A's source build).

---

## Optional: LiteLLM

If you already run a LiteLLM proxy, you can add [`../litellm/cohere-transcribe-entry.yaml`](../litellm/cohere-transcribe-entry.yaml) to it and use `http://<litellm-host>:4000/v1` with your LiteLLM key as the base URL instead. This is not required.
