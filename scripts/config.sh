# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=8105 ./start.sh`, `PRESET=nano ./start.sh restart`, `PRESET=full ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Preset: which Cohere Transcribe 2 checkpoint & backend to serve.
#   q4-mixed  devopsfortunato/cohere-transcribe-2.0-GGUF  2.15B Q8_0 + Q4_K encoder FFNs, 1.53 GiB GGUF (default)
#   q4        devopsfortunato/cohere-transcribe-2.0-GGUF  2.15B standard Q4_K_M,          1.31 GiB GGUF
#   q8        devopsfortunato/cohere-transcribe-2.0-GGUF  2.15B uniform Q8_0,             2.19 GiB GGUF
#   nano      CohereLabs/cohere-transcribe-2.0-nano       450M BF16 PyTorch,              ~0.9 GiB VRAM
#   full      CohereLabs/cohere-transcribe-2.0            2.15B BF16 PyTorch,             ~4.2 GiB VRAM
# Switch with `PRESET=<name> ./start.sh restart`: start.sh notices the new checkpoint, downloads and verifies it
# (scripts/prepare.sh) and reuses the Docker image, so nothing is rebuilt. Explicit MODEL_ID, MODEL_REVISION,
# GGUF_FILE, BACKEND, SERVED_NAME, MEM_LIMIT, MEM_NEED_GIB, MEM_FLOOR_GIB, WEIGHTS_GIB and MIN_FREE_GB always win.
PRESET="${PRESET:-q4-mixed}"
case "$PRESET" in
  q4-mixed)
    _p_backend=gguf
    _p_model=devopsfortunato/cohere-transcribe-2.0-GGUF
    _p_rev=6116912e38eeb11eca8382fa44f57417b4bddfa2
    _p_gguf=cohere-transcribe-2.0-Q8_0-FFN-Q4_K.gguf
    _p_dtype=q8_0-ffn-q4_k
    _p_name=cohere-transcribe-2
    _p_limit=6g; _p_need=3; _p_floor=2; _p_weights=1.5; _p_disk=4 ;;
  q4)
    _p_backend=gguf
    _p_model=devopsfortunato/cohere-transcribe-2.0-GGUF
    _p_rev=6116912e38eeb11eca8382fa44f57417b4bddfa2
    _p_gguf=cohere-transcribe-2.0-Q4_K_M.gguf
    _p_dtype=q4_k_m
    _p_name=cohere-transcribe-2-q4
    _p_limit=6g; _p_need=3; _p_floor=2; _p_weights=1.3; _p_disk=4 ;;
  q8)
    _p_backend=gguf
    _p_model=devopsfortunato/cohere-transcribe-2.0-GGUF
    _p_rev=6116912e38eeb11eca8382fa44f57417b4bddfa2
    _p_gguf=cohere-transcribe-2.0-Q8_0.gguf
    _p_dtype=q8_0
    _p_name=cohere-transcribe-2-q8
    _p_limit=8g; _p_need=4; _p_floor=3; _p_weights=2.2; _p_disk=6 ;;
  nano)
    _p_backend=pytorch
    _p_model=CohereLabs/cohere-transcribe-2.0-nano
    _p_rev=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
    _p_gguf=
    _p_dtype=bf16
    _p_name=cohere-transcribe-2-nano
    _p_limit=6g; _p_need=3; _p_floor=2; _p_weights=0.9; _p_disk=5 ;;
  full)
    _p_backend=pytorch
    _p_model=CohereLabs/cohere-transcribe-2.0
    _p_rev=48365bd792a8542f8a833ee468c261106a9dc80d
    _p_gguf=
    _p_dtype=bf16
    _p_name=cohere-transcribe-2
    _p_limit=12g; _p_need=7; _p_floor=5; _p_weights=4.2; _p_disk=12 ;;
  *)
    printf '[%s] ERROR: PRESET is "q4-mixed" (default, 1.53 GiB), "q4" (1.31 GiB), "q8" (2.19 GiB), "nano" (450M BF16), or "full" (2.15B BF16), not "%s".\n' \
      "$(basename "$0")" "$PRESET" >&2
    exit 1 ;;
esac

# An explicit MODEL_ID drops the pinned revision (it belongs to the preset checkpoint) unless MODEL_REVISION is set too.
_pin=1; [[ -z "${MODEL_ID:-}" ]] || _pin=0
: "${MODEL_ID:=$_p_model}"
(( ! _pin )) || : "${MODEL_REVISION:=$_p_rev}"
MODEL_REVISION="${MODEL_REVISION:-}"
unset _pin

BACKEND="${BACKEND:-$_p_backend}"
GGUF_FILE="${GGUF_FILE:-$_p_gguf}"
DTYPE="${DTYPE:-$_p_dtype}"
WEIGHTS_GIB="${WEIGHTS_GIB:-$_p_weights}"
TRANSCRIBE_BACKEND="${TRANSCRIBE_BACKEND:-cuda}"

# Serving & endpoint defaults.
SERVED_NAME="${SERVED_NAME:-$_p_name}"
# HOST=0.0.0.0 lets OpenWhispr on your LAN/Tailscale reach http://<server-ip>:PORT/v1 directly. Set HOST=127.0.0.1
# when the server sits behind a local reverse proxy or LiteLLM. start.sh and stop.sh probe 127.0.0.1 either way.
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8105}"
API_KEY="${API_KEY:-}"
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-500}"

# Decoding, batching & long-audio chunking defaults.
# CHUNK_SECONDS splits long meeting audio on low-energy silence boundaries below the model's 35 s window and runs
# the pieces in GPU batches of BATCH_SIZE, so a 1-hour meeting finishes in seconds while short dictation clips run in one pass.
BATCH_SIZE="${BATCH_SIZE:-16}"
CHUNK_SECONDS="${CHUNK_SECONDS:-30}"

# Cohere Transcribe 2 control knobs (defaults; each request can override them via form fields or chat_template_kwargs):
#   DEFAULT_LANGUAGE:        empty for automatic language detection across 14 languages, or an ISO code / English name ("it", "Italian")
#   DEFAULT_TRANSCRIPT_MODE: clean drops fillers ("uh") and repeated words, verbatim keeps the speech as spoken
DEFAULT_LANGUAGE="${DEFAULT_LANGUAGE:-}"
DEFAULT_TRANSCRIPT_MODE="${DEFAULT_TRANSCRIPT_MODE:-clean}"

# Container & base image settings.
# nvcr.io/nvidia/pytorch:26.07-py3 is a multi-arch (aarch64 DGX Spark, x86_64) CUDA image. The build compiles
# handy-computer/transcribe.cpp (shared libtranscribe.so with CUDA + Python bindings) for the GGUF presets
# (q4-mixed default, q4, q8) and installs transformers from main with --no-deps for the PyTorch presets (nano, full).
# Override BASE_IMAGE with any CUDA PyTorch image if you prefer, and CUDA_ARCHS to target specific SM architectures.
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
IMAGE="${IMAGE:-cohere-transcribe-2:v2}"
CONTAINER_NAME="${CONTAINER_NAME:-cohere-transcribe-2}"
MEM_LIMIT="${MEM_LIMIT:-$_p_limit}"
TRANSCRIBE_CPP_REV="${TRANSCRIBE_CPP_REV:-fcdf11ce393741db1bf7a84c9d3b6d74c6684866}"
CUDA_ARCHS="${CUDA_ARCHS:-}"

# Memory & disk guards.
# The default q4-mixed preset takes ~1.53 GiB of weights on the GPU, so it runs comfortably alongside a local LLM server.
MEM_NEED_GIB="${MEM_NEED_GIB:-$_p_need}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$_p_floor}"
MIN_FREE_GB="${MIN_FREE_GB:-$_p_disk}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-10}"
unset _p_backend _p_model _p_rev _p_gguf _p_dtype _p_name _p_limit _p_need _p_floor _p_weights _p_disk

# Cache & state directories.
# Default to the standard Hugging Face cache (~/.cache/huggingface). An existing ~/.cache/speech-spark/hf is reused
# silently so hosts that already downloaded checkpoints there do not download them twice.
if [[ -z "${HF_CACHE:-}" && -z "${HF_HOME:-}" && -d "$HOME/.cache/speech-spark/hf/hub" && -w "$HOME/.cache/speech-spark/hf/hub" ]]; then
  HF_CACHE="$HOME/.cache/speech-spark/hf"
else
  HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
fi
STATE_DIR="${STATE_DIR:-$HOME/.local/state/cohere-transcribe-2}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/cohere-transcribe-2/logs}"
LOG_KEEP="${LOG_KEEP:-10}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

[[ -z "${HF_TOKEN:-}" ]] || export HF_TOKEN

# Hash of app/server.py + scripts/prepare.sh so changes trigger an automatic image rebuild on ./start.sh.
# The preset and the checkpoint are not part of it: switching PRESET never rebuilds the image.
image_hash() {
  sha256sum app/server.py scripts/prepare.sh 2>/dev/null | sha256sum | cut -c1-12
}

model_cache_dir() { echo "$HF_CACHE/hub/models--${MODEL_ID//\//--}"; }
snapshot_rev() {
  if [[ -n "$MODEL_REVISION" ]]; then echo "$MODEL_REVISION"
  elif [[ -f "$(model_cache_dir)/refs/main" ]]; then cat "$(model_cache_dir)/refs/main" 2>/dev/null
  else
    # shellcheck disable=SC2012
    ls -1t "$(model_cache_dir)/snapshots" 2>/dev/null | head -n 1
  fi
}
model_sub() {
  echo "hub/models--${MODEL_ID//\//--}/snapshots/$(snapshot_rev)"
}

# The marker records PRESET, BACKEND, MODEL_ID@rev and GGUF_FILE next to the image id and app hash.
# Switching presets triggers scripts/prepare.sh to fetch/verify the checkpoint while skipping the image build.
PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local hash label rev
  hash=$(image_hash)
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  rev=$(snapshot_rev)
  echo "preset=$PRESET backend=$BACKEND model=$MODEL_ID@$rev file=${GGUF_FILE:-safetensors} image=$label app=$hash"
}
