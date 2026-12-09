#!/usr/bin/env bash
# Prepare a DGX Spark or any NVIDIA CUDA GPU Linux machine to serve Cohere Transcribe 2
# (PRESET=q4-mixed 2.15B 1.53 GiB selective GGUF by default; q4, q8, nano, and full opt-in):
#   1. preflight: memory, Docker, NVIDIA driver, disk space
#   2. build the image ($IMAGE) from $BASE_IMAGE (default nvcr.io/nvidia/pytorch:26.07-py3, aarch64 and x86_64)
#      with ffmpeg, libsndfile1, FastAPI & Uvicorn, handy-computer/transcribe.cpp CUDA shared library +
#      Python bindings (for GGUF presets), and transformers from main (for PyTorch BF16 presets).
#      The image is shared by all presets and is not rebuilt on a PRESET switch.
#   3. download the pinned checkpoint of the active preset into $HF_CACHE/hub (resumable; skips blobs already there)
#   4. verify the checkpoint (GGUF magic + non-empty file for gguf presets; cohere_asr_v2 config + safetensors for pytorch)
# ./start.sh runs this by itself when needed. Safe to re-run: every step skips work that is already done.
# Pass --rebuild to rebuild the image from scratch.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$STATE_DIR" "$HF_CACHE/hub"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks (preset $PRESET, backend $BACKEND: $MODEL_ID${GGUF_FILE:+ / $GGUF_FILE})"
_mem_here=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB MemAvailable (the floor is MEM_FLOOR_GIB=$MEM_FLOOR_GIB): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
log "Memory: ${_mem_here} GiB MemAvailable (floor $MEM_FLOOR_GIB GiB)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"; fi
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus all may fail"

detect_cuda_archs() {
  if [[ -n "$CUDA_ARCHS" ]]; then
    echo "$CUDA_ARCHS"
    return
  fi
  if command -v nvidia-smi >/dev/null; then
    local caps
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | awk 'NF && !seen[$0]++' | paste -sd';' -)
    if [[ -n "$caps" ]]; then
      echo "$caps"
      return
    fi
  fi
  echo "80;86;89;90;120;121"
}

APP_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "cohere.app_hash"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

have=$(free_gb "$HF_CACHE")
(( have >= MIN_FREE_GB )) || die "only ${have} GB free under $HF_CACHE, ~${MIN_FREE_GB} GB needed"
log "Disk: ${have} GB free under $HF_CACHE"

if [[ $REBUILD -eq 1 || "$built_hash" != "$APP_HASH" ]]; then
  BUILD_CUDA_ARCHS=$(detect_cuda_archs)
  log "Building image $IMAGE from $BASE_IMAGE (app hash $APP_HASH, CUDA_ARCHS=$BUILD_CUDA_ARCHS)"
  ctx=$(mktemp -d)
  trap 'rm -rf -- "$ctx"' EXIT
  cp -r app "$ctx/app"
  cat > "$ctx/Dockerfile" <<DOCKERFILE
ARG BASE_IMAGE=${BASE_IMAGE}
FROM \${BASE_IMAGE}

ARG TRANSCRIBE_CPP_REV=${TRANSCRIBE_CPP_REV}
ARG CUDA_ARCHS=${BUILD_CUDA_ARCHS}

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 HF_HOME=/root/.cache/huggingface PYTHONUNBUFFERED=1 TRANSCRIBE_LIBRARY=/usr/local/lib/libtranscribe.so
RUN apt-get update \\
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git cmake ninja-build \\
 && rm -rf /var/lib/apt/lists/*

RUN pip install hatchling sentencepiece protobuf "huggingface-hub>=2.4.0,<3.0" tokenizers fastapi "uvicorn[standard]" python-multipart soundfile librosa

# Build handy-computer/transcribe.cpp (shared CUDA libtranscribe.so + pure-Python ctypes bindings) for GGUF presets.
RUN git clone https://github.com/handy-computer/transcribe.cpp.git /opt/transcribe.cpp \\
 && git -C /opt/transcribe.cpp checkout "\${TRANSCRIBE_CPP_REV}" \\
 && cmake -S /opt/transcribe.cpp -B /opt/transcribe.cpp/build -G Ninja \\
      -DCMAKE_BUILD_TYPE=Release \\
      -DTRANSCRIBE_CUDA=ON \\
      -DTRANSCRIBE_BUILD_SHARED=ON \\
      -DTRANSCRIBE_BUILD_TESTS=OFF \\
      -DTRANSCRIBE_BUILD_EXAMPLES=OFF \\
      -DTRANSCRIBE_BUILD_TOOLS=OFF \\
      -DTRANSCRIBE_USE_OPENMP=OFF \\
      -DTRANSCRIBE_USE_SYSTEM_BLAS=OFF \\
      -DCMAKE_INSTALL_PREFIX=/usr/local \\
      -DCMAKE_INSTALL_LIBDIR=lib \\
      -DCMAKE_CUDA_ARCHITECTURES="\${CUDA_ARCHS}" \\
 && cmake --build /opt/transcribe.cpp/build --target transcribe -j"\$(nproc)" \\
 && cmake --install /opt/transcribe.cpp/build \\
 && ldconfig \\
 && pip install --no-deps --no-build-isolation /opt/transcribe.cpp/bindings/python \\
 && rm -rf /opt/transcribe.cpp

# CohereAsrV2ForConditionalGeneration lives on the transformers main branch (for PRESET=nano/full). --no-deps keeps CUDA PyTorch intact.
RUN pip install --no-deps "git+https://github.com/huggingface/transformers.git"

# Fail the build if libtranscribe CUDA library or PyTorch / Cohere ASR v2 support is missing.
# Note: libcuda.so.1 is mounted by NVIDIA Container Runtime at runtime (docker run --gpus all), not during docker build.
RUN test -f /usr/local/lib/libtranscribe.so \\
 && ldd /usr/local/lib/libtranscribe.so | grep -q "libggml-cuda" \\
 && python -c "import importlib.metadata, torch, transformers; from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, CohereAsrV2ForConditionalGeneration; assert torch.version.cuda, torch.__version__; print('transcribe_cpp', importlib.metadata.version('transcribe-cpp'), 'torch', torch.__version__, 'transformers', transformers.__version__)" \\
 && pip freeze | grep -i -E '^(transcribe[-_]cpp|torch|transformers|huggingface[-_]hub|numpy|fastapi|uvicorn|soundfile|librosa)==' > /requirements.lock

COPY app/ /app/
WORKDIR /app
LABEL cohere.recipe="cohere-transcribe-2" cohere.app_hash="${APP_HASH}"
EXPOSE 8105
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8105", "--log-level", "info"]
DOCKERFILE
  docker build \
    --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --build-arg "TRANSCRIBE_CPP_REV=$TRANSCRIBE_CPP_REV" \
    --build-arg "CUDA_ARCHS=$BUILD_CUDA_ARCHS" \
    -t "$IMAGE" "$ctx" || die "image build failed"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with app hash $APP_HASH"
fi

docker run --rm --network none --entrypoint test "$IMAGE" -f /app/server.py || die "$IMAGE has no /app/server.py"
if [[ "$BACKEND" == "gguf" ]]; then
  tcpp_info=$(docker run --rm --gpus all --network none --entrypoint python "$IMAGE" -c "import transcribe_cpp; print(transcribe_cpp.__version__, [b.name for b in transcribe_cpp.backends()])" 2>&1) || die "transcribe_cpp CUDA check failed in $IMAGE: $tcpp_info"
  log "Image $IMAGE: /app/server.py and transcribe.cpp runtime ready ($tcpp_info)"
else
  log "Image $IMAGE: /app/server.py, transcribe.cpp CUDA and PyTorch runtimes present"
fi

download() {   # download <repo> [revision] [single_filename]
  local repo="$1" rev="${2:-}" fname="${3:-}"
  if command -v hf >/dev/null; then
    local dl_args=("$repo")
    [[ -z "$fname" ]] || dl_args+=("$fname")
    dl_args+=(--cache-dir "$HF_CACHE/hub")
    [[ -z "$rev" ]] || dl_args+=(--revision "$rev")
    hf download "${dl_args[@]}" >/dev/null
  else
    local env_args=()
    [[ -z "${HF_TOKEN:-}" ]] || env_args+=(-e HF_TOKEN)
    [[ -z "${HF_HUB_OFFLINE:-}" ]] || env_args+=(-e HF_HUB_OFFLINE)
    if [[ -n "$fname" ]]; then
      docker run --rm --user "$(id -u):$(id -g)" --network host --entrypoint python "${env_args[@]}" \
        -v "$HF_CACHE":/hf -e HF_HOME=/hf -e HOME=/tmp "$IMAGE" -c \
        'import os, sys; from huggingface_hub import hf_hub_download; hf_hub_download(sys.argv[1], filename=sys.argv[3], revision=sys.argv[2] or None, token=os.environ.get("HF_TOKEN") or False)' "$repo" "$rev" "$fname"
    else
      docker run --rm --user "$(id -u):$(id -g)" --network host --entrypoint python "${env_args[@]}" \
        -v "$HF_CACHE":/hf -e HF_HOME=/hf -e HOME=/tmp "$IMAGE" -c \
        'import os, sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None, token=os.environ.get("HF_TOKEN") or False)' "$repo" "$rev"
    fi
  fi
}

dir=$(model_cache_dir)
pin=$MODEL_REVISION
if [[ "$BACKEND" == "gguf" ]]; then
  [[ -n "$GGUF_FILE" ]] || die "BACKEND=gguf requires GGUF_FILE to be set"
  had=0; [[ -n "$pin" && -f "$dir/snapshots/$pin/$GGUF_FILE" ]] && had=1
  log "Downloading $MODEL_ID / $GGUF_FILE${pin:+ @ ${pin:0:8}} into $HF_CACHE/hub"
  if ! download "$MODEL_ID" "$pin" "$GGUF_FILE"; then
    [[ -n "$pin" && -f "$dir/snapshots/$pin/$GGUF_FILE" ]] || die "$MODEL_ID ($GGUF_FILE): the download failed"
    warn "$MODEL_ID: could not reach Hugging Face; using the cached GGUF (${pin:0:8})"
  fi
  (( had )) || [[ -z "$pin" || -f "$dir/refs/main" ]] || { mkdir -p "$dir/refs"; printf %s "$pin" > "$dir/refs/main"; }
  rev=$(snapshot_rev)
  [[ -n "$rev" && -f "$dir/snapshots/$rev/$GGUF_FILE" ]] || die "$MODEL_ID: missing $GGUF_FILE after download"
  gguf_path="$dir/snapshots/$rev/$GGUF_FILE"
  log "Checkpoint: $gguf_path ($(du -shL "$gguf_path" | cut -f1))"

  log "Verifying the GGUF checkpoint"
  CHECK_GGUF_PY='
import os, sys
p = sys.argv[1]
if not os.path.isfile(p) or os.path.getsize(p) < 1024:
    sys.exit("missing or truncated GGUF file")
with open(p, "rb") as f:
    magic = f.read(4)
if magic != b"GGUF":
    sys.exit("invalid GGUF magic %r" % (magic,))
print("GGUF (%s), %.2f GiB" % (os.path.basename(p), os.path.getsize(p) / 2**30))'
  info=$(python3 -I -c "$CHECK_GGUF_PY" "$gguf_path" 2>&1) || die "the GGUF at $gguf_path is not ready: $info"
  log "Checkpoint OK: $info"
else
  had=0; [[ -n "$pin" && -f "$dir/snapshots/$pin/config.json" ]] && had=1
  log "Downloading $MODEL_ID${pin:+ @ ${pin:0:8}} into $HF_CACHE/hub"
  if ! download "$MODEL_ID" "$pin"; then
    [[ -n "$pin" && -f "$dir/snapshots/$pin/config.json" ]] || die "$MODEL_ID: the download failed"
    warn "$MODEL_ID: could not reach Hugging Face; using the snapshot already here (${pin:0:8})"
  fi
  (( had )) || [[ -z "$pin" || -f "$dir/refs/main" ]] || { mkdir -p "$dir/refs"; printf %s "$pin" > "$dir/refs/main"; }
  rev=$(snapshot_rev)
  [[ -n "$rev" && -d "$dir/snapshots/$rev" ]] || die "$MODEL_ID: no snapshot after the download"
  log "Checkpoint: $dir/snapshots/$rev ($(du -shL "$dir/snapshots/$rev" | cut -f1))"

  log "Verifying the checkpoint"
  CHECK_PY='
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "cohere_asr_v2":
    sys.exit("model_type is %r, not cohere_asr_v2" % cfg.get("model_type"))
st = os.path.join(d, "model.safetensors")
if not os.path.isfile(st) or os.path.getsize(st) == 0:
    sys.exit("missing or empty model.safetensors")
print("cohere_asr_v2 (%s), %.2f GiB model.safetensors" % (
    cfg.get("architectures", ["?"])[0], os.path.getsize(st) / 2**30))'
  snap="$dir/snapshots/$rev"
  info=$(python3 -I -c "$CHECK_PY" "$snap" 2>&1) || die "the checkpoint at $snap is not ready: $info"
  log "Checkpoint OK: $info"
fi

prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (preset $PRESET, backend $BACKEND, port $PORT)."
