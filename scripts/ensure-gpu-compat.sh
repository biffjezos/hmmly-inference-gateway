#!/usr/bin/env bash
# Runtime GPU-specific PyTorch + vLLM rebuild. Runs inside the deployed
# container, after NVIDIA has exposed the assigned GPU to the container.
set -Eeuo pipefail

log() { printf '[gpu-build] %s\n' "$*" >&2; }
fail() { log "ERROR: $*"; exit 1; }

command -v nvidia-smi >/dev/null || fail "NVIDIA GPU is not exposed to this container (nvidia-smi missing). Enable GPU passthrough in the Vast.ai template."
python3 - <<'PY'
import torch
print("[gpu-build] GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")
print("[gpu-build] PyTorch:", torch.__version__)
print("[gpu-build] CUDA runtime:", torch.version.cuda)
PY

# Use PyTorch's own CUDA kernel launch as the compatibility test. Merely
# checking cuda.is_available() is insufficient: it can be true even when the
# installed binary has no code for this GPU's SM architecture.
if python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
x = torch.ones((1,), device="cuda")
torch.cuda.synchronize()
print("[gpu-build] Existing PyTorch binary supports this GPU.")
PY
then
  exit 0
fi

log "Installed PyTorch cannot launch a CUDA kernel on this GPU; rebuilding matching PyTorch and vLLM from source."

# Fail early instead of silently attempting an impossible build.
command -v nvcc >/dev/null || fail "nvcc is missing. This vLLM image does not contain the CUDA development toolkit required for an in-container architecture build."
command -v git >/dev/null || { apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git; }
command -v cmake >/dev/null || { apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential cmake ninja-build; }
command -v c++ >/dev/null || { apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential; }

# Get the exact SM of the assigned GPU, not a hard-coded list of GPU models.
read -r GPU_NAME SM TORCH_TAG VLLM_TAG < <(python3 - <<'PY'
import importlib.metadata as md
import torch
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
torch_version = torch.__version__.split("+", 1)[0]
vllm_version = md.version("vllm")
print(name.replace(" ", "_"), f"{major}.{minor}", f"v{torch_version}", f"v{vllm_version}")
PY
)
export TORCH_CUDA_ARCH_LIST="$SM"
export MAX_JOBS="${GPU_BUILD_JOBS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
export USE_CUDA=1
export BUILD_TEST=0
export USE_DISTRIBUTED=0
export USE_MKLDNN=0
export USE_FLASH_ATTENTION=0

log "GPU=$GPU_NAME compute-capability=$SM; compiling for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
log "Build jobs=$MAX_JOBS. First deployment can take a long time; mount persistent storage at /root/.cache to retain pip/ccache caches."

BUILD_ROOT="${GPU_BUILD_DIR:-${HF_HOME:-/root/.cache/huggingface}/gpu-build-${SM//./_}}"
mkdir -p "$BUILD_ROOT"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  build-essential git cmake ninja-build ccache libopenblas-dev libomp-dev \
  python3-dev
python3 -m pip install --no-cache-dir -U cmake ninja pyyaml typing_extensions sympy filelock networkx jinja2 fsspec setuptools wheel

# Rebuild the exact PyTorch release already paired with this vLLM release.
# Do not install an arbitrary newer wheel: that can break vLLM's compiled ABI.
if [[ ! -d "$BUILD_ROOT/pytorch/.git" ]]; then
  git clone --recursive --depth 1 --branch "$TORCH_TAG" https://github.com/pytorch/pytorch.git "$BUILD_ROOT/pytorch"
else
  git -C "$BUILD_ROOT/pytorch" fetch --depth 1 origin "refs/tags/$TORCH_TAG:refs/tags/$TORCH_TAG"
  git -C "$BUILD_ROOT/pytorch" checkout -f "$TORCH_TAG"
  git -C "$BUILD_ROOT/pytorch" submodule update --init --recursive
fi
rm -rf "$BUILD_ROOT/pytorch/dist"
(
  cd "$BUILD_ROOT/pytorch"
  python3 setup.py bdist_wheel
)
TORCH_WHEEL="$(find "$BUILD_ROOT/pytorch/dist" -maxdepth 1 -name 'torch-*.whl' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
[[ -n "$TORCH_WHEEL" ]] || fail "PyTorch source build produced no wheel."
python3 -m pip install --no-deps --force-reinstall "$TORCH_WHEEL"

# Recompile vLLM's CUDA/C++ extensions against the newly built PyTorch ABI
# and the exact installed vLLM release.
if [[ ! -d "$BUILD_ROOT/vllm/.git" ]]; then
  git clone --depth 1 --branch "$VLLM_TAG" https://github.com/vllm-project/vllm.git "$BUILD_ROOT/vllm"
else
  git -C "$BUILD_ROOT/vllm" fetch --depth 1 origin "refs/tags/$VLLM_TAG:refs/tags/$VLLM_TAG"
  git -C "$BUILD_ROOT/vllm" checkout -f "$VLLM_TAG"
fi
(
  cd "$BUILD_ROOT/vllm"
  python3 -m pip install --no-build-isolation --no-deps --force-reinstall .
)

# Never launch the inference server unless the repaired stack actually works.
python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable after rebuild"
x = torch.ones((1,), device="cuda")
torch.cuda.synchronize()
print("[gpu-build] GPU kernel smoke test passed:", torch.cuda.get_device_name(0))
import vllm
print("[gpu-build] vLLM import passed:", vllm.__version__)
PY
# The installed wheels/extensions are now in site-packages; the checked-out
# PyTorch/vLLM sources and intermediate build products are no longer needed.
# Keeping them beside the model cache can consume tens of GB and leave too
# little room for the model download on modest Vast.ai disks.
rm -rf "$BUILD_ROOT"
log "GPU-specific rebuild complete; removed temporary build sources to free model-cache space."
