#!/usr/bin/env bash
set -Eeuo pipefail

# Run this on the GPU host (the machine that has the NVIDIA GPU and Docker).
# Override VLLM_CANDIDATE_IMAGES with a space-separated list of approved
# vLLM images, ordered from preferred to oldest/most compatible.
: "${IMAGE_TAG:=hmmly-inference-gateway:gpu}"
: "${BUILD_CONTEXT:=.}"
: "${VLLM_CANDIDATE_IMAGES:=vllm/vllm-openai:v0.33.0 vllm/vllm-openai:v0.12.0}"

command -v nvidia-smi >/dev/null 2>&1 || {
  echo "ERROR: nvidia-smi is missing. Run this script on the NVIDIA GPU host." >&2
  exit 1
}
command -v docker >/dev/null 2>&1 || {
  echo "ERROR: docker is missing." >&2
  exit 1
}

echo "Detected GPU(s) and driver:"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is unavailable to this user." >&2
  exit 1
fi

# This test deliberately executes a real CUDA tensor operation inside each
# candidate image. It is more reliable than selecting an image from GPU names
# or compute-capability lookup tables.
probe_candidate() {
  local image="$1"
  echo
  echo "Probing $image ..."
  docker pull "$image" >/dev/null || return 1
  docker run --rm --gpus all --entrypoint python3 "$image" -c '
import sys
try:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see CUDA")
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:", torch.cuda.get_device_name(i),
              "compute capability:", torch.cuda.get_device_capability(i))
        x = torch.ones((16, 16), device=f"cuda:{i}")
        torch.cuda.synchronize(i)
        assert x.sum().item() == 256
    print("CUDA tensor-kernel probe passed")
except Exception as exc:
    print(f"CUDA probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(1)
' || return 1
  return 0
}

selected=""
for candidate in $VLLM_CANDIDATE_IMAGES; do
  if probe_candidate "$candidate"; then
    selected="$candidate"
    break
  fi
  echo "Candidate $candidate is not usable on this GPU; trying the next one."
done

if [[ -z "$selected" ]]; then
  cat >&2 <<'EOF'
ERROR: None of the configured vLLM images passed the CUDA kernel probe.
Set VLLM_CANDIDATE_IMAGES to a space-separated list of vLLM OpenAI image
tags appropriate for this GPU/driver, newest first, then rerun this script.
No image has been built.
EOF
  exit 1
fi

echo
echo "Selected vLLM base image: $selected"
echo "Building $IMAGE_TAG ..."
docker build --pull --build-arg "VLLM_IMAGE=$selected" -t "$IMAGE_TAG" "$BUILD_CONTEXT"

echo
echo "Verifying the resulting image ..."
docker run --rm --gpus all --entrypoint python3 "$IMAGE_TAG" -c '
import torch, vllm
assert torch.cuda.is_available(), "CUDA unavailable in final image"
x = torch.ones((16, 16), device="cuda")
torch.cuda.synchronize()
print("Final image OK; PyTorch", torch.__version__,
      "CUDA", torch.version.cuda, "vLLM", vllm.__version__)
print("GPU:", torch.cuda.get_device_name(0),
      "compute capability:", torch.cuda.get_device_capability(0))
'

echo
echo "Build complete: $IMAGE_TAG"
echo "Selected base:  $selected"
echo "NOTE: This validates CUDA/PyTorch tensor kernels, not model loading or"
echo "every vLLM custom kernel. Run the project's inference smoke test before"
echo "publishing/deploying the image."
