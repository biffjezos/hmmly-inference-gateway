#!/usr/bin/env bash
set -Eeuo pipefail

: "${GATEWAY_API_TOKEN:?Set a unique GATEWAY_API_TOKEN (32+ printable ASCII characters)}"
: "${MODEL:?Set MODEL to a Hugging Face model ID or local model path}"
: "${HF_HOME:=/data/huggingface}"
# Vast.ai may expose the larger attached volume at /data or /workspace.
# Prefer the candidate filesystem with the most free space so a stale/default
# HF_HOME value cannot silently put multi-GB model downloads on the small root disk.
best_path="$HF_HOME"
best_available="$(df -Pk "$best_path" 2>/dev/null | awk 'NR==2 {print $4+0}')"
best_available="${best_available:-0}"
for candidate in /data/huggingface /workspace/huggingface /root/.cache/huggingface; do
  mkdir -p "$candidate"
  available="$(df -Pk "$candidate" 2>/dev/null | awk 'NR==2 {print $4+0}')"
  available="${available:-0}"
  if (( available > best_available )); then
    best_path="$candidate"
    best_available="$available"
  fi
done
HF_HOME="$best_path"
export HF_HOME
mkdir -p "$HF_HOME"
echo "Hugging Face cache directory: $HF_HOME"
df -h "$HF_HOME" || true

VLLM_HOST=127.0.0.1
VLLM_PORT=8000
VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-1800}"

# Detect and repair a PyTorch binary that does not contain kernels for the
# GPU actually assigned by Vast.ai. This must run at container startup because
# the GPU is not visible while Vast.ai builds/pulls the image.
/opt/gateway/scripts/ensure-gpu-compat.sh

python3 -m vllm.entrypoints.openai.api_server \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --model "$MODEL" \
  ${VLLM_ARGS:-} &
VLLM_PID=$!

shutdown() {
  kill "$VLLM_PID" 2>/dev/null || true
}
trap shutdown EXIT INT TERM

echo "Waiting for vLLM readiness on loopback..."
deadline=$((SECONDS + VLLM_STARTUP_TIMEOUT))
until python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3).read()' >/dev/null 2>&1; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    wait "$VLLM_PID"
    echo "vLLM exited before becoming ready" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "Timed out waiting for vLLM after ${VLLM_STARTUP_TIMEOUT}s" >&2
    exit 1
  fi
  sleep 5
done

echo "vLLM ready; starting authenticated gateway."
exec /usr/local/bin/hmmly-inference-gateway
