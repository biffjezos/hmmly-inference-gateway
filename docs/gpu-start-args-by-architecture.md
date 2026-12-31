# vLLM start arguments by NVIDIA GPU architecture

This guide provides conservative starting points for the `VLLM_ARGS` environment variable used by the Vast.ai deployment. These are **starting presets, not guarantees**: model architecture, model size, quantization, context length, available VRAM, driver, and the pinned vLLM/PyTorch/CUDA build all affect compatibility.

Set `VLLM_ARGS` to exactly one preset below. Do not put `VLLM_STARTUP_TIMEOUT` in `VLLM_ARGS`; it is an entrypoint setting, not a vLLM engine argument. Set it separately as an environment variable (seconds).

## Turing (compute capability 7.5)
Examples: T4, RTX 20-series, including RTX 2080 Ti.

```bash
VLLM_ARGS="--dtype half --enforce-eager --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 4"
RTX 2080 Ti
--dtype half --enforce-eager --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 4 --tensor-parallel-size 1
```

Turing does not support BF16. Use FP16 (`half`). `--enforce-eager` is a conservative compatibility/debugging choice that disables CUDA graphs; remove it only after confirming stable startup and benchmarking.

## Ampere (compute capability 8.0 / 8.6)
Examples: A100, A30, RTX 30-series.

```bash
VLLM_ARGS="--dtype auto --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 4"
```

Ampere supports BF16 on supported SKUs; `auto` lets vLLM choose a compatible dtype for the GPU and model. If startup or graph capture fails, try adding `--enforce-eager`.

## Ada Lovelace (compute capability 8.9)
Examples: L4, L40/L40S, RTX 40-series.

```bash
VLLM_ARGS="--dtype auto --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 4"
```

If CUDA graph capture is unstable on a particular model/build, try adding `--enforce-eager` as a diagnostic fallback.

## Hopper (compute capability 9.0)
Examples: H100, H200.

```bash
VLLM_ARGS="--dtype auto --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 8"
```

The longer context and higher sequence count are only starting points for GPUs with sufficient VRAM. Reduce them if the KV cache allocation fails or memory headroom is low.

## Blackwell (compute capability 10.x / 12.x)
Examples: B200/GB200 and RTX 50-series. Exact support depends on the specific GPU, driver, and installed vLLM/PyTorch/CUDA build.

```bash
VLLM_ARGS="--dtype auto --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 8"
```

Do not assume that a Blackwell preset makes an older container image compatible with Blackwell. Use a vLLM image/build that explicitly supports the GPU and its CUDA stack. If graph capture fails, try adding `--enforce-eager`.

## Tuning and troubleshooting

- Start with a model that fits the GPU's VRAM. These arguments do not quantize model weights or make an oversized model fit.
- Lower `--max-model-len` first (for example, to `2048`) when KV-cache allocation fails. Lower `--max-num-seqs` when concurrency or activation memory is the issue.
- `--gpu-memory-utilization` is a per-instance memory budget fraction, not a request to reserve that amount of physical VRAM for the process. Leave headroom for the driver and other processes.
- Use `--enforce-eager` as a diagnostic workaround for CUDA graph/capture issues; it can reduce performance.
- If startup appears stalled, inspect the vLLM logs, `nvidia-smi`, host RAM/swap, and model download/load progress before assuming the readiness probe is broken.
- For a reproducible baseline, first test with a small supported model and then increase model size, context length, and concurrency independently.

The entrypoint polls vLLM's loopback health endpoint. Keep vLLM bound to loopback as configured by the entrypoint, and expose only the gateway port publicly.
