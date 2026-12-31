# hmmly inference gateway

A standalone, OpenAI-compatible inference gateway for a single Vast.ai container. The gateway authenticates requests with `hmmly-security`'s `StaticToken`; vLLM listens only on loopback and has no separate authentication layer.

## Request flow

```text
Client -- Bearer GATEWAY_API_TOKEN --> :8080 (gateway)
                                         |
                                         | loopback, no auth
                                         v
                                  vLLM :8000
```

The gateway proxies `POST /v1/chat/completions`, `POST /v1/chat/completions/batch`, and `POST /v1/responses`, authenticated `GET /v1/responses/{response_id}`, and authenticated `POST /v1/responses/{response_id}/cancel`. All inference routes require the gateway bearer token and pass through the same rate limiter. `GET /health` is a liveness endpoint and does not expose vLLM.

## Environment

| Variable | Required | Default | Meaning |
|---|---:|---|---|
| `GATEWAY_API_TOKEN` | yes | — | Static bearer token. At least 32 printable ASCII characters; do not use a published/example value. |
| `MODEL` | yes | — | Hugging Face model ID or local model path passed to vLLM's `--model`. |
| `HF_TOKEN` | no | — | Hugging Face token for gated/private models. |
| `HF_HOME` | no | `/root/.cache/huggingface` | Model cache location; persist this path on Vast.ai to avoid re-downloading. |
| `VLLM_ARGS` | no | — | Additional vLLM CLI arguments (space-separated). |
| `GATEWAY_BIND` | no | `0.0.0.0:8080` | Gateway listen address. |
| `UPSTREAM_BASE_URL` | no | `http://127.0.0.1:8000` | Path-free internal vLLM origin. The gateway appends its fixed Chat Completions, batch, and Responses API paths. |
| `GATEWAY_MAX_BATCH_PROMPTS` | no | `1024` | Maximum conversations in one batch request; must not exceed vLLM's `VLLM_MAX_COMPLETION_PROMPTS`. Must be greater than zero. |
| `GATEWAY_MAX_INFLIGHT_REQUESTS` | no | `8` | Maximum concurrent inference requests, held until streamed response bodies finish. Excess requests receive HTTP `503`. Must be greater than zero. |
| `GATEWAY_UPSTREAM_TIMEOUT_SECS` | no | `600` | Total timeout for each upstream request/response stream; must be greater than zero. Connect timeout remains 10 seconds. |
| `VLLM_STARTUP_TIMEOUT` | no | `1800` | Seconds to wait for vLLM readiness. |
| `GATEWAY_RATE_LIMIT_PER_IP` | no | `30` | Requests per client IP per window; set to `0` to disable this limit. |
| `GATEWAY_RATE_LIMIT_GLOBAL` | no | `300` | Requests across all clients per window; set to `0` to disable this limit. |
| `GATEWAY_RATE_LIMIT_WINDOW_SECS` | no | `60` | Rate-limit window in seconds; must be greater than zero. |

Rate limits are enforced on the inference route before authentication/body processing. A denied request receives HTTP `429` and `Retry-After`. The counters use `hmmly-security`'s bounded `MemoryAttempts` store: they are local to this process and reset on restart. The gateway trusts the socket peer address and ignores `X-Forwarded-For` by default; only configure trusted proxy hops if you deliberately put a controlled proxy in front of the container.

vLLM downloads the model specified by `MODEL` into the Hugging Face cache when it starts. The container starts vLLM first, waits for its health endpoint, then starts the gateway. vLLM is bound to `127.0.0.1`, so it is not exposed publicly and has no API key configured.

## Local run

Build the image:

```sh
docker build -t hmmly-inference-gateway .
```

Run with a GPU and a model:

```sh
docker run --gpus all --rm -p 8080:8080 \
  -e GATEWAY_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')" \
  -e MODEL="meta-llama/Llama-3.1-8B-Instruct" \
  -v hf-cache:/root/.cache/huggingface \
  hmmly-inference-gateway
```

Call it using the OpenAI v1 Chat Completions shape:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"Hello"}]}'
```

The gateway forwards the JSON request and upstream response status/body/content-type without rewriting the OpenAI payload. Configure the upstream once with `UPSTREAM_BASE_URL` (an origin only, such as `http://127.0.0.1:8000`); the gateway constructs the fixed `/v1/chat/completions`, `/v1/chat/completions/batch`, and `/v1/responses` endpoints internally. Do not include an API path in the base URL.

For multiple independent conversations, use `POST /v1/chat/completions/batch` with `messages` as an array of conversation arrays. The gateway defaults to a maximum of 1,024 conversations and a 16 MiB request body limit for this route (ordinary Chat Completions remains limited to 2 MiB). Set `GATEWAY_MAX_BATCH_PROMPTS` to a lower ceiling if desired, and keep it at or below vLLM's `VLLM_MAX_COMPLETION_PROMPTS`. The vLLM batch endpoint is synchronous and does not support streaming or tool use; it is not OpenAI's asynchronous `/v1/batches` API. Each batch HTTP request currently consumes one rate-limit attempt and one concurrency slot, regardless of the number of conversations in it. The prompt-count and 16 MiB body ceilings bound an individual batch, while the in-flight limit bounds simultaneous requests. Tune both to the GPU memory and throughput profile.

For the vLLM Responses API, use `POST /v1/responses`. The gateway forwards the JSON request to the derived `/v1/responses` endpoint based on `UPSTREAM_BASE_URL` (default origin `http://127.0.0.1:8000`) and streams the backend response without rewriting its response ID, status or body. Background-mode support depends on the deployed vLLM version and configuration. Retrieve a created response with `GET /v1/responses/{response_id}`. The gateway validates the ID as a single conservative path segment, forwards it to the same configured Responses endpoint, and preserves the upstream status, content type and streamed body. It also forwards `x-request-id` and any query string. The gateway does not persist response state or guarantee cancellation durability across backend restarts. Cancel an in-progress response with `POST /v1/responses/{response_id}/cancel`; the gateway forwards this body-less request to vLLM and preserves the upstream response semantics.

## Vast.ai template

The workflow is configured to publish `ghcr.io/biffjezos/hmmly-inference-gateway:latest` and a full commit-SHA tag when re-enabled in the standalone repository. The image is built on the pinned `vllm/vllm-openai:v0.33.0` base by default; changing vLLM requires an explicit Docker build-arg and a full smoke test. If you clone this branch into a new repository, the workflow will publish under that repository's GHCR image name. After the first successful push, set the GHCR package visibility to **Public** (or configure registry credentials in Vast.ai), otherwise Vast.ai cannot pull the image anonymously.

Create a Vast.ai template with:
- Docker image: the GHCR image published by this repository.
- Expose TCP port `8080`; do not expose `8000`.
- GPU: select a GPU with enough VRAM for the chosen model.
- Environment variables: `GATEWAY_API_TOKEN`, `MODEL`; optionally `HF_TOKEN`, `VLLM_ARGS`, `HF_HOME`.
- Persistent disk/mount: mount a persistent volume at `/root/.cache/huggingface`.
- Container command: use the image default entrypoint; it starts vLLM and then the gateway.

A Vast.ai-compatible template definition is in [deploy/vastai-template.json](deploy/vastai-template.json), and the variables are listed in [deploy/vastai.env.example](deploy/vastai.env.example). Import/create it in Vast.ai Templates (or use `vastai create template`), set a private `GATEWAY_API_TOKEN` through your account/instance environment rather than publishing a real secret in a public template, expose only TCP 8080, select the Docker ENTRYPOINT launch mode, and allocate enough disk for the model cache. Vast.ai templates wrap the image, environment, ports, and launch mode; creating one in your account requires your Vast.ai account session. See the [official template guide](https://docs.vast.ai/guides/templates/creating-templates) and [CLI reference](https://docs.vast.ai/cli/reference/create-template).

## Security notes

- Authentication is delegated to `hmmly-security` `hmmly-auth-core::StaticToken`. This project does not implement JWT, password, or token-verification cryptography itself.
- Request throttling uses `hmmly-auth-core::Throttle` through `hmmly-auth-axum::Admitted`, with per-IP and global limits.
- The configured token is compared using the security crate's constant-time matcher. Missing/invalid configuration fails container startup.
- vLLM binds to loopback, with no public unauthenticated inference port. Do not change `VLLM_HOST` to `0.0.0.0` or expose port 8000.
- TLS should terminate at a trusted ingress/proxy in front of this container.
- `hmmly-security` currently documents that its crates have not had independent human security review and carry no license. Resolve the licensing status and obtain an independent security review before production/distribution.

## Integration smoke test

Follow [the published-image smoke test procedure](docs/INFERENCE_GATEWAY_SMOKE_TEST.md) against the exact branch-SHA image on a GPU host. CI builds the image but does not replace this live vLLM integration test.

## Development

```sh
cargo fmt --all --check
cargo test
cargo clippy --all-targets -- -D warnings
```

The GitHub Actions workflow is configured for pushes and pull requests targeting `dev`, and publishes the gateway container to GHCR with both `latest` and full commit-SHA tags. Jobs are temporarily disabled in this transfer branch; remove the `if: false` guards in `.github/workflows/publish.yml` after cloning into `biffjezos/hmmly-inference-gateway` to activate CI and publishing. The gateway depends on the immutable `hmmly-security` source revision `3b7e83ddcbbfb447ae60a39ebf28338ff264ddca`.

## GPU-aware image build

The vLLM runtime must contain CUDA kernels compatible with the GPU that will run
the container. Do not assume that one prebuilt vLLM image works on every GPU
generation. The helper script probes candidate images on the actual GPU host
before building the gateway image.

Requirements on the machine running the build:
- NVIDIA GPU and working host driver (`nvidia-smi` must work).
- Docker Engine and NVIDIA Container Toolkit (`docker run --gpus all ...` must work).
- Access to pull the candidate vLLM images.

From the repository root, run:

```sh
chmod +x scripts/build-for-gpu.sh
./scripts/build-for-gpu.sh
```

The script reports GPU model/driver, then tries candidate images in order. For
each candidate it runs a real PyTorch CUDA tensor operation on every visible GPU.
The first candidate that passes becomes the `VLLM_IMAGE` Docker build argument.
It then builds the gateway image and repeats a basic CUDA/PyTorch check against
the final image.

By default, the candidates are `vllm/vllm-openai:v0.33.0` and
`vllm/vllm-openai:v0.12.0`. You can supply an organization-approved list,
newest/preferred first:

```sh
VLLM_CANDIDATE_IMAGES="vllm/vllm-openai:<tag-a> vllm/vllm-openai:<tag-b>" \
  IMAGE_TAG="ghcr.io/your-org/hmmly-inference-gateway:gpu" \
  ./scripts/build-for-gpu.sh
```

The candidate list is intentionally configurable: CUDA compatibility depends
on GPU architecture, driver, and the CUDA/PyTorch build in the image. A failed
candidate is skipped; if none pass, the script stops without building and
prints the override to use. It does not install arbitrary Python packages into
the vLLM image.

**Important:** this probe verifies basic CUDA/PyTorch kernel execution, not
every vLLM custom kernel, model architecture, quantization backend, or model
load. Run the full inference smoke test on the target GPU before publishing.
Build on the GPU host that will run the container (or a host with the same GPU
architecture and compatible driver); a CPU-only CI runner cannot select a GPU
runtime reliably. The script builds a Docker image; it does not change an
already-running Vast.ai instance's image. Push the resulting image to a registry
and deploy that image in Vast.ai.
