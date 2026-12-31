# syntax=docker/dockerfile:1.7
ARG VLLM_IMAGE=vllm/vllm-openai:v0.33.0

FROM rust:1.91-bookworm AS builder
WORKDIR /build
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM ${VLLM_IMAGE}
WORKDIR /opt/gateway
COPY --from=builder /build/target/release/hmmly-inference-gateway /usr/local/bin/hmmly-inference-gateway
COPY docker/entrypoint.sh /usr/local/bin/hmmly-entrypoint
RUN chmod 0755 /usr/local/bin/hmmly-entrypoint
ENV GATEWAY_BIND=0.0.0.0:8080 \
    UPSTREAM_URL=http://127.0.0.1:8000/v1/chat/completions \
    HF_HOME=/root/.cache/huggingface
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/hmmly-entrypoint"]
