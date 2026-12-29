# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Stage 1: Build single-binary GlosSub release with whisper-builtin + IPADIC
# ---------------------------------------------------------------------------
FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    clang \
    libclang-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy manifests and source (web/ is embedded at compile time via rust-embed)
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY web ./web

RUN cargo build --release --locked

# ---------------------------------------------------------------------------
# Stage 2: Minimal Debian runtime with FFmpeg, CJK fonts, and non-root user
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    fonts-dejavu-core \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 glossub \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin glossub \
    && mkdir -p /data \
    && chown -R glossub:glossub /data

COPY --from=builder /build/target/release/glossub /usr/local/bin/glossub

ENV GLOSSUB_HOME=/data \
    RUST_LOG=glossub=info

VOLUME ["/data"]
EXPOSE 3456

USER glossub
WORKDIR /data

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:3456/api/health || exit 1

ENTRYPOINT ["glossub"]
CMD ["serve", "--host", "0.0.0.0", "--port", "3456"]
