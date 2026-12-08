# Reproducible environment for dora-spectral-init.
#   GPU (default):  docker build -t dora-spectral .
#   CPU only:       docker build --build-arg BACKEND=cpu --build-arg BASE_IMAGE=ubuntu:22.04 \
#                     -t dora-spectral:cpu .
# Or use compose.yaml:  docker compose run --rm cpu bash examples/run_all_cpu.sh
ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ARG BACKEND=cuda
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /usr/local/bin/

WORKDIR /workspace
# Install the locked dependencies first so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src/dora_spectral/__init__.py src/dora_spectral/__init__.py
RUN uv python install 3.11 \
 && uv sync --locked --extra "${BACKEND}" --extra models --extra analysis --no-install-project
COPY . .
RUN uv sync --locked --extra "${BACKEND}" --extra models --extra analysis

ENV PATH="/workspace/.venv/bin:${PATH}"
CMD ["bash"]
