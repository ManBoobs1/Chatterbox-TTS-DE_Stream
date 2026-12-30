# Chatterbox TTS on vLLM — OpenAI-compatible streaming server
# Requires an NVIDIA GPU at runtime (`docker run --gpus all ...`).
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ARG DEBIAN_FRONTEND=noninteractive
ENV NVIDIA_DISABLE_REQUIRE=0
ENV PYTHONUNBUFFERED=1

# Install runtime dependencies
RUN apt-get update && \
    apt-get install -y \
    procps \
    curl \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY . /app
WORKDIR /app

# Install the package (pulls vLLM, torchaudio, etc. from PyPI)
RUN rm -rf .venv && pip install .

RUN apt clean -y && \
  rm -rf \
  /var/cache/debconf/* \
  /var/lib/apt/lists/* \
  /var/log/* \
  /var/tmp/* \
  && rm -rf /tmp/* /root/.cache

EXPOSE 8000

# Model weights download from the Hugging Face Hub on first run.
# Mount a cache to avoid re-downloading: -v $HOME/.cache/huggingface:/root/.cache/huggingface
CMD ["chatterbox-serve", "--variant", "multilingual", "--host", "0.0.0.0", "--port", "8000"]
