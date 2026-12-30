# Braucht zur Laufzeit eine NVIDIA-GPU. CUDA steckt in den Python-Paketen.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Zuerst nur die Abhängigkeiten: Codeänderungen laden so nicht alles neu herunter.
COPY constraints.txt pyproject.toml LICENSE NOTICE README.md ./
RUN mkdir -p src/chatterbox_vllm \
    && echo '__version__ = "0"' > src/chatterbox_vllm/__init__.py \
    && pip install --no-cache-dir -c constraints.txt . \
    && pip uninstall -y chatterbox-tts-de-stream && rm -rf src build
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && rm -rf build

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/data/huggingface \
    VLLM_CACHE_ROOT=/data/vllm \
    VLLM_NO_USAGE_STATS=1 \
    CHATTERBOX_VOICES_DIR=/voices
VOLUME /data
EXPOSE 8000 10200
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["chatterbox-serve"]
