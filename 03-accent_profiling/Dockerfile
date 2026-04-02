# Block 3 — Accent Profiling
# SpeechBrain ECAPA + wav2vec2 — CPU-only, no GPU required.
# Models are downloaded from HuggingFace Hub at build time (baked in).
# Build context: the 03-accent_profiling/ directory.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache \
    MODEL_CACHE_DIR=/app/model_cache

# System deps — libsndfile for audio I/O, git for speechbrain model fetch
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      git \
      curl \
      ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Bake models in at build time so first run is instant.
# Requires internet access during docker build.
# Pass --build-arg SKIP_MODEL_DOWNLOAD=1 to skip (models downloaded at runtime instead).
ARG SKIP_MODEL_DOWNLOAD=0

# Write the download script to a file — avoids heredoc-in-conditional fragility.
RUN printf '%s\n' \
    'import os' \
    'from speechbrain.inference.classifiers import EncoderClassifier' \
    'cache = os.environ.get("MODEL_CACHE_DIR", "/app/model_cache")' \
    'print("Downloading SpeechBrain ECAPA accent model...", flush=True)' \
    'EncoderClassifier.from_hparams(' \
    '    source="Jzuluaga/accent-id-commonaccent_ecapa",' \
    '    savedir=cache + "/accent-id",' \
    '    run_opts={"device": "cpu"},' \
    ')' \
    'print("Model download complete.", flush=True)' \
    > /tmp/download_models.py

RUN if [ "$SKIP_MODEL_DOWNLOAD" = "0" ]; then \
      python /tmp/download_models.py; \
    fi && \
    rm -f /tmp/download_models.py

# App code
COPY accent_identifier.py .

# Usage:
#   docker run --rm \
#     -v /path/to/input:/input \
#     -v /path/to/output:/output \
#     oral-block3-accent /input/audio_processed.wav /output
ENTRYPOINT ["python", "accent_identifier.py"]
