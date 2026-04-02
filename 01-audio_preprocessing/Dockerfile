# Block 1 — Audio Preprocessor
# Containerized CLI. Runs `preprocessor.py <audio_file> [output_dir]`.
# Installs minimal deps for this block only (no GPU stack).

FROM python:3.11-slim AS base

LABEL org.opencontainers.image.title="OraclExpression Block 01 — Audio Preprocessor"
LABEL org.opencontainers.image.description="PoC: ffmpeg + librosa → 16 kHz mono cleaned WAV"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System packages for audio processing
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps for Block 1 only
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# App code
COPY preprocessor.py .

# Default entrypoint — accepts args at runtime:
# docker run --rm -v $PWD/input:/input -v $PWD/output:/output image \
#   /input/audio.wav /output
ENTRYPOINT ["python", "preprocessor.py"]
