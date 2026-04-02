# Block 4 — Prosody extractor (Parselmouth / Praat + librosa)
FROM python:3.11-slim

LABEL org.opencontainers.image.title="OraclExpression Block 04 — Prosody Extractor"
LABEL org.opencontainers.image.description="PoC prosody features (Parselmouth, librosa, scipy)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      praat && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY prosody-extractor.py .

ENTRYPOINT ["python", "prosody-extractor.py"]
