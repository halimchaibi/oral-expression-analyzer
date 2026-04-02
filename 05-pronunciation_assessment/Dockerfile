# Block 5 — Pronunciation scorer (Azure Cognitive Services Speech)
FROM python:3.11-slim

LABEL org.opencontainers.image.title="OraclExpression Block 05 — Pronunciation Scorer"
LABEL org.opencontainers.image.description="PoC Azure Speech pronunciation assessment"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pronunciation-scorer.py .

ENTRYPOINT ["python", "pronunciation-scorer.py"]
