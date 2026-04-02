# Block 6 — Synthesis & scoring (OpenAI SDK → Azure OpenAI)
FROM python:3.11-slim

LABEL org.opencontainers.image.title="OraclExpression Block 06 — Synthesis & Scoring"
LABEL org.opencontainers.image.description="PoC Azure OpenAI (openai SDK)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Main scoring script
COPY final_scoring.py .

ENTRYPOINT ["python", "final_scoring.py"]
