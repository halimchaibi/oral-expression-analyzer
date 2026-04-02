#!/usr/bin/env bash
# Build all oral-expression pipeline images.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Audio preprocessing"
docker build -t oral:01-audio-preprocessing -f "${ROOT}/01-audio_preprocessing/Dockerfile" "${ROOT}/01-audio_preprocessing"

echo "==> Transcription (faster-whisper)"
docker build -t oral:02-transcription-alignment -f "${ROOT}/02-transcription_alignment/Dockerfile.faster-whisper" "${ROOT}/02-transcription_alignment"

echo "==> MFA alignment"
docker build -t oral:02-mfa -f "${ROOT}/02-transcription_alignment/Dockerfile.mfa" "${ROOT}/02-transcription_alignment"

echo "==> Accent profiling"
docker build -t oral:03-accent-profiling -f "${ROOT}/03-accent_profiling/Dockerfile" "${ROOT}/03-accent_profiling"

echo "==> Prosody analysis"
docker build -t oral:04-prosody-analysis -f "${ROOT}/04-prosody_analysis/Dockerfile" "${ROOT}/04-prosody_analysis"

echo "==> Pronunciation assessment (Azure Speech)"
docker build -t oral:05-pronunciation-assessment -f "${ROOT}/05-pronunciation_assessment/Dockerfile" "${ROOT}/05-pronunciation_assessment"

echo "==> Synthesis (Azure OpenAI / openai SDK)"
docker build -t oral:06-synthesis-scoring -f "${ROOT}/06-synthesis_scoring/Dockerfile" "${ROOT}/06-synthesis_scoring"

echo "Done. Images: oral:01-audio-preprocessing, :02-transcription-alignment, :02-mfa, :03-accent-profiling, :04-prosody-analysis, :05-pronunciation-assessment, :06-synthesis-scoring"
