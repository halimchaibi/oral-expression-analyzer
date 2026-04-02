# 05 — Pronunciation Assessment

## Purpose
Run Azure Speech Pronunciation Assessment and apply accent-aware discounting (from Stage 03) to separate genuine errors from accent effects.

## Inputs
- Clean WAV from Stage 01.
- Optional `AccentProfile` from Stage 03 (phoneme confusion map).

## Outputs
- `*_pronunciation.json` containing:
  - Raw Azure scores (accuracy, fluency, completeness, prosody, pronunciation)
  - Accent-discounted scores + deltas
  - Word/phoneme-level detail with error types
  - Intelligibility estimate and error analysis

## Tooling
- Azure Cognitive Services Speech SDK (Pronunciation Assessment).
- Python post-processing for accent discounting.

## How to run (compose)
- Service: `pronunciation_assessment`
- Volume: mounts `./pipeline-data` to `/data`
- Env: `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`
- Example: `docker compose run --rm pronunciation_assessment`
