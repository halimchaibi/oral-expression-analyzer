# 06 — Synthesis & Scoring

## Purpose
Combine outputs from Stages 01–05 into a final assessment (CEFR band, naturalness, narratives). Uses Azure OpenAI for narrative/justification only; all numeric scores are deterministic.

## Inputs
- Audio stats (Stage 01)
- Transcription + timing (Stage 02)
- Accent profile (Stage 03)
- Prosody profile (Stage 04)
- Pronunciation report (Stage 05)

## Outputs
- `AssessmentResult` JSON (band, scores, narrative) under `pipeline-data/out/06-synthesis_scoring/`.
- Stub placeholder JSON if Azure OpenAI env vars are missing.

## Tooling
- Azure OpenAI via `openai` SDK (Azure endpoint).
- Rule-based pre-classification + JSON schema to constrain LLM output.

## How to run (compose)
- Service: `synthesis_scoring`
- Volume: mounts `./pipeline-data` to `/data`
- Env: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`
- Example: `docker compose run --rm synthesis_scoring`
