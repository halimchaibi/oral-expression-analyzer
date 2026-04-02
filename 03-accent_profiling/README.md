# 03 — Accent Profiling

## Purpose
Estimate English variety (e.g., American/British/Indian) and L1 hypothesis, producing a phoneme confusion map for downstream accent-aware scoring.

## Inputs
- Clean WAV from Stage 01.

## Outputs
- `*_accent.json` containing:
  - `english_variety`, `variety_scores`, `nativeness`
  - Optional `l1_hypothesis` + scores
  - `phoneme_confusion_map` (consumed by Stage 05)
  - `variety_norms` (consumed by Stage 04)

## Tooling
- `speechbrain` ECAPA-TDNN (variety classifier)
- `transformers` `wav2vec2` pipeline (L1 hypothesis, placeholder model)
- Pure Python; no GPU required.

## How to run (compose)
- Service: `accent_profiling`
- Volume: mounts `./pipeline-data` to `/data`
- Example: `docker compose run --rm accent_profiling`
