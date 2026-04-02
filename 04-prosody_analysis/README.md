# 04 — Prosody Analysis

## Purpose
Extract prosodic features (pitch, rhythm, stress, intonation, energy) and compute calibrated scores for downstream synthesis.

## Inputs
- Clean WAV from Stage 01 (optionally variety norms from Stage 03).

## Outputs
- `*_prosody.json` containing `ProsodyProfile`:
  - Pitch stats, nPVI/rhythm metrics, stress/intonation markers, energy dynamics
  - Composite prosody scores and flags (monotone/choppy/syllable-timed/flat-energy)

## Tooling
- `parselmouth` (Praat bindings) for pitch/intensity/formants.
- `librosa`, `numpy`, `scipy` for rhythm and signal features.
- No neural models; deterministic and fast.

## How to run (compose)
- Service: `prosody_analysis`
- Volume: mounts `./pipeline-data` to `/data`
- Example: `docker compose run --rm prosody_analysis`
