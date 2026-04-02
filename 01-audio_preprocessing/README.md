# 01 — Audio Preprocessing

## Purpose
Normalize input audio to a clean, analysis-ready WAV (16 kHz mono, PCM16), trim silence, and compute quality stats for downstream stages.

## Inputs
- Any supported audio file (WAV/WebM/MP3/OGG/FLAC).

## Outputs
- Cleaned WAV written to `pipeline-data/out/01-audio_preprocessing/*_processed.wav`.
- Quality stats JSON (duration, silence ratio, RMS, SNR, clipping risk, flags).

## Tooling
- `ffmpeg` for decoding/resampling.
- `librosa`, `soundfile`, `numpy` for processing and metrics.

## How to run (compose)
- Service: `audio_preprocessing`
- Volume: mounts `./pipeline-data` to `/data`
- Example: `docker compose run --rm audio_preprocessing`
