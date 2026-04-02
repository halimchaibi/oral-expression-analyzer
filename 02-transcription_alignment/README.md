# 02 — Transcription & Alignment

## Purpose
Generate word-level transcripts with accurate phoneme boundaries by combining `faster-whisper` (transcription) and Montreal Forced Aligner (phoneme alignment) as separate processes.

## Inputs
- Clean WAV from Stage 01.

## Outputs
- `transcript.json` with text, word timestamps, language guess.
- TextGrid/phoneme data from MFA merged into the transcript result.

## Tooling
- `faster-whisper` (pip/venv) for transcription.
- Montreal Forced Aligner (conda) for phoneme alignment.
- Orchestrated via a Python entrypoint; data exchanged via JSON/TextGrid on disk.

## How to run (compose)
- Service: `transcription_alignment` (and `mfa_alignment` for MFA)
- Volume: mounts `./pipeline-data` to `/data`
- Example: `docker compose up transcription_alignment mfa_alignment`
