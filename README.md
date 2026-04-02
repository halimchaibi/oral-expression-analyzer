# oral-expression-analyzer

Modernized oral-expression assessment pipeline composed of six Python stages, containerized with Docker Compose. Each stage produces artifacts under `pipeline-data/out/<stage>/` and consumes prior outputs as needed.

## Pipeline stages
| #  | Stage                        | Input                 | Output                                    | Key tooling                        |
|----|------------------------------|-----------------------|-------------------------------------------|------------------------------------|
| 01 | Audio Preprocessing          | Any audio             | Clean WAV (16 kHz mono) + quality stats   | `ffmpeg`, `librosa`, `soundfile`   |
| 02 | Transcription & Alignment    | Clean WAV             | Transcript + word/phoneme timestamps      | `faster-whisper`, Montreal FA      |
| 03 | Accent Profiling             | Clean WAV             | Accent profile + phoneme confusion map    | `speechbrain`, `wav2vec2`          |
| 04 | Prosody Analysis             | Clean WAV (+ norms)   | Prosody profile (pitch/rhythm/stress)     | `parselmouth`, `librosa`, `scipy`  |
| 05 | Pronunciation Assessment     | Clean WAV (+ accent)  | Raw + accent-adjusted scores, intelligibility | Azure Speech SDK               |
| 06 | Synthesis & Scoring          | All prior outputs     | CEFR band, naturalness, narratives        | Azure OpenAI (`openai` SDK)        |

### Data flow (high level)
```
input WAV
 └─ 01 audio_preprocessing → clean WAV
     ├─ 02 transcription_alignment → transcript + phonemes
     ├─ 03 accent_profiling        → accent profile (confusion map)
     └─ 04 prosody_analysis        → prosody profile
           └─ 05 pronunciation_assessment (uses 02 + 03)
                 └─ 06 synthesis_scoring (uses 01–05)
```

## Prerequisites
- Docker + Docker Compose v2
- (Optional) Azure accounts/keys for Speech and OpenAI

## Quick start
```bash
# From project root
./build.sh                   # build all images
cp .env.example .env         # fill in env values
docker compose up            # run full pipeline
```

### Environment variables
- `PIPELINE_DATA_HOST` (default `./pipeline-data`)
- `INPUT_WAV` (e.g., `/data/in/sample.wav`)
- `WHISPER_MODEL` (`small`, `base`, `medium`, `large-v3`, ...)
- `WHISPER_CPU_THREADS`, `WHISPER_BEAM_SIZE`, `WHISPER_BEST_OF`
- `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`
- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`

## Outputs
- Location: `pipeline-data/out/<stage>/...`
- Example artifacts:
  - `01-audio_preprocessing/*_processed.wav`, stats JSON
  - `02-transcription_alignment/transcript.json`
  - `03-accent_profiling/*_accent.json`
  - `04-prosody_analysis/*_prosody.json`
  - `05-pronunciation_assessment/*_pronunciation.json`
  - `06-synthesis_scoring/*` (final assessment JSON)

## Directory layout (condensed)
```
01-audio_preprocessing/
02-transcription_alignment/
03-accent_profiling/
04-prosody_analysis/
05-pronunciation_assessment/
06-synthesis_scoring/
pipeline-data/
  ├─ in/    # place input WAV/WebM, etc.
  └─ out/   # stage outputs
docker-compose.yml
build.sh
```

## Per-stage docs
- [01-audio_preprocessing/README.md](01-audio_preprocessing/README.md)
- [02-transcription_alignment/README.md](02-transcription_alignment/README.md)
- [03-accent_profiling/README.md](03-accent_profiling/README.md)
- [04-prosody_analysis/README.md](04-prosody_analysis/README.md)
- [05-pronunciation_assessment/README.md](05-pronunciation_assessment/README.md)
- [06-synthesis_scoring/README.md](06-synthesis_scoring/README.md)

## Running individual stages
All services mount `./pipeline-data` to `/data`.
- Preprocess only: `docker compose run --rm audio_preprocessing`
- Transcribe only: `docker compose run --rm transcription_alignment`
- MFA align: `docker compose run --rm mfa_alignment`
- Accent: `docker compose run --rm accent_profiling`
- Prosody: `docker compose run --rm prosody_analysis`
- Pronunciation: `docker compose run --rm pronunciation_assessment`
- Final scoring: `docker compose run --rm synthesis_scoring`

## Notes
- GPU is optional; defaults are CPU-friendly (`WHISPER_MODEL=small`, low beam).
- MFA runs in its own image to avoid dependency conflicts with faster-whisper.
- Azure env vars are required for stages 05 and 06 to produce non-stub outputs.
