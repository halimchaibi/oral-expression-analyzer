#!/usr/bin/env python3
"""CLI entrypoint for Block 2 faster-whisper image: transcribe WAV → JSON."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from faster_whisper_transcriber import FasterWhisperTranscriber

_DEFAULT_MODEL = os.environ.get("WHISPER_MODEL", "small")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with faster-whisper.")
    parser.add_argument("wav_path", help="Path to 16 kHz mono WAV (or any format ffmpeg can read)")
    parser.add_argument(
        "out_json",
        nargs="?",
        default=None,
        help="Output JSON path (default: <stem>_transcript.json next to wav)",
    )
    parser.add_argument(
        "--model",
        default=_DEFAULT_MODEL,
        help="Whisper model size (default: env WHISPER_MODEL or small). Options: tiny, base, small, medium, large-v3",
    )
    parser.add_argument("--language", default="en", help="Language code (default: en)")
    args = parser.parse_args()

    wav = Path(args.wav_path).resolve()
    if not wav.is_file():
        print(f"Error: file not found: {wav}", file=sys.stderr)
        sys.exit(1)

    out = Path(args.out_json) if args.out_json else wav.with_name(wav.stem + "_transcript.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    transcriber = FasterWhisperTranscriber(
        model_size=args.model,
        language=args.language,
    )
    data = transcriber.transcribe(str(wav))
    out.write_text(data.to_json(), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
