"""
Block 2 — Transcriber (faster-whisper component)
==================================================
Responsibility: transcription + word-level timestamps ONLY.
Phoneme alignment is handled by mfa_aligner.py (separate conda env).

This module runs in the main pip/venv environment.
MFA runs in a separate conda env via subprocess (see mfa_aligner.py).

Output: TranscriptData (intermediate) — merged into TranscriptionResult
        by transcriber.py after MFA alignment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from faster_whisper import WhisperModel


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        return int(raw.strip())
    except ValueError:
        return default


# ─── Intermediate data contract ───────────────────────────────────────────────
# This is NOT the final TranscriptionResult — it's the output of the
# transcription step before MFA phoneme alignment is merged in.

@dataclass
class WordTimestamp:
    word: str
    start_s: float
    end_s: float
    confidence: float
    segment_id: int         # which utterance segment this word belongs to

@dataclass
class SegmentTimestamp:
    id: int
    text: str
    start_s: float
    end_s: float
    avg_logprob: float      # segment-level confidence (log probability)
    no_speech_prob: float   # probability this is silence/noise

@dataclass
class TranscriptData:
    """
    Intermediate output of FasterWhisperTranscriber.
    Consumed by block2_transcriber_v2/transcriber.py merger.
    """
    audio_path: str
    language: str
    language_probability: float
    duration_s: float
    segments: list[SegmentTimestamp]
    words: list[WordTimestamp]
    full_text: str

    def write_lab_file(self, output_path: str) -> str:
        """
        Write MFA .lab file — plain text transcript, one line.
        MFA requires this alongside the WAV file for forced alignment.
        """
        lab_path = str(output_path)
        Path(lab_path).write_text(self.full_text.strip())
        return lab_path

    def to_json(self) -> str:
        return json.dumps({
            "audio_path": self.audio_path,
            "language": self.language,
            "language_probability": self.language_probability,
            "duration_s": self.duration_s,
            "full_text": self.full_text,
            "segments": [
                {
                    "id": s.id, "text": s.text,
                    "start_s": s.start_s, "end_s": s.end_s,
                    "avg_logprob": s.avg_logprob,
                    "no_speech_prob": s.no_speech_prob,
                }
                for s in self.segments
            ],
            "words": [
                {
                    "word": w.word, "start_s": w.start_s,
                    "end_s": w.end_s, "confidence": w.confidence,
                    "segment_id": w.segment_id,
                }
                for w in self.words
            ],
        }, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "TranscriptData":
        data = json.loads(Path(path).read_text())
        return cls(
            audio_path=data["audio_path"],
            language=data["language"],
            language_probability=data["language_probability"],
            duration_s=data["duration_s"],
            full_text=data["full_text"],
            segments=[SegmentTimestamp(**s) for s in data["segments"]],
            words=[WordTimestamp(**w) for w in data["words"]],
        )


# ─── Faster-Whisper Transcriber ───────────────────────────────────────────────

class FasterWhisperTranscriber:
    """
    Transcription using faster-whisper (CTranslate2-optimized Whisper).
    Produces word-level timestamps for MFA .lab file generation.

    Model sizes vs accuracy/speed:
      tiny    : dev/testing only
      base    : fast PoC
      small   : good balance (default in Docker — better accuracy than base)
      medium  : high accuracy
      large-v3: production (best accuracy, ~4x audio duration on CPU)
    """

    DEFAULT_MODEL = "small"
    PRODUCTION_MODEL = "large-v3"

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "en",
    ):
        self.language = language
        self._model = None

        # Device resolution
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        self.device = device
        self.compute_type = compute_type
        self.model_size = model_size
        # Lower thread count reduces peak RAM in Docker/WSL (default 2; 0 = faster-whisper default).
        self._cpu_threads = _env_int("WHISPER_CPU_THREADS", 2)

    def _load(self):
        if self._model is not None:
            return
        kw: dict = dict(
            device=self.device,
            compute_type=self.compute_type,
        )
        if self._cpu_threads > 0:
            kw["cpu_threads"] = self._cpu_threads
        print(
            f"[Block2/Whisper] Loading {self.model_size} on {self.device} "
            f"(cpu_threads={kw.get('cpu_threads', 'default')})..."
        )
        self._model = WhisperModel(self.model_size, **kw)
        print("[Block2/Whisper] Model loaded.")

    def transcribe(self, wav_path: str) -> TranscriptData:
        self._load()
        wav_path = str(Path(wav_path).resolve())

        beam_size = max(1, _env_int("WHISPER_BEAM_SIZE", 1))
        best_of = max(1, _env_int("WHISPER_BEST_OF", 1))
        print(
            f"[Block2/Whisper] Transcribing: {wav_path} "
            f"(beam_size={beam_size}, best_of={best_of})"
        )
        segments_iter, info = self._model.transcribe(
            wav_path,
            language=self.language,
            word_timestamps=True,          # required for MFA .lab alignment
            vad_filter=True,               # skip silent segments
            vad_parameters={
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 200,      # increased: more padding around speech regions
            },
            beam_size=beam_size,
            best_of=best_of,
            temperature=0.0,               # greedy — deterministic output
            # ── KEY FIX: prevents repetition loop on hesitant/accented speech ──
            # Default True causes Whisper to condition each segment on previous
            # text. For non-native speakers with uh/um/pauses, this triggers
            # repetition → compression_ratio_threshold filter → segments silently
            # dropped → only last 10-15s survive.
            condition_on_previous_text=False,
            # Lower no_speech threshold (default 0.6 is too aggressive for
            # accented or slow speech — keeps more genuine speech segments).
            no_speech_threshold=0.3,
            # Explicit compression ratio guard (was implicit default 2.4).
            compression_ratio_threshold=2.4,
        )

        segments = []
        words = []
        full_text_parts = []

        for seg in segments_iter:
            s = SegmentTimestamp(
                id=seg.id,
                text=seg.text.strip(),
                start_s=round(seg.start, 4),
                end_s=round(seg.end, 4),
                avg_logprob=round(seg.avg_logprob, 4),
                no_speech_prob=round(seg.no_speech_prob, 4),
            )
            segments.append(s)
            full_text_parts.append(seg.text.strip())

            if seg.words:
                for w in seg.words:
                    words.append(WordTimestamp(
                        word=w.word.strip(),
                        start_s=round(w.start, 4),
                        end_s=round(w.end, 4),
                        confidence=round(w.probability, 4),
                        segment_id=seg.id,
                    ))

        full_text = " ".join(full_text_parts)

        print(f"[Block2/Whisper] Done — {len(words)} words, "
              f"language={info.language} ({info.language_probability:.0%})")

        return TranscriptData(
            audio_path=wav_path,
            language=info.language,
            language_probability=round(info.language_probability, 4),
            duration_s=round(info.duration, 3),
            segments=segments,
            words=words,
            full_text=full_text,
        )
