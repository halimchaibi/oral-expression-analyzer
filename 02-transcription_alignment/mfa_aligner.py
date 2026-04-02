"""
Block 2 — MFA Aligner (subprocess wrapper)
============================================
Runs Montreal Forced Aligner in its conda environment as a subprocess.
Communicates via filesystem: WAV + .lab → TextGrid.

This module runs in the main pip/venv environment.
It shells out to the conda MFA environment — never imports MFA directly.

MFA conda env setup (one-time, on your WSL machine):
  conda create -n mfa python=3.10 -y
  conda activate mfa
  conda install -c conda-forge montreal-forced-aligner -y
  mfa model download acoustic english_mfa
  mfa model download dictionary english_mfa

TextGrid parsing done here (pip env) — no extra dependencies needed,
TextGrid format is plain text and we parse it with regex.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ─── Data contract ────────────────────────────────────────────────────────────

@dataclass
class AlignedPhoneme:
    """
    Single phoneme with true acoustic boundary from MFA.
    Precision: ~10–15ms (vs ~50–80ms for WhisperX alignment).
    """
    phoneme: str            # Arpabet symbol (e.g. "AH", "T", "HH")
    start_s: float
    end_s: float
    duration_ms: float
    word: str               # parent word
    word_start_s: float
    confidence: float = 1.0 # MFA doesn't give per-phoneme confidence


@dataclass
class MFAResult:
    audio_path: str
    transcript: str
    phonemes: list[AlignedPhoneme]
    words_with_boundaries: list[dict]
    alignment_success: bool
    failure_reason: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps({
            "audio_path": self.audio_path,
            "transcript": self.transcript,
            "alignment_success": self.alignment_success,
            "failure_reason": self.failure_reason,
            "phonemes": [
                {
                    "phoneme": p.phoneme, "start_s": p.start_s,
                    "end_s": p.end_s, "duration_ms": p.duration_ms,
                    "word": p.word, "word_start_s": p.word_start_s,
                    "confidence": p.confidence,
                }
                for p in self.phonemes
            ],
            "words_with_boundaries": self.words_with_boundaries,
        }, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "MFAResult":
        data = json.loads(Path(path).read_text())
        phonemes = [AlignedPhoneme(**p) for p in data["phonemes"]]
        return cls(
            audio_path=data["audio_path"],
            transcript=data["transcript"],
            phonemes=phonemes,
            words_with_boundaries=data["words_with_boundaries"],
            alignment_success=data["alignment_success"],
            failure_reason=data.get("failure_reason"),
        )


# ─── MFA Aligner ─────────────────────────────────────────────────────────────

class MFAAligner:

    MFA_CONDA_ENV = "mfa"
    ACOUSTIC_MODEL = "english_mfa"
    DICTIONARY = "english_mfa"
    SILENCE_LABELS = {"sil", "sp", "spn", "<eps>", ""}

    def __init__(
        self,
        conda_env: str = MFA_CONDA_ENV,
        acoustic_model: str = ACOUSTIC_MODEL,
        dictionary: str = DICTIONARY,
        beam: int = 10,
        retry_beam: int = 400,
        num_jobs: int = 1,
    ):
        self.conda_env = conda_env
        self.acoustic_model = acoustic_model
        self.dictionary = dictionary
        self.beam = beam
        self.retry_beam = retry_beam
        self.num_jobs = num_jobs
        self._conda_base = self._find_conda_base()

    def _find_conda_base(self) -> Optional[str]:
        for candidate in [
            os.path.expanduser("~/miniconda3"),
            os.path.expanduser("~/anaconda3"),
            os.path.expanduser("~/miniforge3"),
            "/opt/conda", "/opt/miniconda3",
        ]:
            if Path(candidate).exists():
                return candidate
        try:
            r = subprocess.run(
                ["conda", "info", "--base"],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0:
                return r.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return None

    def _mfa_bin(self) -> list[str]:
        if self._conda_base:
            mfa = Path(self._conda_base) / "envs" / self.conda_env / "bin" / "mfa"
            if mfa.exists():
                return [str(mfa)]
        return ["conda", "run", "-n", self.conda_env, "mfa"]

    def align(self, wav_path: str, transcript: str) -> MFAResult:
        wav_path = Path(wav_path).resolve()

        with tempfile.TemporaryDirectory(prefix="mfa_") as tmpdir:
            tmpdir = Path(tmpdir)

            # MFA input: input_dir/speaker_id/utterance.wav + utterance.lab
            speaker_dir = tmpdir / "input" / "spk1"
            speaker_dir.mkdir(parents=True)
            shutil.copy2(str(wav_path), str(speaker_dir / "utterance.wav"))
            (speaker_dir / "utterance.lab").write_text(
                self._clean_for_mfa(transcript)
            )

            output_dir = tmpdir / "output"
            output_dir.mkdir()

            cmd = self._mfa_bin() + [
                "align",
                str(tmpdir / "input"),
                self.dictionary,
                self.acoustic_model,
                str(output_dir),
                "--beam", str(self.beam),
                "--retry_beam", str(self.retry_beam),
                "--num_jobs", str(self.num_jobs),
                "--clean", "--quiet",
            ]

            print(f"[Block2/MFA] Running: {' '.join(cmd[:4])} ...")
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300,
            )

            if result.returncode != 0:
                return MFAResult(
                    audio_path=str(wav_path), transcript=transcript,
                    phonemes=[], words_with_boundaries=[],
                    alignment_success=False,
                    failure_reason=result.stderr[:500],
                )

            # Find TextGrid output
            tg = output_dir / "spk1" / "utterance.TextGrid"
            if not tg.exists():
                tg = output_dir / "utterance.TextGrid"
            if not tg.exists():
                return MFAResult(
                    audio_path=str(wav_path), transcript=transcript,
                    phonemes=[], words_with_boundaries=[],
                    alignment_success=False,
                    failure_reason="TextGrid not found in output",
                )

            phonemes, words = self._parse_textgrid(str(tg))
            print(f"[Block2/MFA] Done — {len(phonemes)} phonemes, {len(words)} words")

            return MFAResult(
                audio_path=str(wav_path), transcript=transcript,
                phonemes=phonemes, words_with_boundaries=words,
                alignment_success=True,
            )

    def _clean_for_mfa(self, text: str) -> str:
        text = re.sub(r"[^\w\s']", " ", text)
        return re.sub(r"\s+", " ", text).strip().lower()

    def _parse_textgrid(
        self, path: str
    ) -> tuple[list[AlignedPhoneme], list[dict]]:
        tg_text = Path(path).read_text(encoding="utf-8")
        phone_intervals = self._extract_tier(tg_text, "phones")
        word_intervals = self._extract_tier(tg_text, "words")

        phonemes = []
        words_out = []

        for wstart, wend, wlabel in word_intervals:
            if not wlabel or wlabel in self.SILENCE_LABELS:
                continue

            word_phones = []
            for pstart, pend, plabel in phone_intervals:
                if (plabel and plabel not in self.SILENCE_LABELS
                        and pstart >= wstart - 0.005
                        and pend <= wend + 0.005):

                    ph = AlignedPhoneme(
                        phoneme=plabel.upper().rstrip("012"),
                        start_s=round(pstart, 4),
                        end_s=round(pend, 4),
                        duration_ms=round((pend - pstart) * 1000, 2),
                        word=wlabel,
                        word_start_s=round(wstart, 4),
                    )
                    phonemes.append(ph)
                    word_phones.append({
                        "phoneme": ph.phoneme,
                        "start_s": ph.start_s,
                        "end_s": ph.end_s,
                        "duration_ms": ph.duration_ms,
                    })

            words_out.append({
                "word": wlabel,
                "start_s": round(wstart, 4),
                "end_s": round(wend, 4),
                "duration_ms": round((wend - wstart) * 1000, 2),
                "phonemes": word_phones,
            })

        return phonemes, words_out

    def _extract_tier(
        self, tg_text: str, tier_name: str
    ) -> list[tuple[float, float, str]]:
        tier_pattern = rf'name = "{tier_name}".*?(?=item \[\d+\]|\Z)'
        m = re.search(tier_pattern, tg_text, re.DOTALL)
        if not m:
            return []

        interval_pattern = (
            r'intervals\s*\[\d+\]'
            r'.*?xmin\s*=\s*([\d.]+)'
            r'.*?xmax\s*=\s*([\d.]+)'
            r'.*?text\s*=\s*"([^"]*)"'
        )
        return [
            (float(i.group(1)), float(i.group(2)), i.group(3).strip())
            for i in re.finditer(interval_pattern, m.group(0), re.DOTALL)
        ]


# ─── CMU Dict fallback ────────────────────────────────────────────────────────

class CMUDictFallback:
    """
    When MFA is unavailable or fails — approximates phoneme boundaries
    by distributing word duration evenly across CMU dict phoneme sequence.
    Precision: ~50ms. Use for PoC only.
    """

    def __init__(self):
        self._dict = None

    def _load(self):
        if self._dict is not None:
            return
        try:
            import nltk
            try:
                from nltk.corpus import cmudict
                self._dict = cmudict.dict()
            except LookupError:
                nltk.download("cmudict", quiet=True)
                from nltk.corpus import cmudict
                self._dict = cmudict.dict()
        except Exception:
            self._dict = {}

    def get_phonemes(
        self, word: str, start_s: float, end_s: float
    ) -> list[AlignedPhoneme]:
        self._load()
        clean = word.lower().strip(".,!?;:'\"")
        pronunciations = self._dict.get(clean)
        if not pronunciations:
            return []

        phones = [p.rstrip("012") for p in pronunciations[0]]
        dur = (end_s - start_s) / max(len(phones), 1)

        return [
            AlignedPhoneme(
                phoneme=p.upper(),
                start_s=round(start_s + i * dur, 4),
                end_s=round(start_s + (i + 1) * dur, 4),
                duration_ms=round(dur * 1000, 2),
                word=word,
                word_start_s=start_s,
                confidence=0.5,
            )
            for i, p in enumerate(phones)
        ]
