"""
Block 1 — Audio Preprocessor
==============================
Input  : Any audio file (WAV, WebM, MP3, OGG, FLAC)
Output : PreprocessedAudio dataclass containing:
           - clean_wav_path   : 16kHz mono PCM s16le WAV ready for all downstream blocks
           - stats            : AudioStats (duration, silence, SNR, quality flags)

Data contract (what every downstream block can assume):
  - Sample rate  : 16000 Hz
  - Channels     : 1 (mono)
  - Format       : PCM 16-bit signed little-endian
  - Silence trim : leading/trailing silence removed
  - Min duration : enforced (raises if too short for meaningful analysis)
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf


# ─── Constants ────────────────────────────────────────────────────────────────

TARGET_SR = 16_000          # Hz — required by Azure Speech SDK + WhisperX
TARGET_CHANNELS = 1         # mono
MIN_DURATION_S = 10.0       # below this → flag as too_short (unreliable analysis)
RECOMMENDED_MIN_S = 20.0    # Azure Pronunciation Assessment recommendation
MAX_DURATION_S = 600.0      # 10 min hard cap

# Silence detection
SILENCE_TOP_DB = 40         # dB below peak = silence threshold (librosa default 60, we're stricter)
SILENCE_FRAME_LENGTH = 2048
SILENCE_HOP_LENGTH = 512

# SNR estimation
SNR_NOISE_PERCENTILE = 10   # bottom 10% RMS frames = noise floor estimate


# ─── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class AudioStats:
    """
    Numeric and diagnostic output of preprocessing.
    Consumed by Block 6 (Synthesis) to flag low-quality recordings
    and by Block 4 (Prosody) as baseline signal quality context.
    """
    original_path: str
    original_format: str
    original_sample_rate: int
    original_channels: int
    original_duration_s: float

    processed_duration_s: float         # after silence trim
    silence_ratio: float                # 0–1, fraction of original that was silence
    leading_silence_s: float
    trailing_silence_s: float

    rms_db: float                       # overall loudness
    snr_estimate_db: float              # rough signal-to-noise ratio
    peak_amplitude: float               # 0–1, clipping risk if > 0.99

    # Quality flags — downstream blocks check these
    too_short: bool                     # < MIN_DURATION_S after trim
    below_recommended: bool             # < RECOMMENDED_MIN_S (warn, don't fail)
    possible_clipping: bool             # peak > 0.99
    low_snr: bool                       # SNR < 10 dB — noisy recording
    mostly_silence: bool                # silence_ratio > 0.5


@dataclass
class PreprocessedAudio:
    """
    The output contract of Block 1.
    All downstream blocks receive this object.
    """
    clean_wav_path: str      # absolute path to the processed WAV
    stats: AudioStats

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def is_usable(self) -> bool:
        """Hard gate — abort pipeline if True"""
        return not self.stats.too_short and not self.stats.mostly_silence

    def quality_warnings(self) -> list[str]:
        """Soft warnings — pipeline continues but flags are recorded"""
        warnings = []
        if self.stats.below_recommended:
            warnings.append(
                f"Recording is {self.stats.processed_duration_s:.1f}s — "
                f"below recommended {RECOMMENDED_MIN_S}s minimum for reliable analysis"
            )
        if self.stats.possible_clipping:
            warnings.append("Peak amplitude near clipping — audio quality may be degraded")
        if self.stats.low_snr:
            warnings.append(
                f"Low estimated SNR ({self.stats.snr_estimate_db:.1f} dB) — "
                f"background noise may affect accuracy"
            )
        return warnings


# ─── Core Processor ───────────────────────────────────────────────────────────

class AudioPreprocessor:

    def __init__(self, output_dir: Optional[str] = None):
        """
        output_dir: where to write processed WAV files.
                    Defaults to a sibling 'processed/' folder next to the input.
        """
        self.output_dir = Path(output_dir) if output_dir else None

    def process(self, input_path: str) -> PreprocessedAudio:
        input_path = Path(input_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Audio file not found: {input_path}")

        output_dir = self.output_dir or input_path.parent / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / (input_path.stem + "_processed.wav")

        # Step 1: Convert to standard WAV via ffmpeg (handles WebM, MP3, OGG, etc.)
        raw_wav_path = output_dir / (input_path.stem + "_raw.wav")
        self._convert_to_wav(input_path, raw_wav_path)

        # Step 2: Load with librosa for analysis and processing
        y, sr = librosa.load(str(raw_wav_path), sr=TARGET_SR, mono=True)

        # Step 3: Collect pre-trim stats
        original_meta = self._get_original_metadata(input_path)
        original_duration = len(y) / TARGET_SR

        # Step 4: Trim silence
        y_trimmed, (leading_s, trailing_s) = self._trim_silence(y, TARGET_SR)
        processed_duration = len(y_trimmed) / TARGET_SR
        silence_duration = original_duration - processed_duration
        silence_ratio = silence_duration / original_duration if original_duration > 0 else 0.0

        # Step 5: Compute quality metrics
        rms_db = self._rms_db(y_trimmed)
        snr_db = self._estimate_snr(y_trimmed)
        peak = float(np.abs(y_trimmed).max()) if len(y_trimmed) > 0 else 0.0

        # Step 6: Write clean WAV
        sf.write(str(output_path), y_trimmed, TARGET_SR, subtype='PCM_16')

        # Step 7: Cleanup raw intermediate file
        raw_wav_path.unlink(missing_ok=True)

        stats = AudioStats(
            original_path=str(input_path),
            original_format=input_path.suffix.lstrip('.').lower(),
            original_sample_rate=original_meta['sample_rate'],
            original_channels=original_meta['channels'],
            original_duration_s=round(original_duration, 3),
            processed_duration_s=round(processed_duration, 3),
            silence_ratio=round(silence_ratio, 4),
            leading_silence_s=round(leading_s, 3),
            trailing_silence_s=round(trailing_s, 3),
            rms_db=round(rms_db, 2),
            snr_estimate_db=round(snr_db, 2),
            peak_amplitude=round(peak, 4),
            too_short=processed_duration < MIN_DURATION_S,
            below_recommended=processed_duration < RECOMMENDED_MIN_S,
            possible_clipping=peak > 0.99,
            low_snr=snr_db < 10.0,
            mostly_silence=silence_ratio > 0.5,
        )

        result = PreprocessedAudio(
            clean_wav_path=str(output_path),
            stats=stats,
        )

        # Fail fast on hard quality gates
        if not result.is_usable():
            reasons = []
            if stats.too_short:
                reasons.append(f"duration {processed_duration:.1f}s < {MIN_DURATION_S}s minimum")
            if stats.mostly_silence:
                reasons.append(f"silence ratio {silence_ratio:.0%} > 50%")
            raise ValueError(f"Audio unusable for analysis: {'; '.join(reasons)}")

        return result

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def _convert_to_wav(self, input_path: Path, output_path: Path) -> None:
        """ffmpeg conversion — handles any format, resamples to 16kHz mono PCM"""
        cmd = [
            "ffmpeg", "-i", str(input_path),
            "-ar", str(TARGET_SR),
            "-ac", str(TARGET_CHANNELS),
            "-acodec", "pcm_s16le",
            str(output_path),
            "-y", "-loglevel", "error"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")

    def _trim_silence(self, y: np.ndarray, sr: int) -> tuple[np.ndarray, tuple[float, float]]:
        """
        Trims leading and trailing silence.
        Returns trimmed audio + (leading_seconds, trailing_seconds) removed.
        """
        original_len = len(y)

        # librosa.effects.trim returns (trimmed, (start_sample, end_sample))
        y_trimmed, index = librosa.effects.trim(
            y,
            top_db=SILENCE_TOP_DB,
            frame_length=SILENCE_FRAME_LENGTH,
            hop_length=SILENCE_HOP_LENGTH,
        )

        leading_s = index[0] / sr
        trailing_s = (original_len - index[1]) / sr

        return y_trimmed, (leading_s, trailing_s)

    def _rms_db(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return -120.0
        rms = np.sqrt(np.mean(y ** 2))
        return float(20 * np.log10(rms + 1e-10))

    def _estimate_snr(self, y: np.ndarray) -> float:
        """
        Rough SNR estimate:
        Signal power = top 90th percentile of frame RMS values
        Noise floor  = bottom 10th percentile of frame RMS values
        """
        if len(y) < SILENCE_HOP_LENGTH * 4:
            return 0.0

        frame_rms = librosa.feature.rms(
            y=y,
            frame_length=SILENCE_FRAME_LENGTH,
            hop_length=SILENCE_HOP_LENGTH,
        )[0]

        noise_floor = np.percentile(frame_rms, SNR_NOISE_PERCENTILE)
        signal_power = np.percentile(frame_rms, 90)

        if noise_floor < 1e-10:
            return 60.0  # essentially silent background

        return float(20 * np.log10(signal_power / noise_floor))

    def _get_original_metadata(self, input_path: Path) -> dict:
        """Use ffprobe to get original file metadata"""
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            str(input_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return {"sample_rate": 0, "channels": 0}

        try:
            data = json.loads(result.stdout)
            audio_stream = next(
                (s for s in data.get("streams", []) if s.get("codec_type") == "audio"),
                {}
            )
            return {
                "sample_rate": int(audio_stream.get("sample_rate", 0)),
                "channels": int(audio_stream.get("channels", 0)),
            }
        except (json.JSONDecodeError, StopIteration):
            return {"sample_rate": 0, "channels": 0}


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessor.py <audio_file> [output_dir]")
        sys.exit(1)

    input_file = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else None

    processor = AudioPreprocessor(output_dir=out_dir)

    try:
        result = processor.process(input_file)
        print("\n✅ Preprocessing complete")
        print(f"   Clean WAV : {result.clean_wav_path}")
        print(f"   Duration  : {result.stats.processed_duration_s}s "
              f"(trimmed {result.stats.silence_ratio:.0%} silence)")
        print(f"   RMS       : {result.stats.rms_db:.1f} dB")
        print(f"   SNR est.  : {result.stats.snr_estimate_db:.1f} dB")

        warnings = result.quality_warnings()
        if warnings:
            print("\n⚠️  Quality warnings:")
            for w in warnings:
                print(f"   - {w}")

        print("\n--- Full Stats JSON ---")
        print(result.to_json())

    except ValueError as e:
        print(f"\n❌ Audio rejected: {e}")
        sys.exit(2)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)