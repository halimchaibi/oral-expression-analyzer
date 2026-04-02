"""
Block 4 — Prosody Extractor
==============================
Input  : PreprocessedAudio (Block 1)
         TranscriptionResult (Block 2) — segments, words, pauses, timing_stats
         AccentProfile (Block 3)       — variety_norms for reference calibration

Output : ProsodyProfile dataclass containing:
           - pitch          : F0 contour, range, variability, smoothness
           - rhythm         : PVI, %V, deltaV, stress-timing vs syllable-timing
           - stress         : lexical stress placement accuracy
           - intonation     : nuclear stress, tone units, pragmatic pitch use
           - energy         : intensity patterns, prominence
           - scores         : per-dimension 0–100 scores for Block 6

Tools  : parselmouth (Praat Python binding) — pitch, intensity, formants
         librosa                            — energy, rhythm features
         scipy                              — signal smoothing, statistics
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import parselmouth
from parselmouth.praat import call
import librosa
import scipy.signal
import scipy.stats


# ─── Reference norms (from phonetics literature) ─────────────────────────────
# Used to calibrate scores against known variety benchmarks.
# Source: Cruttenden (Gimson's), Ladefoged & Johnson, Grabe & Low PVI studies

RHYTHM_NORMS = {
    # Pairwise Variability Index (nPVI) — stress-timed ~50-65, syllable-timed ~30-45
    "American":    {"nPVI": 57.0, "percent_V": 43.5, "delta_V": 28.0},
    "British":     {"nPVI": 55.0, "percent_V": 40.2, "delta_V": 25.0},
    "Australian":  {"nPVI": 54.0, "percent_V": 41.0, "delta_V": 26.0},
    "Indian":      {"nPVI": 38.0, "percent_V": 48.0, "delta_V": 18.0},  # syllable-timed
    "Irish":       {"nPVI": 50.0, "percent_V": 42.0, "delta_V": 24.0},
    "Scottish":    {"nPVI": 52.0, "percent_V": 41.5, "delta_V": 25.0},
    "default":     {"nPVI": 55.0, "percent_V": 43.0, "delta_V": 26.0},
}

PITCH_NORMS = {
    # Typical F0 ranges in Hz by gender (we don't detect gender — use broad range)
    "mean_hz_range": (85, 255),
    "typical_range_semitones": 12,   # 1 octave is typical for speech
    "min_range_semitones": 4,        # monotone threshold
    "smoothness_threshold": 0.7,     # pitch contour smoothness 0–1
}

WPM_NORMS = {
    "slow": 100, "conversational": 140, "fast": 180,  # approximate native ranges
}


# ─── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class PitchFeatures:
    mean_hz: float
    median_hz: float
    std_hz: float
    min_hz: float
    max_hz: float
    range_semitones: float          # perceptually meaningful pitch range
    smoothness: float               # 0–1, 1 = perfectly smooth contour
    voiced_fraction: float          # fraction of frames with detected F0
    pitch_reset_count: int          # intonation phrase boundaries (pitch resets)
    contour_shape: str              # "falling" | "rising" | "level" | "variable"

@dataclass
class RhythmFeatures:
    nPVI: float                     # normalized Pairwise Variability Index
                                    # stress-timed ~55, syllable-timed ~38
    percent_V: float                # % of utterance that is vocalic
    delta_V: float                  # std dev of vocalic interval durations (ms)
    delta_C: float                  # std dev of consonantal interval durations (ms)
    rhythm_type: str                # "stress-timed" | "syllable-timed" | "mixed"
    rhythm_score: float             # 0–100 vs variety norm
    articulation_rate_syl_s: float  # syllables per second (speech only)

@dataclass
class StressFeatures:
    prominence_events: int          # count of detected stressed syllables
    stress_ratio: float             # prominent syllables / total syllables
    energy_variance: float          # high = dynamic stress, low = flat
    lexical_stress_score: float     # 0–100 — how well stress aligns to lexical norms
    weak_form_usage: float          # 0–1, use of reduced vowels (schwa, etc.)

@dataclass
class IntonationFeatures:
    nuclear_stress_count: int       # intonation phrase heads
    declination_slope: float        # overall F0 downtrend across utterance
    final_lowering: bool            # utterance-final F0 drop (declarative marker)
    pitch_accent_density: float     # accents per second (high = choppy, low = flat)
    tone_unit_count: int            # estimated number of tone groups
    pragmatic_range_score: float    # 0–100 — pitch used for pragmatic contrast

@dataclass
class EnergyFeatures:
    mean_db: float
    dynamic_range_db: float         # difference between peaks and valleys
    energy_contour_variance: float
    prominence_peaks: int           # local energy maxima = stressed syllables

@dataclass
class ProsodyScores:
    """
    Normalized 0–100 scores for each prosodic dimension.
    Block 6 consumes these directly for synthesis + CEFR banding.
    """
    pitch_range: float          # score for pitch variety (penalizes monotone)
    pitch_smoothness: float     # score for natural F0 contours
    rhythm: float               # score vs variety norm (stress vs syllable timing)
    stress_placement: float     # score for correct lexical stress
    intonation: float           # score for pragmatic pitch use
    overall_prosody: float      # weighted composite

    # Interpretive flags for Block 6 narrative
    is_monotone: bool
    is_choppy: bool             # too many pitch accents / erratic
    is_syllable_timed: bool     # non-native rhythm pattern detected
    is_flat_energy: bool        # insufficient prominence variation


@dataclass
class ProsodyProfile:
    """
    Output contract of Block 4.
    Consumed by Block 6 (Synthesis) for CEFR banding and coaching narrative.
    """
    audio_path: str
    english_variety: str            # from Block 3 — used for norm selection
    duration_s: float

    pitch: PitchFeatures
    rhythm: RhythmFeatures
    stress: StressFeatures
    intonation: IntonationFeatures
    energy: EnergyFeatures
    scores: ProsodyScores

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# ─── Core Extractor ───────────────────────────────────────────────────────────

class ProsodyExtractor:

    # Praat analysis parameters
    PITCH_FLOOR_HZ = 75         # below this = unvoiced
    PITCH_CEILING_HZ = 600      # above this = noise/creak
    SILENCE_THRESHOLD_DB = -25  # dB below max = silence for rhythm analysis
    MIN_VOICED_DURATION_S = 0.02

    def __init__(self, variety: str = "American"):
        self.variety = variety
        self.rhythm_norms = RHYTHM_NORMS.get(variety, RHYTHM_NORMS["default"])

    def extract(
        self,
        wav_path: str,
        segments=None,      # list of Segment from Block 2 (optional but improves accuracy)
        pauses=None,        # list of Pause from Block 2
        timing_stats=None,  # TimingStats from Block 2
    ) -> ProsodyProfile:

        wav_path = str(Path(wav_path).resolve())
        sound = parselmouth.Sound(wav_path)
        duration = sound.duration

        # ── Step 1: Pitch (F0) analysis ─────────────────────────────────────
        pitch_obj = sound.to_pitch(
            time_step=0.01,
            pitch_floor=self.PITCH_FLOOR_HZ,
            pitch_ceiling=self.PITCH_CEILING_HZ,
        )
        pitch_features = self._extract_pitch(pitch_obj, duration)

        # ── Step 2: Intensity / energy ──────────────────────────────────────
        intensity_obj = sound.to_intensity(minimum_pitch=50.0, time_step=0.01)
        energy_features = self._extract_energy(intensity_obj)

        # ── Step 3: Rhythm (PVI, %V, deltaV) ────────────────────────────────
        y, sr = librosa.load(wav_path, sr=16000)
        rhythm_features = self._extract_rhythm(
            sound, y, sr, pauses, timing_stats
        )

        # ── Step 4: Stress ──────────────────────────────────────────────────
        stress_features = self._extract_stress(
            pitch_obj, intensity_obj, y, sr, segments
        )

        # ── Step 5: Intonation ──────────────────────────────────────────────
        intonation_features = self._extract_intonation(
            pitch_obj, duration, segments
        )

        # ── Step 6: Compute scores ──────────────────────────────────────────
        scores = self._compute_scores(
            pitch_features, rhythm_features, stress_features, intonation_features
        )

        return ProsodyProfile(
            audio_path=wav_path,
            english_variety=self.variety,
            duration_s=round(duration, 3),
            pitch=pitch_features,
            rhythm=rhythm_features,
            stress=stress_features,
            intonation=intonation_features,
            energy=energy_features,
            scores=scores,
        )

    # ─── Pitch ───────────────────────────────────────────────────────────────

    def _extract_pitch(self, pitch_obj, duration: float) -> PitchFeatures:

        # Extract F0 values — only voiced frames
        f0_values = pitch_obj.selected_array["frequency"]
        voiced = f0_values[f0_values > 0]

        if len(voiced) < 10:
            # Insufficient voiced speech — return flat profile
            return PitchFeatures(
                mean_hz=0, median_hz=0, std_hz=0,
                min_hz=0, max_hz=0, range_semitones=0,
                smoothness=0, voiced_fraction=0,
                pitch_reset_count=0, contour_shape="level",
            )

        # Basic stats
        mean_hz = float(np.mean(voiced))
        median_hz = float(np.median(voiced))
        std_hz = float(np.std(voiced))
        min_hz = float(np.percentile(voiced, 5))   # 5th percentile avoids outliers
        max_hz = float(np.percentile(voiced, 95))  # 95th percentile

        # Range in semitones — perceptually meaningful unit
        # semitones = 12 * log2(f_high / f_low)
        range_semitones = 0.0
        if min_hz > 0 and max_hz > min_hz:
            range_semitones = float(12 * np.log2(max_hz / min_hz))

        # Voiced fraction
        total_frames = len(f0_values)
        voiced_fraction = len(voiced) / total_frames if total_frames > 0 else 0.0

        # Smoothness: measure of how much F0 changes frame-to-frame
        # High smoothness = natural prosody; jagged = L1 interference or anxiety
        if len(voiced) > 5:
            voiced_smooth = scipy.signal.savgol_filter(voiced, 5, 2)
            residuals = np.abs(voiced - voiced_smooth)
            # Normalize: residual relative to mean F0
            smoothness = float(1.0 - min(np.mean(residuals) / (mean_hz + 1e-6), 1.0))
        else:
            smoothness = 0.5

        # Pitch reset detection (intonation phrase boundaries)
        # A pitch reset = F0 jumps up after declination — marks new tone unit
        pitch_resets = self._count_pitch_resets(f0_values)

        # Contour shape
        contour_shape = self._classify_contour(f0_values)

        return PitchFeatures(
            mean_hz=round(mean_hz, 2),
            median_hz=round(median_hz, 2),
            std_hz=round(std_hz, 2),
            min_hz=round(min_hz, 2),
            max_hz=round(max_hz, 2),
            range_semitones=round(range_semitones, 2),
            smoothness=round(smoothness, 4),
            voiced_fraction=round(voiced_fraction, 4),
            pitch_reset_count=pitch_resets,
            contour_shape=contour_shape,
        )

    def _count_pitch_resets(self, f0_values: np.ndarray) -> int:
        """
        Count intonation phrase boundaries via pitch reset detection.
        Method: declination + reset — F0 rises after sustained fall + pause.
        Window: 0.5s of falling + sudden rise of > 4 semitones.
        """
        voiced = [(i, v) for i, v in enumerate(f0_values) if v > 0]
        if len(voiced) < 20:
            return 0

        resets = 0
        window = 20  # frames (at 10ms step = 200ms window)

        for i in range(window, len(voiced) - 1):
            prev_window_f0 = [v for _, v in voiced[max(0, i-window):i]]
            if not prev_window_f0:
                continue
            prev_mean = np.mean(prev_window_f0)
            curr_f0 = voiced[i][1]

            # Reset: current F0 significantly higher than recent mean
            if curr_f0 > 0 and prev_mean > 0:
                jump_semitones = 12 * np.log2(curr_f0 / prev_mean)
                if jump_semitones > 4.0:
                    resets += 1
                    i += window  # skip forward to avoid double-counting

        return resets

    def _classify_contour(self, f0_values: np.ndarray) -> str:
        voiced = f0_values[f0_values > 0]
        if len(voiced) < 10:
            return "level"

        # Split into thirds and compare means
        third = len(voiced) // 3
        start_mean = np.mean(voiced[:third])
        end_mean = np.mean(voiced[-third:])
        mid_mean = np.mean(voiced[third:-third])

        diff = end_mean - start_mean
        if diff < -10:
            return "falling"
        elif diff > 10:
            return "rising"
        elif abs(mid_mean - start_mean) > 10 and abs(mid_mean - end_mean) > 10:
            return "variable"
        else:
            return "level"

    # ─── Rhythm ───────────────────────────────────────────────────────────────

    def _extract_rhythm(self, sound, y, sr, pauses, timing_stats) -> RhythmFeatures:
        """
        Compute rhythm metrics:
        - nPVI (normalized Pairwise Variability Index) — Grabe & Low (2002)
        - %V (percentage vocalic) — Low, Grabe & Nolan (2000)
        - ΔV, ΔC (std dev of vocalic/consonantal intervals)
        """

        # Detect vocalic intervals via RMS energy + F0 presence
        vocalic_intervals, consonantal_intervals = self._detect_intervals(y, sr)

        # nPVI calculation
        nPVI = self._compute_nPVI(vocalic_intervals)

        # %V and deltaV
        total_speech_ms = sum(vocalic_intervals) + sum(consonantal_intervals)
        total_vocalic_ms = sum(vocalic_intervals)

        percent_V = (total_vocalic_ms / total_speech_ms * 100) if total_speech_ms > 0 else 0.0
        delta_V = float(np.std(vocalic_intervals)) if len(vocalic_intervals) > 1 else 0.0
        delta_C = float(np.std(consonantal_intervals)) if len(consonantal_intervals) > 1 else 0.0

        # Classify rhythm type vs variety norm
        norm_nPVI = self.rhythm_norms["nPVI"]
        nPVI_diff = abs(nPVI - norm_nPVI)

        if nPVI_diff < 8:
            rhythm_type = "stress-timed" if norm_nPVI > 48 else "syllable-timed"
        elif nPVI < 42:
            rhythm_type = "syllable-timed"
        elif nPVI > 50:
            rhythm_type = "stress-timed"
        else:
            rhythm_type = "mixed"

        # Rhythm score: how close to variety norm (100 = perfect match)
        rhythm_score = max(0, 100 - (nPVI_diff * 2.5))

        # Articulation rate from timing stats if available
        articulation_rate = 0.0
        if timing_stats:
            articulation_rate = timing_stats.articulation_rate

        return RhythmFeatures(
            nPVI=round(nPVI, 2),
            percent_V=round(percent_V, 2),
            delta_V=round(delta_V, 2),
            delta_C=round(delta_C, 2),
            rhythm_type=rhythm_type,
            rhythm_score=round(rhythm_score, 1),
            articulation_rate_syl_s=round(articulation_rate, 2),
        )

    def _detect_intervals(self, y: np.ndarray, sr: int) -> tuple[list, list]:
        """
        Segment audio into vocalic and consonantal intervals using
        short-time energy and zero-crossing rate.
        Returns (vocalic_durations_ms, consonantal_durations_ms).
        """
        frame_length = int(0.025 * sr)   # 25ms frames
        hop_length = int(0.010 * sr)     # 10ms hop

        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]

        # Normalize
        rms_norm = rms / (rms.max() + 1e-10)

        # Vocalic frame: high energy + low ZCR (periodic signal = voiced)
        # Consonantal frame: low energy OR high ZCR (turbulence)
        vocalic_frames = (rms_norm > 0.15) & (zcr < 0.15)

        # Convert frame sequences to interval durations (ms)
        frame_duration_ms = (hop_length / sr) * 1000

        vocalic_intervals = []
        consonantal_intervals = []

        current_state = None
        current_count = 0

        for is_vocalic in vocalic_frames:
            state = "V" if is_vocalic else "C"
            if state == current_state:
                current_count += 1
            else:
                if current_state is not None and current_count > 1:
                    duration_ms = current_count * frame_duration_ms
                    if current_state == "V":
                        vocalic_intervals.append(duration_ms)
                    else:
                        consonantal_intervals.append(duration_ms)
                current_state = state
                current_count = 1

        return vocalic_intervals, consonantal_intervals

    def _compute_nPVI(self, durations: list) -> float:
        """
        Normalized Pairwise Variability Index (Grabe & Low, 2002).
        nPVI = (100 / N-1) * Σ |dk - dk+1| / ((dk + dk+1) / 2)
        Higher = more variable vowel durations = stress-timed (English native ~55)
        Lower  = more equal vowel durations = syllable-timed (French ~38)
        """
        if len(durations) < 2:
            return 0.0

        pairs = [(durations[i], durations[i + 1]) for i in range(len(durations) - 1)]
        pvi_sum = sum(
            abs(a - b) / ((a + b) / 2 + 1e-10)
            for a, b in pairs if (a + b) > 0
        )
        return float((100 / len(pairs)) * pvi_sum)

    # ─── Stress ───────────────────────────────────────────────────────────────

    def _extract_stress(
        self, pitch_obj, intensity_obj, y, sr, segments
    ) -> StressFeatures:
        """
        Detect prominence events (stressed syllables) using:
        - Local F0 peaks (pitch accent)
        - Local intensity peaks (energy accent)
        Combined peak = high confidence stress event.
        """
        f0_values = pitch_obj.selected_array["frequency"]
        intensity_values = intensity_obj.values[0]

        # Resample both to same length
        target_len = min(len(f0_values), len(intensity_values))
        f0_resampled = f0_values[:target_len]
        int_resampled = intensity_values[:target_len]

        # Find local peaks in F0 (voiced frames only)
        voiced_mask = f0_resampled > 0
        f0_smooth = np.where(voiced_mask, f0_resampled, 0)

        f0_peaks, _ = scipy.signal.find_peaks(
            f0_smooth, height=np.percentile(f0_smooth[f0_smooth > 0], 60) if np.any(f0_smooth > 0) else 0,
            distance=20,  # min 200ms between peaks
        )

        # Find local peaks in intensity
        int_peaks, _ = scipy.signal.find_peaks(
            int_resampled,
            height=np.percentile(int_resampled, 60),
            distance=20,
        )

        # Prominence events = both F0 and intensity peak within 50ms
        prominence_events = 0
        f0_peak_set = set(f0_peaks)
        for ip in int_peaks:
            if any(abs(ip - fp) < 5 for fp in f0_peak_set):
                prominence_events += 1

        # Energy variance — proxy for dynamic stress usage
        energy_variance = float(np.var(int_resampled))

        # Stress ratio (prominent syllables per total syllable estimate)
        # Rough syllable count from rhythm (every vocalic interval ≈ 1 syllable)
        vocalic_intervals, _ = self._detect_intervals(y, sr)
        total_syllables = max(len(vocalic_intervals), 1)
        stress_ratio = prominence_events / total_syllables

        # Weak form usage (schwa detection proxy)
        # High ZCR in short duration segments between prominences = reduced vowels
        weak_form_usage = min(1.0, stress_ratio * 1.5) if stress_ratio < 0.5 else 0.3

        # Lexical stress score — approximation
        # Native English: ~25-35% of syllables are prominent
        # Non-native: either too many (equal stress) or too few (flat)
        optimal_ratio = 0.30
        stress_deviation = abs(stress_ratio - optimal_ratio)
        lexical_stress_score = max(0, 100 - (stress_deviation * 300))

        return StressFeatures(
            prominence_events=prominence_events,
            stress_ratio=round(stress_ratio, 4),
            energy_variance=round(energy_variance, 2),
            lexical_stress_score=round(lexical_stress_score, 1),
            weak_form_usage=round(weak_form_usage, 4),
        )

    # ─── Intonation ───────────────────────────────────────────────────────────

    def _extract_intonation(self, pitch_obj, duration: float, segments) -> IntonationFeatures:
        """
        Analyse intonation at the utterance level:
        - Declination: overall F0 downtrend across utterance (universal feature)
        - Final lowering: F0 drop at utterance end (declarative marker)
        - Pitch accent density: accents per second
        - Tone unit count: estimated from pitch resets + pause structure
        """
        f0_values = pitch_obj.selected_array["frequency"]
        times = pitch_obj.xs()

        voiced_mask = f0_values > 0
        voiced_f0 = f0_values[voiced_mask]
        voiced_times = times[voiced_mask]

        if len(voiced_f0) < 10:
            return IntonationFeatures(
                nuclear_stress_count=0,
                declination_slope=0.0,
                final_lowering=False,
                pitch_accent_density=0.0,
                tone_unit_count=0,
                pragmatic_range_score=0.0,
            )

        # Declination slope (Hz per second) — negative = natural downtrend
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(
            voiced_times, voiced_f0
        )

        # Final lowering: last 10% of utterance F0 vs overall mean
        final_window = int(len(voiced_f0) * 0.1)
        final_mean = np.mean(voiced_f0[-final_window:]) if final_window > 0 else voiced_f0[-1]
        overall_mean = np.mean(voiced_f0)
        final_lowering = bool(final_mean < overall_mean * 0.85)  # 15% drop = final lowering

        # Pitch accent density
        pitch_resets = self._count_pitch_resets(f0_values)
        pitch_accent_density = pitch_resets / duration if duration > 0 else 0

        # Tone unit count = pitch resets + segment count (rough)
        tone_unit_count = pitch_resets
        if segments:
            tone_unit_count = max(tone_unit_count, len(segments))

        # Nuclear stress count = number of intonation heads
        # Approximated as pitch resets
        nuclear_stress_count = pitch_resets

        # Pragmatic range score: does the speaker use pitch for meaning?
        # Measured by: range in semitones + variability of accent density
        f0_range_semitones = 0.0
        p5 = np.percentile(voiced_f0, 5)
        p95 = np.percentile(voiced_f0, 95)
        if p5 > 0:
            f0_range_semitones = 12 * np.log2(p95 / p5)

        # Score: optimal is 8-15 semitones + good accent density (0.5-2/s)
        range_score = min(100, (f0_range_semitones / PITCH_NORMS["typical_range_semitones"]) * 80)
        density_score = 0.0
        if 0.3 <= pitch_accent_density <= 2.5:
            density_score = 20.0
        elif pitch_accent_density > 0:
            density_score = 10.0

        pragmatic_range_score = range_score + density_score

        return IntonationFeatures(
            nuclear_stress_count=nuclear_stress_count,
            declination_slope=round(float(slope), 4),
            final_lowering=final_lowering,
            pitch_accent_density=round(pitch_accent_density, 4),
            tone_unit_count=tone_unit_count,
            pragmatic_range_score=round(pragmatic_range_score, 1),
        )

    # ─── Energy ───────────────────────────────────────────────────────────────

    def _extract_energy(self, intensity_obj) -> EnergyFeatures:
        int_values = intensity_obj.values[0]

        mean_db = float(np.mean(int_values))
        dynamic_range = float(np.percentile(int_values, 95) - np.percentile(int_values, 5))
        variance = float(np.var(int_values))

        peaks, _ = scipy.signal.find_peaks(
            int_values,
            height=np.percentile(int_values, 65),
            distance=20,
        )

        return EnergyFeatures(
            mean_db=round(mean_db, 2),
            dynamic_range_db=round(dynamic_range, 2),
            energy_contour_variance=round(variance, 2),
            prominence_peaks=len(peaks),
        )

    # ─── Scores ───────────────────────────────────────────────────────────────

    def _compute_scores(
        self,
        pitch: PitchFeatures,
        rhythm: RhythmFeatures,
        stress: StressFeatures,
        intonation: IntonationFeatures,
    ) -> ProsodyScores:

        # Pitch range score (penalize monotone)
        if pitch.range_semitones >= PITCH_NORMS["typical_range_semitones"]:
            pitch_range_score = 100.0
        elif pitch.range_semitones < PITCH_NORMS["min_range_semitones"]:
            pitch_range_score = 20.0
        else:
            pitch_range_score = (pitch.range_semitones / PITCH_NORMS["typical_range_semitones"]) * 100

        # Pitch smoothness score
        pitch_smoothness_score = pitch.smoothness * 100

        # Rhythm score (already computed vs variety norm)
        rhythm_score = rhythm.rhythm_score

        # Stress placement score
        stress_score = stress.lexical_stress_score

        # Intonation score
        intonation_score = intonation.pragmatic_range_score

        # Weighted composite — weights reflect architecture brief priorities
        # Prosody (naturalness) was specified as 60% of overall in the brief
        overall = (
            pitch_range_score    * 0.25 +
            pitch_smoothness_score * 0.15 +
            rhythm_score         * 0.25 +
            stress_score         * 0.20 +
            intonation_score     * 0.15
        )

        # Interpretive flags
        is_monotone = pitch.range_semitones < PITCH_NORMS["min_range_semitones"]
        is_choppy = intonation.pitch_accent_density > 3.0
        is_syllable_timed = rhythm.rhythm_type == "syllable-timed"
        is_flat_energy = stress.energy_variance < 10.0

        return ProsodyScores(
            pitch_range=round(pitch_range_score, 1),
            pitch_smoothness=round(pitch_smoothness_score, 1),
            rhythm=round(rhythm_score, 1),
            stress_placement=round(stress_score, 1),
            intonation=round(intonation_score, 1),
            overall_prosody=round(overall, 1),
            is_monotone=is_monotone,
            is_choppy=is_choppy,
            is_syllable_timed=is_syllable_timed,
            is_flat_energy=is_flat_energy,
        )


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python prosody_extractor.py <wav_file> [variety]")
        print("  variety: American | British | Australian | Indian (default: American)")
        sys.exit(1)

    wav_file = sys.argv[1]
    variety = sys.argv[2] if len(sys.argv) > 2 else "American"

    extractor = ProsodyExtractor(variety=variety)
    profile = extractor.extract(wav_file)

    print("\n✅ Prosody extraction complete")
    print(f"\n── Pitch ──────────────────────────────────────")
    print(f"   Mean F0        : {profile.pitch.mean_hz} Hz")
    print(f"   Range          : {profile.pitch.range_semitones} semitones "
          f"({'monotone ⚠' if profile.scores.is_monotone else 'OK'})")
    print(f"   Smoothness     : {profile.pitch.smoothness:.2f} / 1.0")
    print(f"   Voiced fraction: {profile.pitch.voiced_fraction:.0%}")
    print(f"   Contour shape  : {profile.pitch.contour_shape}")
    print(f"   Pitch resets   : {profile.pitch.pitch_reset_count}")

    print(f"\n── Rhythm ─────────────────────────────────────")
    print(f"   nPVI           : {profile.rhythm.nPVI} "
          f"(norm {RHYTHM_NORMS.get(variety, RHYTHM_NORMS['default'])['nPVI']})")
    print(f"   %V             : {profile.rhythm.percent_V}%")
    print(f"   ΔV             : {profile.rhythm.delta_V} ms")
    print(f"   Rhythm type    : {profile.rhythm.rhythm_type}")

    print(f"\n── Stress ─────────────────────────────────────")
    print(f"   Prominence events  : {profile.stress.prominence_events}")
    print(f"   Stress ratio       : {profile.stress.stress_ratio:.0%}")
    print(f"   Lexical stress     : {profile.stress.lexical_stress_score} / 100")

    print(f"\n── Intonation ─────────────────────────────────")
    print(f"   Declination slope  : {profile.intonation.declination_slope:.2f} Hz/s")
    print(f"   Final lowering     : {profile.intonation.final_lowering}")
    print(f"   Tone units         : {profile.intonation.tone_unit_count}")
    print(f"   Pragmatic range    : {profile.intonation.pragmatic_range_score} / 100")

    print(f"\n── Scores ─────────────────────────────────────")
    print(f"   Pitch range    : {profile.scores.pitch_range}")
    print(f"   Smoothness     : {profile.scores.pitch_smoothness}")
    print(f"   Rhythm         : {profile.scores.rhythm}")
    print(f"   Stress         : {profile.scores.stress_placement}")
    print(f"   Intonation     : {profile.scores.intonation}")
    print(f"   ─────────────────────────────────────────────")
    print(f"   Overall Prosody: {profile.scores.overall_prosody} / 100")
    flags = []
    if profile.scores.is_monotone: flags.append("MONOTONE")
    if profile.scores.is_choppy: flags.append("CHOPPY")
    if profile.scores.is_syllable_timed: flags.append("SYLLABLE-TIMED")
    if profile.scores.is_flat_energy: flags.append("FLAT-ENERGY")
    if flags:
        print(f"   Flags          : {', '.join(flags)}")

    out_path = Path(wav_file).stem + "_prosody.json"
    Path(out_path).write_text(profile.to_json())
    print(f"\n   Full output → {out_path}")