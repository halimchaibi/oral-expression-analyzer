"""
Block 5 — Pronunciation Scorer
================================
Input  : clean WAV path (Block 1)
         AccentProfile (Block 3)       — phoneme_confusion_map for discounting
         TranscriptionResult (Block 2) — transcript as optional reference text

Output : PronunciationReport dataclass containing:
           - raw_scores      : Azure SDK scores (accuracy, fluency, prosody, completeness)
           - word_scores     : per-word accuracy + error classification
           - phoneme_scores  : per-phoneme accuracy + error type
           - adjusted_scores : accent-discounted scores (Block 3 phoneme_confusion_map applied)
           - error_analysis  : categorized error patterns with L1 attribution
           - intelligibility : estimated listener comprehension impact

This block is the bridge between the open-source pipeline (Blocks 1-4)
and Azure Speech cognitive services.

Key design: TWO scoring passes
  Pass 1 — Raw Azure scores     (what Azure measures)
  Pass 2 — Accent-adjusted scores (discounting L1-expected substitutions)

The delta between Pass 1 and Pass 2 is itself a signal:
  Large delta → strong accent but not truly mispronounced (competent speaker)
  Small delta → errors are genuine, not accent-expected (needs remediation)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import azure.cognitiveservices.speech as speechsdk


# ─── Error type taxonomy ──────────────────────────────────────────────────────

class ErrorType:
    NONE             = "None"
    MISPRONUNCIATION = "Mispronunciation"
    OMISSION         = "Omission"
    INSERTION        = "Insertion"
    UNEXPECTED_BREAK = "UnexpectedBreak"
    MISSING_BREAK    = "MissingBreak"
    MONOTONE         = "Monotone"


# ─── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class PhonemeScore:
    phoneme: str                    # Arpabet symbol
    accuracy_score: float           # 0–100 (Azure raw)
    adjusted_score: float           # 0–100 (after accent discounting)
    is_accent_expected: bool        # True = L1-predicted substitution → discounted
    duration_ms: float
    offset_ms: float

@dataclass
class WordScore:
    word: str
    accuracy_score: float           # 0–100 raw
    adjusted_score: float           # 0–100 accent-discounted
    error_type: str                 # ErrorType constant
    is_accent_expected_error: bool  # True = error predicted by L1 confusion map
    phonemes: list[PhonemeScore] = field(default_factory=list)
    syllable_count: int = 1

    @property
    def is_mispronounced(self) -> bool:
        return self.error_type == ErrorType.MISPRONUNCIATION

    @property
    def is_genuine_error(self) -> bool:
        """True mispronunciation — not explained by L1 accent"""
        return self.is_mispronounced and not self.is_accent_expected_error

@dataclass
class AzureRawScores:
    """Direct output from Azure Pronunciation Assessment API"""
    accuracy_score: float
    fluency_score: float
    completeness_score: float
    prosody_score: Optional[float]
    pronunciation_score: float      # Azure composite

@dataclass
class AdjustedScores:
    """
    Scores after applying accent-discounting logic.
    These are the psychometrically valid scores for assessment purposes.
    """
    accuracy_score: float
    fluency_score: float            # unchanged (fluency is not accent-dependent)
    pronunciation_score: float      # recomputed composite

    # Deltas — key for Block 6 narrative
    accuracy_delta: float           # adjusted - raw (positive = accent was penalized unfairly)
    pronunciation_delta: float

@dataclass
class ErrorAnalysis:
    """
    Categorized error breakdown — feeds directly into coaching narrative.
    """
    # Counts
    total_words: int
    correct_words: int
    mispronounced_words: int
    omitted_words: int
    inserted_words: int

    # Rates
    raw_mispronunciation_rate: float        # mispronounced / total
    adjusted_mispronunciation_rate: float   # genuine errors only / total
    accent_attribution_rate: float          # how much error is accent vs genuine

    # Phoneme patterns
    problematic_phonemes: list[dict]        # [{phoneme, error_count, avg_score, l1_attributed}]
    worst_words: list[dict]                 # [{word, score, error_type, accent_expected}]

    # L1 interference summary
    l1_interference_score: float            # 0–100, how much L1 affects pronunciation
    fossilized_errors: list[str]            # phonemes with consistent low scores

@dataclass
class IntelligibilityEstimate:
    """
    Estimated listener comprehension impact.
    Derived from error patterns + phoneme criticality weighting.
    """
    score: float                    # 0–100
    impact_level: str               # "minimal" | "moderate" | "significant" | "severe"
    high_impact_errors: list[str]   # errors most likely to cause misunderstanding

@dataclass
class PronunciationReport:
    """
    Output contract of Block 5.
    Consumed by Block 6 (Synthesis) for CEFR banding and coaching narrative.
    """
    audio_path: str
    transcript: str
    english_variety: str
    l1_hypothesis: Optional[str]

    raw_scores: AzureRawScores
    adjusted_scores: AdjustedScores
    word_scores: list[WordScore]
    error_analysis: ErrorAnalysis
    intelligibility: IntelligibilityEstimate

    processing_time_ms: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def summary(self) -> dict:
        """Compact summary for Block 6 prompt construction"""
        return {
            "raw_pronunciation_score": self.raw_scores.pronunciation_score,
            "adjusted_pronunciation_score": self.adjusted_scores.pronunciation_score,
            "fluency_score": self.raw_scores.fluency_score,
            "prosody_score": self.raw_scores.prosody_score,
            "raw_mispronunciation_rate": self.error_analysis.raw_mispronunciation_rate,
            "adjusted_mispronunciation_rate": self.error_analysis.adjusted_mispronunciation_rate,
            "accent_attribution_rate": self.error_analysis.accent_attribution_rate,
            "intelligibility_score": self.intelligibility.score,
            "intelligibility_impact": self.intelligibility.impact_level,
            "worst_words": self.error_analysis.worst_words[:5],
            "fossilized_errors": self.error_analysis.fossilized_errors,
            "l1_interference_score": self.error_analysis.l1_interference_score,
        }


# ─── Phoneme criticality weights ─────────────────────────────────────────────
# Phonemes that cause most misunderstanding when mispronounced.
# Source: intelligibility research (Ziegler et al., Field 2019)
# Higher weight = more impact on listener comprehension

PHONEME_CRITICALITY = {
    # Consonants with high functional load (many minimal pairs)
    "TH": 0.9,   # think/sink — frequent L2 error, high confusion risk
    "V":  0.8,   # vine/wine, very/berry
    "W":  0.7,   # wine/vine
    "L":  0.7,   # light/right (Mandarin/Japanese)
    "R":  0.7,   # right/light
    "P":  0.8,   # pin/bin (Arabic)
    "B":  0.8,   # bin/pin
    "SH": 0.6,   # ship/sip
    "Z":  0.6,   # zero/sero
    "NG": 0.5,   # singing/sinning
    # Vowels — high functional load
    "IH": 0.7,   # ship/sheep
    "IY": 0.7,   # sheep/ship
    "AE": 0.6,   # bad/bed
    "EH": 0.6,   # bed/bad
    "UH": 0.6,   # foot/food
    "UW": 0.6,   # food/foot
    # Default for other phonemes
    "_default": 0.4,
}


# ─── Core Pronunciation Scorer ────────────────────────────────────────────────

class PronunciationScorer:

    def __init__(
        self,
        speech_key: Optional[str] = None,
        speech_region: Optional[str] = None,
        language: str = "en-US",
    ):
        self.speech_key = speech_key or os.environ["AZURE_SPEECH_KEY"]
        self.speech_region = speech_region or os.environ.get(
            "AZURE_SPEECH_REGION", "francecentral"
        )
        self.language = language

    def score(
        self,
        wav_path: str,
        accent_profile=None,        # AccentProfile from Block 3
        reference_text: str = "",   # optional script — enables miscue detection
    ) -> PronunciationReport:

        start_time = time.time()
        wav_path = str(Path(wav_path).resolve())

        # ── Step 1: Run Azure Pronunciation Assessment ───────────────────────
        print("[Block5] Running Azure Pronunciation Assessment...")
        azure_result = self._run_azure_assessment(wav_path, reference_text)

        # ── Step 2: Parse raw scores and word/phoneme detail ────────────────
        transcript, raw_scores, word_scores = self._parse_azure_result(azure_result)

        # ── Step 3: Apply accent discounting ────────────────────────────────
        phoneme_confusion = {}
        l1_hypothesis = None
        english_variety = "American"

        if accent_profile is not None:
            phoneme_confusion = accent_profile.phoneme_confusion_map or {}
            l1_hypothesis = accent_profile.l1_hypothesis
            english_variety = accent_profile.english_variety

        word_scores = self._apply_accent_discounting(word_scores, phoneme_confusion)

        # ── Step 4: Compute adjusted scores ─────────────────────────────────
        adjusted_scores = self._compute_adjusted_scores(word_scores, raw_scores)

        # ── Step 5: Error analysis ───────────────────────────────────────────
        error_analysis = self._analyze_errors(word_scores, l1_hypothesis)

        # ── Step 6: Intelligibility estimate ────────────────────────────────
        intelligibility = self._estimate_intelligibility(word_scores, error_analysis)

        processing_time_ms = (time.time() - start_time) * 1000

        return PronunciationReport(
            audio_path=wav_path,
            transcript=transcript,
            english_variety=english_variety,
            l1_hypothesis=l1_hypothesis,
            raw_scores=raw_scores,
            adjusted_scores=adjusted_scores,
            word_scores=word_scores,
            error_analysis=error_analysis,
            intelligibility=intelligibility,
            processing_time_ms=round(processing_time_ms, 1),
        )

    # ─── Azure Assessment ─────────────────────────────────────────────────────

    def _run_azure_assessment(self, wav_path: str, reference_text: str) -> dict:
        """
        Run Azure Speech Pronunciation Assessment SDK.
        Returns raw JSON result dict.
        """
        speech_config = speechsdk.SpeechConfig(
            subscription=self.speech_key,
            region=self.speech_region,
        )
        speech_config.speech_recognition_language = self.language

        # Pronunciation Assessment config
        # Unscripted mode (no reference text) = free speech assessment
        # Scripted mode (with reference text) = miscue detection enabled
        pron_config = speechsdk.PronunciationAssessmentConfig(
            reference_text=reference_text,
            grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
            granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
            enable_miscue=bool(reference_text),
        )
        pron_config.enable_prosody_assessment()

        audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config, audio_config)
        pron_config.apply_to(recognizer)

        # Collect all utterance results (continuous recognition)
        results = []
        done = False

        def recognized_cb(evt):
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                results.append(evt.result)

        def stop_cb(evt):
            nonlocal done
            done = True

        recognizer.recognized.connect(recognized_cb)
        recognizer.session_stopped.connect(stop_cb)
        recognizer.canceled.connect(stop_cb)

        recognizer.start_continuous_recognition()
        while not done:
            time.sleep(0.1)
        recognizer.stop_continuous_recognition()

        return results

    @staticmethod
    def _azure_error_type_to_contract(raw: object) -> str:
        """Map Azure Speech SDK word error_type strings to ErrorType constants."""
        if raw is None or raw == "None":
            return ErrorType.NONE
        if raw == "Mispronunciation":
            return ErrorType.MISPRONUNCIATION
        if raw == "Omission":
            return ErrorType.OMISSION
        if raw == "Insertion":
            return ErrorType.INSERTION
        if raw == "UnexpectedBreak":
            return ErrorType.UNEXPECTED_BREAK
        if raw == "MissingBreak":
            return ErrorType.MISSING_BREAK
        if raw == "Monotone":
            return ErrorType.MONOTONE
        return str(raw) if raw else ErrorType.NONE

    @staticmethod
    def _word_time_bounds_ms(word_result: object) -> tuple[float, float]:
        """Word start/end in ms from syllable timing (SDK exposes ticks: 100 ns units)."""
        syls = getattr(word_result, "_syllables", None) or []
        if not syls:
            return 0.0, 0.0
        start_tick = syls[0].offset
        total_dur = sum(s.duration for s in syls)
        return start_tick / 10000.0, (start_tick + total_dur) / 10000.0

    # ─── Parsing ──────────────────────────────────────────────────────────────

    def _parse_azure_result(
        self, results: list
    ) -> tuple[str, AzureRawScores, list[WordScore]]:
        """
        Parse Azure SDK results into our data contracts.
        Azure returns one result per utterance — we aggregate across all.
        """
        transcript_parts = []
        all_words: list[WordScore] = []

        # Aggregate scores across utterances (weighted by word count)
        accuracy_scores = []
        fluency_scores = []
        completeness_scores = []
        prosody_scores = []
        pron_scores = []

        for result in results:
            # Python SDK uses constructor, not fromResult (removed / never existed in Python).
            try:
                pron_result = speechsdk.PronunciationAssessmentResult(result)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue

            try:
                transcript_parts.append(result.text)
                accuracy_scores.append(pron_result.accuracy_score)
                fluency_scores.append(pron_result.fluency_score)
                completeness_scores.append(pron_result.completeness_score)
                if pron_result.prosody_score is not None:
                    prosody_scores.append(pron_result.prosody_score)
                pron_scores.append(pron_result.pronunciation_score)
            except AttributeError:
                continue

            if not hasattr(pron_result, "_words"):
                continue

            for w in pron_result.words:
                word_start_ms, word_end_ms = self._word_time_bounds_ms(w)
                phoneme_objs = getattr(w, "_phonemes", None) or []
                n_ph = max(len(phoneme_objs), 1)
                slot_ms = (word_end_ms - word_start_ms) / n_ph if word_end_ms > word_start_ms else 0.0

                phoneme_scores: list[PhonemeScore] = []
                for i, ph in enumerate(phoneme_objs):
                    off_ms = word_start_ms + i * slot_ms
                    phoneme_scores.append(
                        PhonemeScore(
                            phoneme=str(getattr(ph, "phoneme", "") or "").upper(),
                            accuracy_score=float(getattr(ph, "accuracy_score", 0) or 0),
                            adjusted_score=float(getattr(ph, "accuracy_score", 0) or 0),
                            is_accent_expected=False,
                            duration_ms=round(slot_ms, 2),
                            offset_ms=round(off_ms, 2),
                        )
                    )

                err_raw = getattr(w, "_error_type", None)
                syls = getattr(w, "_syllables", None) or []
                syllable_count = len(syls) if syls else max(1, len(phoneme_scores) // 3)
                word = WordScore(
                    word=str(getattr(w, "word", "") or ""),
                    accuracy_score=float(getattr(w, "accuracy_score", 0) or 0),
                    adjusted_score=float(getattr(w, "accuracy_score", 0) or 0),
                    error_type=self._azure_error_type_to_contract(err_raw),
                    is_accent_expected_error=False,
                    phonemes=phoneme_scores,
                    syllable_count=max(1, syllable_count),
                )
                all_words.append(word)

        def safe_mean(lst):
            return round(sum(lst) / len(lst), 2) if lst else 0.0

        raw_scores = AzureRawScores(
            accuracy_score=safe_mean(accuracy_scores),
            fluency_score=safe_mean(fluency_scores),
            completeness_score=safe_mean(completeness_scores),
            prosody_score=safe_mean(prosody_scores) if prosody_scores else None,
            pronunciation_score=safe_mean(pron_scores),
        )

        return " ".join(transcript_parts), raw_scores, all_words

    # ─── Accent Discounting ───────────────────────────────────────────────────

    def _apply_accent_discounting(
        self,
        word_scores: list[WordScore],
        phoneme_confusion: dict,
    ) -> list[WordScore]:
        """
        Core accent-discounting logic.

        For each mispronounced phoneme:
          1. Check if the target phoneme is in the L1 confusion map
          2. If so, mark as accent-expected and boost score toward neutral (70)
          3. Recompute word adjusted_score from phoneme adjusted_scores

        The boost logic: we don't give full credit, but we reduce the penalty.
        An accent-expected /TH/ → /S/ substitution gets adjusted to 70/100
        (intelligible with accent) rather than its raw score (often 10–30).
        """
        if not phoneme_confusion:
            return word_scores

        ACCENT_DISCOUNT_FLOOR = 70.0    # minimum score for accent-expected errors

        for word in word_scores:
            if not word.is_mispronounced:
                continue

            phoneme_adjusted_scores = []
            word_has_accent_expected = False

            for ph in word.phonemes:
                arpabet = ph.phoneme.upper()

                # Check if this phoneme is in the L1 confusion map
                if arpabet in phoneme_confusion:
                    expected_subs = phoneme_confusion[arpabet]
                    if isinstance(expected_subs, list) and len(expected_subs) > 0:
                        ph.is_accent_expected = True
                        # Boost score: take max of raw score and floor
                        ph.adjusted_score = max(ph.accuracy_score, ACCENT_DISCOUNT_FLOOR)
                        word_has_accent_expected = True
                    else:
                        ph.adjusted_score = ph.accuracy_score
                else:
                    ph.adjusted_score = ph.accuracy_score

                phoneme_adjusted_scores.append(ph.adjusted_score)

            # Recompute word adjusted score from phoneme adjusted scores
            if phoneme_adjusted_scores:
                word.adjusted_score = round(
                    sum(phoneme_adjusted_scores) / len(phoneme_adjusted_scores), 2
                )
            word.is_accent_expected_error = word_has_accent_expected

        return word_scores

    # ─── Score Computation ────────────────────────────────────────────────────

    def _compute_adjusted_scores(
        self,
        word_scores: list[WordScore],
        raw_scores: AzureRawScores,
    ) -> AdjustedScores:
        """
        Recompute accuracy and pronunciation scores using adjusted word scores.
        Fluency score is unchanged — fluency is not accent-dependent.
        """
        if not word_scores:
            return AdjustedScores(
                accuracy_score=raw_scores.accuracy_score,
                fluency_score=raw_scores.fluency_score,
                pronunciation_score=raw_scores.pronunciation_score,
                accuracy_delta=0.0,
                pronunciation_delta=0.0,
            )

        adjusted_accuracy = round(
            sum(w.adjusted_score for w in word_scores) / len(word_scores), 2
        )

        # Azure pronunciation score formula (approximate):
        # pron_score = 0.4 * accuracy + 0.2 * fluency + 0.2 * completeness + 0.2 * prosody
        prosody = raw_scores.prosody_score or raw_scores.fluency_score
        adjusted_pron = round(
            0.4 * adjusted_accuracy
            + 0.2 * raw_scores.fluency_score
            + 0.2 * raw_scores.completeness_score
            + 0.2 * prosody,
            2
        )

        return AdjustedScores(
            accuracy_score=adjusted_accuracy,
            fluency_score=raw_scores.fluency_score,
            pronunciation_score=adjusted_pron,
            accuracy_delta=round(adjusted_accuracy - raw_scores.accuracy_score, 2),
            pronunciation_delta=round(adjusted_pron - raw_scores.pronunciation_score, 2),
        )

    # ─── Error Analysis ───────────────────────────────────────────────────────

    def _analyze_errors(
        self,
        word_scores: list[WordScore],
        l1_hypothesis: Optional[str],
    ) -> ErrorAnalysis:

        total = len(word_scores)
        if total == 0:
            return ErrorAnalysis(
                total_words=0, correct_words=0, mispronounced_words=0,
                omitted_words=0, inserted_words=0,
                raw_mispronunciation_rate=0, adjusted_mispronunciation_rate=0,
                accent_attribution_rate=0, problematic_phonemes=[],
                worst_words=[], l1_interference_score=0, fossilized_errors=[],
            )

        correct = sum(1 for w in word_scores if w.error_type == ErrorType.NONE)
        mispronounced = sum(1 for w in word_scores if w.is_mispronounced)
        omitted = sum(1 for w in word_scores if w.error_type == ErrorType.OMISSION)
        inserted = sum(1 for w in word_scores if w.error_type == ErrorType.INSERTION)
        genuine_errors = sum(1 for w in word_scores if w.is_genuine_error)
        accent_errors = mispronounced - genuine_errors

        raw_rate = mispronounced / total
        adjusted_rate = genuine_errors / total
        accent_attribution = (accent_errors / mispronounced) if mispronounced > 0 else 0.0

        # Phoneme-level analysis
        phoneme_stats: dict[str, dict] = {}
        for word in word_scores:
            for ph in word.phonemes:
                if ph.accuracy_score < 70:  # below threshold
                    p = ph.phoneme.upper()
                    if p not in phoneme_stats:
                        phoneme_stats[p] = {
                            "phoneme": p,
                            "error_count": 0,
                            "total_score": 0,
                            "l1_attributed": ph.is_accent_expected,
                        }
                    phoneme_stats[p]["error_count"] += 1
                    phoneme_stats[p]["total_score"] += ph.accuracy_score

        problematic = []
        for p, stats in phoneme_stats.items():
            avg = stats["total_score"] / stats["error_count"]
            problematic.append({
                "phoneme": p,
                "error_count": stats["error_count"],
                "avg_score": round(avg, 1),
                "l1_attributed": stats["l1_attributed"],
            })
        problematic.sort(key=lambda x: x["avg_score"])

        # Worst words (genuine errors, lowest adjusted score)
        worst = sorted(
            [w for w in word_scores if w.is_mispronounced],
            key=lambda w: w.adjusted_score
        )[:10]
        worst_dicts = [
            {
                "word": w.word,
                "raw_score": w.accuracy_score,
                "adjusted_score": w.adjusted_score,
                "error_type": w.error_type,
                "accent_expected": w.is_accent_expected_error,
            }
            for w in worst
        ]

        # Fossilized errors: phonemes consistently below 50 across multiple words
        fossilized = [
            p["phoneme"] for p in problematic
            if p["error_count"] >= 3 and p["avg_score"] < 50 and not p["l1_attributed"]
        ]

        # L1 interference score: 0–100
        # High = most errors explained by L1 (speaker is intelligible despite accent)
        l1_interference = round(accent_attribution * 100, 1)

        return ErrorAnalysis(
            total_words=total,
            correct_words=correct,
            mispronounced_words=mispronounced,
            omitted_words=omitted,
            inserted_words=inserted,
            raw_mispronunciation_rate=round(raw_rate, 4),
            adjusted_mispronunciation_rate=round(adjusted_rate, 4),
            accent_attribution_rate=round(accent_attribution, 4),
            problematic_phonemes=problematic[:10],
            worst_words=worst_dicts,
            l1_interference_score=l1_interference,
            fossilized_errors=fossilized,
        )

    # ─── Intelligibility ──────────────────────────────────────────────────────

    def _estimate_intelligibility(
        self,
        word_scores: list[WordScore],
        error_analysis: ErrorAnalysis,
    ) -> IntelligibilityEstimate:
        """
        Estimate comprehension impact using phoneme criticality weighting.
        An error on /TH/ (high criticality) matters more than on a schwa.
        """
        if not word_scores:
            return IntelligibilityEstimate(
                score=0.0, impact_level="severe", high_impact_errors=[]
            )

        # Start from adjusted pronunciation score as baseline
        base = 100.0
        high_impact_errors = []

        for word in word_scores:
            if not word.is_genuine_error:
                continue

            for ph in word.phonemes:
                if ph.adjusted_score < 60 and not ph.is_accent_expected:
                    criticality = PHONEME_CRITICALITY.get(
                        ph.phoneme.upper(),
                        PHONEME_CRITICALITY["_default"]
                    )
                    # Penalty = (1 - score/100) * criticality * 10
                    penalty = (1 - ph.adjusted_score / 100) * criticality * 10
                    base -= penalty

                    if criticality >= 0.7 and ph.phoneme not in high_impact_errors:
                        high_impact_errors.append(ph.phoneme)

        score = round(max(0.0, min(100.0, base)), 1)

        if score >= 85:
            impact_level = "minimal"
        elif score >= 70:
            impact_level = "moderate"
        elif score >= 50:
            impact_level = "significant"
        else:
            impact_level = "severe"

        return IntelligibilityEstimate(
            score=score,
            impact_level=impact_level,
            high_impact_errors=high_impact_errors[:5],
        )


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pronunciation_scorer.py <wav_file> [l1_language]")
        print("  l1_language: French | Arabic | Mandarin | Spanish | German (optional)")
        print("\nRequired env vars:")
        print("  AZURE_SPEECH_KEY    — your Azure Speech resource key")
        print("  AZURE_SPEECH_REGION — e.g. francecentral")
        sys.exit(1)

    wav_file = sys.argv[1]
    l1_language = sys.argv[2] if len(sys.argv) > 2 else None

    # Build a minimal AccentProfile stub for CLI testing
    # In the full pipeline this comes from Block 3
    class MinimalAccentProfile:
        def __init__(self, l1):
            from block3_accent.accent_identifier import L1_PHONEME_CONFUSION
            self.l1_hypothesis = l1
            self.english_variety = "American"
            self.phoneme_confusion_map = L1_PHONEME_CONFUSION.get(l1, {}) if l1 else {}

    accent_profile = MinimalAccentProfile(l1_language) if l1_language else None

    scorer = PronunciationScorer()

    try:
        report = scorer.score(wav_file, accent_profile=accent_profile)

        print("\n✅ Pronunciation Assessment complete")
        print(f"\n── Raw Scores (Azure) ─────────────────────────────")
        print(f"   Pronunciation  : {report.raw_scores.pronunciation_score}")
        print(f"   Accuracy       : {report.raw_scores.accuracy_score}")
        print(f"   Fluency        : {report.raw_scores.fluency_score}")
        print(f"   Prosody        : {report.raw_scores.prosody_score}")
        print(f"   Completeness   : {report.raw_scores.completeness_score}")

        if l1_language:
            print(f"\n── Adjusted Scores (accent-discounted for {l1_language} L1) ──")
            print(f"   Pronunciation  : {report.adjusted_scores.pronunciation_score} "
                  f"(Δ {report.adjusted_scores.pronunciation_delta:+.1f})")
            print(f"   Accuracy       : {report.adjusted_scores.accuracy_score} "
                  f"(Δ {report.adjusted_scores.accuracy_delta:+.1f})")

        print(f"\n── Error Analysis ─────────────────────────────────")
        ea = report.error_analysis
        print(f"   Total words          : {ea.total_words}")
        print(f"   Mispronounced (raw)  : {ea.mispronounced_words} "
              f"({ea.raw_mispronunciation_rate:.0%})")
        print(f"   Genuine errors       : "
              f"{int(ea.adjusted_mispronunciation_rate * ea.total_words)} "
              f"({ea.adjusted_mispronunciation_rate:.0%})")
        print(f"   Accent-attributed    : {ea.accent_attribution_rate:.0%} of errors")
        print(f"   L1 interference score: {ea.l1_interference_score}")

        if ea.worst_words:
            print(f"\n── Worst Words ────────────────────────────────────")
            for w in ea.worst_words[:5]:
                flag = " ← accent" if w["accent_expected"] else " ← genuine"
                print(f"   {w['word']:20s} {w['adjusted_score']:5.1f}/100{flag}")

        if ea.fossilized_errors:
            print(f"\n── Fossilized Errors ──────────────────────────────")
            print(f"   Phonemes: {', '.join(ea.fossilized_errors)}")

        print(f"\n── Intelligibility ────────────────────────────────")
        print(f"   Score   : {report.intelligibility.score}")
        print(f"   Impact  : {report.intelligibility.impact_level}")
        if report.intelligibility.high_impact_errors:
            print(f"   High impact phonemes: {report.intelligibility.high_impact_errors}")

        print(f"\n   Processing time: {report.processing_time_ms:.0f}ms")

        out_path = Path(wav_file).stem + "_pronunciation.json"
        Path(out_path).write_text(report.to_json())
        print(f"   Full output → {out_path}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise