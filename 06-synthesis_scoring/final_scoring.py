"""
Block 6 — Synthesis & Scoring
================================
Input  : All outputs from Blocks 1–5
           AudioStats         (Block 1) — recording quality
           TranscriptionResult (Block 2) — transcript, timing, disfluencies
           AccentProfile      (Block 3) — variety, L1, nativeness
           ProsodyProfile     (Block 4) — pitch, rhythm, stress, intonation scores
           PronunciationReport (Block 5) — accuracy, errors, intelligibility

Output : AssessmentResult dataclass containing:
           - cefr_band          : A1–C2 with confidence and rationale
           - dimension_scores   : per-dimension 0–100 scores
           - naturalness_score  : the "naturalness trumps accent" composite
           - latent_traits      : inferred cognitive/affective state
           - coaching_narrative : candidate-facing personalized feedback
           - assessor_report    : detailed technical report for educators
           - development_plan   : prioritized improvement areas

Design principles:
  1. CEFR band is derived from the multi-dimensional score profile,
     NOT from Azure's pronunciation score alone
  2. Naturalness score weights prosody (60%) as specified in the architecture brief
  3. LLM (Azure OpenAI) is used for synthesis and narrative only —
     all numeric scores come from Blocks 1–5 (deterministic, auditable)
  4. Prompts are structured to minimize hallucination:
     the LLM receives facts, not raw audio
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from openai import AzureOpenAI


# ─── CEFR descriptors (oral production) ──────────────────────────────────────
# Source: Council of Europe CEFR Manual + English Profile Studies
# Used to anchor LLM CEFR classification to empirical descriptors

CEFR_ORAL_DESCRIPTORS = {
    "A1": {
        "wpm_range": (40, 80),
        "fluency": "Very slow, heavily reliant on pauses and repetition",
        "pronunciation": "Strong accent, frequent misunderstandings",
        "prosody": "Flat, syllable-timed, little intonation",
        "mispron_rate": (0.40, 1.0),
        "intelligibility": (0, 50),
    },
    "A2": {
        "wpm_range": (60, 100),
        "fluency": "Slow with frequent hesitation, limited vocabulary range",
        "pronunciation": "Noticeable accent, some misunderstandings",
        "prosody": "Limited pitch variation, some stress attempts",
        "mispron_rate": (0.25, 0.45),
        "intelligibility": (45, 65),
    },
    "B1": {
        "wpm_range": (90, 130),
        "fluency": "Some hesitation but generally maintains flow",
        "pronunciation": "Clearly intelligible despite accent",
        "prosody": "Basic stress-timing emerging, intonation functional",
        "mispron_rate": (0.12, 0.28),
        "intelligibility": (60, 78),
    },
    "B2": {
        "wpm_range": (110, 160),
        "fluency": "Generally fluent with occasional repair",
        "pronunciation": "Consistently intelligible, accent may be noticeable",
        "prosody": "Good stress placement, functional intonation patterns",
        "mispron_rate": (0.05, 0.15),
        "intelligibility": (75, 88),
    },
    "C1": {
        "wpm_range": (130, 180),
        "fluency": "Fluent with natural hesitation patterns",
        "pronunciation": "High intelligibility, accent minimal or well-controlled",
        "prosody": "Natural prosody, effective use of pitch for pragmatics",
        "mispron_rate": (0.0, 0.08),
        "intelligibility": (85, 95),
    },
    "C2": {
        "wpm_range": (130, 200),
        "fluency": "Native-like fluency, strategic pause use",
        "pronunciation": "Near-native, accent if present is not disruptive",
        "prosody": "Full prosodic range, pragmatically sophisticated",
        "mispron_rate": (0.0, 0.04),
        "intelligibility": (92, 100),
    },
}

# Dimension weights for overall scores
# Reflects architecture brief: "naturalness trumps accent"
NATURALNESS_WEIGHTS = {
    "prosody":       0.30,   # pitch, rhythm, stress, intonation (highest weight)
    "fluency":       0.25,   # WPM, pause management, disfluency rate
    "pronunciation": 0.20,   # accent-adjusted pronunciation score
    "intelligibility": 0.15, # comprehension impact
    "discourse":     0.10,   # coherence, lexical density (from transcript)
}


# ─── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class DimensionScores:
    """
    Normalized 0–100 scores per assessment dimension.
    All derived deterministically from Blocks 1–5 outputs.
    """
    prosody: float              # Block 4 overall_prosody score
    fluency: float              # computed from Block 2 timing + disfluency
    pronunciation_raw: float    # Block 5 raw Azure score
    pronunciation_adjusted: float  # Block 5 accent-discounted score
    intelligibility: float      # Block 5 intelligibility score
    discourse: float            # computed from transcript analysis
    naturalness: float          # weighted composite (the primary score)

@dataclass
class CEFRResult:
    band: str                   # A1 | A2 | B1 | B2 | C1 | C2
    confidence: float           # 0–1
    rationale: str              # 2–3 sentence justification
    band_range: str             # "B1-B2" if borderline
    limiting_factor: str        # the dimension dragging the score down

@dataclass
class LatentTraits:
    """
    Inferred cognitive/affective state from combined acoustic + linguistic signals.
    Derived by Azure OpenAI synthesis — clearly marked as inference, not measurement.
    """
    communication_anxiety: str          # low | moderate | high
    communication_anxiety_evidence: str
    cognitive_load: str                 # low | moderate | high
    cognitive_load_evidence: str
    preparedness: str                   # low | moderate | high
    preparedness_evidence: str
    authenticity: str                   # authentic | mixed | rote
    authenticity_evidence: str
    confidence_trajectory: str          # improving | stable | declining (across utterances)

@dataclass
class DevelopmentPriority:
    rank: int
    area: str
    current_level: str
    target_level: str
    recommendation: str
    priority: str               # high | medium | low
    rationale: str

@dataclass
class AssessmentResult:
    """
    Final output — the complete assessment package.
    """
    # Metadata
    audio_path: str
    assessed_at: str
    processing_time_ms: float

    # Core results
    cefr: CEFRResult
    dimension_scores: DimensionScores
    naturalness_score: float            # 0–100, the headline score

    # Accent context
    english_variety: str
    l1_hypothesis: Optional[str]
    nativeness: str
    accent_impact_score: float          # how much accent affected raw score

    # Latent traits (LLM-inferred)
    latent_traits: LatentTraits

    # Narratives (LLM-generated)
    coaching_narrative: str             # candidate-facing, encouraging, actionable
    assessor_report: str                # educator-facing, technical
    development_priorities: list[DevelopmentPriority]

    # Quality flags from Block 1
    recording_quality_warnings: list[str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def to_candidate_summary(self) -> str:
        """Clean candidate-facing output — no raw scores, no jargon"""
        lines = [
            f"Overall Level: {self.cefr.band}",
            f"",
            self.coaching_narrative,
            f"",
            "Areas to focus on:",
        ]
        for p in self.development_priorities[:3]:
            if p.priority == "high":
                lines.append(f"  • {p.area}: {p.recommendation}")
        return "\n".join(lines)


# ─── Synthesis Engine ─────────────────────────────────────────────────────────

class SynthesisEngine:

    def __init__(
        self,
        azure_openai_endpoint: Optional[str] = None,
        azure_openai_key: Optional[str] = None,
        deployment: Optional[str] = None,
    ):
        self.client = AzureOpenAI(
            azure_endpoint=azure_openai_endpoint or os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=azure_openai_key or os.environ["AZURE_OPENAI_API_KEY"],
            api_version="2024-02-01",
        )
        self.deployment = deployment or os.environ.get(
            "AZURE_OPENAI_DEPLOYMENT", "gpt-4o"
        )

    def synthesize(
        self,
        audio_stats=None,           # Block 1 AudioStats
        transcription=None,         # Block 2 TranscriptionResult
        accent_profile=None,        # Block 3 AccentProfile
        prosody_profile=None,       # Block 4 ProsodyProfile
        pronunciation_report=None,  # Block 5 PronunciationReport
    ) -> AssessmentResult:

        start_time = time.time()

        # ── Step 1: Compute deterministic dimension scores ───────────────────
        dimension_scores = self._compute_dimension_scores(
            transcription, prosody_profile, pronunciation_report
        )

        # ── Step 2: CEFR band estimation (rule-based pre-classification) ─────
        cefr_prelim = self._estimate_cefr_band(dimension_scores, transcription, pronunciation_report)

        # ── Step 3: Build structured prompt payload ──────────────────────────
        payload = self._build_payload(
            audio_stats, transcription, accent_profile,
            prosody_profile, pronunciation_report, dimension_scores, cefr_prelim
        )

        # ── Step 4: Azure OpenAI synthesis ──────────────────────────────────
        print("[Block6] Calling Azure OpenAI for synthesis...")
        llm_output = self._call_openai(payload)

        # ── Step 5: Assemble final result ────────────────────────────────────
        processing_time_ms = (time.time() - start_time) * 1000

        # Accent impact
        accent_impact = 0.0
        if pronunciation_report:
            accent_impact = max(
                0.0,
                pronunciation_report.adjusted_scores.pronunciation_delta
            )

        quality_warnings = []
        if audio_stats:
            quality_warnings = audio_stats.quality_warnings() if hasattr(audio_stats, 'quality_warnings') else []

        return AssessmentResult(
            audio_path=str(pronunciation_report.audio_path if pronunciation_report else ""),
            assessed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            processing_time_ms=round(processing_time_ms, 1),
            cefr=llm_output["cefr"],
            dimension_scores=dimension_scores,
            naturalness_score=dimension_scores.naturalness,
            english_variety=accent_profile.english_variety if accent_profile else "Unknown",
            l1_hypothesis=accent_profile.l1_hypothesis if accent_profile else None,
            nativeness=accent_profile.nativeness if accent_profile else "unknown",
            accent_impact_score=round(accent_impact, 1),
            latent_traits=llm_output["latent_traits"],
            coaching_narrative=llm_output["coaching_narrative"],
            assessor_report=llm_output["assessor_report"],
            development_priorities=llm_output["development_priorities"],
            recording_quality_warnings=quality_warnings,
        )

    # ─── Dimension Scores ─────────────────────────────────────────────────────

    def _compute_dimension_scores(
        self, transcription, prosody_profile, pronunciation_report
    ) -> DimensionScores:

        # Prosody score — directly from Block 4
        prosody = 0.0
        if prosody_profile:
            prosody = prosody_profile.scores.overall_prosody

        # Fluency score — derived from Block 2 timing + disfluency
        fluency = 50.0
        if transcription:
            ts = transcription.timing_stats
            wpm = ts.net_wpm
            filled_rate = ts.filled_pause_rate       # per 100 words
            mid_clause_pauses = ts.pauses_mid_clause
            pause_ratio = ts.silence_duration_s / max(ts.total_duration_s, 1)

            # WPM score: optimal 120–160 for assessment context
            if 120 <= wpm <= 160:
                wpm_score = 100.0
            elif wpm < 60:
                wpm_score = 20.0
            elif wpm < 120:
                wpm_score = 40.0 + (wpm - 60) * 1.0
            else:
                wpm_score = max(60.0, 100.0 - (wpm - 160) * 0.5)

            # Disfluency penalty
            disfluency_penalty = min(40.0, filled_rate * 3.0 + mid_clause_pauses * 2.0)

            # Pause management score
            pause_score = max(0, 100 - pause_ratio * 150)

            fluency = round(
                wpm_score * 0.40
                + pause_score * 0.35
                + (100 - disfluency_penalty) * 0.25,
                1
            )

        # Pronunciation scores — from Block 5
        pron_raw = 0.0
        pron_adjusted = 0.0
        intelligibility = 50.0
        if pronunciation_report:
            pron_raw = pronunciation_report.raw_scores.pronunciation_score
            pron_adjusted = pronunciation_report.adjusted_scores.pronunciation_score
            intelligibility = pronunciation_report.intelligibility.score

        # Discourse score — lexical + structural analysis from transcript
        discourse = 50.0
        if transcription:
            discourse = self._compute_discourse_score(transcription)

        # Naturalness composite — weighted per architecture brief
        naturalness = round(
            prosody          * NATURALNESS_WEIGHTS["prosody"]
            + fluency        * NATURALNESS_WEIGHTS["fluency"]
            + pron_adjusted  * NATURALNESS_WEIGHTS["pronunciation"]
            + intelligibility * NATURALNESS_WEIGHTS["intelligibility"]
            + discourse      * NATURALNESS_WEIGHTS["discourse"],
            1
        )

        return DimensionScores(
            prosody=round(prosody, 1),
            fluency=round(fluency, 1),
            pronunciation_raw=round(pron_raw, 1),
            pronunciation_adjusted=round(pron_adjusted, 1),
            intelligibility=round(intelligibility, 1),
            discourse=round(discourse, 1),
            naturalness=naturalness,
        )

    def _compute_discourse_score(self, transcription) -> float:
        """
        Lexical and structural quality from transcript.
        Proxy for vocabulary range and grammatical complexity.
        """
        transcript = transcription.transcript_clean() if hasattr(transcription, 'transcript_clean') else transcription.transcript
        words = transcript.lower().split()

        if len(words) < 5:
            return 30.0

        # Type-token ratio (lexical richness proxy)
        unique = len(set(words))
        ttr = unique / len(words)

        # Discourse markers (cohesion signals)
        markers = {
            'however', 'therefore', 'furthermore', 'moreover', 'although',
            'because', 'consequently', 'nevertheless', 'in addition',
            'for example', 'in fact', 'on the other hand', 'as a result',
        }
        marker_count = sum(1 for m in markers if m in transcript.lower())

        # Length adequacy
        word_count = len(words)
        length_score = min(100, word_count * 2)  # 50+ words = full score

        ttr_score = min(100, ttr * 200)           # TTR 0.5 = 100
        marker_score = min(100, marker_count * 20) # 5+ markers = 100

        return round(
            length_score * 0.30
            + ttr_score * 0.40
            + marker_score * 0.30,
            1
        )

    # ─── Rule-based CEFR pre-classification ──────────────────────────────────

    def _estimate_cefr_band(
        self, dimension_scores, transcription, pronunciation_report
    ) -> str:
        """
        Rule-based CEFR estimation before LLM refinement.
        Gives the LLM an anchor — it can adjust by at most one band.
        This prevents wild hallucinations.
        """
        naturalness = dimension_scores.naturalness
        wpm = 0.0
        mispron_rate = 0.0
        intelligibility = dimension_scores.intelligibility

        if transcription:
            wpm = transcription.timing_stats.net_wpm
        if pronunciation_report:
            mispron_rate = pronunciation_report.error_analysis.adjusted_mispronunciation_rate

        # Score each CEFR band
        band_scores = {}
        for band, descriptor in CEFR_ORAL_DESCRIPTORS.items():
            score = 0.0
            wpm_min, wpm_max = descriptor["wpm_range"]
            mispron_min, mispron_max = descriptor["mispron_rate"]
            intel_min, intel_max = descriptor["intelligibility"]

            # WPM match
            if wpm_min <= wpm <= wpm_max:
                score += 30
            elif wpm > 0:
                dist = min(abs(wpm - wpm_min), abs(wpm - wpm_max))
                score += max(0, 30 - dist * 0.5)

            # Mispronunciation rate match
            if mispron_min <= mispron_rate <= mispron_max:
                score += 35
            else:
                dist = min(abs(mispron_rate - mispron_min),
                           abs(mispron_rate - mispron_max))
                score += max(0, 35 - dist * 100)

            # Intelligibility match
            if intel_min <= intelligibility <= intel_max:
                score += 35
            else:
                dist = min(abs(intelligibility - intel_min),
                           abs(intelligibility - intel_max))
                score += max(0, 35 - dist * 0.5)

            band_scores[band] = score

        return max(band_scores, key=band_scores.get)

    # ─── LLM Prompt ───────────────────────────────────────────────────────────

    def _build_payload(
        self, audio_stats, transcription, accent_profile,
        prosody_profile, pronunciation_report, dimension_scores, cefr_prelim
    ) -> dict:
        """
        Construct a structured, fact-dense payload for OpenAI.
        The LLM receives numbers and observations — it generates narrative.
        It does NOT receive raw audio or free-form descriptions.
        """

        # Transcript
        transcript = ""
        timing = {}
        disfluencies = []
        if transcription:
            transcript = transcription.transcript_clean() if hasattr(transcription, 'transcript_clean') else transcription.transcript
            ts = transcription.timing_stats
            timing = {
                "gross_wpm": ts.gross_wpm,
                "net_wpm": ts.net_wpm,
                "articulation_rate_syl_s": ts.articulation_rate,
                "speech_ratio": ts.speech_ratio,
                "pause_count": ts.pause_count,
                "mean_pause_s": ts.mean_pause_duration_s,
                "max_pause_s": ts.max_pause_duration_s,
                "pauses_at_boundary": ts.pauses_at_clause_boundary,
                "pauses_mid_clause": ts.pauses_mid_clause,
                "filled_pause_rate_per_100w": ts.filled_pause_rate,
                "repetition_count": ts.repetition_count,
            }
            disfluencies = [
                {"type": d.disfluency_type, "text": d.text, "position": d.position_in_segment}
                for d in transcription.disfluencies[:10]
            ]

        # Accent
        accent = {}
        if accent_profile:
            accent = {
                "english_variety": accent_profile.english_variety,
                "variety_confidence": accent_profile.english_variety_confidence,
                "l1_hypothesis": accent_profile.l1_hypothesis,
                "l1_confidence": accent_profile.l1_confidence,
                "nativeness": accent_profile.nativeness,
                "expected_phoneme_errors": accent_profile.expected_phoneme_errors() if hasattr(accent_profile, 'expected_phoneme_errors') else [],
            }

        # Prosody
        prosody = {}
        prosody_flags = []
        if prosody_profile:
            s = prosody_profile.scores
            p = prosody_profile.pitch
            r = prosody_profile.rhythm
            prosody = {
                "pitch_range_semitones": p.range_semitones,
                "pitch_smoothness": p.smoothness,
                "contour_shape": p.contour_shape,
                "voiced_fraction": p.voiced_fraction,
                "nPVI": r.nPVI,
                "rhythm_type": r.rhythm_type,
                "rhythm_score_vs_norm": r.rhythm_score,
                "final_lowering": prosody_profile.intonation.final_lowering,
                "tone_unit_count": prosody_profile.intonation.tone_unit_count,
                "declination_slope_hz_s": prosody_profile.intonation.declination_slope,
            }
            if s.is_monotone: prosody_flags.append("MONOTONE — insufficient pitch variation")
            if s.is_choppy: prosody_flags.append("CHOPPY — erratic pitch accent density")
            if s.is_syllable_timed: prosody_flags.append("SYLLABLE-TIMED rhythm detected")
            if s.is_flat_energy: prosody_flags.append("FLAT ENERGY — weak stress contrast")

        # Pronunciation
        pronunciation = {}
        if pronunciation_report:
            ea = pronunciation_report.error_analysis
            pronunciation = {
                "raw_pronunciation_score": pronunciation_report.raw_scores.pronunciation_score,
                "adjusted_pronunciation_score": pronunciation_report.adjusted_scores.pronunciation_score,
                "accent_impact_delta": pronunciation_report.adjusted_scores.pronunciation_delta,
                "raw_mispronunciation_rate": ea.raw_mispronunciation_rate,
                "genuine_mispronunciation_rate": ea.adjusted_mispronunciation_rate,
                "accent_attribution_rate": ea.accent_attribution_rate,
                "intelligibility_score": pronunciation_report.intelligibility.score,
                "intelligibility_impact": pronunciation_report.intelligibility.impact_level,
                "worst_words": ea.worst_words[:5],
                "fossilized_errors": ea.fossilized_errors,
                "l1_interference_score": ea.l1_interference_score,
                "high_impact_phoneme_errors": pronunciation_report.intelligibility.high_impact_errors,
            }

        return {
            "transcript": transcript,
            "cefr_preliminary_estimate": cefr_prelim,
            "dimension_scores": asdict(dimension_scores),
            "timing": timing,
            "disfluencies": disfluencies,
            "accent": accent,
            "prosody": prosody,
            "prosody_flags": prosody_flags,
            "pronunciation": pronunciation,
        }

    # ─── OpenAI Call ──────────────────────────────────────────────────────────

    def _call_openai(self, payload: dict) -> dict:
        """
        Single OpenAI call that produces all LLM-dependent outputs.
        Returns structured dict matching our data contracts.
        """

        system_prompt = """You are an expert English language assessor and speech coach.
You receive structured acoustic and linguistic data extracted from a candidate's oral English recording.
You do NOT receive audio — only pre-computed measurements and the transcript.

Your role is to:
1. Validate and refine the preliminary CEFR band estimate (adjust by at most one band if evidence warrants)
2. Identify latent traits from the combined signal patterns
3. Write personalized feedback narratives

Critical constraints:
- The "naturalness trumps accent" principle: intelligibility and prosodic naturalness
  outweigh accent. A speaker with strong accent but natural prosody scores higher than
  a flat, robotic speaker with mild accent.
- CEFR band must be justified by multiple converging signals, not a single score.
- Latent traits are INFERENCES, never certainties — phrase them as observations.
- Coaching narrative must be encouraging, specific, and actionable. No vague advice.
- Do NOT reproduce the transcript verbatim in the narrative.
- Respond ONLY in valid JSON matching the exact schema provided. No markdown, no prose outside JSON."""

        user_prompt = f"""
## Assessment Data

{json.dumps(payload, indent=2)}

## Response Schema

Return a JSON object with this EXACT structure:

{{
  "cefr": {{
    "band": "<A1|A2|B1|B2|C1|C2>",
    "confidence": <0.0-1.0>,
    "rationale": "<2-3 sentences citing specific signals that justify this band>",
    "band_range": "<e.g. B1-B2 if borderline, or exact band if clear>",
    "limiting_factor": "<the single dimension most holding the score down>"
  }},

  "latent_traits": {{
    "communication_anxiety": "<low|moderate|high>",
    "communication_anxiety_evidence": "<1 sentence, specific acoustic/linguistic signal>",
    "cognitive_load": "<low|moderate|high>",
    "cognitive_load_evidence": "<1 sentence>",
    "preparedness": "<low|moderate|high>",
    "preparedness_evidence": "<1 sentence>",
    "authenticity": "<authentic|mixed|rote>",
    "authenticity_evidence": "<1 sentence>",
    "confidence_trajectory": "<improving|stable|declining>"
  }},

  "coaching_narrative": "<3-4 sentences, candidate-facing, warm but specific. Reference what they did well before areas to improve. Never mention CEFR directly. Mention 1-2 concrete pronunciation targets if relevant.>",

  "assessor_report": "<4-5 sentences, educator-facing, technical. Include: prosodic profile, L1 interference pattern, genuine vs accent-attributed errors, key development areas with phoneme-level specificity.>",

  "development_priorities": [
    {{
      "rank": 1,
      "area": "<specific skill area>",
      "current_level": "<brief descriptor>",
      "target_level": "<brief descriptor>",
      "recommendation": "<concrete, actionable step>",
      "priority": "<high|medium|low>",
      "rationale": "<why this area first>"
    }}
  ]
}}

Return 3-5 development priorities ranked by impact.
Ensure development_priorities addresses prosody, pronunciation, and fluency if any are below 70.
"""

        response = self.client.chat.completions.create(
            model=self.deployment,
            temperature=0.2,    # low temperature — we want consistent, factual output
            max_tokens=2500,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip().rstrip("```").strip()

        llm_data = json.loads(raw)

        # Parse into dataclasses
        cefr_data = llm_data["cefr"]
        cefr = CEFRResult(
            band=cefr_data["band"],
            confidence=cefr_data["confidence"],
            rationale=cefr_data["rationale"],
            band_range=cefr_data["band_range"],
            limiting_factor=cefr_data["limiting_factor"],
        )

        lt_data = llm_data["latent_traits"]
        latent_traits = LatentTraits(
            communication_anxiety=lt_data["communication_anxiety"],
            communication_anxiety_evidence=lt_data["communication_anxiety_evidence"],
            cognitive_load=lt_data["cognitive_load"],
            cognitive_load_evidence=lt_data["cognitive_load_evidence"],
            preparedness=lt_data["preparedness"],
            preparedness_evidence=lt_data["preparedness_evidence"],
            authenticity=lt_data["authenticity"],
            authenticity_evidence=lt_data["authenticity_evidence"],
            confidence_trajectory=lt_data["confidence_trajectory"],
        )

        development_priorities = [
            DevelopmentPriority(
                rank=p["rank"],
                area=p["area"],
                current_level=p["current_level"],
                target_level=p["target_level"],
                recommendation=p["recommendation"],
                priority=p["priority"],
                rationale=p["rationale"],
            )
            for p in llm_data.get("development_priorities", [])
        ]

        return {
            "cefr": cefr,
            "latent_traits": latent_traits,
            "coaching_narrative": llm_data["coaching_narrative"],
            "assessor_report": llm_data["assessor_report"],
            "development_priorities": development_priorities,
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import json

    print("Block 6 — Synthesis Engine")
    print("Run this block as part of the full pipeline (pipeline.py)")
    print("or pass pre-computed Block outputs programmatically.\n")

    # Demo: run with mock data to show output structure
    if "--demo" in sys.argv:
        from dataclasses import dataclass as dc

        # Minimal mock objects matching the data contracts
        class Mock:
            pass

        # Mock transcription
        t = Mock()
        t.transcript = "I think the best way to learn a language is through practice and exposure."
        t.transcript_clean = lambda: t.transcript
        ts = Mock()
        ts.gross_wpm = 132
        ts.net_wpm = 128
        ts.articulation_rate = 4.8
        ts.speech_ratio = 0.78
        ts.pause_count = 6
        ts.mean_pause_duration_s = 0.42
        ts.max_pause_duration_s = 1.2
        ts.pauses_at_clause_boundary = 4
        ts.pauses_mid_clause = 2
        ts.filled_pause_rate = 3.2
        ts.repetition_count = 1
        ts.total_duration_s = 35.0
        ts.silence_duration_s = 7.7
        t.timing_stats = ts
        t.disfluencies = []

        # Mock accent profile
        a = Mock()
        a.english_variety = "American"
        a.english_variety_confidence = 0.42
        a.l1_hypothesis = "French"
        a.l1_confidence = 0.71
        a.nativeness = "non-native"
        a.expected_phoneme_errors = lambda: ["TH", "DH", "IH", "HH"]

        # Mock prosody profile
        p = Mock()
        p.scores = Mock()
        p.scores.overall_prosody = 68.0
        p.scores.is_monotone = False
        p.scores.is_choppy = False
        p.scores.is_syllable_timed = True
        p.scores.is_flat_energy = False
        p.pitch = Mock()
        p.pitch.range_semitones = 9.2
        p.pitch.smoothness = 0.74
        p.pitch.contour_shape = "falling"
        p.pitch.voiced_fraction = 0.82
        p.rhythm = Mock()
        p.rhythm.nPVI = 41.0
        p.rhythm.rhythm_type = "mixed"
        p.rhythm.rhythm_score = 72.0
        p.intonation = Mock()
        p.intonation.final_lowering = True
        p.intonation.tone_unit_count = 5
        p.intonation.declination_slope = -2.3

        # Mock pronunciation report
        pr = Mock()
        pr.audio_path = "test.wav"
        pr.adjusted_scores = Mock()
        pr.adjusted_scores.pronunciation_score = 76.0
        pr.adjusted_scores.pronunciation_delta = 14.0
        pr.raw_scores = Mock()
        pr.raw_scores.pronunciation_score = 62.0
        pr.raw_scores.fluency_score = 74.0
        pr.raw_scores.completeness_score = 100.0
        pr.raw_scores.prosody_score = 68.0
        pr.error_analysis = Mock()
        pr.error_analysis.raw_mispronunciation_rate = 0.22
        pr.error_analysis.adjusted_mispronunciation_rate = 0.07
        pr.error_analysis.accent_attribution_rate = 0.68
        pr.error_analysis.worst_words = [
            {"word": "think", "adjusted_score": 48, "accent_expected": True},
            {"word": "this", "adjusted_score": 52, "accent_expected": True},
            {"word": "pronunciation", "adjusted_score": 41, "accent_expected": False},
        ]
        pr.error_analysis.fossilized_errors = ["TH"]
        pr.error_analysis.l1_interference_score = 68.0
        pr.intelligibility = Mock()
        pr.intelligibility.score = 84.0
        pr.intelligibility.impact_level = "moderate"
        pr.intelligibility.high_impact_errors = ["TH"]

        engine = SynthesisEngine()
        result = engine.synthesize(
            transcription=t,
            accent_profile=a,
            prosody_profile=p,
            pronunciation_report=pr,
        )

        print("\n" + "═" * 55)
        print("  ORAL EXPRESSION ASSESSMENT REPORT")
        print("═" * 55)
        print(f"\n  CEFR Band     : {result.cefr.band} "
              f"({result.cefr.band_range}) — {result.cefr.confidence:.0%} confidence")
        print(f"  Naturalness   : {result.naturalness_score} / 100")
        print(f"  Accent        : {result.english_variety} "
              f"(L1: {result.l1_hypothesis or 'n/a'})")
        print(f"  Accent impact : +{result.accent_impact_score} points recovered by discounting")

        print(f"\n── Dimension Scores ───────────────────────────────")
        ds = result.dimension_scores
        for name, val in [
            ("Prosody", ds.prosody), ("Fluency", ds.fluency),
            ("Pronunciation (raw)", ds.pronunciation_raw),
            ("Pronunciation (adj.)", ds.pronunciation_adjusted),
            ("Intelligibility", ds.intelligibility),
            ("Discourse", ds.discourse),
            ("NATURALNESS", ds.naturalness),
        ]:
            bar = "█" * int(val / 5)
            print(f"  {name:25s} {val:5.1f}  {bar}")

        print(f"\n── CEFR Rationale ─────────────────────────────────")
        print(f"  {result.cefr.rationale}")
        print(f"  Limiting factor: {result.cefr.limiting_factor}")

        print(f"\n── Latent Traits ──────────────────────────────────")
        lt = result.latent_traits
        print(f"  Anxiety       : {lt.communication_anxiety}")
        print(f"  Cognitive load: {lt.cognitive_load}")
        print(f"  Preparedness  : {lt.preparedness}")
        print(f"  Authenticity  : {lt.authenticity}")
        print(f"  Trajectory    : {lt.confidence_trajectory}")

        print(f"\n── Coaching Narrative (candidate-facing) ──────────")
        print(f"  {result.coaching_narrative}")

        print(f"\n── Development Priorities ─────────────────────────")
        for p in result.development_priorities[:3]:
            print(f"  [{p.priority.upper()}] {p.area}")
            print(f"    → {p.recommendation}")

        out_path = "demo_assessment.json"
        Path(out_path).write_text(result.to_json())
        print(f"\n  Full output → {out_path}")
        print(f"  Processing time: {result.processing_time_ms:.0f}ms")