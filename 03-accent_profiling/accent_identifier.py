"""
Block 3 — Accent Identifier
==============================
Input  : clean WAV path (from Block 1 PreprocessedAudio)
Output : AccentProfile JSON written to /output/<stem>_accent.json

Two-model strategy:
  Model A — SpeechBrain ECAPA-TDNN  → English variety (American/British/Indian/etc.)
  Model B — wav2vec2 pipeline        → L1 hypothesis (French/Arabic/Mandarin/etc.)

Decision gate:
  variety confidence >= 0.65  → native-like, skip Model B
  variety confidence  < 0.40  → non-native, run Model B
  0.40–0.65                   → ambiguous, run both

Output also includes:
  - phoneme_confusion_map  → consumed by Block 5 for accent discounting
  - variety_norms          → consumed by Block 4 for prosody reference
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


# ─── L1 Phoneme Confusion Maps ────────────────────────────────────────────────
# Source: Swan & Smith "Learner English" + published L2 phonology research
# Arpabet notation — matches Azure Speech SDK + CMU dict

L1_PHONEME_CONFUSION = {
    "French": {
        "IH": ["IY"], "IY": ["IH"], "AE": ["EH"], "AH": ["AA"],
        "UH": ["UW"], "ER": ["EH"], "TH": ["S", "Z", "D"],
        "HH": [""], "W": ["V"], "NG": ["N G"],
    },
    "Arabic": {
        "IH": ["IY"], "UH": ["UW"], "AE": ["EH", "AA"], "EH": ["AE"],
        "OW": ["AO"], "P": ["B"], "TH": ["S", "Z", "T", "D"], "V": ["F", "B"],
    },
    "Mandarin": {
        "IH": ["IY"], "UH": ["UW"], "AE": ["EH"], "ER": ["EH"],
        "R": ["L"], "L": ["R"], "TH": ["S", "D", "Z"], "V": ["W"],
        "N": ["NG"],
    },
    "Spanish": {
        "IH": ["IY"], "UH": ["UW"], "AE": ["AA"], "EH": ["EY"], "AH": ["AA"],
        "TH": ["D", "T", "S"], "V": ["B"], "Z": ["S"], "HH": [""], "SH": ["S"],
    },
    "German": {
        "TH": ["Z", "D", "S"], "V": ["W"], "W": ["V"], "Z": ["S"],
        "NG": ["N G G"], "AE": ["EH"], "IH": ["IY"],
    },
    "Portuguese": {
        "TH": ["D", "T"], "IH": ["IY"], "HH": [""], "AH": ["AA"], "EY": ["EH"],
    },
    "Russian": {
        "TH": ["D", "Z", "S"], "W": ["V"], "AE": ["EH"], "IH": ["IY"],
        "NG": ["N G"], "HH": ["KH"],
    },
    "Hindi": {
        "TH": ["T", "D"], "AE": ["EH"], "V": ["W", "V"], "W": ["V", "W"], "Z": ["J"],
    },
    "Japanese": {
        "L": ["R"], "R": ["L", "R"], "V": ["B"], "TH": ["S", "Z", "D"],
        "AE": ["EH", "AA"], "IH": ["IY"], "UH": ["UW"],
    },
}

ENGLISH_VARIETY_NORMS = {
    "American":     {"rhotic": True,  "rhythm_type": "stress-timed", "reference_wpm_range": (120, 180)},
    "British":      {"rhotic": False, "rhythm_type": "stress-timed", "reference_wpm_range": (110, 170)},
    "Australian":   {"rhotic": False, "rhythm_type": "stress-timed", "reference_wpm_range": (110, 170)},
    "Indian":       {"rhotic": True,  "rhythm_type": "syllable-timed", "reference_wpm_range": (100, 160)},
    "Irish":        {"rhotic": True,  "rhythm_type": "stress-timed", "reference_wpm_range": (110, 170)},
    "Scottish":     {"rhotic": True,  "rhythm_type": "stress-timed", "reference_wpm_range": (110, 170)},
    "South African":{"rhotic": False, "rhythm_type": "stress-timed", "reference_wpm_range": (110, 170)},
    "Canadian":     {"rhotic": True,  "rhythm_type": "stress-timed", "reference_wpm_range": (120, 180)},
}

NATIVE_CONFIDENCE_THRESHOLD    = 0.65
NONNATIVE_CONFIDENCE_THRESHOLD = 0.40

SPEECHBRAIN_MODEL = "Jzuluaga/accent-id-commonaccent_ecapa"
WAV2VEC_L1_MODEL  = "facebook/wav2vec2-base"   # placeholder — swap for fine-tuned L1 model


@dataclass
class AccentProfile:
    english_variety: str
    english_variety_confidence: float
    variety_scores: dict
    l1_hypothesis: Optional[str]
    l1_confidence: Optional[float]
    l1_scores: dict
    nativeness: str
    phoneme_confusion_map: dict
    variety_norms: dict
    model_used: str
    ambiguous: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def expected_phoneme_errors(self) -> list:
        return [
            p for p, subs in self.phoneme_confusion_map.items()
            if isinstance(subs, list) and len(subs) > 0
        ]


class AccentIdentifier:

    def __init__(self, device: str = "auto"):
        try:
            import torch
            self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu"
        except ImportError:
            self.device = "cpu"
        self._variety_classifier = None
        self._l1_classifier      = None

    def _load_variety_classifier(self):
        if self._variety_classifier is not None:
            return
        from speechbrain.inference.classifiers import EncoderClassifier
        print("[Block3] Loading SpeechBrain ECAPA variety classifier...", flush=True)
        self._variety_classifier = EncoderClassifier.from_hparams(
            source=SPEECHBRAIN_MODEL,
            savedir=os.environ.get("MODEL_CACHE_DIR", "/tmp/models/accent-id"),
            run_opts={"device": self.device},
        )

    def _load_l1_classifier(self):
        if self._l1_classifier is not None:
            return
        from transformers import pipeline
        print("[Block3] Loading L1 classifier (wav2vec2)...", flush=True)
        self._l1_classifier = pipeline(
            "audio-classification",
            model=WAV2VEC_L1_MODEL,
            device=0 if self.device == "cuda" else -1,
        )

    def identify(self, wav_path: str) -> AccentProfile:
        self._load_variety_classifier()
        variety_scores = self._classify_variety(wav_path)
        top_variety    = max(variety_scores, key=variety_scores.get)
        top_score      = variety_scores[top_variety]

        l1_hypothesis, l1_confidence, l1_scores = None, None, {}
        model_used = "variety_only"
        ambiguous  = False

        if top_score >= NATIVE_CONFIDENCE_THRESHOLD:
            nativeness = "native-like"
        elif top_score < NONNATIVE_CONFIDENCE_THRESHOLD:
            self._load_l1_classifier()
            l1_hypothesis, l1_confidence, l1_scores = self._classify_l1(wav_path)
            nativeness = "non-native"
            model_used = "variety_and_l1"
        else:
            self._load_l1_classifier()
            l1_hypothesis, l1_confidence, l1_scores = self._classify_l1(wav_path)
            nativeness = "near-native"
            model_used = "variety_and_l1"
            ambiguous  = True

        phoneme_confusion = {}
        if l1_hypothesis and l1_hypothesis in L1_PHONEME_CONFUSION:
            phoneme_confusion = L1_PHONEME_CONFUSION[l1_hypothesis]
        elif top_variety == "Indian":
            phoneme_confusion = L1_PHONEME_CONFUSION.get("Hindi", {})

        variety_norms = ENGLISH_VARIETY_NORMS.get(top_variety, ENGLISH_VARIETY_NORMS["American"])

        return AccentProfile(
            english_variety=top_variety,
            english_variety_confidence=round(top_score, 4),
            variety_scores={k: round(v, 4) for k, v in variety_scores.items()},
            l1_hypothesis=l1_hypothesis,
            l1_confidence=round(l1_confidence, 4) if l1_confidence else None,
            l1_scores={k: round(v, 4) for k, v in l1_scores.items()},
            nativeness=nativeness,
            phoneme_confusion_map=phoneme_confusion,
            variety_norms=variety_norms,
            model_used=model_used,
            ambiguous=ambiguous,
        )

    def _classify_variety(self, wav_path: str) -> dict:
        import torch
        audio_out = self._variety_classifier.load_audio(wav_path)
        # SpeechBrain load_audio may return (signal, sr) or more; we only need the signal tensor.
        if isinstance(audio_out, (list, tuple)):
            signal = audio_out[0]
        else:
            signal = audio_out
        out_prob, score, index, text_lab = self._variety_classifier.classify_batch(
            signal.unsqueeze(0)
        )
        probs  = torch.softmax(out_prob[0], dim=0).tolist()
        labels = self._variety_classifier.hparams.label_encoder.decode_ndim(list(range(len(probs))))

        label_map = {
            "us": "American", "england": "British", "australia": "Australian",
            "india": "Indian", "canada": "Canadian", "ireland": "Irish",
            "scotland": "Scottish", "southatlandtic": "South African",
            "african": "South African", "wales": "British", "newzealand": "Australian",
        }
        scores: dict = {}
        for label, prob in zip(labels, probs):
            norm = label_map.get(label.lower().replace(" ", ""), label.title())
            scores[norm] = scores.get(norm, 0) + prob
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def _classify_l1(self, wav_path: str) -> tuple:
        import librosa, numpy as np
        audio, sr = librosa.load(wav_path, sr=16000, duration=30.0)
        results   = self._l1_classifier({"raw": audio, "sampling_rate": sr}, top_k=5)

        lang_map = {
            "fra": "French", "fr": "French", "ara": "Arabic", "ar": "Arabic",
            "cmn": "Mandarin", "zh": "Mandarin", "zho": "Mandarin",
            "spa": "Spanish", "es": "Spanish", "deu": "German", "de": "German",
            "rus": "Russian", "ru": "Russian", "por": "Portuguese", "pt": "Portuguese",
            "jpn": "Japanese", "ja": "Japanese", "hin": "Hindi", "hi": "Hindi",
        }
        l1_scores = {}
        for r in results:
            l1 = lang_map.get(r["label"].lower(), r["label"].title())
            l1_scores[l1] = round(r["score"], 4)
        top = max(l1_scores, key=l1_scores.get)
        return top, l1_scores[top], l1_scores


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python accent_identifier.py <wav_file> [output_dir]")
        sys.exit(1)

    wav_file   = sys.argv[1]
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    identifier = AccentIdentifier()
    profile    = identifier.identify(wav_file)

    print(f"\n✅ Accent identification complete")
    print(f"   English variety  : {profile.english_variety} ({profile.english_variety_confidence:.0%})")
    print(f"   Nativeness       : {profile.nativeness}")
    if profile.l1_hypothesis:
        print(f"   L1 hypothesis    : {profile.l1_hypothesis} ({profile.l1_confidence:.0%})")
    print(f"   Ambiguous        : {profile.ambiguous}")

    out_path = output_dir / (Path(wav_file).stem + "_accent.json")
    out_path.write_text(profile.to_json())
    print(f"   Output           : {out_path}")
