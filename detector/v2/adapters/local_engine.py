"""
Dutton AI Detector 2.0 — Calibrated Local Statistical & Stylometric Engine
Always available with zero external network dependency.
Loads trained linear weights + Platt calibration parameters from model_weights.json.
"""

import json
import os
import threading
import time
from typing import Any, Optional

import numpy as np

from detector.v2.calibration import apply_platt_scaling, sigmoid
from detector.v2.features import DENSE_FEATURE_NAMES, HASH_DIM, extract_combined_features
from detector.v2.preprocessing import PreprocessedText, segment_for_providers
from detector.v2.reliability import GLOBAL_REGISTRY, ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult, SignalBreakdown

_DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model_weights.json")
_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Optional[dict[str, Any]] = None


def load_model_artifact(path: str = _DEFAULT_WEIGHTS_PATH, force_reload: bool = False) -> Optional[dict[str, Any]]:
    global _CACHED_MODEL
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and not force_reload and path == _DEFAULT_WEIGHTS_PATH:
            return _CACHED_MODEL
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if path == _DEFAULT_WEIGHTS_PATH:
            _CACHED_MODEL = data
        return data


class LocalCalibratedAdapter:
    provider_name = "local_calibrated_v2"
    score_type = "ai_probability"

    def __init__(self, weights_path: str = _DEFAULT_WEIGHTS_PATH, registry: Optional[ProviderReliabilityRegistry] = None):
        self.weights_path = weights_path
        self.registry = registry or GLOBAL_REGISTRY

    def _predict_single(self, text: str, artifact: dict[str, Any]) -> tuple[float, float, dict[str, Any]]:
        vec, stats = extract_combined_features(text)
        n_dense = len(DENSE_FEATURE_NAMES)
        mean = np.asarray(artifact["dense_mean"], dtype=np.float64)
        scale = np.asarray(artifact["dense_std"], dtype=np.float64)
        w = np.asarray(artifact["weights"], dtype=np.float64)
        bias = float(artifact["bias"])

        vec_norm = vec.copy()
        vec_norm[:n_dense] = (vec_norm[:n_dense] - mean) / np.where(scale > 1e-8, scale, 1.0)
        z = float(np.dot(vec_norm, w) + bias)
        raw_prob = sigmoid(z)
        platt_scale = float(artifact.get("platt_scale", 1.0))
        platt_bias = float(artifact.get("platt_bias", 0.0))
        cal_prob = apply_platt_scaling(raw_prob, platt_scale, platt_bias)
        return cal_prob, raw_prob, stats

    def _fallback_heuristic_score(self, text: str) -> tuple[float, dict[str, Any]]:
        """Conservative non-clamping heuristic fallback if model_weights.json is missing."""
        _, stats = extract_combined_features(text)
        score = 0.50
        if stats["discourse_hits"] >= 3:
            score += 0.25
        elif stats["discourse_hits"] >= 1:
            score += 0.10
        if stats["sent_cv"] < 0.26 and stats["sentence_count"] >= 4:
            score += 0.12
        elif stats["sent_cv"] > 0.50:
            score -= 0.10
        if stats["proper_noun_mid_rate"] > 0.08:
            score -= 0.10
        if stats["contraction_count"] >= 2:
            score -= 0.06
        return min(max(score, 0.05), 0.95), stats

    def build_signals(self, stats: dict[str, Any], cal_prob: float) -> list[SignalBreakdown]:
        signals: list[SignalBreakdown] = []

        # 1. Calibrated Statistical Model Score
        signals.append(SignalBreakdown(
            name="Calibrated Statistical & N-Gram Model",
            ai_score=round(cal_prob, 4),
            weight=1.0,
            label=f"Combined calibrated estimate across {len(DENSE_FEATURE_NAMES)} stylometric + {HASH_DIM} n-gram dimensions",
            source="local_calibrated_v2",
        ))

        # 2. Discourse / Template Markers
        hits = stats["discourse_hits"]
        markers = stats["matched_markers"]
        if hits >= 3:
            d_score = 0.85
            d_lbl = f"Multiple LLM-associated discourse phrases ({hits} matched: {', '.join(markers[:3])})"
        elif hits >= 1:
            d_score = 0.62
            d_lbl = f"Some template discourse markers ({hits} matched: {', '.join(markers[:2])})"
        else:
            d_score = 0.35
            d_lbl = "No tracked AI discourse markers matched (note: modern LLMs can avoid clichés)"
        signals.append(SignalBreakdown(
            name="Discourse & Phrasing Markers",
            ai_score=d_score,
            weight=0.4,
            label=d_lbl,
            source="local_feature",
        ))

        # 3. Sentence Cadence & Burstiness
        cv = stats["sent_cv"]
        if stats["sentence_count"] < 3:
            c_score, c_lbl = 0.50, f"Too few sentences ({stats['sentence_count']}) for cadence measurement"
        elif cv < 0.25:
            c_score, c_lbl = 0.72, f"Low sentence-length variation (CV={cv:.2f}; uniform pacing)"
        elif cv > 0.48:
            c_score, c_lbl = 0.28, f"High sentence-length variation (CV={cv:.2f}; varied pacing)"
        else:
            c_score, c_lbl = 0.48, f"Moderate sentence-length variation (CV={cv:.2f})"
        signals.append(SignalBreakdown(
            name="Sentence Length Burstiness",
            ai_score=c_score,
            weight=0.3,
            label=c_lbl,
            source="local_feature",
        ))

        # 4. Specificity / Grounding (Proper nouns & lexical richness)
        pn = stats["proper_noun_mid_rate"]
        ttr = stats["ttr_root"]
        if pn >= 0.06:
            g_score = 0.32
            g_lbl = f"Higher mid-sentence proper noun density ({pn:.1%}, root-TTR={ttr:.2f})"
        elif pn <= 0.015 and stats["word_count"] >= 40:
            g_score = 0.65
            g_lbl = f"Low mid-sentence entity specificity ({pn:.1%}, root-TTR={ttr:.2f})"
        else:
            g_score = 0.48
            g_lbl = f"Balanced entity specificity ({pn:.1%}, root-TTR={ttr:.2f})"
        signals.append(SignalBreakdown(
            name="Entity Specificity & Lexical Richness",
            ai_score=g_score,
            weight=0.3,
            label=g_lbl,
            source="local_feature",
        ))

        return signals

    def analyze(self, prep: PreprocessedText) -> tuple[ProviderResult, list[SignalBreakdown], dict[str, Any]]:
        start = time.monotonic()
        artifact = load_model_artifact(self.weights_path)

        if artifact is None:
            prob, stats = self._fallback_heuristic_score(prep.analysis_text)
            elapsed_ms = int((time.monotonic() - start) * 1000)
            self.registry.record_success(self.provider_name, elapsed_ms)
            res = ProviderResult(
                provider=self.provider_name,
                status="success",
                score=prob,
                raw_score=prob,
                score_type="ai_probability",
                model_version="dutton-v2-fallback-untrained",
                latency_ms=elapsed_ms,
                segment_scores=[prob],
                metadata={"calibrated": False},
            )
            return res, self.build_signals(stats, prob), stats

        cal_prob, raw_prob, stats = self._predict_single(prep.analysis_text, artifact)

        # Evaluate multi-paragraph segments for mixed-authorship detection on long texts
        segment_scores: list[float] = []
        if len(prep.analysis_text) > 1200:
            chunks = segment_for_providers(prep.analysis_text, max_chars_per_segment=900, max_segments=4)
            for ch in chunks:
                if len(ch.split()) >= 25:
                    ch_prob, _, _ = self._predict_single(ch, artifact)
                    segment_scores.append(ch_prob)
        if not segment_scores:
            segment_scores = [cal_prob]

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self.registry.record_success(self.provider_name, elapsed_ms)
        model_ver = str(artifact.get("model_version", "dutton-v2-local-cal"))

        res = ProviderResult(
            provider=self.provider_name,
            status="success",
            score=cal_prob,
            raw_score=raw_prob,
            score_type="ai_probability",
            model_version=model_ver,
            latency_ms=elapsed_ms,
            segment_scores=segment_scores,
            metadata={"calibrated": True, "segment_spread": round(max(segment_scores) - min(segment_scores), 4)},
        )
        return res, self.build_signals(stats, cal_prob), stats
