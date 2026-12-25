"""
Dutton AI Detector 2.0 — Calibration-Aware 5-State Decision Engine
Supports explicit abstention and never treats provider failures as Human.
"""

import math
from typing import Any, Optional

from detector.v2.reliability import GLOBAL_REGISTRY, ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult, SignalBreakdown, TextQualityReport

LIMITATIONS_NOTICE = (
    "AI detection results are probabilistic indicators, not definitive proof of authorship. "
    "False positives and false negatives are possible. Results should not be used as the "
    "sole basis for academic, professional or disciplinary decisions."
)

AI_THRESHOLD = 0.62
HUMAN_THRESHOLD = 0.38


def _provider_weight(pr: ProviderResult, registry: ProviderReliabilityRegistry) -> float:
    prof = registry.get_profile(pr.provider)
    if prof is not None and prof.enabled:
        return max(0.05, float(prof.weight))
    return 1.0


def evaluate_decision(
    quality: TextQualityReport,
    provider_results: list[ProviderResult],
    local_signals: list[SignalBreakdown],
    stats: dict[str, Any],
    registry: Optional[ProviderReliabilityRegistry] = None,
) -> dict[str, Any]:
    reg = registry or GLOBAL_REGISTRY

    if not quality.valid:
        return {
            "classification": "Unable to analyse",
            "calibrated_probability": None,
            "uncertainty_interval": None,
            "evidence_quality": "Insufficient",
            "provider_agreement": "Unavailable",
            "explanation": [quality.rejection_reason or "Input failed validation."],
            "signals": [],
        }

    successful = [r for r in provider_results if r.status == "success" and r.score is not None]
    failed = [r for r in provider_results if r.status not in ("success", "unavailable")]

    if not successful:
        err_msgs = [f"{r.provider}: {r.status} ({r.error})" for r in provider_results if r.error]
        return {
            "classification": "Unable to analyse",
            "calibrated_probability": None,
            "uncertainty_interval": None,
            "evidence_quality": "Unavailable",
            "provider_agreement": "Unavailable",
            "explanation": ["No detection provider succeeded."] + err_msgs[:3],
            "signals": [s.to_dict() for s in local_signals],
        }

    # Weighted probability fusion using measured validation weights
    weights = [_provider_weight(r, reg) for r in successful]
    total_w = sum(weights)
    fused_prob = sum(float(r.score) * w for r, w in zip(successful, weights)) / max(1e-9, total_w)
    fused_prob = min(max(fused_prob, 0.01), 0.99)

    scores = [float(r.score) for r in successful if r.score is not None]
    if len(scores) >= 2:
        spread = max(scores) - min(scores)
        if spread <= 0.15:
            agreement = "High"
        elif spread <= 0.30:
            agreement = "Moderate"
        else:
            agreement = "Low"
    else:
        spread = 0.0
        agreement = "Single Source"

    # Check segment-level variance for mixed human+AI writing
    all_segments: list[float] = []
    for r in successful:
        if len(r.segment_scores) >= 2:
            all_segments.extend(r.segment_scores)
    seg_spread = (max(all_segments) - min(all_segments)) if len(all_segments) >= 2 else 0.0
    has_mixed_segments = (
        len(all_segments) >= 2
        and seg_spread >= 0.36
        and max(all_segments) >= 0.62
        and min(all_segments) <= 0.38
    )

    # Estimate uncertainty interval width from text length, source count, and spread
    len_margin = 0.22 / math.sqrt(max(1.0, quality.word_count / 25.0))
    source_margin = 0.08 if len(successful) == 1 else 0.03
    spread_margin = 0.4 * max(spread, seg_spread * 0.5)
    half_width = min(0.38, max(0.05, len_margin + source_margin + spread_margin))
    ci_low = round(max(0.0, fused_prob - half_width), 4)
    ci_high = round(min(1.0, fused_prob + half_width), 4)

    # Combine signals list (include external providers cleanly)
    combined_signals = [s.to_dict() for s in local_signals]
    for r in successful:
        if r.provider != "local_calibrated_v2":
            combined_signals.append(SignalBreakdown(
                name=f"External Model: {r.model_version}",
                ai_score=float(r.score),
                weight=_provider_weight(r, reg),
                label=f"Normalized {r.score_type} from {r.provider} (latency {r.latency_ms}ms)",
                source=r.provider,
            ).to_dict())

    explanation: list[str] = []
    for w_msg in quality.warnings:
        explanation.append(w_msg)

    # Classification decision with explicit abstention
    if not quality.language_supported:
        classification = "Inconclusive"
        explanation.append(
            f"Abstained from definitive classification because input appears '{quality.detected_language}'."
        )
    elif has_mixed_segments:
        classification = "Mixed indicators"
        explanation.append(
            f"Segment-level analysis varied substantially across sections (range {min(all_segments):.0%} to {max(all_segments):.0%}), consistent with mixed or edited writing."
        )
    elif len(successful) >= 2 and spread >= 0.35:
        classification = "Mixed indicators" if 0.35 <= fused_prob <= 0.65 else "Inconclusive"
        explanation.append(
            f"Active providers disagreed substantially (spread {spread:.0%}); confidence is reduced."
        )
    elif quality.evidence_level == "Low" and 0.15 <= fused_prob <= 0.85:
        classification = "Inconclusive"
        explanation.append(
            f"Short or limited-evidence input ({quality.word_count} words) yields a wide uncertainty interval ({ci_low:.0%}–{ci_high:.0%}); abstaining from binary classification."
        )
    elif fused_prob >= AI_THRESHOLD:
        classification = "AI indicators detected"
        explanation.append(
            f"Calibrated estimate ({fused_prob:.0%}, interval {ci_low:.0%}–{ci_high:.0%}) exceeds the AI-indicator threshold ({AI_THRESHOLD:.0%})."
        )
    elif fused_prob <= HUMAN_THRESHOLD:
        classification = "Human indicators detected"
        explanation.append(
            f"Calibrated estimate ({fused_prob:.0%}, interval {ci_low:.0%}–{ci_high:.0%}) falls within the human-indicator range (<= {HUMAN_THRESHOLD:.0%})."
        )
    else:
        classification = "Inconclusive"
        explanation.append(
            f"Calibrated estimate ({fused_prob:.0%}) lies inside the uncertain middle band ({HUMAN_THRESHOLD:.0%}–{AI_THRESHOLD:.0%})."
        )

    if stats.get("discourse_hits", 0) > 0:
        explanation.append(
            f"Matched {stats['discourse_hits']} LLM-associated transition/phrasing marker(s): {', '.join(stats.get('matched_markers', [])[:3])}."
        )
    if quality.quote_ratio > 0.35:
        explanation.append(
            f"Quoted text accounts for ~{quality.quote_ratio:.0%} of the submission and was isolated where possible."
        )
    if failed:
        failed_names = ", ".join(f"{r.provider} ({r.status})" for r in failed)
        explanation.append(f"Unavailable external provider(s) excluded from score: {failed_names}.")

    return {
        "classification": classification,
        "calibrated_probability": round(fused_prob, 4),
        "uncertainty_interval": [ci_low, ci_high],
        "evidence_quality": quality.evidence_level,
        "provider_agreement": agreement,
        "explanation": explanation,
        "signals": combined_signals,
    }
