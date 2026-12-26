"""
Dutton AI Detector 3.0 — Pure-NumPy Track A Inference & 5-State Decision Engine
Zero dependency on scipy, torch, benchmarks, or detector.v2.
"""

import math
from typing import Any

import numpy as np

from detector.v3.features import extract_v3_features
from detector.v3.preprocessing import PreprocessedV3


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return xc / (1.0 + np.exp(-xc))


def _predict_logreg(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    z = np.clip(X @ w + b, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _predict_mlp_v3(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    W1 = np.asarray(model["W1"], dtype=np.float64)
    b1 = np.asarray(model["b1"], dtype=np.float64)
    W2 = np.asarray(model["W2"], dtype=np.float64)
    b2 = np.asarray(model["b2"], dtype=np.float64)
    W3 = np.asarray(model["W3"], dtype=np.float64)
    b3 = np.asarray(model["b3"], dtype=np.float64)
    a1 = _silu(X @ W1 + b1)
    a2 = _silu(a1 @ W2 + b2)
    z3 = np.clip((a2 @ W3 + b3).ravel(), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z3))


def _eval_tree(X: np.ndarray, node: dict[str, Any]) -> np.ndarray:
    if "leaf" in node:
        return np.full(X.shape[0], float(node["leaf"]), dtype=np.float64)
    out = np.empty(X.shape[0], dtype=np.float64)
    m = X[:, node["feat"]] <= node["thr"]
    if np.any(m):
        out[m] = _eval_tree(X[m], node["left"])
    if np.any(~m):
        out[~m] = _eval_tree(X[~m], node["right"])
    return out


def _predict_gbdt_v3(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    lr = float(model["learning_rate"])
    raw = np.full(X.shape[0], float(model.get("base_score", 0.0)), dtype=np.float64)
    for tree in model["trees"]:
        raw += lr * _eval_tree(X, tree)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -35.0, 35.0)))


def _apply_isotonic_knots(p: float, x_knots: list[float], y_knots: list[float]) -> float:
    if not x_knots:
        return p
    val = float(np.interp(p, x_knots, y_knots))
    return min(max(val, 0.015), 0.985)


def _apply_platt_scaling(p: float, scale: float, bias: float) -> float:
    return _sigmoid(scale * _logit(p) + bias)


def _score_segment(text: str, artifact: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    mean = np.asarray(artifact["dense_mean"], dtype=np.float64)
    std = np.asarray(artifact["dense_std"], dtype=np.float64)
    safe_std = np.where(std > 1e-8, std, 1.0)
    ens_w = artifact["ensemble_weights"]
    cal_type = artifact.get("calibrator_type", "isotonic")
    platt_s = float(artifact.get("platt_scale", 1.0))
    platt_b = float(artifact.get("platt_bias", 0.0))
    iso_x = artifact.get("iso_x", [])
    iso_y = artifact.get("iso_y", [])

    dense, syn_hash, stats = extract_v3_features(text)
    dense_z = (dense - mean) / safe_std
    dense_z_clipped = np.clip(dense_z, -6.0, 6.0)
    ood_rms_z = float(np.sqrt(np.mean(dense_z ** 2)))

    X_comb = np.concatenate([dense_z_clipped, syn_hash])[None, :]
    X_dense = dense_z_clipped[None, :]

    p_m1 = float(_predict_logreg(X_comb, artifact["m1_syntactic_lr"])[0])
    p_m2 = float(_predict_mlp_v3(X_dense, artifact["m2_dense_mlp"])[0])
    X_gbdt = np.concatenate([dense, [p_m1]])[None, :]
    p_m3 = float(_predict_gbdt_v3(X_gbdt, artifact["m3_gbdt"])[0])

    raw_blend = ens_w["m1"] * p_m1 + ens_w["m2"] * p_m2 + ens_w["m3"] * p_m3
    if cal_type == "isotonic" and iso_x:
        cal_p = _apply_isotonic_knots(raw_blend, iso_x, iso_y)
    else:
        cal_p = _apply_platt_scaling(raw_blend, platt_s, platt_b)

    if ood_rms_z > 3.5:
        shrink = min(0.65, (ood_rms_z - 3.5) * 0.25)
        cal_p = cal_p * (1.0 - shrink) + 0.5 * shrink

    spread = max(p_m1, p_m2, p_m3) - min(p_m1, p_m2, p_m3)
    return cal_p, {
        "p_m1": round(p_m1, 4),
        "p_m2": round(p_m2, 4),
        "p_m3": round(p_m3, 4),
        "raw_blend": round(raw_blend, 4),
        "submodel_spread": round(spread, 4),
        "ood_rms_z": round(ood_rms_z, 3),
        "stats": stats,
    }


def _build_signals(stats: dict[str, Any], submeta: dict[str, Any], cal_p: float) -> list[dict[str, Any]]:
    hits = int(stats.get("discourse_hits", 0))
    markers = stats.get("matched_markers", [])
    cv = float(stats.get("sent_cv", 0.42))
    shift = float(stats.get("split_half_shift", 0.35))
    return [
        {
            "name": "Track A Isotonic Calibrated Ensemble",
            "ai_score": round(cal_p, 4),
            "weight": 1.0,
            "label": "Calibrated estimate blending M1 Syntactic LR, M2 SiLU MLP, and M3 GBDT",
            "source": "track_a_local",
        },
        {
            "name": "Sentence Cadence & Burstiness",
            "ai_score": round(0.72 if (stats.get("sentence_count", 0) >= 3 and cv < 0.25) else (0.28 if cv > 0.50 else 0.50), 4),
            "weight": 0.45,
            "label": f"Sentence length coefficient of variation CV={cv:.2f} across {stats.get('sentence_count', 0)} sentences",
            "source": "stylometric",
        },
        {
            "name": "Discourse Template Markers",
            "ai_score": round(0.82 if hits >= 3 else (0.62 if hits >= 1 else 0.38), 4),
            "weight": 0.35,
            "label": (
                f"Matched {hits} phrasing pattern(s): {', '.join(markers[:3])}"
                if hits > 0
                else "No tracked template discourse phrases matched"
            ),
            "source": "stylometric",
        },
        {
            "name": "Intra-Document Style Shift",
            "ai_score": round(min(0.85, 0.35 + shift * 0.2), 4),
            "weight": 0.25,
            "label": f"First-half vs second-half stylometric divergence score = {shift:.2f}",
            "source": "consistency",
        },
    ]


def evaluate_v3_document(prep: PreprocessedV3, artifact: dict[str, Any]) -> dict[str, Any]:
    q = prep.quality
    if not q.valid:
        return {
            "classification": "Unable to analyse",
            "calibrated_probability": None,
            "uncertainty_interval": None,
            "evidence_quality": "Insufficient",
            "submodel_agreement": "Unavailable",
            "submodels": {},
            "signals": [],
            "explanation": [q.rejection_reason or "Input could not be analysed."],
        }

    # Explicit language gate: non-English submissions abstain neutrally at 0.50
    if not q.language_supported:
        return {
            "classification": "Inconclusive",
            "calibrated_probability": 0.50,
            "uncertainty_interval": [0.10, 0.90],
            "evidence_quality": "Low",
            "submodel_agreement": "Language Abstention",
            "submodels": {
                "calibrator": artifact.get("calibrator_type", "isotonic"),
                "submodel_spread": 0.0,
                "ood_rms_z": 0.0,
            },
            "signals": [],
            "explanation": [
                f"Language gate triggered ({q.detected_language}). Track A was calibrated exclusively on English prose and intentionally abstains rather than emitting false scores."
            ] + list(q.warnings),
        }

    ai_thr = float(artifact.get("ai_threshold", 0.75))
    hu_thr = float(artifact.get("human_threshold", 0.25))

    cal_p, meta = _score_segment(prep.analysis_text, artifact)
    spread = meta["submodel_spread"]
    ood_z = meta["ood_rms_z"]
    stats = meta["stats"]

    # Split-chunk consistency check for mixed authorship on >= 160 word submissions
    seg_scores: list[float] = []
    if q.word_count >= 160:
        words = prep.analysis_text.split()
        mid = len(words) // 2
        c1, _ = _score_segment(" ".join(words[:mid]), artifact)
        c2, _ = _score_segment(" ".join(words[mid:]), artifact)
        seg_scores = [round(c1, 4), round(c2, 4)]

    seg_spread = (max(seg_scores) - min(seg_scores)) if len(seg_scores) == 2 else 0.0
    has_mixed_chunks = (
        len(seg_scores) == 2
        and seg_spread >= 0.34
        and max(seg_scores) >= 0.62
        and min(seg_scores) <= 0.40
    )

    len_margin = 0.22 / math.sqrt(max(1.0, q.word_count / 35.0))
    half_w = min(
        0.40,
        max(0.06, len_margin + 0.45 * max(spread, seg_spread * 0.4) + max(0.0, (ood_z - 2.0) * 0.05)),
    )
    ci_low = round(max(0.0, cal_p - half_w), 4)
    ci_high = round(min(1.0, cal_p + half_w), 4)
    agreement = "High" if spread <= 0.14 else ("Moderate" if spread <= 0.28 else "Low")

    explanation: list[str] = list(q.warnings)
    if has_mixed_chunks:
        classification = "Mixed indicators"
        explanation.append(
            f"First and second halves diverged noticeably ({seg_scores[0]:.0%} vs {seg_scores[1]:.0%}), consistent with mixed or edited prose."
        )
    elif ood_z > 3.2 and 0.15 < cal_p < 0.85:
        classification = "Inconclusive"
        explanation.append(
            f"Style profile differs substantially from training distributions (OOD z={ood_z:.2f}); abstaining to protect against domain false positives."
        )
    elif spread >= 0.32:
        classification = "Mixed indicators" if 0.38 <= cal_p <= 0.65 else "Inconclusive"
        explanation.append(
            f"Submodels disagreed (spread {spread:.0%} across LR / MLP / GBDT); abstaining from binary classification."
        )
    elif q.evidence_level == "Low" and 0.22 <= cal_p <= max(0.80, ai_thr + 0.10):
        classification = "Inconclusive"
        explanation.append(
            f"Short text ({q.word_count} words) carries wide statistical uncertainty ({ci_low:.0%}–{ci_high:.0%}); abstaining cleanly."
        )
    elif q.quote_ratio > 0.55 and cal_p < 0.82:
        classification = "Inconclusive"
        explanation.append(
            f"High quoted content ({q.quote_ratio:.0%}) limits original prose available for stylometric estimation."
        )
    elif cal_p >= ai_thr:
        classification = "AI indicators detected"
        explanation.append(
            f"Calibrated probability estimate ({cal_p:.0%}, interval {ci_low:.0%}–{ci_high:.0%}) exceeds Track A's conservative AI threshold ({ai_thr:.0%})."
        )
    elif cal_p <= hu_thr:
        classification = "Human indicators detected"
        explanation.append(
            f"Calibrated probability estimate ({cal_p:.0%}, interval {ci_low:.0%}–{ci_high:.0%}) falls below the human-indicator ceiling ({hu_thr:.0%})."
        )
    else:
        classification = "Inconclusive"
        explanation.append(
            f"Calibrated probability estimate ({cal_p:.0%}) falls inside the conservative uncertain band ({hu_thr:.0%}–{ai_thr:.0%})."
        )

    submodels = {
        "m1_syntactic_lr": meta["p_m1"],
        "m2_silu_mlp": meta["p_m2"],
        "m3_gbdt": meta["p_m3"],
        "raw_blend": meta["raw_blend"],
        "calibrator": artifact.get("calibrator_type", "isotonic"),
        "ai_threshold": ai_thr,
        "human_threshold": hu_thr,
        "submodel_spread": spread,
        "ood_rms_z": ood_z,
        "chunk_scores": seg_scores,
    }

    return {
        "classification": classification,
        "calibrated_probability": round(cal_p, 4),
        "uncertainty_interval": [ci_low, ci_high],
        "evidence_quality": q.evidence_level,
        "submodel_agreement": agreement,
        "submodels": submodels,
        "signals": _build_signals(stats, meta, cal_p),
        "explanation": explanation,
    }
