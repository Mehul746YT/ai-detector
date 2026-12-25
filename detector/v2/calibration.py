"""
Dutton AI Detector 2.0 — Score Normalization, Calibration & Validation Metrics
Strictly separates raw provider outputs by score_type before calibration.
Provides Platt scaling calibration and ECE / Brier / AUROC / F1 metrics.
"""

import math
from typing import Any, Optional

import numpy as np


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def logit(p: float, eps: float = 1e-6) -> float:
    p_c = min(max(float(p), eps), 1.0 - eps)
    return math.log(p_c / (1.0 - p_c))


def normalize_provider_score(
    raw_score: Optional[float],
    score_type: str,
    raw_label: Optional[str] = None,
) -> Optional[float]:
    """
    Converts provider-specific score types into a normalized AI likelihood in [0, 1].
    Does NOT pretend uncalibrated risk or confidence scores are already calibrated.
    Returns None if score_type / label cannot be unambiguously mapped.
    """
    if raw_score is None:
        return None
    try:
        val = float(raw_score)
    except (TypeError, ValueError):
        return None

    val = min(max(val, 0.0), 1.0)

    if score_type == "ai_probability":
        return val
    if score_type == "human_probability":
        return 1.0 - val
    if score_type == "proprietary_risk_score":
        # Treat risk score on [0, 1] as monotonic AI risk indicator (calibrated downstream)
        return val
    if score_type in ("classification_label", "confidence_score"):
        if not raw_label:
            return None
        lbl = raw_label.strip().lower()
        ai_tokens = ("ai", "artificial", "fake", "machine", "chatgpt", "generated", "synthetic", "spoof", "deepfake", "label_1")
        human_tokens = ("human", "real", "natural", "photo", "authentic", "bonafide", "label_0")
        if any(tok in lbl for tok in ai_tokens):
            return val
        if any(tok in lbl for tok in human_tokens):
            return 1.0 - val
        return None
    return None


def fit_platt_scaling(raw_scores: np.ndarray, labels: np.ndarray, lr: float = 0.05, steps: int = 800, l2: float = 1e-3) -> tuple[float, float]:
    """
    Fits Platt scaling parameters (scale, bias) on a held-out calibration split:
        P(AI) = sigmoid(scale * logit(raw_score) + bias)
    """
    x = np.array([logit(float(p)) for p in raw_scores], dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = 1.0
    b = 0.0
    n = max(1, len(y))

    for _ in range(steps):
        z = np.clip(w * x + b, -40.0, 40.0)
        pred = 1.0 / (1.0 + np.exp(-z))
        err = pred - y
        grad_w = float(np.dot(err, x) / n + l2 * (w - 1.0))
        grad_b = float(np.mean(err) + l2 * b)
        w -= lr * grad_w
        b -= lr * grad_b

    # Enforce positive monotonicity
    w = max(0.25, float(w))
    return float(w), float(b)


def apply_platt_scaling(raw_prob: float, scale: float = 1.0, bias: float = 0.0) -> float:
    return sigmoid(scale * logit(raw_prob) + bias)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """
    Computes Expected Calibration Error (ECE) and reliability diagram bins.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    diagram: list[dict[str, Any]] = []
    n = max(1, len(p))

    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            emp_acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(avg_conf - emp_acc)
            diagram.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_predicted_prob": round(avg_conf, 4),
                "empirical_ai_rate": round(emp_acc, 4),
            })
        else:
            diagram.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": 0,
                "mean_predicted_prob": None,
                "empirical_ai_rate": None,
            })
    return float(ece), diagram


def compute_auroc(probs: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Computes AUROC via Mann-Whitney U statistic (handles ties)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Vectorized pairwise comparison with 0.5 for ties
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return float(wins / (len(pos) * len(neg)))


def compute_binary_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = (p >= threshold).astype(np.int64)

    tp = int(np.sum((preds == 1) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    total = max(1, len(y))
    acc = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)
    auroc = compute_auroc(p, y)
    brier = compute_brier_score(p, y)
    ece, reliability = compute_ece(p, y)

    return {
        "n": int(len(y)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "reliability_diagram": reliability,
    }
