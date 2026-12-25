"""
Dutton AI Detector 2.0 — Pure-NumPy Logistic Regression Training & Platt Calibration
Strictly trains on benchmarks/data/train_split.jsonl and fits Platt scaling ONLY on
benchmarks/data/calibration_split.jsonl. Never touches test_benchmark.jsonl.
Writes compact weights (<100 KB) to detector/v2/model_weights.json.
"""

import json
import os
import sys
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from detector.v2.calibration import (
    apply_platt_scaling,
    compute_auroc,
    compute_binary_metrics,
    compute_brier_score,
    fit_platt_scaling,
    sigmoid,
)
from detector.v2.features import DENSE_FEATURE_NAMES, HASH_DIM, extract_combined_features

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEIGHTS_OUT = os.path.join(ROOT, "detector", "v2", "model_weights.json")


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_feature_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    feats = []
    labels = []
    for r in rows:
        vec, _ = extract_combined_features(r["text"])
        feats.append(vec)
        labels.append(int(r["label"]))
    return np.vstack(feats), np.asarray(labels, dtype=np.float64)


def train_logreg_adam(
    X_norm: np.ndarray,
    y: np.ndarray,
    l2_dense: float = 0.01,
    l2_hash: float = 0.03,
    lr: float = 0.05,
    epochs: int = 350,
) -> tuple[np.ndarray, float]:
    n, d = X_norm.shape
    n_dense = len(DENSE_FEATURE_NAMES)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    l2_vec = np.empty(d, dtype=np.float64)
    l2_vec[:n_dense] = l2_dense
    l2_vec[n_dense:] = l2_hash

    m_w = np.zeros(d, dtype=np.float64)
    v_w = np.zeros(d, dtype=np.float64)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        z = np.clip(X_norm @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) / n
        grad_w = (X_norm.T @ err) + l2_vec * w
        grad_b = float(np.sum(err))

        m_w = beta1 * m_w + (1.0 - beta1) * grad_w
        v_w = beta2 * v_w + (1.0 - beta2) * (grad_w ** 2)
        m_w_hat = m_w / (1.0 - beta1 ** t)
        v_w_hat = v_w / (1.0 - beta2 ** t)
        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

        m_b = beta1 * m_b + (1.0 - beta1) * grad_b
        v_b = beta2 * v_b + (1.0 - beta2) * (grad_b ** 2)
        m_b_hat = m_b / (1.0 - beta1 ** t)
        v_b_hat = v_b / (1.0 - beta2 ** t)
        b -= lr * m_b_hat / (math.sqrt(v_b_hat) + eps) if False else lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    return w, float(b)


def predict_raw(X_norm: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    z = np.clip(X_norm @ w + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def augment_train_short_crops(train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Creates short (20-42 word) sentence-aligned crops from a balanced slice of train_split ONLY
    so length invariance holds across both long essays and short user snippets.
    """
    import re
    out = list(train_rows)
    h_added = 0
    a_added = 0
    target_per_class = min(140, len(train_rows) // 10)
    for r in train_rows:
        lbl = int(r["label"])
        if lbl == 0 and h_added >= target_per_class:
            continue
        if lbl == 1 and a_added >= target_per_class:
            continue
        words = r["text"].split()
        if len(words) < 60:
            continue
        sents = re.split(r"(?<=[.!?])\s+", r["text"].strip())
        crop = " ".join(sents[:2]) if len(sents) >= 2 else " ".join(words[:32])
        c_words = crop.split()
        if len(c_words) > 45:
            crop = " ".join(c_words[:35]) + "."
        if len(crop.split()) >= 16:
            out.append({**r, "text": crop, "category": "short_aug"})
            if lbl == 0:
                h_added += 1
            else:
                a_added += 1
    return out


def main() -> None:
    raw_train_rows = load_jsonl(os.path.join(DATA_DIR, "train_split.jsonl"))
    train_rows = augment_train_short_crops(raw_train_rows)
    cal_rows = load_jsonl(os.path.join(DATA_DIR, "calibration_split.jsonl"))

    print(f"Loaded train={len(train_rows)}, cal={len(cal_rows)}")
    X_tr, y_tr = build_feature_matrix(train_rows)
    X_cal, y_cal = build_feature_matrix(cal_rows)

    n_dense = len(DENSE_FEATURE_NAMES)
    dense_mean = np.mean(X_tr[:, :n_dense], axis=0)
    dense_std = np.std(X_tr[:, :n_dense], axis=0)
    safe_std = np.where(dense_std > 1e-8, dense_std, 1.0)

    X_tr_norm = X_tr.copy()
    X_tr_norm[:, :n_dense] = (X_tr[:, :n_dense] - dense_mean) / safe_std

    X_cal_norm = X_cal.copy()
    X_cal_norm[:, :n_dense] = (X_cal[:, :n_dense] - dense_mean) / safe_std

    # Select regularization strength using calibration split AUROC & Brier score
    best_cfg = None
    best_score = -1e9
    for l2_d, l2_h in [(0.005, 0.01), (0.01, 0.03), (0.02, 0.05), (0.05, 0.10)]:
        w, b = train_logreg_adam(X_tr_norm, y_tr, l2_dense=l2_d, l2_hash=l2_h)
        cal_raw = predict_raw(X_cal_norm, w, b)
        auroc = compute_auroc(cal_raw, y_cal.astype(np.int64)) or 0.5
        brier = compute_brier_score(cal_raw, y_cal)
        obj = auroc - 0.5 * brier
        print(f"  Candidate l2=({l2_d}, {l2_h}): cal AUROC={auroc:.4f}, Brier={brier:.4f}")
        if obj > best_score:
            best_score = obj
            best_cfg = (l2_d, l2_h, w, b, cal_raw)

    l2_d, l2_h, w, b, cal_raw = best_cfg
    platt_scale, platt_bias = fit_platt_scaling(cal_raw, y_cal)
    cal_probs = np.array([apply_platt_scaling(float(p), platt_scale, platt_bias) for p in cal_raw])
    cal_metrics = compute_binary_metrics(cal_probs, y_cal.astype(np.int64), threshold=0.5)

    print(f"\nSelected l2=({l2_d}, {l2_h}), Platt(scale={platt_scale:.4f}, bias={platt_bias:.4f})")
    print(f"Calibration Split Metrics: AUROC={cal_metrics['auroc']}, ECE={cal_metrics['ece']}, Brier={cal_metrics['brier_score']}, F1={cal_metrics['f1']}, Recall={cal_metrics['recall']}, FPR={cal_metrics['fpr']}")

    artifact = {
        "model_version": "dutton-v2-logreg-cal-1.0",
        "train_samples": int(len(train_rows)),
        "calibration_samples": int(len(cal_rows)),
        "l2_dense": l2_d,
        "l2_hash": l2_h,
        "dense_feature_names": DENSE_FEATURE_NAMES,
        "hash_dim": HASH_DIM,
        "dense_mean": [round(float(x), 6) for x in dense_mean],
        "dense_std": [round(float(x), 6) for x in safe_std],
        "weights": [round(float(x), 6) for x in w],
        "bias": round(float(b), 6),
        "platt_scale": round(float(platt_scale), 6),
        "platt_bias": round(float(platt_bias), 6),
        "calibration_metrics": cal_metrics,
    }

    with open(WEIGHTS_OUT, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    size_kb = os.path.getsize(WEIGHTS_OUT) / 1024.0
    print(f"Saved weights to {WEIGHTS_OUT} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
