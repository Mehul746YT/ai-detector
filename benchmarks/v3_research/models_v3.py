"""
Dutton AI Detector 3.0 — Experimental Lightweight Pure-NumPy/SciPy Model Families
All models train in <15s on CPU, serialize to compact JSON (<250 KB), and run inference
in pure Python + NumPy (<20ms per doc) for serverless deployment compatibility.

Models:
  - M0: Interpretable Dense Logistic Regression (38 dense features, L-BFGS-B)
  - M1: Domain-Masked Syntactic Logistic Regression (38 dense + 512 delex/char hash, L-BFGS-B)
  - M2: Non-Linear Swish MLP over normalized dense + compressed hash projection (AdamW)
  - M3: Histogram Gradient-Boosted Depth-3 Decision Trees over dense + syntactic score
  - V3_Ensemble: Agreement-gated calibrated blend of M1 + M2 + M3
"""

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from benchmarks.v3_research.features_v3 import DENSE_V3_NAMES, HASH_DIM_V3, extract_v3_features
from benchmarks.v3_research.preprocessing_v3 import preprocess_v3
from detector.v2.calibration import apply_platt_scaling, compute_ece, fit_platt_scaling, sigmoid


def fit_isotonic_pava(probs: np.ndarray, labels: np.ndarray) -> tuple[list[float], list[float]]:
    """
    Fits Pool Adjacent Violators Algorithm (PAVA) isotonic calibration on calibration split
    and compresses into piecewise-linear knot points (x_knots, y_knots).
    """
    order = np.argsort(probs, kind="mergesort")
    x_s = np.asarray(probs[order], dtype=np.float64)
    y_s = np.asarray(labels[order], dtype=np.float64)

    blocks: list[list[float]] = []  # [sum_y, count, sum_x]
    for xi, yi in zip(x_s, y_s):
        blocks.append([float(yi), 1.0, float(xi)])
        while len(blocks) >= 2:
            v1 = blocks[-2][0] / blocks[-2][1]
            v2 = blocks[-1][0] / blocks[-1][1]
            if v1 > v2:
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]
            else:
                break

    x_knots = []
    y_knots = []
    for sy, cnt, sx in blocks:
        x_knots.append(round(sx / cnt, 6))
        y_knots.append(round(min(max(sy / cnt, 0.015), 0.985), 6))
    return x_knots, y_knots


def apply_isotonic_knots(p: float, x_knots: list[float], y_knots: list[float]) -> float:
    if not x_knots:
        return p
    val = float(np.interp(p, x_knots, y_knots))
    return min(max(val, 0.015), 0.985)


def train_logreg_lbfgs(
    X: np.ndarray,
    y: np.ndarray,
    l2_per_col: np.ndarray,
    class_balanced: bool = True,
) -> dict[str, Any]:
    n, d = X.shape
    sample_w = np.ones(n, dtype=np.float64)
    if class_balanced:
        n_pos = max(1.0, float(np.sum(y == 1)))
        n_neg = max(1.0, float(np.sum(y == 0)))
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        sample_w = np.where(y == 1, w_pos, w_neg)

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = np.clip(X @ w + b, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Binary cross entropy with sample weights
        eps = 1e-12
        loss = -float(np.mean(sample_w * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))))
        loss += 0.5 * float(np.sum(l2_per_col * (w ** 2)))
        err = sample_w * (p - y) / n
        grad_w = (X.T @ err) + l2_per_col * w
        grad_b = float(np.sum(err))
        return loss, np.append(grad_w, grad_b)

    theta0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_loss_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-9})
    w = res.x[:d]
    b = float(res.x[d])
    return {"weights": [round(float(v), 6) for v in w], "bias": round(b, 6)}


def predict_logreg(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    z = np.clip(X @ w + b, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return xc / (1.0 + np.exp(-xc))


def _silu_grad(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    s = 1.0 / (1.0 + np.exp(-xc))
    return s + xc * s * (1.0 - s)


def train_mlp_v3(
    X: np.ndarray,
    y: np.ndarray,
    h1: int = 48,
    h2: int = 16,
    l2: float = 0.015,
    lr: float = 0.008,
    epochs: int = 220,
    dropout: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Lightweight pure-NumPy 2-hidden-layer SiLU MLP with AdamW, cosine LR,
    dropout, and 15% internal train-only early stopping.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    perm = rng.permutation(n)
    n_val = max(40, int(0.15 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[val_idx], y[val_idx]

    n_pos = max(1.0, float(np.sum(y_tr == 1)))
    n_neg = max(1.0, float(np.sum(y_tr == 0)))
    sw_tr = np.where(y_tr == 1, len(y_tr) / (2.0 * n_pos), len(y_tr) / (2.0 * n_neg))

    W1 = rng.normal(0.0, math.sqrt(2.0 / d), size=(d, h1))
    b1 = np.zeros(h1, dtype=np.float64)
    W2 = rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2))
    b2 = np.zeros(h2, dtype=np.float64)
    W3 = rng.normal(0.0, math.sqrt(2.0 / h2), size=(h2, 1))
    b3 = np.zeros(1, dtype=np.float64)

    params = [W1, b1, W2, b2, W3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]

    best_va_loss = 1e9
    best_snapshot = [p.copy() for p in params]

    for ep in range(1, epochs + 1):
        # Forward with dropout
        z1 = X_tr @ W1 + b1
        a1 = _silu(z1)
        mask1 = (rng.random(a1.shape) >= dropout).astype(np.float64) / (1.0 - dropout)
        a1_d = a1 * mask1

        z2 = a1_d @ W2 + b2
        a2 = _silu(z2)
        mask2 = (rng.random(a2.shape) >= (dropout * 0.5)).astype(np.float64) / (1.0 - dropout * 0.5)
        a2_d = a2 * mask2

        z3 = np.clip((a2_d @ W3 + b3).ravel(), -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z3))

        # Backprop
        dz3 = (sw_tr * (p - y_tr) / len(y_tr))[:, None]
        gW3 = a2_d.T @ dz3 + l2 * W3
        gb3 = np.sum(dz3, axis=0)

        da2 = (dz3 @ W3.T) * mask2
        dz2 = da2 * _silu_grad(z2)
        gW2 = a1_d.T @ dz2 + l2 * W2
        gb2 = np.sum(dz2, axis=0)

        da1 = (dz2 @ W2.T) * mask1
        dz1 = da1 * _silu_grad(z1)
        gW1 = X_tr.T @ dz1 + l2 * W1
        gb1 = np.sum(dz1, axis=0)

        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        for idx, (param, g) in enumerate(zip(params, grads)):
            m_adam[idx] = 0.9 * m_adam[idx] + 0.1 * g
            v_adam[idx] = 0.999 * v_adam[idx] + 0.001 * (g ** 2)
            mh = m_adam[idx] / (1.0 - 0.9 ** ep)
            vh = v_adam[idx] / (1.0 - 0.999 ** ep)
            param -= cur_lr * mh / (np.sqrt(vh) + 1e-8)

        # Internal early stopping check
        vz1 = _silu(X_va @ W1 + b1)
        vz2 = _silu(vz1 @ W2 + b2)
        vz3 = np.clip((vz2 @ W3 + b3).ravel(), -30.0, 30.0)
        vp = 1.0 / (1.0 + np.exp(-vz3))
        vloss = -float(np.mean(y_va * np.log(vp + 1e-12) + (1.0 - y_va) * np.log(1.0 - vp + 1e-12)))
        if vloss < best_va_loss:
            best_va_loss = vloss
            best_snapshot = [p.copy() for p in params]

    W1, b1, W2, b2, W3, b3 = best_snapshot
    return {
        "W1": np.round(W1, 6).tolist(),
        "b1": np.round(b1, 6).tolist(),
        "W2": np.round(W2, 6).tolist(),
        "b2": np.round(b2, 6).tolist(),
        "W3": np.round(W3, 6).tolist(),
        "b3": np.round(b3, 6).tolist(),
    }


def predict_mlp_v3(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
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


def _fit_tree(
    X: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    depth: int,
    max_depth: int,
    thresholds: list[np.ndarray],
    l2_leaf: float = 10.0,
    min_child_hess: float = 8.0,
    rng: np.random.Generator | None = None,
    col_subsample: float = 0.75,
) -> dict[str, Any]:
    g_sum = float(np.sum(grad))
    h_sum = float(np.sum(hess))
    leaf_val = -g_sum / (h_sum + l2_leaf)

    if depth >= max_depth or len(grad) < 25 or h_sum < 2 * min_child_hess:
        return {"leaf": round(leaf_val, 6)}

    n_cols = X.shape[1]
    cols = rng.choice(n_cols, size=max(1, int(n_cols * col_subsample)), replace=False) if rng is not None else range(n_cols)

    base_gain = (g_sum ** 2) / (h_sum + l2_leaf)
    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0

    for j in cols:
        col_vals = X[:, j]
        for thr in thresholds[j]:
            left_m = col_vals <= thr
            hl = float(np.sum(hess[left_m]))
            hr = h_sum - hl
            if hl < min_child_hess or hr < min_child_hess:
                continue
            gl = float(np.sum(grad[left_m]))
            gr = g_sum - gl
            gain = ((gl ** 2) / (hl + l2_leaf)) + ((gr ** 2) / (hr + l2_leaf)) - base_gain
            if gain > best_gain:
                best_gain = gain
                best_feat = int(j)
                best_thr = float(thr)

    if best_feat == -1 or best_gain <= 1e-3:
        return {"leaf": round(leaf_val, 6)}

    left_mask = X[:, best_feat] <= best_thr
    right_mask = ~left_mask
    return {
        "feat": best_feat,
        "thr": round(best_thr, 6),
        "left": _fit_tree(X[left_mask], grad[left_mask], hess[left_mask], depth + 1, max_depth, thresholds, l2_leaf, min_child_hess, rng, col_subsample),
        "right": _fit_tree(X[right_mask], grad[right_mask], hess[right_mask], depth + 1, max_depth, thresholds, l2_leaf, min_child_hess, rng, col_subsample),
    }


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


def train_gbdt_v3(
    X: np.ndarray,
    y: np.ndarray,
    n_trees: int = 85,
    max_depth: int = 3,
    learning_rate: float = 0.08,
    l2_leaf: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compact regularized depth-3 GBDT (Newton logistic boosting) in pure NumPy."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    n_pos = max(1.0, float(np.sum(y == 1)))
    n_neg = max(1.0, float(np.sum(y == 0)))
    sw = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    qs = np.linspace(5, 95, 19)
    thresholds = [np.unique(np.percentile(X[:, j], qs)) for j in range(d)]

    raw_f = np.zeros(n, dtype=np.float64)
    trees = []
    for _ in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(raw_f, -25.0, 25.0)))
        grad = sw * (p - y)
        hess = sw * p * (1.0 - p) + 1e-6
        # Subsample 80% rows per tree for variance reduction
        sub = rng.random(n) < 0.80
        tree = _fit_tree(X[sub], grad[sub], hess[sub], 0, max_depth, thresholds, l2_leaf=l2_leaf, rng=rng)
        raw_f += learning_rate * _eval_tree(X, tree)
        trees.append(tree)

    return {"learning_rate": learning_rate, "base_score": 0.0, "trees": trees}


def predict_gbdt_v3(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    lr = float(model["learning_rate"])
    raw = np.full(X.shape[0], float(model.get("base_score", 0.0)), dtype=np.float64)
    for tree in model["trees"]:
        raw += lr * _eval_tree(X, tree)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -35.0, 35.0)))


def build_v3_predictor(artifact: dict[str, Any]):
    """Returns a fast inference function text -> detailed V3 dict (compatible with 5-state engine)."""
    mean = np.asarray(artifact["dense_mean"], dtype=np.float64)
    std = np.asarray(artifact["dense_std"], dtype=np.float64)
    safe_std = np.where(std > 1e-8, std, 1.0)
    n_dense = len(DENSE_V3_NAMES)

    ens_w = artifact["ensemble_weights"]  # {"m1": float, "m2": float, "m3": float}
    cal_type = artifact.get("calibrator_type", "platt")
    platt_s = float(artifact.get("platt_scale", 1.0))
    platt_b = float(artifact.get("platt_bias", 0.0))
    iso_x = artifact.get("iso_x", [])
    iso_y = artifact.get("iso_y", [])
    ai_threshold = float(artifact.get("ai_threshold", 0.65))
    human_threshold = float(artifact.get("human_threshold", 0.35))

    def _score_text_raw(txt: str) -> tuple[float, dict[str, Any]]:
        dense, syn_hash, stats = extract_v3_features(txt)
        dense_z = (dense - mean) / safe_std
        # Clip extreme outlier z-scores to prevent explosive OOD logits
        dense_z_clipped = np.clip(dense_z, -6.0, 6.0)
        ood_rms_z = float(np.sqrt(np.mean(dense_z ** 2)))

        X_comb = np.concatenate([dense_z_clipped, syn_hash])[None, :]
        X_dense = dense_z_clipped[None, :]

        p_m1 = float(predict_logreg(X_comb, artifact["m1_syntactic_lr"])[0])
        p_m2 = float(predict_mlp_v3(X_dense, artifact["m2_dense_mlp"])[0])
        # GBDT takes raw interpretable dense features + M1 syntactic probability!
        X_gbdt = np.concatenate([dense, [p_m1]])[None, :]
        p_m3 = float(predict_gbdt_v3(X_gbdt, artifact["m3_gbdt"])[0])

        raw_blend = ens_w["m1"] * p_m1 + ens_w["m2"] * p_m2 + ens_w["m3"] * p_m3
        if cal_type == "isotonic" and iso_x:
            cal_p = apply_isotonic_knots(raw_blend, iso_x, iso_y)
        else:
            cal_p = apply_platt_scaling(raw_blend, platt_s, platt_b)

        # Conservative shrinking on extreme OOD dense features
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

    def predict_document(raw_text: str, threshold_override: float | None = None) -> dict[str, Any]:
        ai_thr = ai_threshold if threshold_override is None else float(threshold_override)
        hu_thr = min(human_threshold, 1.0 - ai_thr)

        prep = preprocess_v3(raw_text)
        q = prep.quality
        if not q.valid:
            return {
                "classification": "Unable to analyse",
                "calibrated_probability": None,
                "uncertainty_interval": None,
                "evidence_quality": "Insufficient",
                "provider_agreement": "Unavailable",
                "word_count": q.word_count,
                "char_count": q.char_count,
                "quality": q.__dict__,
            }

        # Strict language gate: non-English inputs stay neutral (0.50) and abstain cleanly
        if not q.language_supported:
            return {
                "classification": "Inconclusive",
                "calibrated_probability": 0.50,
                "uncertainty_interval": [0.10, 0.90],
                "evidence_quality": "Low",
                "provider_agreement": "Language Abstention",
                "word_count": q.word_count,
                "char_count": q.char_count,
                "submodel_spread": 0.0,
                "ood_rms_z": 0.0,
                "quality": q.__dict__,
            }

        cal_p, meta = _score_text_raw(prep.analysis_text)
        spread = meta["submodel_spread"]
        ood_z = meta["ood_rms_z"]

        # Chunk-level check on longer texts (>=160 words) for mixed-authorship signals
        seg_scores = []
        if q.word_count >= 160:
            words = prep.analysis_text.split()
            mid = len(words) // 2
            c1, _ = _score_text_raw(" ".join(words[:mid]))
            c2, _ = _score_text_raw(" ".join(words[mid:]))
            seg_scores = [c1, c2]
        seg_spread = (max(seg_scores) - min(seg_scores)) if len(seg_scores) == 2 else 0.0
        has_mixed_chunks = (
            len(seg_scores) == 2 and seg_spread >= 0.34 and max(seg_scores) >= 0.62 and min(seg_scores) <= 0.40
        )

        # Conservative uncertainty half-width
        len_margin = 0.22 / math.sqrt(max(1.0, q.word_count / 35.0))
        half_w = min(0.40, max(0.06, len_margin + 0.45 * max(spread, seg_spread * 0.4) + max(0.0, (ood_z - 2.0) * 0.05)))
        ci_low = round(max(0.0, cal_p - half_w), 4)
        ci_high = round(min(1.0, cal_p + half_w), 4)

        agreement = "High" if spread <= 0.14 else ("Moderate" if spread <= 0.28 else "Low")

        # 5-State Conservative Decision System prioritizing low false positives
        if has_mixed_chunks:
            classification = "Mixed indicators"
        elif ood_z > 3.2 and cal_p < 0.85 and cal_p > 0.15:
            classification = "Inconclusive"
        elif spread >= 0.32:
            classification = "Mixed indicators" if 0.38 <= cal_p <= 0.65 else "Inconclusive"
        elif q.evidence_level == "Low" and 0.22 <= cal_p <= max(0.80, ai_thr + 0.10):
            classification = "Inconclusive"
        elif q.quote_ratio > 0.55 and cal_p < 0.82:
            classification = "Inconclusive"
        elif cal_p >= ai_thr:
            classification = "AI indicators detected"
        elif cal_p <= hu_thr:
            classification = "Human indicators detected"
        else:
            classification = "Inconclusive"

        return {
            "classification": classification,
            "calibrated_probability": round(cal_p, 4),
            "uncertainty_interval": [ci_low, ci_high],
            "evidence_quality": q.evidence_level,
            "provider_agreement": agreement,
            "word_count": q.word_count,
            "char_count": q.char_count,
            "quality": q.__dict__,
            **meta,
        }

    return predict_document
