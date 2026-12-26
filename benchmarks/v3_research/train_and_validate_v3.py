"""
Dutton AI Detector 3.0 — Phase 5 & Phase 6: Training, Calibration, LOCO Robustness & Model Selection
Runs strictly on benchmarks/data_v3/train.jsonl and benchmarks/data_v3/calibration.jsonl ONLY.
NEVER reads or touches locked_test.jsonl.

Runs two separate research tracks:
  - Track A: Tier A only (MIT / CC-BY-4.0 / Apache-2.0 -> 2,917 train, 759 calibration)
  - Track B: Tier A + Tier B (+ CC-BY-SA ShareAlike -> 3,856 train, 993 calibration)
"""

import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.v3_research.features_v3 import DENSE_V3_NAMES, HASH_DIM_V3, extract_v3_features
from benchmarks.v3_research.models_v3 import (
    apply_isotonic_knots,
    build_v3_predictor,
    fit_isotonic_pava,
    predict_gbdt_v3,
    predict_logreg,
    predict_mlp_v3,
    train_gbdt_v3,
    train_logreg_lbfgs,
    train_mlp_v3,
)
from benchmarks.v3_research.preprocessing_v3 import preprocess_v3
from detector.v2.calibration import apply_platt_scaling, compute_auroc, compute_brier_score, compute_ece, fit_platt_scaling

DATA_DIR = os.path.join(ROOT, "benchmarks", "data_v3")
MODELS_DIR = os.path.join(ROOT, "benchmarks", "models_v3")
DOCS_DIR = os.path.join(ROOT, "docs")
os.makedirs(MODELS_DIR, exist_ok=True)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    ranks = np.arange(1, len(ys) + 1)
    return float(np.sum((tp / ranks)[ys == 1]) / n_pos)


def quick_metrics(probs: np.ndarray, y: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    preds = (probs >= thr).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    f1 = (2 * pr * rc) / max(1e-12, pr + rc)
    auroc = compute_auroc(probs, y) or 0.0
    auprc = compute_auprc(y, probs)
    brier = compute_brier_score(probs, y)
    ece, _ = compute_ece(probs, y, 10)
    return {
        "n": int(len(y)),
        "accuracy": round((tp + tn) / max(1, len(y)), 4),
        "precision": round(pr, 4),
        "recall": round(rc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
    }


def load_track_rows(split_file: str, allowed_cu: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pure, mixed = [], []
    with open(os.path.join(DATA_DIR, split_file), "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["commercial_use"] not in allowed_cu:
                continue
            if r["authorship"] in ("human", "ai"):
                pure.append(r)
            else:
                mixed.append(r)
    return pure, mixed


def extract_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_list, h_list, y_list = [], [], []
    for r in rows:
        prep = preprocess_v3(r["text"])
        txt = prep.analysis_text if prep.analysis_text else r["text"]
        dense, syn_hash, _ = extract_v3_features(txt)
        d_list.append(dense)
        h_list.append(syn_hash)
        y_list.append(1 if r["authorship"] == "ai" else 0)
    return np.vstack(d_list), np.vstack(h_list), np.asarray(y_list, dtype=np.int64)


def oof_m1_predictions(
    X_dense_z: np.ndarray,
    X_hash: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    l2_dense: float,
    l2_hash: float,
    n_folds: int = 5,
) -> np.ndarray:
    """5-fold GroupKFold OOF probabilities for M1 so GBDT never sees in-sample M1 leaks."""
    n = len(y)
    n_dense = X_dense_z.shape[1]
    X_comb = np.hstack([X_dense_z, X_hash])
    l2_vec = np.empty(X_comb.shape[1], dtype=np.float64)
    l2_vec[:n_dense] = l2_dense
    l2_vec[n_dense:] = l2_hash

    fold_ids = np.array([int(hashlib.blake2b(g.encode("utf-8"), digest_size=4).hexdigest(), 16) % n_folds for g in groups])
    oof = np.zeros(n, dtype=np.float64)
    for k in range(n_folds):
        va = (fold_ids == k)
        tr = ~va
        if not np.any(va) or np.sum(y[tr] == 1) < 5 or np.sum(y[tr] == 0) < 5:
            continue
        mod = train_logreg_lbfgs(X_comb[tr], y[tr], l2_vec)
        oof[va] = predict_logreg(X_comb[va], mod)
    return oof


def run_loco_validation(rows_tr: list[dict[str, Any]], X_d: np.ndarray, X_h: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Leave-One-Category-Out robustness inside train.jsonl ONLY."""
    cats = np.array([r["writing_category"] for r in rows_tr])
    en_mask = np.array([r["language"] == "en" for r in rows_tr])
    n_dense = X_d.shape[1]
    loco_results: dict[str, Any] = {}

    for target_cat in ("business", "creative", "technical_scientific", "news"):
        te = (cats == target_cat) & en_mask
        tr = (~te) & en_mask
        if np.sum(y[te] == 0) < 20 or np.sum(y[te] == 1) < 20:
            continue
        mu = np.mean(X_d[tr], axis=0)
        sd = np.where(np.std(X_d[tr], axis=0) > 1e-8, np.std(X_d[tr], axis=0), 1.0)
        Xd_tr = np.clip((X_d[tr] - mu) / sd, -6.0, 6.0)
        Xd_te = np.clip((X_d[te] - mu) / sd, -6.0, 6.0)

        # Compare M0 (dense LR), M1 (syntactic LR), M2 (MLP), M3 (GBDT) on unseen domain!
        l2_d = np.full(n_dense, 0.02)
        m0 = train_logreg_lbfgs(Xd_tr, y[tr], l2_d)
        p0 = predict_logreg(Xd_te, m0)

        l2_c = np.concatenate([np.full(n_dense, 0.02), np.full(HASH_DIM_V3, 0.06)])
        m1 = train_logreg_lbfgs(np.hstack([Xd_tr, X_h[tr]]), y[tr], l2_c)
        p1 = predict_logreg(np.hstack([Xd_te, X_h[te]]), m1)

        m2 = train_mlp_v3(Xd_tr, y[tr], h1=48, h2=16, l2=0.02, epochs=180)
        p2 = predict_mlp_v3(Xd_te, m2)

        m3 = train_gbdt_v3(np.hstack([X_d[tr], np.zeros((np.sum(tr), 1))]), y[tr], n_trees=70, max_depth=3)
        p3 = predict_gbdt_v3(np.hstack([X_d[te], np.zeros((np.sum(te), 1))]), m3)

        p_ens = 0.35 * p1 + 0.35 * p2 + 0.30 * p3
        loco_results[target_cat] = {
            "n": int(np.sum(te)),
            "m0_dense_auroc": round(compute_auroc(p0, y[te]) or 0.0, 4),
            "m1_syn_auroc": round(compute_auroc(p1, y[te]) or 0.0, 4),
            "m2_mlp_auroc": round(compute_auroc(p2, y[te]) or 0.0, 4),
            "m3_gbdt_auroc": round(compute_auroc(p3, y[te]) or 0.0, 4),
            "ens_auroc": round(compute_auroc(p_ens, y[te]) or 0.0, 4),
            "ens_fpr_0_65": round(float(np.mean(p_ens[y[te] == 0] >= 0.65)), 4),
            "ens_rec_0_65": round(float(np.mean(p_ens[y[te] == 1] >= 0.65)), 4),
        }
        print(f"  LOCO [{target_cat:20s}] n={np.sum(te)}: M0={loco_results[target_cat]['m0_dense_auroc']} | M1={loco_results[target_cat]['m1_syn_auroc']} | M2={loco_results[target_cat]['m2_mlp_auroc']} | M3={loco_results[target_cat]['m3_gbdt_auroc']} | ENS={loco_results[target_cat]['ens_auroc']}", flush=True)
    return loco_results


def run_track(track_name: str, allowed_cu: set[str]) -> dict[str, Any]:
    print(f"\n================ {track_name} ================", flush=True)
    tr_pure, tr_mixed = load_track_rows("train.jsonl", allowed_cu)
    ca_pure, ca_mixed = load_track_rows("calibration.jsonl", allowed_cu)
    print(f"Rows loaded: train_pure={len(tr_pure)} (H={sum(1 for r in tr_pure if r['authorship']=='human')}, AI={sum(1 for r in tr_pure if r['authorship']=='ai')}), cal_pure={len(ca_pure)}, cal_mixed={len(ca_mixed)}", flush=True)

    # Filter binary training ONLY to English prose (languages lacking AI examples like pa should never distort English weights; non-EN handled by strict language gate!)
    tr_en = [r for r in tr_pure if r["language"] == "en"]
    ca_en = [r for r in ca_pure if r["language"] == "en"]

    Xd_tr, Xh_tr, y_tr = extract_matrix(tr_en)
    Xd_ca, Xh_ca, y_ca = extract_matrix(ca_en)

    n_dense = Xd_tr.shape[1]
    mean = np.mean(Xd_tr, axis=0)
    std = np.where(np.std(Xd_tr, axis=0) > 1e-8, np.std(Xd_tr, axis=0), 1.0)
    Xd_tr_z = np.clip((Xd_tr - mean) / std, -6.0, 6.0)
    Xd_ca_z = np.clip((Xd_ca - mean) / std, -6.0, 6.0)

    # LOCO generalization check on Track A train
    loco_res = run_loco_validation(tr_en, Xd_tr, Xh_tr, y_tr) if track_name == "TRACK_A" else {}

    candidates = []

    # 1. M0 Dense LR sweep on calibration
    best_m0, best_m0_obj, best_m0_p = None, -1e9, None
    for l2d in (0.005, 0.02, 0.08, 0.25):
        m0 = train_logreg_lbfgs(Xd_tr_z, y_tr, np.full(n_dense, l2d))
        p0 = predict_logreg(Xd_ca_z, m0)
        met = quick_metrics(p0, y_ca, 0.5)
        obj = met["auroc"] - 0.3 * met["brier"]
        if obj > best_m0_obj:
            best_m0_obj, best_m0, best_m0_p = obj, (l2d, m0, met), p0
    candidates.append({"track": track_name, "model": f"M0_Dense_LR(l2={best_m0[0]})", **best_m0[2]})
    print(f"  M0 Dense LR: {best_m0[2]}", flush=True)

    # 2. M1 Syntactic + Char LR sweep on calibration
    best_m1, best_m1_obj, best_m1_p = None, -1e9, None
    X_comb_tr = np.hstack([Xd_tr_z, Xh_tr])
    X_comb_ca = np.hstack([Xd_ca_z, Xh_ca])
    for l2d, l2h in [(0.01, 0.03), (0.02, 0.06), (0.04, 0.12), (0.08, 0.25)]:
        l2_v = np.concatenate([np.full(n_dense, l2d), np.full(HASH_DIM_V3, l2h)])
        m1 = train_logreg_lbfgs(X_comb_tr, y_tr, l2_v)
        p1 = predict_logreg(X_comb_ca, m1)
        met = quick_metrics(p1, y_ca, 0.5)
        obj = met["auroc"] - 0.3 * met["brier"]
        if obj > best_m1_obj:
            best_m1_obj, best_m1, best_m1_p = obj, ((l2d, l2h), m1, met), p1
    candidates.append({"track": track_name, "model": f"M1_Syntactic_LR(l2={best_m1[0]})", **best_m1[2]})
    print(f"  M1 Syntactic LR: {best_m1[2]}", flush=True)

    # 3. M2 Residual SiLU MLP sweep on calibration
    best_m2, best_m2_obj, best_m2_p = None, -1e9, None
    for h1, h2, l2_nn in [(48, 16, 0.015), (64, 24, 0.025), (32, 16, 0.04)]:
        m2 = train_mlp_v3(Xd_tr_z, y_tr, h1=h1, h2=h2, l2=l2_nn, epochs=220)
        p2 = predict_mlp_v3(Xd_ca_z, m2)
        met = quick_metrics(p2, y_ca, 0.5)
        obj = met["auroc"] - 0.3 * met["brier"]
        if obj > best_m2_obj:
            best_m2_obj, best_m2, best_m2_p = obj, ((h1, h2, l2_nn), m2, met), p2
    candidates.append({"track": track_name, "model": f"M2_SiLU_MLP{best_m2[0]}", **best_m2[2]})
    print(f"  M2 SiLU MLP: {best_m2[2]}", flush=True)

    # 4. M3 GBDT Depth-3 using honest 5-fold Group-OOF M1 feature!
    groups_tr = [r["group_id"] for r in tr_en]
    m1_oof = oof_m1_predictions(Xd_tr_z, Xh_tr, y_tr, groups_tr, best_m1[0][0], best_m1[0][1], n_folds=5)
    X_gbdt_tr = np.hstack([Xd_tr, m1_oof[:, None]])
    X_gbdt_ca = np.hstack([Xd_ca, best_m1_p[:, None]])
    best_m3, best_m3_obj, best_m3_p = None, -1e9, None
    for nt, lr_t, l2_leaf in [(75, 0.07, 12.0), (95, 0.06, 18.0)]:
        m3 = train_gbdt_v3(X_gbdt_tr, y_tr, n_trees=nt, max_depth=3, learning_rate=lr_t, l2_leaf=l2_leaf)
        p3 = predict_gbdt_v3(X_gbdt_ca, m3)
        met = quick_metrics(p3, y_ca, 0.5)
        obj = met["auroc"] - 0.3 * met["brier"]
        if obj > best_m3_obj:
            best_m3_obj, best_m3, best_m3_p = obj, ((nt, lr_t, l2_leaf), m3, met), p3
    candidates.append({"track": track_name, "model": f"M3_GBDT{best_m3[0]}", **best_m3[2]})
    print(f"  M3 GBDT: {best_m3[2]}", flush=True)

    # 5. Select Ensemble Blend + Calibration (Platt vs Isotonic) cleanly on calibration split
    best_blend = None
    best_blend_auroc = -1.0
    for w1, w2, w3 in [(0.30, 0.35, 0.35), (0.35, 0.30, 0.35), (0.25, 0.35, 0.40), (0.20, 0.25, 0.55)]:
        p_raw = w1 * best_m1_p + w2 * best_m2_p + w3 * best_m3_p
        auc = compute_auroc(p_raw, y_ca) or 0.0
        if auc > best_blend_auroc:
            best_blend_auroc = auc
            best_blend = ({"m1": w1, "m2": w2, "m3": w3}, p_raw)

    ens_w, p_ens_raw = best_blend
    platt_s, platt_b = fit_platt_scaling(p_ens_raw, y_ca)
    p_platt = np.array([apply_platt_scaling(float(p), platt_s, platt_b) for p in p_ens_raw])
    iso_x, iso_y = fit_isotonic_pava(p_ens_raw, y_ca)
    p_iso = np.array([apply_isotonic_knots(float(p), iso_x, iso_y) for p in p_ens_raw])

    met_raw = quick_metrics(p_ens_raw, y_ca, 0.5)
    met_platt = quick_metrics(p_platt, y_ca, 0.5)
    met_iso = quick_metrics(p_iso, y_ca, 0.5)
    # Use Platt calibration unless isotonic clearly improves ECE without overfitting steps (Platt is smoother & generalizes across domains!)
    chosen_cal = "platt" if met_platt["ece"] <= met_iso["ece"] + 0.015 else "isotonic"
    p_cal_final = p_platt if chosen_cal == "platt" else p_iso
    met_final = met_platt if chosen_cal == "platt" else met_iso
    candidates.append({"track": track_name, "model": f"V3_Ensemble_Calibrated({chosen_cal})", **met_final})
    print(f"  Ensemble Blend={ens_w} | Raw ECE={met_raw['ece']} | Platt ECE={met_platt['ece']} Brier={met_platt['brier']} | Iso ECE={met_iso['ece']} -> Selected: {chosen_cal} | AUROC={met_final['auroc']}", flush=True)

    # 6. Threshold sweep strictly on calibration.jsonl using 5-state decision system
    artifact = {
        "model_version": f"dutton-v3-{track_name.lower()}-1.0",
        "track": track_name,
        "train_samples_pure_en": int(len(tr_en)),
        "cal_samples_pure_en": int(len(ca_en)),
        "dense_features": DENSE_V3_NAMES,
        "hash_dim": HASH_DIM_V3,
        "dense_mean": [round(float(x), 6) for x in mean],
        "dense_std": [round(float(x), 6) for x in std],
        "m1_syntactic_lr": best_m1[1],
        "m2_dense_mlp": best_m2[1],
        "m3_gbdt": best_m3[1],
        "ensemble_weights": ens_w,
        "calibrator_type": chosen_cal,
        "platt_scale": round(platt_s, 6),
        "platt_bias": round(platt_b, 6),
        "iso_x": iso_x,
        "iso_y": iso_y,
        "ai_threshold": 0.65,
        "human_threshold": 0.35,
    }

    predictor = build_v3_predictor(artifact)
    cal_outputs = [predictor(r["text"]) for r in ca_pure]

    thresh_sweep = []
    chosen_thr = 0.65
    best_thr_score = -1e9
    for thr in (0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75, 0.80):
        # Evaluate discrete 5-state outcome at this AI threshold on calibration.jsonl
        tp = fp = fn = tn = inc_h = inc_a = mix_h = mix_a = 0
        # Also evaluate pure score >= thr vs discrete 5-state!
        for r, _ in zip(ca_pure, cal_outputs):
            out = predictor(r["text"], threshold_override=thr)
            cls = out["classification"]
            is_ai = (r["authorship"] == "ai")
            if cls == "AI indicators detected":
                if is_ai: tp += 1
                else: fp += 1
            elif cls == "Human indicators detected":
                if is_ai: fn += 1
                else: tn += 1
            elif cls == "Inconclusive":
                if is_ai: inc_a += 1
                else: inc_h += 1
            elif cls == "Mixed indicators":
                if is_ai: mix_a += 1
                else: mix_h += 1

        n_h = sum(1 for r in ca_pure if r["authorship"] == "human")
        n_a = sum(1 for r in ca_pure if r["authorship"] == "ai")
        disc_fpr = fp / max(1, n_h)
        disc_rec = tp / max(1, n_a)
        inc_rate = (inc_h + inc_a + mix_h + mix_a) / max(1, len(ca_pure))
        row_t = {
            "threshold": thr,
            "discrete_fpr": round(disc_fpr, 4),
            "discrete_recall": round(disc_rec, 4),
            "discrete_precision": round(tp / max(1, tp + fp), 4),
            "inconclusive_or_mixed_rate": round(inc_rate, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }
        thresh_sweep.append(row_t)
        # Prioritize low FPR <= 0.12 while avoiding excessive abstention
        if disc_fpr <= 0.13 and inc_rate <= 0.45:
            score_obj = disc_rec - 1.5 * disc_fpr - 0.15 * inc_rate
            if score_obj > best_thr_score:
                best_thr_score = score_obj
                chosen_thr = thr

    artifact["ai_threshold"] = chosen_thr
    artifact["human_threshold"] = round(max(0.25, min(0.40, 1.0 - chosen_thr)), 2)

    out_model_path = os.path.join(MODELS_DIR, f"v3_{track_name.lower()}.json")
    with open(out_model_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    size_kb = os.path.getsize(out_model_path) / 1024.0
    print(f"  Frozen {out_model_path} ({size_kb:.1f} KB) | Selected threshold={chosen_thr}", flush=True)

    return {
        "track": track_name,
        "artifact_path": out_model_path,
        "artifact_kb": round(size_kb, 1),
        "candidates": candidates,
        "calibration_metrics": {"raw": met_raw, "platt": met_platt, "isotonic": met_iso},
        "threshold_sweep_calibration": thresh_sweep,
        "chosen_threshold": chosen_thr,
        "loco_internal_train": loco_res,
    }


def main() -> None:
    res_a = run_track("TRACK_A", {"Yes"})
    res_b = run_track("TRACK_B", {"Yes", "Yes (ShareAlike)"})

    summary = {"TRACK_A": res_a, "TRACK_B": res_b}
    with open(os.path.join(DATA_DIR, "v3_phase5_6_validation.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Also write docs/V3_MODEL_COMPARISON.csv covering Track A & Track B candidates on calibration split
    cols = ["track", "model", "n", "accuracy", "precision", "recall", "fpr", "fnr", "f1", "auroc", "auprc", "brier", "ece"]
    with open(os.path.join(DOCS_DIR, "V3_MODEL_COMPARISON.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in res_a["candidates"] + res_b["candidates"]:
            w.writerow(c)

    print("\nSaved Phase 5-6 validation summary and docs/V3_MODEL_COMPARISON.csv", flush=True)


if __name__ == "__main__":
    main()
