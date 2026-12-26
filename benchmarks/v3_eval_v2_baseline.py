"""
Dutton AI Detector 3.0 — Phase 3/4 Unchanged V2 Baseline Evaluation
Evaluates the untouched V2 model (detector.v2.pipeline.TextDetectionPipelineV2)
against the locked 2,500-document test set (benchmarks/data_v3/locked_test.jsonl).

Does NOT train, tune, recalibrate, or modify V2 in any way.
"""

import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from detector.v2.calibration import compute_auroc, compute_brier_score, compute_ece
from detector.v2.pipeline import TextDetectionPipelineV2


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact average precision (AUPRC) sorted descending by predicted probability."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted == 1)
    ranks = np.arange(1, len(y_sorted) + 1)
    prec_at_k = tp_cum / ranks
    return float(np.sum(prec_at_k[y_sorted == 1]) / n_pos)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data_v3")
DOCS_DIR = os.path.join(ROOT, "docs")
LOCKED_TEST_PATH = os.path.join(DATA_DIR, "locked_test.jsonl")
MODEL_WEIGHTS_PATH = os.path.join(ROOT, "detector", "v2", "model_weights.json")

STATES = [
    "AI indicators detected",
    "Human indicators detected",
    "Mixed indicators",
    "Inconclusive",
    "Unable to analyse",
]


def sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def binary_metrics_with_ci(probs: np.ndarray, labels: np.ndarray, threshold: float, n_boot: int = 1200) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    preds = (p >= threshold).astype(np.int64)

    tp = int(np.sum((preds == 1) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    n = len(y)

    acc = (tp + tn) / max(1, n)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    f1 = (2.0 * prec * rec) / max(1e-12, prec + rec)

    has_both = bool(np.any(y == 1) and np.any(y == 0))
    auroc = compute_auroc(p, y) if has_both else None
    auprc = compute_auprc(y, p) if has_both else None
    brier = compute_brier_score(p, y)
    ece, rel_bins = compute_ece(p, y, n_bins=10)

    # Stratified bootstrap CIs for composite metrics
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    boot_f1, boot_auroc, boot_auprc, boot_brier, boot_ece = [], [], [], [], []
    if has_both and len(pos_idx) >= 5 and len(neg_idx) >= 5:
        for _ in range(n_boot):
            bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            bi = np.concatenate([bp, bn])
            by = y[bi]
            bpr = p[bi]
            bpred = (bpr >= threshold).astype(np.int64)
            btp = int(np.sum((bpred == 1) & (by == 1)))
            bfp = int(np.sum((bpred == 1) & (by == 0)))
            bfn = int(np.sum((bpred == 0) & (by == 1)))
            pr_b = btp / max(1, btp + bfp)
            rc_b = btp / max(1, btp + bfn)
            boot_f1.append((2 * pr_b * rc_b) / max(1e-12, pr_b + rc_b))
            a_b = compute_auroc(bpr, by)
            if a_b is not None:
                boot_auroc.append(a_b)
            boot_auprc.append(compute_auprc(by, bpr))
            boot_brier.append(compute_brier_score(bpr, by))
            e_b, _ = compute_ece(bpr, by, n_bins=10)
            boot_ece.append(e_b)

    def _ci_list(arr: list[float]) -> list[float] | None:
        if not arr:
            return None
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n": int(n),
        "n_human": int(np.sum(y == 0)),
        "n_ai": int(np.sum(y == 1)),
        "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round(acc, 4),
        "accuracy_ci95": wilson_ci(tp + tn, n),
        "precision": round(prec, 4),
        "precision_ci95": wilson_ci(tp, tp + fp),
        "recall": round(rec, 4),
        "recall_ci95": wilson_ci(tp, tp + fn),
        "fpr": round(fpr, 4),
        "fpr_ci95": wilson_ci(fp, fp + tn),
        "fnr": round(fnr, 4),
        "fnr_ci95": wilson_ci(fn, fn + tp),
        "f1": round(f1, 4),
        "f1_ci95": _ci_list(boot_f1),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auroc_ci95": _ci_list(boot_auroc),
        "auprc": round(auprc, 4) if auprc is not None else None,
        "auprc_ci95": _ci_list(boot_auprc),
        "brier_score": round(brier, 4),
        "brier_ci95": _ci_list(boot_brier),
        "ece": round(ece, 4),
        "ece_ci95": _ci_list(boot_ece),
        "reliability_diagram": rel_bins,
    }


def summarize_group_slice(items: list[dict[str, Any]], threshold: float = 0.62) -> dict[str, Any]:
    states = Counter(r["classification"] for r in items)
    n = len(items)
    pure = [r for r in items if r["authorship"] in ("human", "ai")]
    h_items = [r for r in pure if r["authorship"] == "human"]
    a_items = [r for r in pure if r["authorship"] == "ai"]

    res: dict[str, Any] = {
        "n_total": n,
        "n_human": len(h_items),
        "n_ai": len(a_items),
        "state_counts": {st: states[st] for st in STATES},
        "human_discrete_ai_flagged": sum(1 for r in h_items if r["classification"] == "AI indicators detected"),
        "human_discrete_inconclusive": sum(1 for r in h_items if r["classification"] == "Inconclusive"),
        "human_discrete_mixed": sum(1 for r in h_items if r["classification"] == "Mixed indicators"),
        "human_discrete_human_flagged": sum(1 for r in h_items if r["classification"] == "Human indicators detected"),
        "ai_discrete_ai_flagged": sum(1 for r in a_items if r["classification"] == "AI indicators detected"),
        "ai_discrete_inconclusive": sum(1 for r in a_items if r["classification"] == "Inconclusive"),
        "ai_discrete_mixed": sum(1 for r in a_items if r["classification"] == "Mixed indicators"),
        "ai_discrete_human_flagged": sum(1 for r in a_items if r["classification"] == "Human indicators detected"),
        "human_prob_mean": round(statistics.mean([r["prob"] for r in h_items]), 4) if h_items else None,
        "ai_prob_mean": round(statistics.mean([r["prob"] for r in a_items]), 4) if a_items else None,
    }
    # Score threshold stats cleanly
    if h_items:
        res["human_fpr_at_0_50"] = round(sum(1 for r in h_items if r["prob"] >= 0.50) / len(h_items), 4)
        res["human_fpr_at_0_62"] = round(sum(1 for r in h_items if r["prob"] >= 0.62) / len(h_items), 4)
    else:
        res["human_fpr_at_0_50"] = None
        res["human_fpr_at_0_62"] = None
    if a_items:
        res["ai_recall_at_0_50"] = round(sum(1 for r in a_items if r["prob"] >= 0.50) / len(a_items), 4)
        res["ai_recall_at_0_62"] = round(sum(1 for r in a_items if r["prob"] >= 0.62) / len(a_items), 4)
    else:
        res["ai_recall_at_0_50"] = None
        res["ai_recall_at_0_62"] = None

    if len(h_items) >= 10 and len(a_items) >= 10:
        y = np.array([0 if r["authorship"] == "human" else 1 for r in pure], dtype=np.int64)
        p = np.array([r["prob"] for r in pure], dtype=np.float64)
        preds = (p >= threshold).astype(np.int64)
        tp = int(np.sum((preds == 1) & (y == 1)))
        fp = int(np.sum((preds == 1) & (y == 0)))
        fn = int(np.sum((preds == 0) & (y == 1)))
        tn = int(np.sum((preds == 0) & (y == 0)))
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        res["accuracy_at_0_62"] = round((tp + tn) / len(pure), 4)
        res["f1_at_0_62"] = round((2 * pr * rc) / max(1e-12, pr + rc), 4)
        res["auroc"] = round(compute_auroc(p, y) or 0.0, 4)
        res["auprc"] = round(compute_auprc(y, p), 4)
        res["ece"] = round(compute_ece(p, y, 10)[0], 4)
        res["brier"] = round(compute_brier_score(p, y), 4)
        res["sample_note"] = "Sufficient binary sample"
    else:
        res["accuracy_at_0_62"] = None
        res["f1_at_0_62"] = None
        res["auroc"] = None
        res["auprc"] = None
        res["ece"] = None
        res["brier"] = None
        res["sample_note"] = "Insufficient paired human/AI count (<10 per class)"
    return res


def summarize_mixed(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    probs = [r["prob"] for r in items]
    sc = Counter(r["classification"] for r in items)
    return {
        "n": n,
        "ai_indicator_count": sc["AI indicators detected"],
        "ai_indicator_rate": round(sc["AI indicators detected"] / max(1, n), 4),
        "human_indicator_count": sc["Human indicators detected"],
        "human_indicator_rate": round(sc["Human indicators detected"] / max(1, n), 4),
        "mixed_indicator_count": sc["Mixed indicators"],
        "mixed_indicator_rate": round(sc["Mixed indicators"] / max(1, n), 4),
        "inconclusive_count": sc["Inconclusive"],
        "inconclusive_rate": round(sc["Inconclusive"] / max(1, n), 4),
        "unable_count": sc["Unable to analyse"],
        "prob_mean": round(float(np.mean(probs)), 4) if probs else None,
        "prob_std": round(float(np.std(probs)), 4) if probs else None,
        "prob_p10": round(float(np.percentile(probs, 10)), 4) if probs else None,
        "prob_p25": round(float(np.percentile(probs, 25)), 4) if probs else None,
        "prob_median": round(float(np.percentile(probs, 50)), 4) if probs else None,
        "prob_p75": round(float(np.percentile(probs, 75)), 4) if probs else None,
        "prob_p90": round(float(np.percentile(probs, 90)), 4) if probs else None,
    }


def main() -> None:
    lt_sha, lt_bytes = sha256_file(LOCKED_TEST_PATH)
    mw_sha, mw_bytes = sha256_file(MODEL_WEIGHTS_PATH)
    rows = [json.loads(l) for l in open(LOCKED_TEST_PATH, "r", encoding="utf-8") if l.strip()]
    assert len(rows) == 2500, f"Expected 2500 locked test docs, found {len(rows)}"

    # Ensure zero external API calls during reproducible local baseline eval
    saved_hf = os.environ.pop("HF_TOKEN", None)
    pipe = TextDetectionPipelineV2()

    evaluated: list[dict[str, Any]] = []
    latencies: list[float] = []
    try:
        for r in rows:
            t0 = time.perf_counter()
            res = pipe.analyze(r["text"], use_cache=False, enable_external=False)
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)
            prob = float(res.calibrated_probability if res.calibrated_probability is not None else 0.5)
            top_sigs = sorted(res.signals, key=lambda s: abs(float(s.get("ai_score", 0.5)) - 0.5), reverse=True)[:2]
            evaluated.append({
                "doc_id": r["doc_id"],
                "authorship": r["authorship"],
                "original_source": r["original_source"],
                "language": r["language"],
                "writing_category": r["writing_category"],
                "word_count": r["word_count"],
                "length_bucket": r["length_bucket"],
                "ai_model": r["ai_model"],
                "editing_history": r["editing_history"],
                "is_unseen_holdout_model": bool(r.get("is_unseen_holdout_model")),
                "prob": prob,
                "classification": res.classification,
                "evidence_quality": res.evidence_quality,
                "uncertainty_interval": res.uncertainty_interval,
                "language_supported": res.quality.get("language_supported"),
                "explanation_head": res.explanation[0] if res.explanation else "",
                "top_signal_summary": "; ".join(f"{s['name']}={s['ai_score']}" for s in top_sigs),
                "latency_ms": round(ms, 3),
            })
    finally:
        if saved_hf is not None:
            os.environ["HF_TOKEN"] = saved_hf

    # Separate Pure Binary (1000 Human + 1000 AI) vs Mixed (250 + 250)
    pure = [x for x in evaluated if x["authorship"] in ("human", "ai")]
    pure_en = [x for x in pure if x["language"] == "en"]
    mixed_he_ai = [x for x in evaluated if x["authorship"] == "human_edited_ai"]
    mixed_ai_hu = [x for x in evaluated if x["authorship"] == "ai_assisted_human"]

    y_pure = np.array([0 if x["authorship"] == "human" else 1 for x in pure], dtype=np.int64)
    p_pure = np.array([x["prob"] for x in pure], dtype=np.float64)

    y_en = np.array([0 if x["authorship"] == "human" else 1 for x in pure_en], dtype=np.int64)
    p_en = np.array([x["prob"] for x in pure_en], dtype=np.float64)

    pure_at_050 = binary_metrics_with_ci(p_pure, y_pure, threshold=0.50)
    pure_at_062 = binary_metrics_with_ci(p_pure, y_pure, threshold=0.62)
    en_at_050 = binary_metrics_with_ci(p_en, y_en, threshold=0.50)
    en_at_062 = binary_metrics_with_ci(p_en, y_en, threshold=0.62)

    # 2x5 Discrete State Matrix on pure (1000H, 1000AI)
    pure_5state = {
        cls_true: dict(Counter(x["classification"] for x in pure if x["authorship"] == cls_true))
        for cls_true in ("human", "ai")
    }
    en_5state = {
        cls_true: dict(Counter(x["classification"] for x in pure_en if x["authorship"] == cls_true))
        for cls_true in ("human", "ai")
    }

    # Seen vs Unseen AI Models (against all 1000 human or 966 EN human)
    seen_ai = [x for x in pure if x["authorship"] == "ai" and not x["is_unseen_holdout_model"]]
    unseen_ai = [x for x in pure if x["authorship"] == "ai" and x["is_unseen_holdout_model"]]
    all_h = [x for x in pure if x["authorship"] == "human"]

    def _ai_vs_all_human(ai_subset: list[dict[str, Any]]) -> dict[str, Any]:
        comb = all_h + ai_subset
        yy = np.array([0 if x["authorship"] == "human" else 1 for x in comb], dtype=np.int64)
        pp = np.array([x["prob"] for x in comb], dtype=np.float64)
        return {
            "n_ai": len(ai_subset),
            "recall_0_50": round(sum(1 for x in ai_subset if x["prob"] >= 0.50) / max(1, len(ai_subset)), 4),
            "recall_0_62": round(sum(1 for x in ai_subset if x["prob"] >= 0.62) / max(1, len(ai_subset)), 4),
            "discrete_ai_flagged_rate": round(sum(1 for x in ai_subset if x["classification"] == "AI indicators detected") / max(1, len(ai_subset)), 4),
            "auroc_vs_1000h": round(compute_auroc(pp, yy) or 0.0, 4),
            "auprc_vs_1000h": round(compute_auprc(yy, pp), 4),
        }

    # Breakdowns
    by_category = {}
    for cat in sorted(set(x["writing_category"] for x in pure)):
        by_category[cat] = summarize_group_slice([x for x in pure if x["writing_category"] == cat])

    by_language = {}
    for lang in ("en", "hi", "pa"):
        by_language[lang] = summarize_group_slice([x for x in pure if x["language"] == lang])

    by_length = {}
    for lb in ("short", "medium", "long"):
        by_length[lb] = summarize_group_slice([x for x in pure if x["length_bucket"] == lb])

    by_source = {}
    for src in sorted(set(x["original_source"] for x in pure)):
        by_source[src] = summarize_group_slice([x for x in pure if x["original_source"] == src])

    by_ai_model = {}
    for mod in sorted(set(x["ai_model"] for x in pure if x["authorship"] == "ai")):
        sub = [x for x in pure if x["authorship"] == "ai" and x["ai_model"] == mod]
        by_ai_model[mod] = {
            "n": len(sub),
            "is_unseen_holdout": any(x["is_unseen_holdout_model"] for x in sub),
            "mean_prob": round(statistics.mean([x["prob"] for x in sub]), 4),
            "recall_0_50": round(sum(1 for x in sub if x["prob"] >= 0.50) / len(sub), 4),
            "recall_0_62": round(sum(1 for x in sub if x["prob"] >= 0.62) / len(sub), 4),
            "discrete_states": dict(Counter(x["classification"] for x in sub)),
        }

    # Mixed breakdowns
    mixed_overall = {
        "human_edited_ai": summarize_mixed(mixed_he_ai),
        "ai_assisted_human": summarize_mixed(mixed_ai_hu),
    }
    mixed_breakdown_rows: list[dict[str, Any]] = []
    mixed_breakdown_rows.append({"group_type": "authorship_overall", "group_value": "human_edited_ai", **mixed_overall["human_edited_ai"]})
    mixed_breakdown_rows.append({"group_type": "authorship_overall", "group_value": "ai_assisted_human", **mixed_overall["ai_assisted_human"]})

    for src in sorted(set(x["original_source"] for x in mixed_he_ai)):
        mixed_breakdown_rows.append({"group_type": "human_edited_ai_source", "group_value": src, **summarize_mixed([x for x in mixed_he_ai if x["original_source"] == src])})
    for mod in sorted(set(x["ai_model"] for x in mixed_he_ai)):
        mixed_breakdown_rows.append({"group_type": "human_edited_ai_model", "group_value": mod, **summarize_mixed([x for x in mixed_he_ai if x["ai_model"] == mod])})
    for cat in sorted(set(x["writing_category"] for x in mixed_ai_hu)):
        mixed_breakdown_rows.append({"group_type": "ai_assisted_human_category", "group_value": cat, **summarize_mixed([x for x in mixed_ai_hu if x["writing_category"] == cat])})

    # Top False Positives & False Negatives (metadata + top signal only, zero raw text)
    fps = sorted([x for x in pure if x["authorship"] == "human" and x["prob"] >= 0.62], key=lambda x: -x["prob"])
    fns = sorted([x for x in pure if x["authorship"] == "ai" and x["prob"] < 0.50], key=lambda x: x["prob"])

    # Export CSV deliverables cleanly
    with open(os.path.join(DOCS_DIR, "V2_CATEGORY_METRICS.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "category", "n_total", "n_human", "n_ai",
            "human_prob_mean", "ai_prob_mean",
            "human_fpr_0_50", "human_fpr_0_62",
            "ai_recall_0_50", "ai_recall_0_62",
            "accuracy_0_62", "f1_0_62", "auroc", "auprc", "ece", "brier",
            "human_discrete_ai_flagged", "human_discrete_inconclusive",
            "ai_discrete_ai_flagged", "ai_discrete_inconclusive", "sample_note",
        ])
        for cat, m in by_category.items():
            w.writerow([
                cat, m["n_total"], m["n_human"], m["n_ai"],
                m["human_prob_mean"], m["ai_prob_mean"],
                m["human_fpr_at_0_50"], m["human_fpr_at_0_62"],
                m["ai_recall_at_0_50"], m["ai_recall_at_0_62"],
                m["accuracy_at_0_62"], m["f1_at_0_62"], m["auroc"], m["auprc"], m["ece"], m["brier"],
                m["human_discrete_ai_flagged"], m["human_discrete_inconclusive"],
                m["ai_discrete_ai_flagged"], m["ai_discrete_inconclusive"], m["sample_note"],
            ])

    with open(os.path.join(DOCS_DIR, "V2_LANGUAGE_METRICS.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "language", "n_total", "n_human", "n_ai",
            "human_prob_mean", "ai_prob_mean",
            "human_fpr_0_50", "human_fpr_0_62",
            "ai_recall_0_50", "ai_recall_0_62",
            "human_discrete_ai_flagged", "human_discrete_inconclusive",
            "ai_discrete_ai_flagged", "ai_discrete_inconclusive",
            "accuracy_0_62", "auroc", "auprc", "ece", "brier", "sample_note",
        ])
        for lang, m in by_language.items():
            w.writerow([
                lang, m["n_total"], m["n_human"], m["n_ai"],
                m["human_prob_mean"], m["ai_prob_mean"],
                m["human_fpr_at_0_50"], m["human_fpr_at_0_62"],
                m["ai_recall_at_0_50"], m["ai_recall_at_0_62"],
                m["human_discrete_ai_flagged"], m["human_discrete_inconclusive"],
                m["ai_discrete_ai_flagged"], m["ai_discrete_inconclusive"],
                m["accuracy_at_0_62"], m["auroc"], m["auprc"], m["ece"], m["brier"], m["sample_note"],
            ])

    with open(os.path.join(DOCS_DIR, "V2_MIXED_AUTHORSHIP_RESULTS.csv"), "w", encoding="utf-8", newline="") as f:
        cols = [
            "group_type", "group_value", "n",
            "ai_indicator_count", "ai_indicator_rate",
            "human_indicator_count", "human_indicator_rate",
            "mixed_indicator_count", "mixed_indicator_rate",
            "inconclusive_count", "inconclusive_rate", "unable_count",
            "prob_mean", "prob_std", "prob_p10", "prob_p25", "prob_median", "prob_p75", "prob_p90",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in mixed_breakdown_rows:
            w.writerow(row)

    conf_matrices = {
        "locked_test_sha256": lt_sha,
        "model_weights_sha256": mw_sha,
        "model_version": "dutton-v2-logreg-cal-1.0",
        "pure_binary_n": len(pure),
        "binary_confusion_0_50": {
            "tn": pure_at_050["tn"], "fp": pure_at_050["fp"],
            "fn": pure_at_050["fn"], "tp": pure_at_050["tp"],
        },
        "binary_confusion_0_62": {
            "tn": pure_at_062["tn"], "fp": pure_at_062["fp"],
            "fn": pure_at_062["fn"], "tp": pure_at_062["tp"],
        },
        "pure_5_state_matrix": pure_5state,
        "english_only_binary_confusion_0_50": {
            "tn": en_at_050["tn"], "fp": en_at_050["fp"],
            "fn": en_at_050["fn"], "tp": en_at_050["tp"],
        },
        "english_only_binary_confusion_0_62": {
            "tn": en_at_062["tn"], "fp": en_at_062["fp"],
            "fn": en_at_062["fn"], "tp": en_at_062["tp"],
        },
        "english_only_5_state_matrix": en_5state,
        "mixed_authorship_5_state": {
            "human_edited_ai": dict(Counter(x["classification"] for x in mixed_he_ai)),
            "ai_assisted_human": dict(Counter(x["classification"] for x in mixed_ai_hu)),
        },
    }
    with open(os.path.join(DOCS_DIR, "V2_CONFUSION_MATRICES.json"), "w", encoding="utf-8") as f:
        json.dump(conf_matrices, f, indent=2)

    full_eval = {
        "integrity": {
            "git_commit_baseline": "a0e02791f8d829e925c0b76eaeec9fc8627c81c9",
            "locked_test_path": "benchmarks/data_v3/locked_test.jsonl",
            "locked_test_count": len(rows),
            "locked_test_bytes": lt_bytes,
            "locked_test_sha256": lt_sha,
            "model_weights_bytes": mw_bytes,
            "model_weights_sha256": mw_sha,
        },
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 3),
            "p50": round(float(np.percentile(latencies, 50)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
            "max": round(max(latencies), 3),
        },
        "pure_binary_overall": {
            "at_0_50": pure_at_050,
            "at_0_62": pure_at_062,
            "five_state_matrix": pure_5state,
        },
        "pure_english_only": {
            "at_0_50": en_at_050,
            "at_0_62": en_at_062,
            "five_state_matrix": en_5state,
        },
        "seen_vs_unseen_ai_holdout": {
            "seen_ai": _ai_vs_all_human(seen_ai),
            "unseen_holdout_ai": _ai_vs_all_human(unseen_ai),
        },
        "by_category": by_category,
        "by_language": by_language,
        "by_length": by_length,
        "by_source": by_source,
        "by_ai_model": by_ai_model,
        "mixed_overall": mixed_overall,
        "mixed_breakdown": mixed_breakdown_rows,
        "false_positives_ge_0_62_count": len(fps),
        "false_negatives_lt_0_50_count": len(fns),
        "sample_false_positives": [
            {k: x[k] for k in ("doc_id", "original_source", "language", "writing_category", "word_count", "prob", "classification", "top_signal_summary")}
            for x in fps[:20]
        ],
        "sample_false_negatives": [
            {k: x[k] for k in ("doc_id", "original_source", "language", "writing_category", "ai_model", "is_unseen_holdout_model", "word_count", "prob", "classification", "top_signal_summary")}
            for x in fns[:20]
        ],
    }
    with open(os.path.join(DATA_DIR, "v2_baseline_eval.json"), "w", encoding="utf-8") as f:
        json.dump(full_eval, f, indent=2)

    print("=== V2 BASELINE ON LOCKED 2,500-DOC TEST SET ===")
    print(f"Pure Binary All (n=2000) @0.50: Acc={pure_at_050['accuracy']} | Prec={pure_at_050['precision']} | Rec={pure_at_050['recall']} | FPR={pure_at_050['fpr']} | F1={pure_at_050['f1']} | AUROC={pure_at_050['auroc']} | AUPRC={pure_at_050['auprc']} | ECE={pure_at_050['ece']} | Brier={pure_at_050['brier_score']}")
    print(f"Pure Binary All (n=2000) @0.62: Acc={pure_at_062['accuracy']} | Prec={pure_at_062['precision']} | Rec={pure_at_062['recall']} | FPR={pure_at_062['fpr']} | F1={pure_at_062['f1']}")
    print(f"Pure EN Only (n={len(pure_en)}) @0.50: Acc={en_at_050['accuracy']} | Rec={en_at_050['recall']} | FPR={en_at_050['fpr']} | AUROC={en_at_050['auroc']} | ECE={en_at_050['ece']}")
    print("Pure 5-state:", pure_5state)
    print("Seen vs Unseen AI:", full_eval["seen_vs_unseen_ai_holdout"])
    print("Mixed overall:", mixed_overall)


if __name__ == "__main__":
    main()
