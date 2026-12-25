"""
Dutton AI Detector 2.0 — Reproducible Held-Out Benchmark & False-Negative Analysis
Compares V1 Baseline (benchmarks/v1_baseline_text.py) vs V2 Local Pipeline
(detector.v2.pipeline.TextDetectionPipelineV2 with enable_external=False)
on the exact same held-out test set: benchmarks/data/test_benchmark.jsonl.
"""

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.v1_baseline_text import analyze_text as v1_analyze_text
from detector.v2.calibration import compute_binary_metrics
from detector.v2.pipeline import TextDetectionPipelineV2

TEST_PATH = os.path.join(os.path.dirname(__file__), "data", "test_benchmark.jsonl")
OUT_PATH = os.path.join(os.path.dirname(__file__), "results_v1_vs_v2.json")


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 3)


def evaluate_system(
    rows: list[dict[str, Any]],
    mode: str,
    v2_pipeline: TextDetectionPipelineV2 | None = None,
) -> dict[str, Any]:
    y_true = []
    y_prob = []
    latencies_ms = []
    classifications = defaultdict(int)
    per_cat: dict[str, dict[str, list[Any]]] = defaultdict(lambda: {"y": [], "p": [], "cls": []})
    fn_cases = []
    fp_cases = []

    saved_hf = os.environ.pop("HF_TOKEN", None)
    try:
        for row in rows:
            text = row["text"]
            label = int(row["label"])
            cat = row.get("category", "unknown")

            t0 = time.perf_counter()
            if mode == "v1":
                res = v1_analyze_text(text, hf_token="")
                prob = float(res.final_score)
                cls_name = res.verdict
            else:
                res_v2 = v2_pipeline.analyze(text, use_cache=False, enable_external=False)
                prob = float(res_v2.calibrated_probability if res_v2.calibrated_probability is not None else 0.5)
                cls_name = res_v2.classification
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            latencies_ms.append(elapsed_ms)
            y_true.append(label)
            y_prob.append(prob)
            classifications[cls_name] += 1
            per_cat[cat]["y"].append(label)
            per_cat[cat]["p"].append(prob)
            per_cat[cat]["cls"].append(cls_name)

            # Track errors at operating threshold 0.50 and V2 decision threshold
            if label == 1 and prob < 0.50:
                fn_cases.append({
                    "sample_id": row.get("sample_id"),
                    "category": cat,
                    "source": row.get("source"),
                    "word_count": row.get("word_count"),
                    "prob": round(prob, 4),
                    "classification": cls_name,
                })
            elif label == 0 and prob >= 0.50:
                fp_cases.append({
                    "sample_id": row.get("sample_id"),
                    "category": cat,
                    "source": row.get("source"),
                    "word_count": row.get("word_count"),
                    "prob": round(prob, 4),
                    "classification": cls_name,
                })
    finally:
        if saved_hf is not None:
            os.environ["HF_TOKEN"] = saved_hf

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)

    overall_05 = compute_binary_metrics(p_arr, y_arr, threshold=0.50)

    # Also measure high-threshold ("AI indicators detected" >= 0.62 / V1 >= 0.60) operating point
    ai_thr = 0.60 if mode == "v1" else 0.62
    overall_ai_thr = compute_binary_metrics(p_arr, y_arr, threshold=ai_thr)

    by_category: dict[str, Any] = {}
    for cat, data in sorted(per_cat.items()):
        cy = np.asarray(data["y"], dtype=np.int64)
        cp = np.asarray(data["p"], dtype=np.float64)
        cls_counts = defaultdict(int)
        for c in data["cls"]:
            cls_counts[c] += 1
        cat_m = {
            "n": int(len(cy)),
            "human_count": int(np.sum(cy == 0)),
            "ai_count": int(np.sum(cy == 1)),
            "mean_prob_human": round(float(np.mean(cp[cy == 0])), 4) if np.any(cy == 0) else None,
            "mean_prob_ai": round(float(np.mean(cp[cy == 1])), 4) if np.any(cy == 1) else None,
            "classification_counts": dict(cls_counts),
        }
        if np.any(cy == 0) and np.any(cy == 1):
            cat_m["metrics_at_0_50"] = compute_binary_metrics(cp, cy, threshold=0.50)
        elif np.any(cy == 1):
            # AI-only bucket (e.g. human_edited_ai): measure recall & FNR directly
            rec = float(np.mean(cp >= 0.50))
            rec_hi = float(np.mean(cp >= ai_thr))
            cat_m["ai_recall_at_0_50"] = round(rec, 4)
            cat_m["ai_fnr_at_0_50"] = round(1.0 - rec, 4)
            cat_m[f"ai_recall_at_{ai_thr}"] = round(rec_hi, 4)
        elif np.any(cy == 0):
            # Human-only bucket (e.g. technical_scientific, ai_assisted_human)
            fpr = float(np.mean(cp >= 0.50))
            fpr_hi = float(np.mean(cp >= ai_thr))
            cat_m["human_fpr_at_0_50"] = round(fpr, 4)
            cat_m[f"human_fpr_at_{ai_thr}"] = round(fpr_hi, 4)
        by_category[cat] = cat_m

    fn_by_cat = defaultdict(int)
    for c in fn_cases:
        fn_by_cat[c["category"]] += 1
    fp_by_cat = defaultdict(int)
    for c in fp_cases:
        fp_by_cat[c["category"]] += 1

    return {
        "mode": mode,
        "total_samples": len(rows),
        "classification_distribution": dict(classifications),
        "overall_at_0_50": overall_05,
        f"overall_at_{ai_thr}": overall_ai_thr,
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 3),
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "max": round(max(latencies_ms), 3),
        },
        "false_negative_count_at_0_50": len(fn_cases),
        "false_negative_by_category": dict(fn_by_cat),
        "false_positive_count_at_0_50": len(fp_cases),
        "false_positive_by_category": dict(fp_by_cat),
        "by_category": by_category,
    }


def main() -> None:
    rows = load_jsonl(TEST_PATH)
    print(f"Evaluating V1 Baseline vs V2 Calibrated Pipeline on {len(rows)} held-out samples...")

    v1_report = evaluate_system(rows, mode="v1")
    v2_pipeline = TextDetectionPipelineV2()
    v2_report = evaluate_system(rows, mode="v2", v2_pipeline=v2_pipeline)

    summary = {
        "dataset": "benchmarks/data/test_benchmark.jsonl",
        "total_samples": len(rows),
        "human_samples": sum(1 for r in rows if r["label"] == 0),
        "ai_samples": sum(1 for r in rows if r["label"] == 1),
        "v1_baseline": v1_report,
        "v2_local_calibrated": v2_report,
        "delta": {
            "accuracy_diff": round(v2_report["overall_at_0_50"]["accuracy"] - v1_report["overall_at_0_50"]["accuracy"], 4),
            "recall_diff": round(v2_report["overall_at_0_50"]["recall"] - v1_report["overall_at_0_50"]["recall"], 4),
            "fpr_diff": round(v2_report["overall_at_0_50"]["fpr"] - v1_report["overall_at_0_50"]["fpr"], 4),
            "f1_diff": round(v2_report["overall_at_0_50"]["f1"] - v1_report["overall_at_0_50"]["f1"], 4),
            "auroc_diff": round((v2_report["overall_at_0_50"]["auroc"] or 0) - (v1_report["overall_at_0_50"]["auroc"] or 0), 4),
            "ece_diff": round(v2_report["overall_at_0_50"]["ece"] - v1_report["overall_at_0_50"]["ece"], 4),
        },
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n--- RESULTS AT 0.50 THRESHOLD ---")
    for label_name, rep in [("V1", v1_report), ("V2", v2_report)]:
        m = rep["overall_at_0_50"]
        print(f"{label_name}: Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | FPR={m['fpr']:.4f} | FNR={m['fnr']:.4f} | F1={m['f1']:.4f} | AUROC={m['auroc']} | ECE={m['ece']:.4f} | Brier={m['brier_score']:.4f} | p50={rep['latency_ms']['p50']}ms")
    print(f"\nSaved full comparison report to {OUT_PATH}")


if __name__ == "__main__":
    main()
