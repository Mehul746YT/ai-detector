"""
Dutton AI Detector 3.0 — Phase 7 Final Independent Evaluation on Locked 2,500-Doc Test Set
Evaluates FROZEN Track A (v3_track_a.json) and Track B (v3_track_b.json) ONCE against
benchmarks/data_v3/locked_test.jsonl and compares against unchanged V2 baseline.
"""

import csv
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.v3_eval_v2_baseline import (
    STATES,
    binary_metrics_with_ci,
    compute_auprc,
    sha256_file,
)
from benchmarks.v3_research.models_v3 import build_v3_predictor
from detector.v2.calibration import compute_auroc, compute_brier_score, compute_ece

DATA_DIR = os.path.join(ROOT, "benchmarks", "data_v3")
MODELS_DIR = os.path.join(ROOT, "benchmarks", "models_v3")
DOCS_DIR = os.path.join(ROOT, "docs")
LOCKED_TEST_PATH = os.path.join(DATA_DIR, "locked_test.jsonl")


def summarize_v3_slice(items: list[dict[str, Any]], ai_thr: float) -> dict[str, Any]:
    pure = [r for r in items if r["authorship"] in ("human", "ai")]
    h_items = [r for r in pure if r["authorship"] == "human"]
    a_items = [r for r in pure if r["authorship"] == "ai"]

    res: dict[str, Any] = {
        "n_total": len(pure),
        "n_human": len(h_items),
        "n_ai": len(a_items),
        "human_prob_mean": round(statistics.mean([r["prob"] for r in h_items]), 4) if h_items else None,
        "ai_prob_mean": round(statistics.mean([r["prob"] for r in a_items]), 4) if a_items else None,
        "human_score_fpr_0_50": round(sum(1 for r in h_items if r["prob"] >= 0.50) / len(h_items), 4) if h_items else None,
        "ai_score_rec_0_50": round(sum(1 for r in a_items if r["prob"] >= 0.50) / len(a_items), 4) if a_items else None,
        "human_discrete_ai_fpr": round(sum(1 for r in h_items if r["classification"] == "AI indicators detected") / len(h_items), 4) if h_items else None,
        "human_discrete_inconclusive_rate": round(sum(1 for r in h_items if r["classification"] in ("Inconclusive", "Mixed indicators")) / len(h_items), 4) if h_items else None,
        "ai_discrete_rec": round(sum(1 for r in a_items if r["classification"] == "AI indicators detected") / len(a_items), 4) if a_items else None,
        "ai_discrete_inconclusive_rate": round(sum(1 for r in a_items if r["classification"] in ("Inconclusive", "Mixed indicators")) / len(a_items), 4) if a_items else None,
    }
    if len(h_items) >= 10 and len(a_items) >= 10:
        y = np.array([0 if r["authorship"] == "human" else 1 for r in pure], dtype=np.int64)
        p = np.array([r["prob"] for r in pure], dtype=np.float64)
        preds_d = np.array([1 if r["classification"] == "AI indicators detected" else 0 for r in pure], dtype=np.int64)
        tp = int(np.sum((preds_d == 1) & (y == 1)))
        fp = int(np.sum((preds_d == 1) & (y == 0)))
        fn = int(np.sum((preds_d == 0) & (y == 1)))
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        res["discrete_f1"] = round((2 * pr * rc) / max(1e-12, pr + rc), 4)
        res["auroc"] = round(compute_auroc(p, y) or 0.0, 4)
        res["auprc"] = round(compute_auprc(y, p), 4)
        res["ece"] = round(compute_ece(p, y, 10)[0], 4)
        res["brier"] = round(compute_brier_score(p, y), 4)
        res["sample_note"] = "Sufficient binary sample"
    else:
        res["discrete_f1"] = None
        res["auroc"] = None
        res["auprc"] = None
        res["ece"] = None
        res["brier"] = None
        res["sample_note"] = "Insufficient paired human/AI count (<10 per class)"
    return res


def eval_track(track_name: str, artifact_path: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    m_sha, m_bytes = sha256_file(artifact_path)
    artifact = json.load(open(artifact_path, "r", encoding="utf-8"))
    ai_thr = float(artifact["ai_threshold"])
    predictor = build_v3_predictor(artifact)

    evaluated: list[dict[str, Any]] = []
    lats: list[float] = []
    for r in rows:
        t0 = time.perf_counter()
        out = predictor(r["text"])
        ms = (time.perf_counter() - t0) * 1000.0
        lats.append(ms)
        prob = float(out["calibrated_probability"] if out["calibrated_probability"] is not None else 0.5)
        evaluated.append({
            "doc_id": r["doc_id"],
            "authorship": r["authorship"],
            "original_source": r["original_source"],
            "language": r["language"],
            "writing_category": r["writing_category"],
            "word_count": r["word_count"],
            "length_bucket": r["length_bucket"],
            "ai_model": r["ai_model"],
            "is_unseen_holdout_model": bool(r.get("is_unseen_holdout_model")),
            "prob": prob,
            "classification": out["classification"],
            "submodel_spread": out.get("submodel_spread", 0.0),
            "ood_rms_z": out.get("ood_rms_z", 0.0),
            "quote_ratio": out["quality"].get("quote_ratio", 0.0),
        })

    pure = [x for x in evaluated if x["authorship"] in ("human", "ai")]
    pure_en = [x for x in pure if x["language"] == "en"]
    mixed_he = [x for x in evaluated if x["authorship"] == "human_edited_ai"]
    mixed_ah = [x for x in evaluated if x["authorship"] == "ai_assisted_human"]

    y_p = np.array([0 if x["authorship"] == "human" else 1 for x in pure], dtype=np.int64)
    p_p = np.array([x["prob"] for x in pure], dtype=np.float64)
    y_en = np.array([0 if x["authorship"] == "human" else 1 for x in pure_en], dtype=np.int64)
    p_en = np.array([x["prob"] for x in pure_en], dtype=np.float64)

    met_050 = binary_metrics_with_ci(p_p, y_p, 0.50)
    met_op = binary_metrics_with_ci(p_p, y_p, ai_thr)
    met_en_050 = binary_metrics_with_ci(p_en, y_en, 0.50)
    met_en_op = binary_metrics_with_ci(p_en, y_en, ai_thr)

    five_state = {
        c: {st: sum(1 for x in pure if x["authorship"] == c and x["classification"] == st) for st in STATES}
        for c in ("human", "ai")
    }
    # Discrete FPR / Recall (considering only definitive "AI indicators detected")
    h_n = sum(1 for x in pure if x["authorship"] == "human")
    a_n = sum(1 for x in pure if x["authorship"] == "ai")
    disc_fpr = five_state["human"]["AI indicators detected"] / max(1, h_n)
    disc_rec = five_state["ai"]["AI indicators detected"] / max(1, a_n)
    disc_prec = five_state["ai"]["AI indicators detected"] / max(1, five_state["ai"]["AI indicators detected"] + five_state["human"]["AI indicators detected"])
    disc_inc_h = (five_state["human"]["Inconclusive"] + five_state["human"]["Mixed indicators"]) / max(1, h_n)
    disc_inc_a = (five_state["ai"]["Inconclusive"] + five_state["ai"]["Mixed indicators"]) / max(1, a_n)

    # Report-only threshold sweep on locked_test (never used to alter frozen model)
    sweep_rows = []
    for thr in (0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75, 0.80):
        # Compute score-threshold binary + abstention with +- symmetric band or V3 engine
        preds_s = (p_p >= thr).astype(np.int64)
        tp_s = int(np.sum((preds_s == 1) & (y_p == 1)))
        fp_s = int(np.sum((preds_s == 1) & (y_p == 0)))
        fn_s = int(np.sum((preds_s == 0) & (y_p == 1)))
        tn_s = int(np.sum((preds_s == 0) & (y_p == 0)))
        pr_s = tp_s / max(1, tp_s + fp_s)
        rc_s = tp_s / max(1, tp_s + fn_s)
        # Abstention count if using symmetric band [min(0.35, 1-thr), thr] + language gate
        inc_cnt = 0
        for x in pure:
            if x["language"] != "en":
                inc_cnt += 1
            elif min(0.35, 1.0 - thr) < x["prob"] < thr:
                inc_cnt += 1
        sweep_rows.append({
            "threshold": thr,
            "score_fpr": round(fp_s / max(1, h_n), 4),
            "score_recall": round(rc_s, 4),
            "score_precision": round(pr_s, 4),
            "score_f1": round((2 * pr_s * rc_s) / max(1e-12, pr_s + rc_s), 4),
            "band_inconclusive_rate": round(inc_cnt / max(1, len(pure)), 4),
        })

    # Seen vs Unseen AI holdouts
    all_h = [x for x in pure if x["authorship"] == "human"]
    seen_ai = [x for x in pure if x["authorship"] == "ai" and not x["is_unseen_holdout_model"]]
    unseen_ai = [x for x in pure if x["authorship"] == "ai" and x["is_unseen_holdout_model"]]

    def _sub_ai(sub_ai: list[dict[str, Any]]) -> dict[str, Any]:
        comb = all_h + sub_ai
        yy = np.array([0 if x["authorship"] == "human" else 1 for x in comb], dtype=np.int64)
        pp = np.array([x["prob"] for x in comb], dtype=np.float64)
        return {
            "n_ai": len(sub_ai),
            "score_rec_0_50": round(sum(1 for x in sub_ai if x["prob"] >= 0.50) / max(1, len(sub_ai)), 4),
            "discrete_rec_op": round(sum(1 for x in sub_ai if x["classification"] == "AI indicators detected") / max(1, len(sub_ai)), 4),
            "auroc_vs_1000h": round(compute_auroc(pp, yy) or 0.0, 4),
            "auprc_vs_1000h": round(compute_auprc(yy, pp), 4),
        }

    by_cat = {cat: summarize_v3_slice([x for x in pure if x["writing_category"] == cat], ai_thr) for cat in sorted(set(x["writing_category"] for x in pure))}
    by_lang = {lg: summarize_v3_slice([x for x in pure if x["language"] == lg], ai_thr) for lg in ("en", "hi", "pa")}
    by_len = {lb: summarize_v3_slice([x for x in pure if x["length_bucket"] == lb], ai_thr) for lb in ("short", "medium", "long")}
    by_src = {s: summarize_v3_slice([x for x in pure if x["original_source"] == s], ai_thr) for s in sorted(set(x["original_source"] for x in pure))}
    by_mod = {}
    for mod in sorted(set(x["ai_model"] for x in pure if x["authorship"] == "ai")):
        sub = [x for x in pure if x["authorship"] == "ai" and x["ai_model"] == mod]
        by_mod[mod] = {
            "n": len(sub),
            "unseen_holdout": any(x["is_unseen_holdout_model"] for x in sub),
            "mean_prob": round(statistics.mean([x["prob"] for x in sub]), 4),
            "score_rec_0_50": round(sum(1 for x in sub if x["prob"] >= 0.50) / len(sub), 4),
            "discrete_rec": round(sum(1 for x in sub if x["classification"] == "AI indicators detected") / len(sub), 4),
            "discrete_inconclusive": round(sum(1 for x in sub if x["classification"] in ("Inconclusive", "Mixed indicators")) / len(sub), 4),
        }

    mixed_summary = {}
    for m_name, m_list in [("human_edited_ai", mixed_he), ("ai_assisted_human", mixed_ah)]:
        sc = Counter(x["classification"] for x in m_list)
        probs = [x["prob"] for x in m_list]
        mixed_summary[m_name] = {
            "n": len(m_list),
            "states": {st: sc[st] for st in STATES},
            "ai_rate": round(sc["AI indicators detected"] / len(m_list), 4),
            "human_rate": round(sc["Human indicators detected"] / len(m_list), 4),
            "mixed_or_inconclusive_rate": round((sc["Mixed indicators"] + sc["Inconclusive"]) / len(m_list), 4),
            "prob_mean": round(float(np.mean(probs)), 4),
            "prob_median": round(float(np.percentile(probs, 50)), 4),
        }

    # Detailed FP audit across quotes / short / formal academic / technical / business
    fp_list = sorted([x for x in pure if x["authorship"] == "human" and x["classification"] == "AI indicators detected"], key=lambda x: -x["prob"])
    high_quote_h = [x for x in pure if x["authorship"] == "human" and x["quote_ratio"] >= 0.25]

    return {
        "track": track_name,
        "model_version": artifact["model_version"],
        "artifact_sha256": m_sha,
        "artifact_bytes": m_bytes,
        "frozen_threshold": ai_thr,
        "calibrator_type": artifact["calibrator_type"],
        "latency_ms": {"mean": round(statistics.mean(lats), 3), "p50": round(float(np.percentile(lats, 50)), 3), "p95": round(float(np.percentile(lats, 95)), 3)},
        "pure_0_50": met_050,
        "pure_operating_score": met_op,
        "en_0_50": met_en_050,
        "en_operating_score": met_en_op,
        "pure_5_state": five_state,
        "discrete_operating_summary": {
            "discrete_fpr": round(disc_fpr, 4),
            "discrete_recall": round(disc_rec, 4),
            "discrete_precision": round(disc_prec, 4),
            "human_inconclusive_or_mixed_rate": round(disc_inc_h, 4),
            "ai_inconclusive_or_mixed_rate": round(disc_inc_a, 4),
        },
        "threshold_sweep_report_only": sweep_rows,
        "seen_vs_unseen_ai": {"seen_ai": _sub_ai(seen_ai), "unseen_holdout_ai": _sub_ai(unseen_ai)},
        "by_category": by_cat,
        "by_language": by_lang,
        "by_length": by_len,
        "by_source": by_src,
        "by_ai_model": by_mod,
        "mixed_summary": mixed_summary,
        "discrete_fp_count": len(fp_list),
        "fp_by_category": dict(Counter(x["writing_category"] for x in fp_list)),
        "fp_by_source": dict(Counter(x["original_source"] for x in fp_list)),
        "quoted_human_n": len(high_quote_h),
        "quoted_human_fp_count": sum(1 for x in high_quote_h if x["classification"] == "AI indicators detected"),
        "top_10_fp_meta": [{k: x[k] for k in ("doc_id", "original_source", "writing_category", "word_count", "prob", "ood_rms_z")} for x in fp_list[:10]],
    }


def main() -> None:
    lt_sha_before, lt_bytes = sha256_file(LOCKED_TEST_PATH)
    rows = [json.loads(l) for l in open(LOCKED_TEST_PATH, "r", encoding="utf-8") if l.strip()]
    v2_base = json.load(open(os.path.join(DATA_DIR, "v2_baseline_eval.json"), "r", encoding="utf-8"))

    res_a = eval_track("TRACK_A", os.path.join(MODELS_DIR, "v3_track_a.json"), rows)
    res_b = eval_track("TRACK_B", os.path.join(MODELS_DIR, "v3_track_b.json"), rows)

    lt_sha_after, _ = sha256_file(LOCKED_TEST_PATH)
    assert lt_sha_before == lt_sha_after, "LOCKED TEST SET HASH CHANGED!"

    out_all = {
        "locked_test_sha256": lt_sha_before,
        "locked_test_count": len(rows),
        "v2_baseline_ref": {
            "pure_0_50": {k: v for k, v in v2_base["pure_binary_overall"]["at_0_50"].items() if k != "reliability_diagram"},
            "pure_0_62": {k: v for k, v in v2_base["pure_binary_overall"]["at_0_62"].items() if k != "reliability_diagram"},
        },
        "TRACK_A": res_a,
        "TRACK_B": res_b,
    }
    with open(os.path.join(DATA_DIR, "v3_locked_test_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2)

    # Export docs/V3_CATEGORY_EVALUATION.csv comparing V2, Track A, Track B side by side
    with open(os.path.join(DOCS_DIR, "V3_CATEGORY_EVALUATION.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "category", "n_human", "n_ai",
            "v2_auroc", "v2_fpr_0_62", "v2_rec_0_62",
            "trackA_auroc", "trackA_disc_fpr", "trackA_disc_rec", "trackA_abst_h",
            "trackB_auroc", "trackB_disc_fpr", "trackB_disc_rec", "trackB_abst_h",
            "sample_note",
        ])
        for cat in sorted(res_a["by_category"].keys()):
            v2c = v2_base["by_category"].get(cat, {})
            ca = res_a["by_category"][cat]
            cb = res_b["by_category"][cat]
            w.writerow([
                cat, ca["n_human"], ca["n_ai"],
                v2c.get("auroc"), v2c.get("human_fpr_at_0_62"), v2c.get("ai_recall_at_0_62"),
                ca["auroc"], ca["human_discrete_ai_fpr"], ca["ai_discrete_rec"], ca["human_discrete_inconclusive_rate"],
                cb["auroc"], cb["human_discrete_ai_fpr"], cb["ai_discrete_rec"], cb["human_discrete_inconclusive_rate"],
                ca["sample_note"],
            ])

    # Export docs/V3_LANGUAGE_EVALUATION.csv
    with open(os.path.join(DOCS_DIR, "V3_LANGUAGE_EVALUATION.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "language", "n_human", "n_ai",
            "v2_auroc", "v2_human_prob_mean", "v2_disc_fpr",
            "trackA_auroc", "trackA_human_prob_mean", "trackA_disc_fpr", "trackA_abst_h",
            "trackB_auroc", "trackB_human_prob_mean", "trackB_disc_fpr", "trackB_abst_h",
            "sample_note",
        ])
        for lg in ("en", "hi", "pa"):
            v2l = v2_base["by_language"].get(lg, {})
            la = res_a["by_language"][lg]
            lb = res_b["by_language"][lg]
            v2_dfpr = round(v2l.get("human_discrete_ai_flagged", 0) / max(1, v2l.get("n_human", 1)), 4)
            w.writerow([
                lg, la["n_human"], la["n_ai"],
                v2l.get("auroc"), v2l.get("human_prob_mean"), v2_dfpr,
                la["auroc"], la["human_prob_mean"], la["human_discrete_ai_fpr"], la["human_discrete_inconclusive_rate"],
                lb["auroc"], lb["human_prob_mean"], lb["human_discrete_ai_fpr"], lb["human_discrete_inconclusive_rate"],
                la["sample_note"],
            ])

    print("=== PHASE 7 LOCKED TEST RESULTS SUMMARY ===")
    print(f"V2 Baseline : AUROC={v2_base['pure_binary_overall']['at_0_50']['auroc']} | FPR@0.50={v2_base['pure_binary_overall']['at_0_50']['fpr']} | FPR@0.62={v2_base['pure_binary_overall']['at_0_62']['fpr']} | ECE={v2_base['pure_binary_overall']['at_0_50']['ece']}")
    for name, r in [("TRACK_A", res_a), ("TRACK_B", res_b)]:
        m50 = r["pure_0_50"]
        ds = r["discrete_operating_summary"]
        print(f"{name:11s} : AUROC={m50['auroc']} {m50['auroc_ci95']} | AUPRC={m50['auprc']} | ECE={m50['ece']} | Brier={m50['brier_score']} | Score@0.50(FPR={m50['fpr']}, Rec={m50['recall']}) | DiscreteOp@{r['frozen_threshold']}(FPR={ds['discrete_fpr']}, Prec={ds['discrete_precision']}, Rec={ds['discrete_recall']}, H_abst={ds['human_inconclusive_or_mixed_rate']})")
        print(f"  Seen vs Unseen AI: {r['seen_vs_unseen_ai']}")
        print(f"  Mixed: {r['mixed_summary']}")


if __name__ == "__main__":
    main()
