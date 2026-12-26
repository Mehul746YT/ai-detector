"""
Dutton AI Detector 3.0 — Phase 5 Step 1: V2 Feature Shortcut & Domain Bias Audit
Audits all 24 V2 dense features and top weighted 512 hashed n-gram dimensions on
train.jsonl (strictly Tier A+B) and calibration.jsonl (never touching locked_test.jsonl).

Quantifies:
  1. Standardized Authorship Signal (Cohen's d between AI and Human overall vs within-domain)
  2. Domain Variance R^2 (variance explained purely by writing_category among Human docs)
  3. Weight inspection of detector/v2/model_weights.json (dense vs hashed dominance)
"""

import json
import math
import os
import sys
from collections import defaultdict
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from detector.v2.features import DENSE_FEATURE_NAMES, HASH_DIM, extract_combined_features

DATA_DIR = os.path.join(ROOT, "benchmarks", "data_v3")
DOCS_DIR = os.path.join(ROOT, "docs")


def load_eligible_pure(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["authorship"] in ("human", "ai") and r["commercial_use"] in ("Yes", "Yes (ShareAlike)") and r["language"] == "en":
                rows.append(r)
    return rows


def main() -> None:
    train_rows = load_eligible_pure(os.path.join(DATA_DIR, "train.jsonl"))
    weights_artifact = json.load(open(os.path.join(ROOT, "detector", "v2", "model_weights.json"), encoding="utf-8"))
    v2_w = np.asarray(weights_artifact["weights"], dtype=np.float64)
    n_dense = len(DENSE_FEATURE_NAMES)
    v2_dense_w = v2_w[:n_dense]
    v2_hash_w = v2_w[n_dense:]

    X = np.vstack([extract_combined_features(r["text"])[0] for r in train_rows])
    y = np.array([1 if r["authorship"] == "ai" else 0 for r in train_rows], dtype=np.int64)
    cats = np.array([r["writing_category"] for r in train_rows])

    X_dense = X[:, :n_dense]
    X_hash = X[:, n_dense:]

    dense_norm_l2 = float(np.linalg.norm(v2_dense_w))
    hash_norm_l2 = float(np.linalg.norm(v2_hash_w))
    print(f"Audit sample: {len(train_rows)} pure EN Tier A+B train docs (H={np.sum(y==0)}, AI={np.sum(y==1)})")
    print(f"V2 Weight Norms: dense_L2={dense_norm_l2:.3f}, hashed_512_L2={hash_norm_l2:.3f}, max_abs_hash_w={np.max(np.abs(v2_hash_w)):.3f}")

    # Measure contribution magnitude of dense vs hashed on train
    mean_v2 = np.asarray(weights_artifact["dense_mean"], dtype=np.float64)
    std_v2 = np.where(np.asarray(weights_artifact["dense_std"], dtype=np.float64) > 1e-8, weights_artifact["dense_std"], 1.0)
    z_dense = np.abs(((X_dense - mean_v2) / std_v2) @ v2_dense_w)
    z_hash = np.abs(X_hash @ v2_hash_w)
    print(f"Mean |logit contribution|: dense={np.mean(z_dense):.3f}, hashed_ngrams={np.mean(z_hash):.3f}")

    audit_rows = []
    h_mask = (y == 0)
    a_mask = (y == 1)

    for idx, fname in enumerate(DENSE_FEATURE_NAMES):
        col = X_dense[:, idx]
        h_vals = col[h_mask]
        a_vals = col[a_mask]
        pooled_sd = math.sqrt(0.5 * (float(np.var(h_vals)) + float(np.var(a_vals)))) + 1e-9
        d_overall = float((np.mean(a_vals) - np.mean(h_vals)) / pooled_sd)

        # Within-category average Cohen's d (controls for domain mix!)
        within_ds = []
        for cat in sorted(set(cats)):
            ch = col[(y == 0) & (cats == cat)]
            ca = col[(y == 1) & (cats == cat)]
            if len(ch) >= 15 and len(ca) >= 15:
                sd_c = math.sqrt(0.5 * (float(np.var(ch)) + float(np.var(ca)))) + 1e-9
                within_ds.append(float((np.mean(ca) - np.mean(ch)) / sd_c))
        d_within = float(np.mean(within_ds)) if within_ds else d_overall

        # Domain R^2 among Human docs ONLY (how much variance is domain topic/format rather than AI!)
        h_cats = cats[h_mask]
        mu_h = float(np.mean(h_vals))
        ss_tot = float(np.sum((h_vals - mu_h) ** 2)) + 1e-9
        ss_between = 0.0
        for cat in sorted(set(h_cats)):
            sub = h_vals[h_cats == cat]
            if len(sub) > 0:
                ss_between += len(sub) * ((float(np.mean(sub)) - mu_h) ** 2)
        domain_r2 = float(ss_between / ss_tot)

        sign_flip = (d_overall * d_within < 0) and (abs(d_overall) > 0.05)
        audit_rows.append({
            "feature": fname,
            "v2_weight": round(float(v2_dense_w[idx]), 4),
            "human_mean": round(float(np.mean(h_vals)), 4),
            "ai_mean": round(float(np.mean(a_vals)), 4),
            "cohens_d_overall": round(d_overall, 4),
            "cohens_d_within_domain": round(d_within, 4),
            "human_domain_r2": round(domain_r2, 4),
            "signal_to_domain_ratio": round(abs(d_within) / max(0.05, domain_r2), 3),
            "sign_flip": sign_flip,
        })

    audit_rows.sort(key=lambda r: -r["human_domain_r2"])
    print("\nTop Domain-Confused V2 Features (High Human Domain R^2):")
    for r in audit_rows[:12]:
        print(f"  {r['feature']:22s} | v2_w={r['v2_weight']:+7.3f} | dom_R2={r['human_domain_r2']:.3f} | d_all={r['cohens_d_overall']:+.3f} | d_within={r['cohens_d_within_domain']:+.3f} | ratio={r['signal_to_domain_ratio']:.2f}")

    print("\nTop Domain-Consistent V2 Features (Highest |d_within|):")
    for r in sorted(audit_rows, key=lambda x: -abs(x["cohens_d_within_domain"]))[:10]:
        print(f"  {r['feature']:22s} | v2_w={r['v2_weight']:+7.3f} | dom_R2={r['human_domain_r2']:.3f} | d_all={r['cohens_d_overall']:+.3f} | d_within={r['cohens_d_within_domain']:+.3f} | ratio={r['signal_to_domain_ratio']:.2f}")

    # Save audit summary JSON
    out = {
        "n_train_audited": len(train_rows),
        "v2_dense_l2": round(dense_norm_l2, 4),
        "v2_hash512_l2": round(hash_norm_l2, 4),
        "mean_abs_logit_dense": round(float(np.mean(z_dense)), 4),
        "mean_abs_logit_hash": round(float(np.mean(z_hash)), 4),
        "features": audit_rows,
    }
    with open(os.path.join(DATA_DIR, "v2_feature_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
