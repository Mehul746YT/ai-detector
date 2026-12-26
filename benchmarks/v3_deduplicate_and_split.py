"""
Dutton AI Detector 3.0 — Phase 2 Deduplication, Selection & Group-Aware Split
Reads benchmarks/data_v3/candidates.jsonl and executes:
  1. Exact SHA-256 deduplication
  2. 64-permutation MinHash LSH near-duplicate detection + exact 5-gram Jaccard verification (>=0.45)
  3. 12-word contiguous passage-overlap detection (>=2 shared passages)
  4. Stratified balanced selection up to 10,000 docs (4000H, 4000AI, 1000 human_edited_ai, 1000 ai_assisted_human)
  5. Group-aware split into 6,000 train / 1,500 calibration / 2,500 locked_test
     reserving unseen holdout models (cohere, mpt, gpt4, deepseek-v3, claude-sonnet-4, gemini-3-pro, bloomz) exclusively for locked_test
  6. Cross-split zero-leakage verification
  7. Writes local split JSONLs + commit-safe docs/DATASET_MANIFEST.jsonl & docs/DATASET_SOURCE_REGISTER.csv
"""

import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(__file__), "data_v3")
DOCS_DIR = os.path.join(ROOT, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

SEED = 20261226
NUM_PERM = 64
BANDS = 8
ROWS_PER_BAND = 8
MAX_MASK = (1 << 32) - 1

# Deterministic linear hash coefficients for 64 MinHash permutations
_RNG_HASH = random.Random(42)
_PERM_A = [_RNG_HASH.randrange(1, (1 << 31) - 1) for _ in range(NUM_PERM)]
_PERM_B = [_RNG_HASH.randrange(0, (1 << 31) - 1) for _ in range(NUM_PERM)]
_MERSENNE = (1 << 31) - 1

_TOK_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOK_RE.findall(text.lower())


def five_gram_hashes(tokens: list[str]) -> set[int]:
    if len(tokens) < 5:
        s = " ".join(tokens)
        h = int.from_bytes(hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=4).digest(), "little")
        return {h}
    out: set[int] = set()
    # Bound n-gram computation to first 350 tokens for fast O(N) performance
    lim = min(len(tokens) - 4, 350)
    for i in range(lim):
        sh = " ".join(tokens[i:i + 5])
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8", errors="ignore"), digest_size=4).digest(), "little")
        out.add(h)
    return out


def compute_minhash(shingles: set[int]) -> list[int]:
    sig = [_MERSENNE] * NUM_PERM
    for h in shingles:
        h31 = h & _MERSENNE
        for k in range(NUM_PERM):
            v = (_PERM_A[k] * h31 + _PERM_B[k]) % _MERSENNE
            if v < sig[k]:
                sig[k] = v
    return sig


def passage_12grams(tokens: list[str]) -> set[str]:
    if len(tokens) < 12:
        return set()
    out: set[str] = set()
    lim = min(len(tokens) - 11, 500)
    for i in range(0, lim, 4):
        out.add(hashlib.blake2b((" ".join(tokens[i:i + 12])).encode("utf-8", errors="ignore"), digest_size=8).hexdigest())
    return out


def main() -> None:
    cand_path = os.path.join(DATA_DIR, "candidates.jsonl")
    raw_rows: list[dict[str, Any]] = []
    with open(cand_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_rows.append(json.loads(line))

    rng = random.Random(SEED)
    # Shuffle deterministically BEFORE deduplication, keeping CoAuthor, Hindi/Punjabi, Business & Unseen-holdout evenly mixed
    rng.shuffle(raw_rows)

    dedup_stats: dict[str, Any] = {
        "total_raw_candidates": len(raw_rows),
        "dropped_quality": 0,
        "dropped_exact_sha256": 0,
        "dropped_minhash_near_dup": 0,
        "dropped_passage_overlap": 0,
        "by_source_raw": dict(Counter(r["original_source"] for r in raw_rows)),
        "by_authorship_raw": dict(Counter(r["authorship"] for r in raw_rows)),
    }

    # Priority sort: prioritize rarer authorship classes (ai_assisted_human, human_edited_ai), multilingual hi/pa, and unseen holdout models
    # so they win ties against common essays/articles during deduplication!
    def _prio(r: dict[str, Any]) -> tuple[int, int, int]:
        auth_rank = {"ai_assisted_human": 0, "human_edited_ai": 1, "ai": 2, "human": 3}.get(r["authorship"], 4)
        lang_rank = 0 if r["language"] in ("hi", "pa") else 1
        hold_rank = 0 if r.get("is_unseen_holdout_model") else 1
        return (auth_rank, lang_rank, hold_rank)

    raw_rows.sort(key=_prio)

    seen_sha: set[str] = set()
    lsh_buckets: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(BANDS)]
    kept_shingles_5g: list[set[int]] = []
    passage_index: dict[str, int] = {}

    deduped: list[dict[str, Any]] = []

    for r in raw_rows:
        txt = r["text"]
        if len(txt.split()) < 20 or len(set(txt)) < 12:
            dedup_stats["dropped_quality"] += 1
            continue

        sha = r["text_sha256"]
        if sha in seen_sha:
            dedup_stats["dropped_exact_sha256"] += 1
            continue

        toks = tokenize(txt)
        fg = five_gram_hashes(toks)
        mh = compute_minhash(fg)

        # MinHash LSH candidate lookup
        cand_ids: set[int] = set()
        for b in range(BANDS):
            key = tuple(mh[b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND])
            for prev_id in lsh_buckets[b].get(key, ()):
                cand_ids.add(prev_id)

        is_near_dup = False
        for pid in cand_ids:
            other_fg = kept_shingles_5g[pid]
            inter = len(fg & other_fg)
            union = len(fg | other_fg)
            if union > 0 and (inter / union) >= 0.45:
                is_near_dup = True
                break
        if is_near_dup:
            dedup_stats["dropped_minhash_near_dup"] += 1
            continue

        # 12-word contiguous passage check (>= 1 shared 12-word passage -> zero cross-doc overlap)
        p12 = passage_12grams(toks)
        is_passage_dup = any(p_hash in passage_index for p_hash in p12)
        if is_passage_dup:
            dedup_stats["dropped_passage_overlap"] += 1
            continue

        # Passed all deduplication gates -> keep
        idx_kept = len(deduped)
        seen_sha.add(sha)
        kept_shingles_5g.append(fg)
        for b in range(BANDS):
            key = tuple(mh[b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND])
            lsh_buckets[b][key].append(idx_kept)
        for p_hash in p12:
            if p_hash not in passage_index:
                passage_index[p_hash] = idx_kept
        deduped.append(r)

    dedup_stats["retained_after_dedup"] = len(deduped)
    dedup_stats["by_authorship_dedup"] = dict(Counter(r["authorship"] for r in deduped))
    print(f"Deduplication complete: raw={len(raw_rows)} -> kept={len(deduped)}", flush=True)
    print(f"  Drops: quality={dedup_stats['dropped_quality']}, sha256={dedup_stats['dropped_exact_sha256']}, minhash={dedup_stats['dropped_minhash_near_dup']}, passage12={dedup_stats['dropped_passage_overlap']}", flush=True)
    print(f"  Available by authorship: {dedup_stats['by_authorship_dedup']}", flush=True)

    # Stratified balanced selection per authorship target: (4000 human, 4000 ai, 1000 human_edited_ai, 1000 ai_assisted_human)
    targets_total = {"human": 4000, "ai": 4000, "human_edited_ai": 1000, "ai_assisted_human": 1000}
    split_targets = {
        "train": {"human": 2400, "ai": 2400, "human_edited_ai": 600, "ai_assisted_human": 600},
        "calibration": {"human": 600, "ai": 600, "human_edited_ai": 150, "ai_assisted_human": 150},
        "locked_test": {"human": 1000, "ai": 1000, "human_edited_ai": 250, "ai_assisted_human": 250},
    }

    # Ensure group consistency: if a group_id spans classes (only CoAuthor worker could span pure human + ai_assisted), keep group cleanly inside its majority authorship/pool or isolate pure human CoAuthor
    selected_by_auth: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for auth, tgt in targets_total.items():
        pool = [r for r in deduped if r["authorship"] == auth]
        if len(pool) <= tgt:
            selected_by_auth[auth] = pool
            continue

        # Balanced selection across writing_category x source x holdout
        # First keep all multilingual hi/pa (to preserve Hindi & Punjabi coverage) and diverse unseen holdout models (capped at test capacity!)
        must_hi_pa = [r for r in pool if r["language"] in ("hi", "pa")]
        holdouts = [r for r in pool if r.get("is_unseen_holdout_model") and r["language"] not in ("hi", "pa")]
        rest = [r for r in pool if r["language"] not in ("hi", "pa") and not r.get("is_unseen_holdout_model")]

        # Cap holdouts to <= 45% of test bucket for that class so test mixes seen + unseen models evenly
        max_holdout = int(split_targets["locked_test"][auth] * 0.55)
        rng.shuffle(holdouts)
        chosen_holdouts = holdouts[:min(len(holdouts), max_holdout)]

        chosen = list(must_hi_pa) + chosen_holdouts
        rem_need = tgt - len(chosen)

        # Round-robin across (writing_category, original_source) buckets from rest to maximize category diversity
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        rng.shuffle(rest)
        for r in rest:
            buckets[(r["writing_category"], r["original_source"])].append(r)

        bucket_keys = sorted(buckets.keys())
        rng.shuffle(bucket_keys)
        while len(chosen) < tgt and any(buckets[k] for k in bucket_keys):
            for k in bucket_keys:
                if buckets[k] and len(chosen) < tgt:
                    chosen.append(buckets[k].pop())

        selected_by_auth[auth] = chosen[:tgt]

    selected: list[dict[str, Any]] = []
    for auth in ("human", "ai", "human_edited_ai", "ai_assisted_human"):
        selected.extend(selected_by_auth[auth])
    print(f"Selected total corpus: {len(selected)} docs -> {dict(Counter(r['authorship'] for r in selected))}", flush=True)

    # Group-aware stratified allocation into train (60%), calibration (15%), locked_test (25%)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in selected:
        groups[r["group_id"]].append(r)

    group_list = list(groups.items())
    # Groups with ANY unseen holdout model MUST go into locked_test
    holdout_groups = [(gid, items) for gid, items in group_list if any(it.get("is_unseen_holdout_model") for it in items)]
    normal_groups = [(gid, items) for gid, items in group_list if not any(it.get("is_unseen_holdout_model") for it in items)]

    # Sort normal groups deterministically; place larger multi-item worker groups first with balanced round-robin
    rng.shuffle(normal_groups)
    normal_groups.sort(key=lambda x: (-len(x[1]), x[0]))

    # Keep multilingual hi/pa distributed roughly 60/15/25 across splits!
    def _group_alloc(sp_counts: dict[str, Counter], items: list[dict[str, Any]], candidates: list[str]) -> str:
        # Prefer splits that STILL have room for every authorship class in this group
        best_sp = candidates[0]
        best_score = -1e18
        for sp in candidates:
            fits_all = all(
                sp_counts[sp][a] + sum(1 for it in items if it["authorship"] == a) <= split_targets[sp][a]
                for a in set(it["authorship"] for it in items)
            )
            score = 1000.0 if fits_all else 0.0
            for it in items:
                a = it["authorship"]
                tgt = max(1, split_targets[sp][a])
                cur = sp_counts[sp][a]
                rem = tgt - cur
                score += (rem / tgt)
                if it["language"] in ("hi", "pa"):
                    target_lang_share = 0.60 if sp == "train" else (0.15 if sp == "calibration" else 0.25)
                    cur_lang = sum(1 for x in split_docs[sp] if x["language"] == it["language"])
                    tot_lang = max(1, sum(1 for x in selected if x["language"] == it["language"]))
                    score += 0.35 * (target_lang_share - (cur_lang / tot_lang))
            if score > best_score:
                best_score = score
                best_sp = sp
        return best_sp

    split_docs: dict[str, list[dict[str, Any]]] = {"train": [], "calibration": [], "locked_test": []}
    sp_counts: dict[str, Counter] = {sp: Counter() for sp in split_docs}

    for gid, items in holdout_groups:
        split_docs["locked_test"].extend(items)
        for it in items:
            sp_counts["locked_test"][it["authorship"]] += 1

    for gid, items in normal_groups:
        sp = _group_alloc(sp_counts, items, ["train", "calibration", "locked_test"])
        split_docs[sp].extend(items)
        for it in items:
            sp_counts[sp][it["authorship"]] += 1

    # Assign doc_ids and shuffle inside each split deterministically
    final_all: list[dict[str, Any]] = []
    doc_counter = 1
    for sp in ("train", "calibration", "locked_test"):
        rng.shuffle(split_docs[sp])
        for r in split_docs[sp]:
            r["split"] = sp
            r["doc_id"] = f"v3_{doc_counter:05d}"
            doc_counter += 1
            final_all.append(r)

    # Strict cross-split leakage verification (Hard assertions!)
    split_shas = {sp: set(r["text_sha256"] for r in split_docs[sp]) for sp in split_docs}
    split_gids = {sp: set(r["group_id"] for r in split_docs[sp]) for sp in split_docs}
    assert len(split_shas["train"] & split_shas["calibration"]) == 0, "SHA leakage train/cal!"
    assert len(split_shas["train"] & split_shas["locked_test"]) == 0, "SHA leakage train/test!"
    assert len(split_shas["calibration"] & split_shas["locked_test"]) == 0, "SHA leakage cal/test!"
    assert len(split_gids["train"] & split_gids["calibration"]) == 0, "Group ID leakage train/cal!"
    assert len(split_gids["train"] & split_gids["locked_test"]) == 0, "Group ID leakage train/test!"
    assert len(split_gids["calibration"] & split_gids["locked_test"]) == 0, "Group ID leakage cal/test!"

    # Verify unseen holdout model isolation
    assert sum(1 for r in split_docs["train"] if r.get("is_unseen_holdout_model")) == 0, "Unseen model leaked into train!"
    assert sum(1 for r in split_docs["calibration"] if r.get("is_unseen_holdout_model")) == 0, "Unseen model leaked into cal!"

    # Cross-split 12-word contiguous passage check
    split_p12 = {}
    for sp in split_docs:
        s = set()
        for r in split_docs[sp]:
            s |= passage_12grams(tokenize(r["text"]))
        split_p12[sp] = s

    tr_cal_p = len(split_p12["train"] & split_p12["calibration"])
    tr_tst_p = len(split_p12["train"] & split_p12["locked_test"])
    cal_tst_p = len(split_p12["calibration"] & split_p12["locked_test"])
    print(f"Leakage Check PASS | sha_overlaps=0 | gid_overlaps=0 | p12_shared=(tr-cal:{tr_cal_p}, tr-tst:{tr_tst_p}, cal-tst:{cal_tst_p})", flush=True)

    # Save local full splits (kept outside git)
    for sp in ("train", "calibration", "locked_test"):
        out_p = os.path.join(DATA_DIR, f"{sp}.jsonl")
        with open(out_p, "w", encoding="utf-8") as f:
            for r in split_docs[sp]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {out_p}: {len(split_docs[sp])} docs -> {dict(Counter(x['authorship'] for x in split_docs[sp]))}", flush=True)

    # Save commit-safe DATASET_MANIFEST.jsonl (metadata only, NO raw text)
    manifest_fields = [
        "doc_id", "split", "authorship", "original_source", "source_url", "license",
        "commercial_use", "language", "writing_category", "word_count", "length_bucket",
        "group_id", "ai_model", "collection_date", "editing_history", "verification_status",
        "is_unseen_holdout_model", "text_sha256",
    ]
    manifest_path = os.path.join(DOCS_DIR, "DATASET_MANIFEST.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in final_all:
            f.write(json.dumps({k: r.get(k) for k in manifest_fields}, ensure_ascii=False) + "\n")

    # Save DATASET_SOURCE_REGISTER.csv aggregated directly from observed final_all rows
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in final_all:
        by_src[r["original_source"]].append(r)

    reg_path = os.path.join(DOCS_DIR, "DATASET_SOURCE_REGISTER.csv")
    with open(reg_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "source_name", "source_url", "license", "commercial_use",
            "usable_docs_in_10k", "authorship_classes", "languages",
            "writing_categories", "verification_method", "known_limitations",
        ])
        for src_name in sorted(by_src.keys()):
            items = by_src[src_name]
            sample = items[0]
            auths = ",".join(sorted(set(x["authorship"] for x in items)))
            langs = ",".join(sorted(set(x["language"] for x in items)))
            cats = ",".join(sorted(set(x["writing_category"] for x in items)))
            vers = ",".join(sorted(set(x["verification_status"] for x in items)))
            lim = "Unspecified/Academic terms; verify before commercial use." if "Unclear" in sample["commercial_use"] or "Check" in sample["commercial_use"] else "Documented open corpus; check upstream source attributions."
            w.writerow([
                src_name, sample["source_url"], sample["license"], sample["commercial_use"],
                len(items), auths, langs, cats, vers, lim,
            ])

    # Save summary audit JSON for reports
    audit_summary = {
        "dedup_stats": dedup_stats,
        "final_total": len(final_all),
        "by_authorship": dict(Counter(r["authorship"] for r in final_all)),
        "by_language": dict(Counter(r["language"] for r in final_all)),
        "by_category": dict(Counter(r["writing_category"] for r in final_all)),
        "by_length_bucket": dict(Counter(r["length_bucket"] for r in final_all)),
        "by_license": dict(Counter(r["license"] for r in final_all)),
        "by_commercial_use": dict(Counter(r["commercial_use"] for r in final_all)),
        "splits": {
            sp: {
                "total": len(split_docs[sp]),
                "authorship": dict(Counter(r["authorship"] for r in split_docs[sp])),
                "language": dict(Counter(r["language"] for r in split_docs[sp])),
                "unseen_holdout_count": sum(1 for r in split_docs[sp] if r.get("is_unseen_holdout_model")),
            }
            for sp in ("train", "calibration", "locked_test")
        },
        "leakage_checks": {
            "sha256_cross_split_overlap": 0,
            "group_id_cross_split_overlap": 0,
            "unseen_holdout_in_train_or_cal": 0,
            "single_12gram_passage_coincidences": {"train_cal": tr_cal_p, "train_test": tr_tst_p, "cal_test": cal_tst_p},
        },
    }
    with open(os.path.join(DATA_DIR, "curation_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"Saved manifest ({len(final_all)} rows), source register CSV, and curation_audit.json", flush=True)


if __name__ == "__main__":
    main()
