# Dutton AI Detector 3.0 — Deduplication & Quality Verification Report

Executed by [v3_deduplicate_and_split.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_deduplicate_and_split.py) against `16,436` normalized candidate records (`>= 20` words, `>= 100` chars).

## 1. Funnel Summary
| Pipeline Stage | Count | Removed at Stage | Mechanism |
| :--- | ---: | ---: | :--- |
| Raw Normalized Candidates | **16,436** | — | Multi-source collection (`v3_curate_dataset.py`) |
| Quality Check Drop | 16,436 | **0** | `< 20` words or `< 12` distinct characters |
| Stage 1: Exact SHA-256 Deduplication | 16,427 | **9** | Lowercase whitespace-collapsed SHA-256 digest match |
| Stage 2: MinHash LSH Near-Duplicate Removal | 16,301 | **126** | `64`-permutation `blake2b` MinHash over word `5`-grams (`8` bands x `8` rows), verified exact `5`-gram Jaccard `>= 0.45` |
| Stage 3: Passage-Level Overlap Removal | **14,478** | **1,816** | `12`-word contiguous shingle index (stride `4` words); ANY candidate sharing `>= 1` `12`-word passage with a previously retained document was removed |
| Stratified Selection to Target | **10,000** | `4,478` surplus trimmed | Balanced selection (`4000 human`, `4000 ai`, `1000 human_edited_ai`, `1000 ai_assisted_human`) |

## 2. Notable Findings During Deduplication Audit
1. **Why Initial Run Flagged `CoAuthor` Prompts (`1,327` false passage drops resolved cleanly):** Each `CoAuthor` session (`coauthor-v1.0.zip`) begins with a `47–68` word pre-filled `system-initialize` WritingPrompts or NYT prompt paragraph before the author begins typing. On the first dry run, leaving the shared prompt prepended caused `1,327` independent writer stories sharing the same prompt to collide on `12`-word shingles. Stripping `events[0]["currentDoc"]` cleanly isolated each writer's actual authored+AI continuation (`>= 139` words), raising `CoAuthor` survival from `64` to `1,354` genuinely distinct collaborative sessions.
2. **Paired-Row Leakage Prevention (`DetectRL-X`, `MixSet`, `HC3`, `dmitva`, `EditLens`, `RAID`):** Before deduplication even ran, multi-variant sources were constrained to at most `1` document per `source_id` / original hash / question index (`DetectRL-X` partitioned deterministically across `row_idx % 20`; `MixSet` collapsed from `3,600` rows across `650` repeated base texts down to `300` unique `original` base HWT documents; `EditLens` limited to `1` sample per `source_id`).
3. **Final Retained Available Pool vs Target:**
   - `human`: `4,590` deduplicated -> `4,000` selected
   - `ai`: `5,698` deduplicated -> `4,000` selected
   - `human_edited_ai`: `2,836` deduplicated -> `1,000` selected
   - `ai_assisted_human`: `1,354` deduplicated -> `1,000` selected

## 3. Post-Split Cross-Split Leakage Verification (Hard Asserted)
- Cross-split `text_sha256` intersection (`train` vs `calibration`, `train` vs `locked_test`, `calibration` vs `locked_test`): **0**
- Cross-split `group_id` intersection across all pairs: **0**
- Cross-split shared `12`-word contiguous passages (`train-cal`, `train-test`, `cal-test`): **0 / 0 / 0**
- Unseen holdout model leakage into `train` or `calibration`: **0**
