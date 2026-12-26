# Dutton AI Detector 3.0 — 10,000-Document Dataset Report

## 1. Executive Summary
- **Total Verified Usable Documents:** **10,000** (curated cleanly from `16,436` raw candidates -> `14,478` strictly deduplicated documents, with `0` fabricated or synthetic-edit samples).
- **Exact Authorship Composition:**
  - `human` (verified human-written): **4,000** (`40.0%`)
  - `ai` (verified AI-generated): **4,000** (`40.0%`)
  - `human_edited_ai` (human-written, subsequently AI-edited): **1,000** (`10.0%`)
  - `ai_assisted_human` (AI-assisted human writing): **1,000** (`10.0%`)
- **Curation & Deduplication Scripts:**
  - [v3_curate_dataset.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_curate_dataset.py)
  - [v3_deduplicate_and_split.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_deduplicate_and_split.py)
- **Raw Storage:** Full document texts are stored strictly locally under `benchmarks/data_v3/` and `benchmarks/data_v3_raw/` (excluded via `.gitignore`), while [DATASET_MANIFEST.jsonl](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/DATASET_MANIFEST.jsonl) records metadata and `text_sha256` digests for all `10,000` rows.

## 2. Language Distribution
| Language | Total | `human` | `ai` | `human_edited_ai` | `ai_assisted_human` | Notes / Honest Coverage Assessment |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **English (`en`)** | 9,366 | 3,508 | 3,858 | 1,000 | 1,000 | Full coverage across all 4 authorship classes & 10 categories |
| **Hindi (`hi`)** | 385 | 243 | 142 | 0 | 0 | Human: Hindi news + Hindi Wikipedia; AI: `ai4bharat/indic-instruct` (`anudesh/hi`, Llama-2-70b). Zero genuine mixed Hindi corpora found. |
| **Punjabi (`pa`)** | 249 | 249 | 0 | 0 | 0 | Human: Punjabi news + Punjabi Wikipedia. **Zero verified public AI-generated or mixed Punjabi corpora found**; retained strictly for false-positive & language-gate evaluation. |

## 3. Writing Category Distribution
| Category | Total | `human` | `ai` | `human_edited_ai` | `ai_assisted_human` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `creative` | 1,992 | 384 | 884 | 224 | 500 |
| `news` | 1,378 | 540 | 568 | 270 | 0 |
| `technical_scientific` | 1,330 | 654 | 676 | 0 | 0 |
| `business` | 1,082 | 500 | 446 | 136 | 0 |
| `explanatory` | 996 | 430 | 479 | 87 | 0 |
| `essay` | 936 | 490 | 446 | 0 | 0 |
| `persuasive` | 866 | 156 | 69 | 141 | 500 |
| `article_informative` | 734 | 523 | 211 | 0 | 0 |
| `informal` | 575 | 275 | 209 | 91 | 0 |
| `academic` | 111 | 48 | 12 | 51 | 0 |

## 4. Document Length Distribution
- `long` (`>= 200` words): **6,138** (`61.38%`)
- `medium` (`60–199` words): **3,458** (`34.58%`)
- `short` (`20–59` words): **404** (`4.04%`)

## 5. Unresolved Data Gaps (Reported Without Padding)
1. **AI & Mixed Punjabi (`pa`) = 0:** No verified non-translated public AI-generated or human-AI collaborative Punjabi dataset was found.
2. **Mixed-Authorship Hindi (`hi`) = 0:** No verified public Hindi `human_edited_ai` or `ai_assisted_human` benchmark exists; `anudesh/hi` provides `142` usable pure AI responses (`>= 20` words).
3. **Commercial Licensing Mix:** Of the `10,000` benchmark documents, **`6,627` (`66.27%`)** come from explicit open licenses permitting commercial use (`5,087` MIT/Apache-2.0/CC-BY-4.0 + `1,540` CC-BY-SA-4.0/3.0), while **`3,373`** carry research/unspecified upstream terms (`CoAuthor`, `EditLens`, `MixSet`, `AI4Bharat/Llama-2`) primarily needed for genuine mixed authorship and Hindi AI evaluation.
