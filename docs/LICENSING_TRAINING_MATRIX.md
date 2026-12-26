# Dutton AI Detector 3.0 — Licensing & Commercial-Use Training Matrix

To prevent intellectual-property or licence contamination in production V3 weights, training and calibration sources are separated into three strict compliance tiers across [DATASET_MANIFEST.jsonl](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/DATASET_MANIFEST.jsonl).

## 1. Per-Split Licence & Commercial Eligibility Matrix

### Tier A — Commercially Cleared (`commercial_use == "Yes"`: `MIT`, `CC-BY-4.0`, `Apache-2.0`)
Safe for training commercial production weights (subject to standard attribution under CC-BY / Apache / MIT notices).

| Split | `human` | `ai` | `human_edited_ai` | `ai_assisted_human` | **Tier A Total** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` (`6,000`) | 1,249 | 1,537 | 131 | 0 | **2,917** |
| `calibration.jsonl` (`1,500`) | 313 | 413 | 33 | 0 | **759** |
| `locked_test.jsonl` (`2,500`) | 520 | 781 | 110 | 0 | **1,411** |
| **Total** | **2,082** | **2,731** | **274** | **0** | **5,087** |

- **Sources Included:** `liamdugan/raid` (`MIT`), `WUJUNCHAO/DetectRL-X` (`MIT`), `d0rj/SemEval2024-task8` (`Apache-2.0`), `dmitva/human_ai_generated_text` (`CC-BY-4.0`), `wardacoder/business-email-dataset` (`MIT`), `Crownelius/Creative-Writing-Gemini3Pro-2700x` (`MIT`), `d0r1h/HindiNewSummaries` (`CC-BY-4.0`), `mteb/PunjabiNewsClassification` (`MIT`).

### Tier B — ShareAlike Obligations Review (`commercial_use == "Yes (ShareAlike)"`: `CC-BY-SA-4.0`, `CC-BY-SA-3.0`)
Permits commercial model training and redistribution *with ShareAlike / attribution review* (and upstream source compliance check for Reddit/Wikipedia extracts).

| Split | `human` | `ai` | `human_edited_ai` | `ai_assisted_human` | **Tier B Total** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 524 | 415 | 0 | 0 | **939** |
| `calibration.jsonl` | 130 | 104 | 0 | 0 | **234** |
| `locked_test.jsonl` | 149 | 218 | 0 | 0 | **367** |
| **Total** | **803** | **737** | **0** | **0** | **1,540** |

- **Sources Included:** `Hello-SimpleAI/HC3` (`CC-BY-SA-4.0`), `hi.wikipedia.org` & `pa.wikipedia.org` (`CC-BY-SA-3.0`).

### Tier C — Unclear / Research / Upstream Restricted (`Unclear / Obtain Permission` or `Check Upstream Terms`)
**Restricted:** Do NOT train commercial production V3 model weights on Tier C samples without explicit upstream licence clearance. Retained strictly for non-commercial research benchmarking and generalisation testing.

| Split | `human` | `ai` | `human_edited_ai` | `ai_assisted_human` | **Tier C Total** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 627 | 327 + `121` (AI4B) = 448 | 469 | 600 | **2,144** |
| `calibration.jsonl` | 157 | 82 + `1` (AI4B) = 83 | 117 | 150 | **507** |
| `locked_test.jsonl` | 262 | 50 + `20` (AI4B) = 70 | 140 | 250 | **722** |
| **Total** | **1,046** | **601** | **726** | **1,000** | **3,373** |

- **Sources Included:** `ml-resources/editlens_iclr` (`1,897`, unspecified repo licence), `CoAuthor` (`1,054`, Stanford research portal without explicit commercial SPDX), `Dongping-Chen/MixSet` (`280`, unspecified repo licence), `ai4bharat/indic-instruct-data-v0.1 anudesh/hi` (`142`, Llama-2 Community License / AI4Bharat terms).

## 2. Production Training Policy Recommendation for Phase 5
1. **Commercial-Safe Production Candidate Model:** Train exclusively on **Tier A** (`2,917` train + `759` cal = `3,676` docs, OR **Tier A + Tier B** = `3,856` train + `993` cal = `4,849` docs after ShareAlike legal review) AND verify performance across BOTH commercial-only and full-corpus research ablations on `calibration.jsonl`.
2. **Test Set Isolation:** Zero documents from `locked_test.jsonl` (regardless of licence tier) are ever used for training weights, feature selection, calibration, or threshold selection.
