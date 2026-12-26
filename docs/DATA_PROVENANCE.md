# Dutton AI Detector 3.0 — Data Provenance & Licensing Analysis

Complete per-source machine-readable inventory is recorded in [DATASET_SOURCE_REGISTER.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/DATASET_SOURCE_REGISTER.csv), and document-level provenance is recorded in [DATASET_MANIFEST.jsonl](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/DATASET_MANIFEST.jsonl).

## 1. Source Investigation Summary (Candidates Probed)
During Phase 2 source investigation, we probed `HC3`, `RAID`, `CoAuthor`, `MAGE`, `MixSet`, `EditLens`, `DetectRL-X`, `SemEval-2024 Task 8 (M4)`, `dmitva`, `artem9k`, `GPT-wiki-intro`, `wardacoder/business-email-dataset`, `Crownelius/Creative-Writing-Gemini3Pro-2700x`, `ai4bharat/indic-instruct-data-v0.1`, `d0r1h/HindiNewSummaries`, `mteb/PunjabiNewsClassification`, and `Wikipedia (hi/pa)`.
- **`yafuly/MAGE`:** Hugging Face dataset card/files returned HTTP `401` (unauthorized/gated) on HF Hub while GitHub (`yafuly/MAGE`) lists code `Apache-2.0` / data `CC-BY-4.0`; excluded in favor of directly verifiable accessible sources.
- **`LaMP` (`Salemi et al.` / `haotiansun014/LaMP`):** Verified via investigation to be an LLM *personalization* benchmark (user history QA/classification), not an AI text authorship corpus; excluded.
- **`pangram/editlens_iclr` vs `ml-resources/editlens_iclr`:** Official `pangram/editlens_iclr` was gated/restricted, whereas public research mirror `ml-resources/editlens_iclr` was accessible (`HTTP 200`); `license` metadata is unspecified (`None`), so its `1,897` samples are explicitly flagged as `Unclear / Obtain Permission` for commercial production model training.

## 2. Licence & Commercial-Use Breakdown Across the `10,000` Samples

| Declared License | Commercial Use Permitted | Docs in 10K | Sources |
| :--- | :--- | ---: | :--- |
| `MIT` | **Yes** | 3,210 | `liamdugan/raid`, `WUJUNCHAO/DetectRL-X`, `wardacoder/business-email-dataset`, `Crownelius/Creative-Writing-Gemini3Pro-2700x`, `mteb/PunjabiNewsClassification` |
| `CC-BY-4.0` | **Yes** | 1,115 | `dmitva/human_ai_generated_text`, `d0r1h/HindiNewSummaries` |
| `Apache-2.0` | **Yes** | 762 | `d0rj/SemEval2024-task8` (M4 monolingual) |
| `CC-BY-SA-4.0` | **Yes (ShareAlike; check upstream Reddit/Wiki provenance)** | 1,304 | `Hello-SimpleAI/HC3` (`finance`, `medicine`, `open_qa`, `reddit_eli5`, `wiki_csai`) |
| `CC-BY-SA-3.0` | **Yes (ShareAlike)** | 236 | `hi.wikipedia.org`, `pa.wikipedia.org` |
| `AI4Bharat Release / Llama-2 Community License` | **Check Upstream Terms** | 142 | `ai4bharat/indic-instruct-data-v0.1` (`anudesh/hi`) |
| `Academic / Non-Specified Dataset Terms (UI MIT)` | **Unclear / Obtain Permission** | 1,054 | `CoAuthor` (`coauthor.stanford.edu`) |
| `Unspecified Academic Release (arXiv:2510.03154)` | **Unclear / Obtain Permission** | 1,897 | `ml-resources/editlens_iclr` |
| `Unspecified Academic Release (NAACL 2024)` | **Unclear / Obtain Permission** | 280 | `Dongping-Chen/MixSet` |

> [!IMPORTANT]
> For strict commercial deployment of trained V3 weights, training/commercial redistribution should filter strictly on `commercial_use in {"Yes", "Yes (ShareAlike)"}` OR obtain explicit written licences from `CoAuthor`, `EditLens`, `MixSet`, and `AI4Bharat` while keeping the `2,500`-document benchmark (or its `Yes`-licensed subset) as a reproducible research evaluation suite.

## 3. Authorship Verification & Known Source Limitations
- **Keystroke Log Verification (`CoAuthor`):** Every `ai_assisted_human` session (`1,000` docs) was reconstructed directly from event-by-event `textDelta` / `suggestion-select` JSONL logs confirming both `eventSource="user"` typing and accepted GPT-3 suggestions; shared prompt prefixes (`system-initialize`) were stripped cleanly so prompt text does not skew stylometry. Known limitation: single-model legacy assistant (`GPT-3 text-davinci`).
- **Paired Benchmark / Edit Tracking (`DetectRL-X`, `EditLens`, `MixSet`):** All `1,000` `human_edited_ai` documents originate from distinct underlying base documents verified never to overlap with `human` or `ai` samples in the `10,000`-doc corpus. Known limitation: `DetectRL-X` and `MixSet` reflect automated LLM editing operations (`polish`, `refine`, `rewrite`, `complete`) rather than natural human-in-the-loop prompt iterations.
- **Unseen Model & Domain Diversity (`RAID`, `SemEval2024-task8`, `HC3`, `Crownelius`, `dmitva`, `wardacoder`):** Filters `RAID` strictly to `attack=="none"` (no homoglyph/whitespace perturbation artifacts) and alternates sampling across paired Q&A (`HC3`, `dmitva`) by unique question/row index to avoid shared-prompt topic leakage. Known limitation: `wardacoder/business-email-dataset` and `dmitva` do not specify exact upstream generator model versions (`llm_business_email`, `llm_essay_corpus`).
