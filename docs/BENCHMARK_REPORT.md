# Benchmark Methodology, Results & Limitations (Dutton AI Detector 2.0)

## 1. Dataset Curation & Leakage Prevention (`benchmarks/curate_datasets.py`)
Three strictly disjoint datasets were curated using non-overlapping index offsets and global SHA-256 deduplication (`OVERLAPS: 0 0 0` verified across all three splits):
- **Train Split (`train_split.jsonl`):** 1,592 base rows (796 human, 796 AI), expanded in `train_and_calibrate.py` with 280 length-matched short excerpts from the train split only (`train=1,872` total rows) to preserve length invariance.
- **Calibration Split (`calibration_split.jsonl`):** 400 rows (200 human, 200 AI) used exclusively for L2 hyperparameter selection and Platt scaling (`platt_scale=1.7145`, `platt_bias=0.1264`).
  - Observed Calibration Split Metrics (`0.50` threshold): AUROC = `0.8944`, ECE = `0.0276`, Brier Score = `0.1314`, F1 = `0.8050`, Recall = `0.8050`, FPR = `0.1950`.
- **Held-Out Test Benchmark (`test_benchmark.jsonl`):** 1,000 samples (500 human, 500 AI), untouched during training and calibration.
  - Sources: `dmitva/human_ai_generated_text`, `artem9k/ai-text-detection-pile`, Wikipedia extracts, and arXiv abstracts across academic essays, informative articles, technical/scientific abstracts, long texts, short texts, quoted texts, `human_edited_ai`, `ai_assisted_human`, informal, and formal persuasive writing.

## 2. Held-Out Comparison: V1 Baseline vs V2 Local Calibrated (`benchmarks/results_v1_vs_v2.json`)
Evaluated on the exact same 1,000 held-out samples with `enable_external=False` (external HF tokens not configured in test environment).

| Metric | V1 Baseline (`>=0.50`) | V2 Local Calibrated (`>=0.50`) | V2 Operating Point (`>=0.62`, `AI indicators detected`) |
| :--- | :--- | :--- | :--- |
| **Accuracy** | `0.5230` | `0.8130` | `0.8050` |
| **Precision** | `0.6456` | `0.8162` | `0.8605` |
| **Recall** | `0.1020` | `0.8080` | `0.7280` |
| **False-Positive Rate (FPR)** | `0.0560` | `0.1820` | `0.1180` |
| **False-Negative Rate (FNR)** | `0.8980` | `0.1920` | `0.2720` |
| **F1 Score** | `0.1762` | `0.8121` | `0.7887` |
| **AUROC** | `0.5162` | `0.8738` | `0.8738` |
| **Brier Score** | `0.2883` | `0.1383` | `0.1383` |
| **Expected Calibration Error (ECE)** | `0.1665` | `0.0494` | `0.0494` |
| **Median Latency (`p50`)** | `5.325 ms` | `36.921 ms` | `36.921 ms` |

### V2 Held-Out Category Breakdown (`0.50` Binary Threshold / Decisions)
- `academic_essay` (`n=340`): Recall `0.9010`, FPR `0.1149`
- `article_informative` (`n=209`): Recall `0.6800`, FPR `0.1468`
- `long_text` (`n=120`): Recall `0.8000`, FPR `0.0500`
- `quoted_text` (`n=80`): Recall `0.7500`, FPR `0.1750`
- `human_edited_ai` (`n=50` AI): Recall `0.8200` (vs V1 `0.0800`)
- `technical_scientific` (`n=60` Human): FPR `0.3000` (vs initial un-normalized prototype `0.4833`)
- `short_text` (`n=100`): Recall `0.7600`, FPR `0.4600`; V2 decision engine abstained (`Inconclusive`) on `37` of `100` short samples due to low statistical evidence under 50 words.

### V2 5-State Decision Distribution Across All 1,000 Test Samples
- `AI indicators detected`: `387`
- `Human indicators detected`: `351`
- `Mixed indicators`: `143`
- `Inconclusive`: `119`

## 3. False-Negative Investigation Findings (Phase 5)
1. **Why V1 Missed 89.8% of AI Writing:** V1's hard clamp (`min(final_score, 0.22)`), heavy personalization penalties (`3.5` weight vs `0`), narrow pre-2023 cliché triggers, and `1.5/17.5` cloud weight caused clean GPT/LLM essays lacking explicit clichés to score `<0.38`.
2. **Remaining V2 False Negatives (`136` at `0.62`, `96` at `0.50`):** Concentrated in fluent informative articles without discourse clichés, long multi-topic essays where surface uniformity averages out, and `human_edited_ai` where colloquial contractions soften surface markers. External neural sequence classifiers (`HFSuperAnnotateAdapter`, `HFFakespotAdapter`) are supported as optional ensemble layers when `HF_TOKEN` is supplied, though unbenchmarked here without live API tokens.

## 4. Documented Limitations
1. **No Proof of Authorship:** Statistical and surface n-gram features cannot establish definitive proof; ECE is `0.0494`, and `11.8%` of held-out human samples still crossed `0.62` at the binary threshold.
2. **Short & Technical Texts:** Inputs under 50 words (`short_text`) and dense third-person scientific abstracts (`technical_scientific`) exhibit elevated false-positive susceptibility (`30%` on arXiv abstracts at `0.50`); the engine abstains into `Inconclusive` across wide uncertainty bands under 50 words.
3. **English-Only Calibration:** Training and calibration used English corpora only; non-English / non-Latin inputs abstain as `Inconclusive`.
4. **Offline Local Benchmark Scope:** Live third-party inference (`HF_TOKEN`, `SIGHTENGINE_*`) is tested via mocked HTTP unit suites because no live paid/API credentials are configured in this environment.
