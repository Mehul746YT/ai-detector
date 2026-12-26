# Dutton AI Detector 3.0 — Unchanged V2 Baseline Report on Locked 2,500-Doc Test Set

Evaluated via [v3_eval_v2_baseline.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_eval_v2_baseline.py) using the completely unchanged V2 model (`dutton-v2-logreg-cal-1.0`, commit `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`, `enable_external=False`). Integrity details are recorded in [LOCKED_TEST_INTEGRITY.md](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/LOCKED_TEST_INTEGRITY.md) (`locked_test.jsonl` SHA-256: `dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`).

---

## 1. Pure Authorship Binary Evaluation (`1,000` Human vs `1,000` AI = `2,000` Docs)

### Overall Binary Performance (All Languages, `n = 2,000`)
| Metric | Score Threshold `>= 0.50` (95% CI) | V2 AI Threshold `>= 0.62` (95% CI) |
| :--- | :--- | :--- |
| **Accuracy** | `0.5880` (`[0.5663, 0.6094]`) | `0.5895` (`[0.5678, 0.6109]`) |
| **Precision** | `0.5809` (`[0.5513, 0.6099]`) | `0.5951` (`[0.5634, 0.6260]`) |
| **Recall** | `0.6320` (`[0.6017, 0.6613]`) | `0.5600` (`[0.5291, 0.5905]`) |
| **False-Positive Rate (FPR)** | **`0.4560`** (`[0.4254, 0.4870]`) | **`0.3810`** (`[0.3514, 0.4115]`) |
| **False-Negative Rate (FNR)** | `0.3680` (`[0.3387, 0.3983]`) | `0.4400` (`[0.4095, 0.4709]`) |
| **F1 Score** | `0.6054` (`[0.5822, 0.6276]`) | `0.5770` (`[0.5516, 0.6008]`) |
| **AUROC** | `0.5999` (`[0.5743, 0.6254]`) | `0.5999` (`[0.5743, 0.6254]`) |
| **AUPRC** | `0.5644` (`[0.5778, 0.6267]`) | `0.5644` (`[0.5778, 0.6267]`) |
| **Brier Score** | `0.3130` (`[0.2969, 0.3289]`) | `0.3130` (`[0.2969, 0.3289]`) |
| **Expected Calibration Error (ECE)** | `0.2355` (`[0.2165, 0.2603]`) | `0.2355` (`[0.2165, 0.2603]`) |

*(English-only pure subset `n = 1,865` [`885` H, `980` AI]: Accuracy `0.5893` / `0.5898`, Precision `0.6057` / `0.6240`, Recall `0.6255` / `0.5520`, FPR `0.4508` / `0.3684`, F1 `0.6155` / `0.5858`, AUROC `0.6044` [`0.5766, 0.6293`], AUPRC `0.6217`, ECE `0.2229`, Brier `0.3058`. Median latency across `2,500` docs: `p50 = 25.689 ms`, `p95 = 42.291 ms`.)*

### 5-State Discrete Outcome Matrix ([V2_CONFUSION_MATRICES.json](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V2_CONFUSION_MATRICES.json))
| True Authorship | `AI indicators detected` | `Human indicators detected` | `Mixed indicators` | `Inconclusive` | `Unable to analyse` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`human` (`n=1,000`)** | **314** (`31.4%`) | 334 (`33.4%`) | 98 (`9.8%`) | 254 (`25.4%`) | 0 |
| **`ai` (`n=1,000`)** | **511** (`51.1%`) | 279 (`27.9%`) | 76 (`7.6%`) | 134 (`13.4%`) | 0 |

---

## 2. Comparison Against Original V2 `1,000`-Sample Benchmark

| Metric | Old V2 Benchmark (`n=1,000`, in-domain) | Locked V3 Benchmark (`n=2,000` pure) | Delta / Shift |
| :--- | ---: | ---: | :--- |
| **AUROC** | `0.8738` | **`0.5999`** | **-0.2739** |
| **FPR (`@0.50`)** | `0.1820` | **`0.4560`** | **+0.2740** (worse) |
| **FPR (`@0.62`)** | `0.1180` | **`0.3810`** | **+0.2630** (worse) |
| **Recall (`@0.50`)** | `0.8080` | `0.6320` | **-0.1760** |
| **Recall (`@0.62`)** | `0.7280` | `0.5600` | **-0.1680** |
| **ECE** | `0.0494` | **`0.2355`** | **+0.1861** (worse) |
| **Brier Score** | `0.1383` | **`0.3130`** | **+0.1747** (worse) |

### Why V2 Degraded So Sharply
1. **Severe Source Overfitting to V2 Training Vocabulary:** V2 was trained narrowly on `1,872` rows dominated by `dmitva/human_ai_generated_text` student essays and `artem9k` web text using `512` blake2b-hashed word/char n-grams. On held-out `dmitva` human essays inside `locked_test.jsonl` (`n=125`), V2's human FPR@0.62 was only `7.2%`; on unseen domains (`EditLens amazon_reviews` `93.6%` FPR, `reddit_writing_prompts` `85.3%` FPR, `HC3 finance` `51.3%` FPR, `enron_email` `46.8%` FPR), V2 suffered extreme domain shift.
2. **Domain Polarity Inversion (`business`, `technical_scientific`, `informal`):** In `business` (`n=164`), V2 gave higher AI scores to real human Enron/finance emails (`0.5667`) than AI business writing (`0.2992`), yielding `AUROC = 0.2776`. In `technical_scientific` (`n=431`), V2 scored `AUROC = 0.4522` with only `19.6%` recall at `0.62`.
3. **Aggressive Calibration Extrapolation:** V2's Platt slope (`1.7145`) pushed out-of-domain logits toward extreme probabilities (`0.01` and `0.99`), inflating ECE to `0.2355`.

---

## 3. Breakdowns by Category, Length, Language & Model Family

Full tabular metrics live in [V2_CATEGORY_METRICS.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V2_CATEGORY_METRICS.csv) and [V2_LANGUAGE_METRICS.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V2_LANGUAGE_METRICS.csv).

### Document Length (`n = 2,000` Pure)
| Length Bucket | `n_total` (`H`/`AI`) | Human FPR (`0.50` / `0.62`) | AI Recall (`0.50` / `0.62`) | AUROC | ECE | Brier |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `short` (`20–59w`) | `96` (`73` / `23`) | `0.6027` / `0.5890` | `0.7391` / `0.6957` | `0.5164` | `0.4533` | `0.4407` |
| `medium` (`60–199w`) | `777` (`380` / `397`) | `0.5026` / `0.4447` | `0.5491` / `0.4710` | `0.5043` | `0.3038` | `0.3659` |
| `long` (`>= 200w`) | `1,127` (`547` / `580`) | `0.4040` / `0.3090` | `0.6845` / `0.6155` | `0.6799` | `0.1869` | `0.2657` |

*(Key insight: V2 failed nearly at coin-flip AUROC on both `short` `0.5164` and `medium` `0.5043` documents!)*

### Notable Category Highlights
- **Highest False-Positive Categories (`FPR@0.62`):** `creative` `0.7667` (`n=90 H`), `persuasive` `0.7949` (`n=39 H`; AI `n=5`, insufficient paired), `informal` `0.5507` (`n=69 H`), `business` `0.4831` (`n=118 H`), `article_informative` `0.4275` (`n=131 H`), `news` `0.4077` (`n=130 H`).
- **Academic (`n=24`: `12 H / 12 AI`):** `FPR@0.62 = 0.0833`, `Recall@0.62 = 0.3333`, `AUROC = 0.6111`.
- **Technical/Scientific (`n=431`: `171 H / 260 AI`):** `FPR@0.62 = 0.1520`, `Recall@0.62 = 0.1962`, `AUROC = 0.4522`.

### Language Behavior (`en`, `hi`, `pa`)
- **`en` (`n=1,865`):** `AUROC = 0.6044`, `FPR@0.62 = 0.3684` (`314` human docs discretely flagged AI), `Recall@0.62 = 0.5520`.
- **`hi` (`n=93`: `73 H / 20 AI`):** V2's language gate discretely abstained **`73/73` human and `20/20` AI (`100% Inconclusive`)**. Underlying raw probabilities showed `AUROC = 0.8339` (likely driven by domain topic difference between `HindiNewSummaries` news `FPR=4.55%` vs `anudesh` Q&A) but flagged `72.4%` (`21/29`) of Hindi Wikipedia humans above `0.62` raw score.
- **`pa` (`n=42`: `42 H / 0 AI`, insufficient paired count):** Discretely abstained `42/42` (`100% Inconclusive`), while underlying raw score was severely AI-biased (`human_prob_mean = 0.7847`, `76.19% >= 0.62`).

### Seen vs Unseen AI Models
- **Seen Model Families (`n=450` AI vs `1,000` H):** `Recall@0.50 = 0.5600`, `Recall@0.62 = 0.4800`, `AUROC vs 1000H = 0.5573` (`gpt2` `0.25`, `llama-chat` `0.1463`, `mistral` `0.3182`, `chatgpt` `0.4541`).
- **Unseen Holdout Model Families (`n=550` AI vs `1,000` H):** `Recall@0.50 = 0.6909`, `Recall@0.62 = 0.6255`, `AUROC vs 1000H = 0.6348` (`deepseek-v3` `0.9672`, `gemini-3-pro` `0.9111` vs `claude-sonnet-4-20250514` `0.4600`, `mpt` `0.2500`, `mpt-chat` `0.3671`, `bloomz` `0.4227`).

---

## 4. Mixed-Authorship Evaluation (`250` + `250`, Separate From Binary)

Detailed rows appear in [V2_MIXED_AUTHORSHIP_RESULTS.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V2_MIXED_AUTHORSHIP_RESULTS.csv). No sentence-level attribution is claimed.

| Mixed Class (`n`) | `AI indicators detected` | `Human indicators detected` | `Mixed indicators` | `Inconclusive` | Prob Mean (Median, IQR) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`human_edited_ai` (`250`)** | 182 (**72.8%**) | 32 (`12.8%`) | 15 (`6.0%`) | 21 (`8.4%`) | `0.7593` (`0.9086`, `[0.624, 0.988]`) |
| **`ai_assisted_human` (`250`)** | 116 (**46.4%**) | 55 (`22.0%`) | 32 (`12.8%`) | 47 (`18.8%`) | `0.5607` (`0.6041`, `[0.373, 0.773]`) |

- **Error Analysis:** On `CoAuthor` (`ai_assisted_human`, predominantly human-typed stories/essays), V2 flagged nearly half (`46.4%`, and `52.0%` on persuasive essays) discretely as `"AI indicators detected"`. Meanwhile on `human_edited_ai`, `EditLens enron_email` (`35.7–47.6%` AI-flagged) and `claude-sonnet-4-20250514` (`51.9%` AI-flagged, `22.2%` human-flagged) frequently evaded detection while `DetectRL-X` (`76.4%`) and `MixSet` (`77.1%`) triggered strongly.

---

## 5. Representative False-Positive & False-Negative Diagnostic Metadata
*(Raw document text omitted to preserve test set confidentiality.)*
- **Representative High-Confidence False Positives (`prob = 0.99` on real humans):** `v3_07566` (`DetectRL-X creative`, `1,224w`), `v3_07615` (`EditLens enron_email`, `73w`), `v3_07665` (`EditLens amazon_reviews`, `81w`), `v3_07710` (`EditLens reddit_writing_prompts`, `184w`), `v3_07769` (`DetectRL-X news`, `410w`). Dominant driver: extreme `Calibrated Statistical & N-Gram Model >= 0.99` caused by out-of-distribution `512` hashed n-gram weights.
- **Representative High-Confidence False Negatives (`prob = 0.01` on real AI):** `v3_07534` (`raid abstracts`, `mistral-chat`, `144w`), `v3_07587` (`raid abstracts`, `mpt-chat`, `97w`), `v3_07610` (`raid abstracts`, `llama-chat`, `366w`), `v3_07719` (`EditLens enron_email`, `claude-sonnet-4-20250514`, `86w`), `v3_07775` (`EditLens enron_email`, `claude-sonnet-4-20250514`, `241w`), `v3_07844` (`raid books`, `mpt`, `357w`).
