# Dutton AI Detector 3.0 — Licensing Track Comparison (Track A vs Track B)

Evaluated side-by-side on the locked `2,500`-document test set (`locked_test.jsonl`, SHA-256 `dd3d0799...`). Zero Tier C samples (`EditLens`, `CoAuthor`, `MixSet`, `AI4Bharat`) were used in either track.

## 1. Track Definitions & Training Budgets
- **Track A (`Tier A Only` — Strict Commercial Clearance):**
  - Permitted Licenses: `MIT`, `CC-BY-4.0`, `Apache-2.0` ONLY.
  - Allocation Used: `2,917` Train (`2,786` pure + `131` Tier A mixed) and `759` Calibration (`726` pure + `33` mixed); binary EN classifier fitted on `2,690` pure EN train docs and calibrated on `700` pure EN cal docs.
  - Commercial Defensibility: **Strongest** — zero ShareAlike copyleft obligation or unspecified academic dataset contamination in model weights.
- **Track B (`Tier A + Tier B` — ShareAlike Experimental):**
  - Permitted Licenses: Tier A + `CC-BY-SA-4.0` (`Hello-SimpleAI/HC3`) + `CC-BY-SA-3.0` (`Wikipedia hi/pa`).
  - Allocation Used: `3,856` Train (`3,725` pure) and `993` Calibration (`960` pure); binary EN classifier fitted on `3,409` pure EN train docs and calibrated on `899` pure EN cal docs.
  - Licensing Caveat: Requires legal review of `CC-BY-SA` ShareAlike obligations (and HC3 upstream sub-corpus terms) before commercial redistribution.

## 2. Head-to-Head Locked Test Comparison (`n = 2,000` Pure + `500` Mixed)

| Dimension | Track A (`Tier A Only`, `thr=0.75`) | Track B (`Tier A+B`, `thr=0.65`) | Advantage |
| :--- | ---: | ---: | :--- |
| **Pure AUROC (`n=2,000`)** | **`0.8453`** (`[0.828, 0.862]`) | `0.8310` (`[0.813, 0.848]`) | **Track A** (`+0.0143`) |
| **English AUROC (`n=1,865`)** | **`0.8664`** (`[0.850, 0.882]`) | `0.8506` (`[0.833, 0.867]`) | **Track A** (`+0.0158`) |
| **Pure AUPRC / Brier / ECE** | `0.8477` / **`0.1707`** / `0.1181` | **`0.8511`** / `0.1763` / **`0.1144`** | Tie |
| **Discrete FPR (`AI indicators detected`)** | `0.0600` (`60/1000`) | **`0.0590`** (`59/1000`) | Tie (`~6%`) |
| **Discrete Precision / Recall** | `0.8917` / `0.4940` | **`0.9000` / `0.5310`** | **Track B** (`+3.7%` Recall) |
| **Unseen Holdout AI (`n=550`) AUROC** | **`0.8204`** (`rec@0.50=62.9%`) | `0.7653` (`rec@0.50=56.7%`) | **Track A** (`+0.0551`!) |
| **Seen AI (`n=450`) AUROC** | `0.8757` (`rec@0.50=77.3%`) | **`0.9114`** (`rec@0.50=84.7%`) | **Track B** |
| **`business` (`n=164`) AUROC / Rec** | `0.7739` / `17.39%` | **`0.8675` / `32.61%`** | **Track B** (`HC3 finance`) |
| **`informal` (`n=133`) AUROC / FPR** | `0.6787` / `15.94%` | **`0.7627` / `8.70%`** | **Track B** (`HC3 eli5`) |
| **`technical_scientific` (`n=431`) FPR / Rec** | **`8.77%`** / `42.69%` | `12.28%` / **`53.08%`** | Tradeoff |
| **`ai_assisted_human` CoAuthor AI-flag (`250`)** | **`11.2%` (`28`)** | `18.0%` (`45`) | **Track A** (fewer mixed FPs) |

## 3. Interpretation & Recommendation
- **Why Track A Generalized Better on Unseen Models (`0.8204` vs `0.7653`):** Adding `HC3` in Track B gave strong gains on in-domain informal/finance text and ChatGPT-era seen models (`AUROC 0.9114`), but slightly tuned `Platt` weights toward ChatGPT/QA style, hurting `deepseek-v3`, `gemini-3-pro`, and `bloomz`.
- **Why Track A is the Recommended Production Candidate:** Track A achieves superior overall AUROC (`0.8453`), superior unseen-model generalisation (`0.8204`), equally low discrete Human FPR (`6.0%`), far safer behavior on collaborative human drafts (`11.2%` vs `18.0%` AI-flagged), AND **complete commercial licence clarity (`MIT`/`CC-BY-4.0`/`Apache-2.0` only)**.
