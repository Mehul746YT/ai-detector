# Dutton AI Detector 3.0 — False-Positive Analysis (Locked Test `n = 1,000` Pure Human + `n = 250` AI-Assisted)

Reducing false positives on genuine human prose was the #1 design goal for V3.

## 1. Aggregate Human False-Positive Reduction
| Metric | V2 Baseline | V3 Track A (`thr=0.75`) | V3 Track B (`thr=0.65`) | Improvement |
| :--- | ---: | ---: | ---: | :--- |
| **Discrete Human `"AI indicators detected"` Count** (`n=1,000` H) | **314 (`31.4%`)** | **60 (`6.0%`)** | **59 (`5.9%`)** | **-81.2% FPs** |
| **English-Only Discrete Human FPR (`n=885` H)** | `35.48%` (`314`) | `6.78%` (`60`) | **`6.67%` (`59`)** | **-5.3x lower FPR** |
| **Human `Inconclusive` + `Mixed` Abstention (`n=1,000` H)** | `35.2%` (`352`) | `36.0%` (`360`) | `33.3%` (`333`) | Comparable abstention! |
| **Score FPR at Raw `0.50` Threshold (`n=1,000` H)** | `45.6%` (`456`) | **`23.9%` (`239`)** | `26.3%` (`263`) | `-19.3` to `-21.7 pts` |
| **`ai_assisted_human` CoAuthor AI-Flagged (`n=250`)** | **116 (`46.4%`)** | **28 (`11.2%`)** | **45 (`18.0%`)** | **-4.1x lower over-flagging** |

## 2. Category-by-Category Human False-Positive Protection ([V3_CATEGORY_EVALUATION.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V3_CATEGORY_EVALUATION.csv))

| Human Category (`n`) | V2 FPR (`@0.62`) | Track A Disc. FPR | Track B Disc. FPR | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `creative` (`90`) | **`76.67%`** | **`1.11%`** (`1/90`) | **`1.11%`** (`1/90`) | Virtually eliminated creative fiction FPs |
| `business` (`118`) | **`48.31%`** | **`3.39%`** (`4/118`) | **`3.39%`** (`4/118`) | Fixed Enron/finance domain inversion |
| `article_informative` (`131`) | `42.75%` | **`1.53%`** (`2/131`) | `3.05%` (`4/131`) | Wikipedia & encyclopedic articles well protected |
| `news` (`130`) | `40.77%` | `4.62%` | **`3.08%`** | Clean news protection |
| `essay` (`122`) | `7.38%` | **`1.64%`** | `2.46%` | Student essays safely below 2.5% FPR |
| `persuasive` (`39`) | `79.49%` | `7.69%` | **`5.13%`** | Massive drop from 79.5% to ~5–8% |
| `academic` (`12`, small `n`) | `8.33%` | `8.33%` (`1/12`) | `8.33%` (`1/12`) | `1` peer review flagged |
| `technical_scientific` (`171`) | `15.20%` | **`8.77%`** (`15/171`) | `12.28%` (`21/171`) | Largest residual FP source (`liamdugan/raid abstracts`) |
| `explanatory` (`118`) | `34.75%` | `12.71%` (`15/118`) | `11.02%` (`13/118`) | Mostly `HC3 open_qa` / `wiki_csai` / `EditLens fineweb_edu` |
| `informal` (`69`) | `55.07%` | `15.94%` (`11/69`) | **`8.70%`** (`6/69`) | Track B (`HC3 reddit_eli5`) halves Track A's informal FPs |

## 3. High-Risk Edge Groups Audited Explicitly
1. **Short Human Documents (`20–59w`, `n=73` H):** V2 score FPR@0.62 was `58.9%`; **Track B** reduced discrete `"AI indicators detected"` FPR to **`6.85%`** (`52.05%` cleanly abstained into `Inconclusive`), while Track A had **`15.07%`** (`64.38%` abstained). *(Notice: underlying short-text AUROC remains ~`0.51–0.53`, meaning conservative abstention is essential.)*
2. **Quoted Human Writing (`quote_ratio >= 0.25`, `n=90` H):** Track A flagged `5/90` (`5.56%`); **Track B flagged only `2/90` (`2.22%`)**!
3. **Hindi & Punjabi Human Writing (`hi=73 H`, `pa=42 H`):** **0% (`0/115`) discrete false positives** in BOTH Track A and Track B (`100%` cleanly abstained as `Inconclusive` with exact `0.5000` neutral probability).
4. **Remaining 59–60 False Positives Root Cause:** Top remaining Track B FPs (`prob 0.95–0.99`, `ood_rms_z ~ 0.48–1.23`) occur in formal technical/encyclopedic abstracts (`16` in `RAID abstracts`, `6` in `HC3 wiki_csai`, `5` in `fineweb_edu`) and clean conversational explainers (`5` in `reddit_eli5`) whose surface structure is syntactically regular, impersonal, and contraction-free with moderate length.
