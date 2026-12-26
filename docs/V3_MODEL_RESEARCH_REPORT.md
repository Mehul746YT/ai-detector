# Dutton AI Detector 3.0 — Model Research & Development Report

Conducted via [train_and_validate_v3.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/train_and_validate_v3.py) on `train.jsonl` and `calibration.jsonl` ONLY (`locked_test.jsonl` untouched throughout R&D). Feature engineering and preprocessing improvements live in isolated research modules [preprocessing_v3.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/preprocessing_v3.py), [features_v3.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/features_v3.py), and [models_v3.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/models_v3.py).

## 1. Architectural Diagnosis & Representation Design
From [V3_FEATURE_AUDIT.md](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V3_FEATURE_AUDIT.md), V2 failed out-of-domain because:
1. Content word n-grams (`512` hashes) memorized topic keywords (`dmitva`/`artem9k`), flipping polarity on `business` (`AUROC=0.2776`).
2. Linear regression could not model domain-conditioned non-linear boundaries (e.g. formal academic/business prose naturally has few contractions and long words, which is only an AI cue when paired with low sentence-cadence variance and formulaic discourse scaffolding).
3. Editorial hard line-wraps (`\n` inside RAID abstracts) and email headers (`Subject:`, `From:`) distorted structural features.

V3 introduced:
- **38 Domain-Robust Stylometric, Rhythmic & Entropy Features (`DENSE_V3_NAMES`):** Entropy of word/sentence lengths, adjacent sentence length jump & vocabulary Jaccard similarity, moving-window (`w=20`) TTR & hapax ratio, formal transitions vs casual sentence starters (`And`/`But`/`So`), passive voice rate, modals, subordinators, acronyms, bullet formatting, and split-half intra-document stylistic divergence.
- **512 Delexicalized Syntactic Skeleton + Character N-Grams (`HASH_DIM_V3 = 512`):** Replaces topic nouns with morphological/casing classes (`<CAPS>`, `<CAP>`, `<N_ABS>`, `<ADV_LY>`, `<V_ING>`, `<V_ED>`, `<WS>/<WM>/<WL>`) while keeping function words (`the`, `of`, `however`, `that`, etc.) verbatim, plus `0.35x`-weighted char 4-grams.
- **Pure-NumPy Inference (<250 KB JSON, ~37–40ms median CPU latency):** Fits Vercel's lightweight serverless runtime (`requirements.txt` unchanged; zero GPU/PyTorch dependency).

## 2. Candidate Model Families Compared on Calibration Split

Full tabular comparison is in [V3_MODEL_COMPARISON.csv](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/docs/V3_MODEL_COMPARISON.csv).

| Track | Candidate Model | `n` (EN Cal) | Accuracy | Precision | Recall | FPR | F1 | AUROC | AUPRC | Brier | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Track A** (`Tier A`) | `M0_Dense_LR(l2=0.005)` | 700 | `0.8543` | `0.8821` | `0.8692` | `0.1672` | `0.8756` | `0.9154` | `0.9372` | `0.1155` | `0.0586` |
| **Track A** (`Tier A`) | `M1_Syntactic_LR(0.01,0.03)` | 700 | `0.8529` | `0.8762` | `0.8741` | `0.1777` | `0.8752` | `0.9169` | `0.9378` | `0.1144` | `0.0506` |
| **Track A** (`Tier A`) | `M2_SiLU_MLP(48,16,0.015)` | 700 | `0.8929` | `0.9183` | `0.8983` | `0.1150` | `0.9082` | **`0.9634`** | **`0.9755`** | `0.0770` | `0.0385` |
| **Track A** (`Tier A`) | `M3_GBDT(95,0.06,18.0)` | 700 | **`0.9043`** | **`0.9347`** | `0.9007` | **`0.0906`** | `0.9174` | `0.9596` | `0.9730` | `0.0799` | `0.0506` |
| **Track A** (`Tier A`) | **`V3_Ensemble_Cal(isotonic)`** | 700 | **`0.9043`** | `0.9325` | `0.9031` | `0.0941` | **`0.9176`** | `0.9616` | `0.9742` | **`0.0735`** | **`0.0119`** |
| **Track B** (`Tier A+B`) | `M0_Dense_LR(l2=0.005)` | 899 | `0.8276` | `0.8563` | `0.8414` | `0.1911` | `0.8488` | `0.8952` | `0.9167` | `0.1301` | `0.0532` |
| **Track B** (`Tier A+B`) | `M1_Syntactic_LR(0.01,0.03)` | 899 | `0.8331` | `0.8577` | `0.8511` | `0.1911` | `0.8544` | `0.8965` | `0.9179` | `0.1297` | `0.0544` |
| **Track B** (`Tier A+B`) | `M2_SiLU_MLP(48,16,0.015)` | 899 | **`0.8799`** | **`0.9115`** | `0.8762` | **`0.1152`** | **`0.8935`** | **`0.9478`** | **`0.9620`** | **`0.0929`** | `0.0528` |
| **Track B** (`Tier A+B`) | `M3_GBDT(95,0.06,18.0)` | 899 | `0.8676` | `0.9061` | `0.8588` | `0.1204` | `0.8818` | `0.9371` | `0.9541` | `0.1004` | `0.0487` |
| **Track B** (`Tier A+B`) | **`V3_Ensemble_Cal(platt)`** | 899 | `0.8610` | `0.8740` | **`0.8859`** | `0.1728` | `0.8799` | `0.9421` | `0.9581` | `0.0952` | **`0.0229`** |

*(Key insight: Non-linear interactions in `M2 SiLU MLP` and `M3 GBDT` improved calibration AUROC by `+0.046–0.051` and halved FPR compared to linear logistic models `M0`/`M1`!)*

## 3. Leave-One-Category-Out (LOCO) Generalisation Check (Track A Train Only)
Evaluated strictly inside `train.jsonl` by holding out each entire domain during fitting:
- Unseen `creative` (`n=451`): `M0=0.9535`, `M1=0.9539`, `M2=0.9463`, `M3=0.9286`, **`Ensemble=0.9555`**
- Unseen `news` (`n=435`): `M0=0.9374`, `M1=0.9382`, `M2=0.9581`, `M3=0.9550`, **`Ensemble=0.9729`**
- Unseen `technical_scientific` (`n=556`): `M0=0.5641`, `M1=0.5644`, **`M2=0.6097`**, `M3=0.5952`, `Ensemble=0.5921` (confirms scientific abstracts require explicit training domain coverage rather than zero-shot transfer!).

## 4. Transformer Feasibility Note & Language-Specific Assessment
- **Local Transformer Feasibility:** Vercel Python serverless functions enforce strict `250 MB` unzipped bundle limits and ~`1–2 GB` RAM without GPU. Bundling PyTorch + RoBERTa (`>800 MB`) locally would exceed serverless limits and add `1.5–4s` CPU latency. Retaining V3's compact pure-NumPy ensemble (`164–169 KB`, `~37–40 ms` p50 latency) as the always-on local core alongside optional `HFSuperAnnotateAdapter` / `HFFakespotAdapter` when user/server `HF_TOKEN` is supplied remains the practical architecture.
- **Separate Hindi/Punjabi Models:** Not justified empirically. Punjabi has `0` verified public AI documents; Track A Hindi has `0` AI documents. Rather than training brittle single-source models or letting English weights spike to `0.99`, V3 enforces strict language abstention (`Inconclusive` with fixed `0.50` neutral probability).

## 5. Robustness & Formatting Perturbation Checks ([test_v3_stability.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/test_v3_stability.py))
Both Track A (`0.4089`) and Track B (`0.0743`) exhibited **`0.0000` probability drift** under hard single-newline wraps, `\u200b` zero-width character insertion, and `From:`/`Subject:` email headers, while returning `Unable to analyse` on empty/short strings and `Inconclusive (0.50)` on Hindi/Punjabi inputs.
