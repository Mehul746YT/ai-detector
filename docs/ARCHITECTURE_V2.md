# Dutton AI Detector 2.0 — Technical Architecture

## 1. System Overview
Dutton AI Detector 2.0 replaces the V1 heuristic average/clamp pipeline with a modular, reliability-first detection pipeline located under `detector/v2/` while keeping lightweight Flask + NumPy deployment compatibility on Vercel (`api/index.py`, `vercel.json`).

## 2. Text Detection Pipeline (`detector/v2/pipeline.py`)
```text
TEXT INPUT
    |
    v
[1] Input Validation & Preprocessing (preprocessing.py)
    - NFKC Unicode normalization, invisible/zero-width char stripping
    - Quote & inline code isolation (preserving prose)
    - English script & stopword language check
    - Evidence quality tiering (<10 invalid, <50 Low, <100 Moderate, 100+ High)
    - Multi-window segmentation (up to 3 x ~1,000-char windows)
    |
    v
[2] Safe Request Cache (cache.py)
    - In-memory TTL cache keyed by SHA-256 of normalized text + external mode
    |
    v
[3] Concurrent Provider Execution (adapters/)
    - LocalCalibratedAdapter (dutton-v2-logreg-cal-1.0, always available)
    - HFSuperAnnotateAdapter (SuperAnnotate/ai-detector, optional HF_TOKEN)
    - HFFakespotAdapter (fakespot-ai/roberta-base-ai-text-detection-v1, optional HF_TOKEN)
    |
    v
[4] Response Normalization & Reliability Registry (calibration.py, reliability.py)
    - Strict separation of ai_probability, human_probability, classification_label, etc.
    - Circuit breakers (threshold=3 failures, cooldown=60s) & latency tracking
    |
    v
[5] Calibration-Aware 5-State Decision Engine (decision.py)
    - Weighted fusion using registry profiles + uncertainty interval estimation
    - Segment spread check for mixed writing
    - Explicit abstention states:
        * AI indicators detected (>= 0.62)
        * Human indicators detected (<= 0.38)
        * Mixed indicators
        * Inconclusive
        * Unable to analyse (all providers failed or invalid input)
```

## 3. Feature Representation (`detector/v2/features.py`)
- **24 Dense Length-Invariant Features:** Function-word rate, average/std word length, 20-word windowed TTR and hapax ratio (eliminating raw document-length bias), sentence cadence (`CV`, skewness, IQR ratio with neutral defaults under 4 sentences), sentence opening diversity, first/second-person rates, contractions, punctuation rates, mid-sentence proper noun density, abstract suffix density, modern LLM discourse markers, n-gram repetition, and paragraph variance.
- **512 Signed Hashed N-Grams:** Deterministic `blake2b` signed hashing over word unigrams, word bigrams, and character 4-grams with log-TF L2 normalization.
- **Compact Model Artifact (`detector/v2/model_weights.json`, 11.4 KB):** L2-regularized Logistic Regression weights trained purely in NumPy (`l2_dense=0.005`, `l2_hash=0.01`) with Platt scaling parameters (`platt_scale=1.7145`, `platt_bias=0.1264`).

## 4. API Surface (`app.py`)
- `GET /` — Web interface (Dutton & Co. 7-tab detector + V2 text breakdown, privacy disclosures, copy/export).
- `GET /health` — Service health, artifact status, open circuit breakers, credential flags.
- `GET /api/providers` — Live provider registry profiles, measured validation metrics, runtime availability & latency.
- `POST /api/v2/analyze/text` — Native V2 JSON endpoint returning full `DetectionResponseV2` schema.
- `POST /analyze/text` — Backward-compatible endpoint merging V2 fields (`classification`, `calibrated_probability`, `uncertainty_interval`, `evidence_quality`, `provider_agreement`, `explanation`, `limitations_notice`, `providers`) with legacy fields (`final_score`, `verdict`, `signals`).
- `POST /analyze/code`, `POST /analyze/media`, `POST /verify/reverse` — Code, image, audio, video, document, and public archive reference lookup routes.
