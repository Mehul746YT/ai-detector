# Dutton AI Detector 3.0 — Phase 8 Isolated Integration Report

## 1. Summary & Isolation Architecture
Track A (`dutton-v3-track_a-1.0`) has been integrated into an isolated package ([detector/v3](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/__init__.py)) with additive staging routes in [app.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/app.py), preserving V1, V2 (`detector/v2/`), and live production (`https://aidetector.duttonco.tech/` on branch `main`, commit `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`) unchanged.

- **Latest Verified Runtime Build Commit (`detector-v3`):** `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` (runtime code commit `7e053866cdd562c50607a4576122f31a448eecf4`)
- **Vercel Preview Deployment ID:** `8865568893`
- **Staging URL:** `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`
- **Model SHA-256 (`v3_track_a.json`):** `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084` (`168,410` bytes)

### Module Structure (`detector/v3/`)
- [__init__.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/__init__.py): Exports version constants (`V3_CODE_VERSION = "3.0.0"`, `V3_MODEL_ID = "dutton-v3-track_a-1.0"`, `V3_TRACK = "track_a"`).
- [schemas.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/schemas.py): `DetectionResponseV3`, `TextQualityV3`, `EXPECTED_TRACK_A_SHA256`, `VALID_DECISION_STATES_V3`, and `LIMITATIONS_NOTICE_V3`.
- [preprocessing.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/preprocessing.py): Unwraps hard line wraps, strips boilerplate email headers (`From:`, `Subject:`, etc.), strips `\x00` and zero-width characters, isolates quotes/code, and enforces EN vs Hindi (Devanagari) / Punjabi (Gurmukhi) / non-Latin language gating.
- [features.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/features.py): `38` domain-robust stylometric/entropy/cadence features + `512` delexicalized syntactic skeleton n-grams.
- [model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py): Lazy singleton loader with SHA-256 verification and strict schema validation.
- [inference.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/inference.py): Pure-NumPy inference (`M1` Syntactic LR + `M2` SiLU MLP + `M3` depth-3 GBDT + `Isotonic` calibration), OOD Z-score shrinkage, split-chunk mixed check (`>=160w`), and 5-state conservative decision engine (`ai_threshold = 0.75`, `human_threshold = 0.25`).
- [cache.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/cache.py): Isolated SHA-256-keyed `SafeV3TTLCache` (`max_entries=256`, `ttl=300s`) and `SlidingWindowRateLimiterV3` (`45 req / 60s`).
- [pipeline.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/pipeline.py): `TextDetectionPipelineV3` with bounded timeout guard (`5.0s`) and `health()` check.

## 2. Serverless Footprint & Measured Startup Resource Usage
- **Dependencies Added:** `0` (`requirements.txt` unchanged; `py -m pip check` -> `No broken requirements found`).
- **Bundle Size Optimization:** [.vercelignore](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/.vercelignore) excludes `benchmarks/`, `docs/`, and `tests/`.
- **Measured Cold-Start & RAM (Local Python 3.14 Windows Process):**
  - Cold artifact load: `19.48 ms` (first `264`-word end-to-end analysis: `211.39 ms`).
  - Process `WorkingSet64`: `57.23 MB` imported baseline -> `58.48 MB` after artifact load & inference (`+1.25 MB` delta; `tracemalloc` peak `743.5 KB`).

## 3. Isolated Routes & Version Reporting
- `GET /v3`, `GET /v3/` — Staging UI (`X-Detector-Version: 3.0`, `X-Detector-Model: dutton-v3-track_a-1.0`, `Cache-Control: no-store`).
- `GET /api/v3/health`, `GET /api/v3/version`, `POST /api/v3/analyze/text` — All V2 routes remain on `version: "2.0"`.

## 4. Known Limitations & Outstanding Defects
- Remote Vercel Preview endpoints on `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app` could not be probed directly over HTTP/browser due to Vercel SSO Deployment Protection (`302 -> vercel.com/sso-api`).
- Minor audit note: `model_loader.py` exception messages (`{exc}`) in `/api/v3/health` could include local path text on filesystem errors and should be sanitized prior to production release.
