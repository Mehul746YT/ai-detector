# Dutton AI Detector 3.0 — Phase 8 Isolated Integration Report

## 1. Summary & Isolation Architecture
Track A (`dutton-v3-track_a-1.0`) has been integrated into a completely isolated package ([detector/v3](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/__init__.py)) with additive staging routes in [app.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/app.py), preserving V1, V2 (`detector/v2/`), and live production (`https://aidetector.duttonco.tech/` on branch `main`, commit `a0e0279`) unchanged.

### Module Structure (`detector/v3/`)
- [__init__.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/__init__.py): Exports version constants (`V3_CODE_VERSION = "3.0.0"`, `V3_MODEL_ID = "dutton-v3-track_a-1.0"`, `V3_TRACK = "track_a"`).
- [schemas.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/schemas.py): `DetectionResponseV3`, `TextQualityV3`, `EXPECTED_TRACK_A_SHA256`, `VALID_DECISION_STATES_V3`, and `LIMITATIONS_NOTICE_V3`.
- [preprocessing.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/preprocessing.py): Unwraps hard line wraps, strips boilerplate email headers (`From:`, `Subject:`, etc.) and zero-width characters, isolates quotes/code, and enforces EN vs Hindi (Devanagari) / Punjabi (Gurmukhi) / non-Latin language gating.
- [features.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/features.py): `38` domain-robust stylometric/entropy/cadence features (`DENSE_V3_NAMES`) + `512` delexicalized syntactic skeleton n-grams (`HASH_DIM_V3 = 512`).
- [model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py): Lazy, thread-safe singleton loader with mandatory SHA-256 checksum (`6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`) and strict schema validation.
- [inference.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/inference.py): Pure-NumPy inference (`M1` Syntactic LR + `M2` SiLU MLP + `M3` depth-3 GBDT + `Isotonic` calibration), OOD Z-score shrinkage, split-chunk mixed check (`>=160` words), and 5-state conservative decision logic (`ai_threshold = 0.75`, `human_threshold = 0.25`).
- [cache.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/cache.py): Isolated SHA-256-keyed `SafeV3TTLCache` (`max_entries=256`, `ttl=300s`) and `SlidingWindowRateLimiterV3` (`45 req / 60s`).
- [pipeline.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/pipeline.py): `TextDetectionPipelineV3` with bounded execution timeout guard (`5.0s` default) and `health()` inspection.
- `detector/v3/weights/v3_track_a.json`: Frozen Track A artifact (`168,410` bytes). Experimental `v3_track_b.json` is strictly excluded.

## 2. Serverless Deployment & Dependency Footprint
- **New Runtime Dependencies Added:** `0` (`requirements.txt` unchanged: `flask`, `requests`, `Pillow`, `numpy`, `pypdf`, `python-docx`). Inference uses pure Python + NumPy without `scipy` or `torch`.
- **Startup & Bundle Optimization:** [.vercelignore](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/.vercelignore) excludes `benchmarks/`, `docs/`, and `tests/` from serverless builds; cold artifact load observed locally at `4 ms` (and `10 ms` reported on browser first health poll).

## 3. Isolated Routes & Version Reporting
- `GET /v3` / `GET /v3/` — Renders [v3.html](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/templates/v3.html) (`X-Detector-Version: 3.0`, `X-Detector-Model: dutton-v3-track_a-1.0`, `Cache-Control: no-store`).
- `GET /api/v3/health` — Verifies artifact integrity (`integrity_ok`), load status, rate limiter config, and `isolated_from_v2: true` (`200` healthy / `503` degraded).
- `GET /api/v3/version` — Reports code version (`3.0.0`), model version, license tier (`Tier A`), SHA-256 checksum, thresholds, and locked-test reference figures.
- `POST /api/v3/analyze/text` — Real V3 inference endpoint leaving `/`, `/health`, `/analyze/text`, and `/api/v2/analyze/text` on V2 (`15/15` tests passing in `tests/test_v2_suite.py`).
