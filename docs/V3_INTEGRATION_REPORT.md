# Dutton AI Detector 3.0 — Phase 8/13 Isolated Integration Report

- **Target Branch:** `detector-v3` (audited commit `91e53300ac07dd1a028c87619b88bce1ddc35ba0`, updated with Phase 13 hardening; production `main` untouched at `a0e0279`)
- **Latest Audited Preview Deployment:** `8866019543` (`https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`)
- **Track A Model SHA-256:** `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084` (`168,410` bytes, `dutton-v3-track_a-1.0`)

## 1. Isolated Package Structure (`detector/v3/`)
- [__init__.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/__init__.py): Exports `V3_CODE_VERSION = "3.0.0"`, `V3_MODEL_ID = "dutton-v3-track_a-1.0"`, `V3_TRACK = "track_a"`.
- [schemas.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/schemas.py): `DetectionResponseV3`, `TextQualityV3`, `EXPECTED_TRACK_A_SHA256`, `VALID_DECISION_STATES_V3`, `LIMITATIONS_NOTICE_V3`.
- [preprocessing.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/preprocessing.py): Unwraps line wraps, strips headers/zero-width/NUL bytes, isolates quotes/code, applies EN vs Hindi/Punjabi/non-Latin gate.
- [features.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/features.py): `38` domain-robust stylometric/cadence features + `512` delexicalized syntactic n-grams.
- [model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py): Lazy loader with **mandatory unconditional** SHA-256 verification and sanitized static error messages (Phase 13 hardened).
- [inference.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/inference.py): Pure-NumPy `M1 + M2 + M3 + Isotonic` inference (`ai_threshold=0.75`, `human_threshold=0.25`) and 5-state conservative decision engine.
- [cache.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/cache.py): SHA-256-keyed `SafeV3TTLCache` and `SlidingWindowRateLimiterV3` reporting `scope: "in_memory_per_instance"` & `shared_store_configured`.
- [pipeline.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/pipeline.py): `TextDetectionPipelineV3` with `5.0s` timeout guard, strict checksum enforcement, and `health()` inspection.

## 2. Footprint & Production Isolation
- **Zero new packages** in `requirements.txt`; [.vercelignore](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/.vercelignore) excludes `benchmarks/`, `docs/`, and `tests/`.
- Cold load measured at `19.48 ms` (first `264w` call `211.39 ms`); process `WorkingSet64` delta `+1.25 MB`.
- V1/V2 modules (`detector/v2/`), routes (`/`, `/health`, `/analyze/text`, `/api/v2/analyze/text`), and `tests/test_v2_suite.py` (`15/15` passing) are completely preserved.
