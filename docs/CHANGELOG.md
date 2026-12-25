# Version History — Dutton AI Detector

## v2.0.0 — Reliability, Calibration & Architecture Overhaul (`detector-v2` -> `main`)
- **Modular V2 Pipeline (`detector/v2/`):** Added `preprocessing.py`, `features.py`, `calibration.py`, `reliability.py`, `decision.py`, `cache.py`, `pipeline.py`, and typed provider adapters.
- **Calibrated Text Classifier:** Trained length-invariant 24-dense + 512-hashed Logistic Regression (`dutton-v2-logreg-cal-1.0`, `model_weights.json`, 11.4 KB) with Platt scaling calibrated on a disjoint 400-sample validation split (`ECE=0.0276`).
- **Held-Out Benchmark (`test_benchmark.jsonl`, n=1,000):** Improved `AUROC` from `0.5162` (V1) to `0.8738` (V2), recall at `0.50` from `10.2%` to `80.8%` (`72.8%` at strict `0.62` AI threshold), `F1` from `0.1762` to `0.8121`, and reduced `ECE` from `0.1665` to `0.0494`.
- **Resilient Media & Text Adapters:** Added exponential-backoff retries, strict auth error handling, circuit breakers, and explicit `"Unable to analyse"` handling (never treating API errors as human).
- **Backend Observability & Routes:** Added `GET /health`, `GET /api/providers`, `POST /api/v2/analyze/text`, `X-Request-Id` tracing without text logging, and sliding-window rate limiting while keeping backward compatibility on `/analyze/text`.
- **Frontend V2 Interface (`templates/index.html`):** Added live word/character/evidence-tier counter, English support indicator, pipeline progress indicator, 5-state classification badges, calibrated estimate + uncertainty interval bar, agreement & evidence badges, explanation list, mandatory limitations notice, and Copy / JSON / TXT export actions.
- **Automated Test Suite (`tests/test_v2_suite.py`):** 15 unit, adapter-failure, circuit-breaker, edge-case, concurrency, caching, Flask route, and benchmark regression checks.

## v1.1.0 — Transparency & API Cleanup (`v1-backup`, commit `b05aa06`)
- Removed `umm-maybe/AI-image-detector`; kept Sightengine GenAI, `Organika/sdxl-detector` (testing), `SuperAnnotate/ai-detector`, `mo-thecreator/Deepfake-audio-detection`, and Sightengine Video.
- Added pre-submit privacy boxes, probabilistic wording, and archived reference lookups in `/verify/reverse`.
