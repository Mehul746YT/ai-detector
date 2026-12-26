# Dutton AI Detector 3.0 — Phase 9 Real API Verification Report

All checks executed against the actual `TextDetectionPipelineV3` inference engine loaded with frozen `v3_track_a.json`—without mocked model predictions—via both Flask test client ([tests/test_v3_suite.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/tests/test_v3_suite.py), `11/11` passing) and a live local Flask HTTP daemon (`http://127.0.0.1:5055`).

## 1. Environment & External Provider Audit
- Runtime environment credential check: `HF_TOKEN: False`, `SIGHTENGINE_API_USER: False`, `SIGHTENGINE_API_SECRET: False`.
- Local Track A inference runs with zero external API keys and exhibits zero runtime dependence on external Hugging Face or Sightengine services.

## 2. Live HTTP Verification Summary (`POST /api/v3/analyze/text`)

| Test Case | HTTP Status | Observed Outcome | Calibrated Prob. | Latency | Notes |
| :--- | ---: | :--- | ---: | ---: | :--- |
| English Informal Human (`72w`) | `200` | `Human indicators detected` | `0.1327` | `12 ms` | Header `X-Detector-Version: 3.0` |
| English Multi-Para AI (`110w`) | `200` | `AI indicators detected` | `0.9845` | `17 ms` | Agreement `High` |
| English Mixed Draft (`>160w`) | `200` | `Mixed indicators` | `0.8358` | `56 ms` | Split-half chunk check triggered |
| Business Email Human (`52w`) | `200` | `Inconclusive` | `0.3365` | `13 ms` | Conservative low-evidence abstention |
| Creative Fiction Human (`57w`) | `200` | `Human indicators detected` | `0.1644` | `13 ms` | Clean human protection |
| Technical Abstract Human (`54w`) | `200` | `Human indicators detected` | `0.1472` | `12 ms` | Avoided technical FP |
| Short English (`22w`) | `200` | `Inconclusive` | `0.3493` | `13 ms` | Short-text abstention active |
| Hindi (Devanagari) | `200` | `Inconclusive` | `0.5000` | `1 ms` | Neutral clamp + language gate |
| Punjabi (Gurmukhi) | `200` | `Inconclusive` | `0.5000` | `1 ms` | Neutral clamp + language gate |
| Very Short (`5w`) | `200` | `Unable to analyse` | `None` | `0 ms` | Below `10`-word minimum |
| Empty / Whitespace (`"   "`) | `400` | `Unable to analyse` | — | — | Structured JSON error |
| Malformed JSON (`"{bad-json"`) | `400` | `Unable to analyse` | — | — | Structured JSON error |
| Oversized (`100,005` chars) | `413` | `Unable to analyse` | — | — | Enforces `100,000`-char limit |

## 3. Concurrency, Timeout, Cold Reload & Cross-Contamination Verification
- **Concurrent HTTP Requests (`12` parallel requests across `8` threads):** Completed in `179.1 ms`, returning `12/12` HTTP `200` responses with valid `dutton-v3-track_a-1.0` payloads and thread-safe cache hits.
- **Timeout Guard Verification:** Configuring `inference_timeout_sec=1e-7` aborted inference without hanging worker threads and returned `Unable to analyse` (`evidence_quality: Unavailable`, `HTTP 504` at route layer), never a human classification.
- **Cold Reload:** `clear_v3_artifact_cache()` followed by `load_v3_artifact(force_reload=True)` succeeded in `4 ms`.
- **V2/V3 Isolation Verified Live & Production Untouched:**
  - Live Production (`https://aidetector.duttonco.tech/health`): `HTTP 200` (`version: "2.0"`), `https://aidetector.duttonco.tech/api/v3/health`: `HTTP 404` (production untouched).
  - Staging `/health`: `HTTP 200` (`version: "2.0"`), Staging `/api/v3/health`: `HTTP 200` (`model_version: "dutton-v3-track_a-1.0"`, `integrity_ok: true`).

## 4. Known Observation During Test Authorship
- A synthetic 64-word string cramming 10 template buzzwords into 4 sentences triggered Track A's OOD guard (`ood_rms_z = 5.942`), yielding `Inconclusive (0.689)`. Natural multi-paragraph AI outputs remain well inside distribution (`ood_rms_z = 1.921`).
