# Dutton AI Detector 3.0 — Phase 9/12 Real API Verification Report

- **Target Revision Tested:** `detector-v3` commit `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` (runtime `7e053866cdd562c50607a4576122f31a448eecf4`)
- **Model Artifact Verified:** `dutton-v3-track_a-1.0` (`detector/v3/weights/v3_track_a.json`, SHA-256 `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`)
- **Vercel Preview Deployment:** ID `8865568893` | URL `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app`

## 1. Remote Vercel Staging Deployment Check (SSO Status)
- **GitHub/Vercel Build Verification:** PASS (`8865568893` built `success` on `3c574f1`).
- **Live Authenticated HTTP Verification on `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app`:** **`NOT VERIFIED` due to Vercel SSO Deployment Protection**.
  - Remote requests returned `HTTP 302 -> https://vercel.com/sso-api?...` and the interactive browser check redirected to `https://vercel.com/login` (`Title: Login – Vercel`). Per Phase 12 security rules, SSO protection was NOT weakened or bypassed, and the user declined interactive sign-in during audit.
- **Production Untouched Check (`https://aidetector.duttonco.tech`):** **PASS** — `/health` returned `200` (`version: "2.0"`); `/api/v3/health` returned `404`.

## 2. Live Local HTTP Staging Verification (`http://127.0.0.1:5055`) & Test Suite
Executed real unmocked Track A inference via both live Flask HTTP (`127.0.0.1:5055`) and `py -m unittest tests\test_v3_suite.py -v` (`11/11` OK in `0.555s`; V2 regression `tests\test_v2_suite.py` `15/15` OK in `0.287s`).

| Test Case | HTTP Status | Observed Classification | Calibrated Prob. | Measured Latency |
| :--- | ---: | :--- | ---: | ---: |
| English Informal Human (`72w`) | `200` | `Human indicators detected` | `0.1327` | `12 ms` |
| English Multi-Para AI (`110w`) | `200` | `AI indicators detected` | `0.9845` | `17 ms` |
| English Mixed Draft (`>160w`) | `200` | `Mixed indicators` | `0.8358` | `56 ms` |
| Business Email Human (`52w`) | `200` | `Inconclusive` | `0.3365` | `13 ms` |
| Creative Fiction Human (`57w`) | `200` | `Human indicators detected` | `0.1644` | `13 ms` |
| Technical Abstract Human (`54w`) | `200` | `Human indicators detected` | `0.1472` | `12 ms` |
| Short English (`22w`) | `200` | `Inconclusive` | `0.3493` | `13 ms` |
| Hindi (Devanagari) | `200` | `Inconclusive` | `0.5000` | `1 ms` |
| Punjabi (Gurmukhi) | `200` | `Inconclusive` | `0.5000` | `1 ms` |
| Very Short (`5w`) | `200` | `Unable to analyse` | `None` | `0 ms` |
| Empty / Malformed JSON | `400` | `Unable to analyse` | — | — |
| Oversized (`100,005` chars) | `413` | `Unable to analyse` | — | — |

## 3. Measured Performance Benchmarks (Phase 12 Section 4)
Measured directly on local Python process without mocking:
- **Cold-start artifact load:** `19.48 ms` | **Cold first `264w` `analyze()`:** `211.39 ms`
- **Warm uncached latency:**
  - `short_30w` (`15w`, `114c`): `mean = 10.85 ms`, `p50 = 10.73 ms`, `p95 = 13.51 ms`
  - `medium_150w` (`150w`, `1329c`): `mean = 14.56 ms`, `p50 = 13.94 ms`, `p95 = 15.63 ms`
  - `long_600w` (`608w`, `5129c`): `mean = 67.62 ms`, `p50 = 64.92 ms`, `p95 = 78.03 ms`
  - `max_99990c` (`19,998w`, `99,990c`): `mean = 877.56 ms`, `p50 = 875.05 ms`, `p95 = 890.25 ms` (`max = 938.94 ms`)
- **Warm cache hit (`150w`):** `mean = 1.243 ms`, `p95 = 1.719 ms`
- **Concurrent uncached load (`32` POSTs, `8` workers):** `807.7 ms` total (`39.6 req/s`), `p50 = 179.83 ms`, `p95 = 301.58 ms`, `0` errors (`statuses = {200}`).

## 4. Known Limitations & Outstanding Defects
- External provider tokens (`HF_TOKEN`, `SIGHTENGINE_*`) are unset locally (`False`); Track A operates purely locally.
- Remote Vercel Preview cold/warm timing and live Vercel lambda execution remain **`NOT VERIFIED`** due to SSO.
