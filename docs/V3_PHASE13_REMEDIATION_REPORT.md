# Dutton AI Detector 3.0 — Phase 13 Security Remediation & Operational Hardening Report

**Final Status:** **`REMEDIATION COMPLETE – READY FOR OWNER REVIEW`**

- **Branch:** `detector-v3` (Pre-remediation commit audited: `91e53300ac07dd1a028c87619b88bce1ddc35ba0`, Preview Deployment `8866019543` -> `https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`)
- **Production Branch (`main` at `a0e0279`):** Verified untouched (`https://aidetector.duttonco.tech/health` returns `version: "2.0"`; `/api/v3/health` returns `404`).
- **Model & Dataset Hashes Preserved Unchanged:**
  - Track A (`detector/v3/weights/v3_track_a.json`, `dutton-v3-track_a-1.0`): `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`
  - V2 (`detector/v2/model_weights.json`): `d57243f65663c36b3a78bb63e24fa92d3f41c8526194215c0b2ac65df1c7ff82`
  - Locked Test (`benchmarks/data_v3/locked_test.jsonl`): `dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`

---

## 1. Security Findings Before Remediation
1. **Error / Path Information Leakage Risk ([model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py)):**
   - `load_v3_artifact()` populated `meta["path"] = os.path.basename(target_path)` and formatted load exceptions as `f"Failed to load V3 artifact ({type(exc).__name__}): {exc}"`, returned directly via `GET /api/v3/health` and `DetectionResponseV3.error`. Under an `OSError`, `PermissionError`, or `JSONDecodeError`, raw `{exc}` could leak internal filesystem paths or parser details.
2. **Optional Checksum Bypass Parameter (`verify_checksum=False`):**
   - `load_v3_artifact(..., verify_checksum=True)` and `TextDetectionPipelineV3(..., verify_checksum=True)` accepted a `verify_checksum` keyword flag capable of bypassing SHA-256 verification if invoked in Python.
3. **Rate-Limiter Serverless Scope & Edge IP Selection:**
   - `_client_key()` prioritized client-supplied `X-Forwarded-For` before Vercel-managed edge headers (`X-Vercel-Forwarded-For` / `X-Real-Ip`), and `/api/v3/health` did not expose the per-instance limitation of `SlidingWindowRateLimiterV3`.

## 2. Remediation Changes Implemented
1. **Unconditional SHA-256 Verification ([model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py), [pipeline.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/pipeline.py)):**
   - Completely removed `verify_checksum` parameter from `load_v3_artifact()` and `TextDetectionPipelineV3.__init__()`. Passing `verify_checksum=False` raises `TypeError`. SHA-256 verification against `EXPECTED_TRACK_A_SHA256` is mandatory on every load path (`checksum_enforced: True`).
2. **Sanitized Public Errors & Path Removal:**
   - Replaced `meta["path"]` with static `"artifact_id": "v3_track_a"`.
   - Mapped `OSError`/`PermissionError`, `JSONDecodeError`/`UnicodeDecodeError`, and schema errors strictly to static sanitized messages (`storage or permission error`, `corrupted (invalid JSON format)`, `failed schema validation`), while logging only safe internal diagnostic tags (`logger.error("v3_artifact_io_error error_type=%s", type(exc).__name__)`) without raw paths or user text.
3. **Rate-Limiter Hardening & Serverless Assessment ([app.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/app.py), [cache.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/cache.py)):**
   - Added `_v3_client_key()` prioritizing `X-Vercel-Forwarded-For`, then `X-Real-Ip`, then `X-Forwarded-For` / `remote_addr` to mitigate client header spoofing behind Vercel's edge proxy.
   - Updated `SlidingWindowRateLimiterV3.config()` in `/api/v3/health` to state `"scope": "in_memory_per_instance"` and `"shared_store_configured": False` cleanly.
   - **Shared Rate Limiting Assessment:** True global rate limiting across concurrent Vercel lambdas and cold starts requires external shared state (e.g. Upstash Redis REST / Vercel KV queried via `requests` with zero new packages). Environment inspection confirmed `KV_REST_API_URL`, `KV_REST_API_TOKEN`, `UPSTASH_REDIS_REST_URL`, and `UPSTASH_REDIS_REST_TOKEN` are all unconfigured (`False`), so distributed enforcement is NOT claimed and requires provisioning external KV credentials before global scaling guarantees apply.

## 3. Authenticated Vercel Preview Verification
- Checked `https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app/v3` via headless browser: redirected to `https://vercel.com/login?next=%2Fsso-api...` (`Title: Login – Vercel`).
- Per strict Phase 13 policy (do not weaken/bypass Vercel SSO, and no interactive owner sign-in completed), hosted preview checks for `/v3`, `/api/v3/health`, `/api/v3/version`, and `/api/v3/analyze/text` on `*.vercel.app` remain **`NOT VERIFIED`**.

## 4. Verification & Regression Results (Actual Measured Runs)
- **Hardened V3 Test Suite ([tests/test_v3_suite.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/tests/test_v3_suite.py)):** **`12/12` passed** (`0.486s`) — includes new regression tests verifying:
  - `load_v3_artifact(verify_checksum=False)` and `TextDetectionPipelineV3(verify_checksum=False)` raise `TypeError`.
  - Simulated `PermissionError` containing `C:\private\server\secrets\v3_track_a.json` returns `503` + `Unable to analyse` cleanly with zero path leakage in `/api/v3/health` or `/api/v3/analyze/text`.
  - Simulated `JSONDecodeError` carrying `/var/task/...` returns sanitized `503` without revealing filesystem paths.
  - Missing & tampered weight files rejected (`503`, `checksum_enforced: True`).
  - Spoofing `X-Forwarded-For` while sending trusted `X-Vercel-Forwarded-For` triggers `HTTP 429` cleanly at request `4`.
- **V2 Regression Suite ([tests/test_v2_suite.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/tests/test_v2_suite.py)):** **`15/15` passed** (`0.305s`).
- **Dependency Security Check:** `py -m pip check` -> `No broken requirements found.` (`0` new packages).
- **Rate-Limiter Burst & Concurrency Tests:**
  - `50`-request sequential burst (`limit=45/60s`): `{200: 45, 429: 5}`, first `429` cleanly at index `45`.
  - `30` concurrent requests (`8` threads, `cap=20`): `{200: 20, 429: 10}` in `56.8 ms` with zero thread-safety failures.
- **Live Local Staging HTTP (`http://127.0.0.1:5055`):**
  - `GET /api/v3/health`: `200`, `model_version="dutton-v3-track_a-1.0"`, `checksum_enforced=True`, `integrity_ok=True`, `rate_limiter.scope="in_memory_per_instance"`, `load_ms=6`.
  - `GET /api/v3/version`: `200`, matching SHA-256 `6d32f4088afc...`.
- **Desktop (`1280x800`) & Mobile (`390x844`) UI Regression Check (`http://127.0.0.1:5055/v3`):**
  - Zero console/page errors and zero horizontal overflow on both viewports.
  - `Sample: Informal Human` -> `Human indicators detected` (`14.8%`, `12 ms`).
  - `Sample: Polished Essay` -> `AI indicators detected` (`98.5%`, `38 ms`).
  - `Sample: Short (<60w)` (`21w`) -> `Mixed indicators` (`38.5%`, `19 ms`, `Evidence: Low`, `Agreement: Low`, `spread=58%` across `M1 4.8% / M2 62.7% / M3 49.2%`) — expected behavior of untouched Track A decision rules cleanly abstaining from binary accusation.

## 5. Remaining Risks & Unverified Checks
1. **Unverified Hosted Preview:** Live authenticated HTTP/browser behavior on Vercel's hosted Preview URL (`*.vercel.app`) remains `NOT VERIFIED` behind Vercel SSO until the owner signs in and reviews.
2. **Per-Lambda Rate Limiter Scope:** Without external Vercel KV / Upstash Redis credentials, rate limits apply per serverless container instance rather than globally.
3. **Documented Track A Model Accuracy Limitations (Untouched):** Elevated human FPs in `informal` (`15.94%`), `short <60w` (`15.07%`, AUROC `0.5331`), and `technical_scientific` (`8.77%`), plus lower recall on unseen `bloomz` / `mpt`.
