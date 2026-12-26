# Dutton AI Detector 3.0 — Phase 10/12 Privacy & Security Audit Report

- **Audited Commit (`detector-v3`):** `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` | **Deployment ID:** `8865568893`
- **Staging URL:** `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app`
- **Model Artifact SHA-256:** `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`

## 1. Security, Privacy & Reliability Findings

| Audit Check | Status | Observed Evidence & Assessment |
| :--- | :--- | :--- |
| **No Raw Text in Logs** | **PASS** | `app.py` logs only `request_id`, `word_count`, `classification`, `cached`, `latency_ms`, and `language_supported`. Sentinel token injected into live request was absent from captured `INFO` logs. |
| **No Unintended Text Storage** | **PASS** | Stateless in-memory processing; `SafeV3TTLCache` keys strictly by `64`-char SHA-256 digests (`ttl=300s`, `max=256`). Zero disk writes; user-facing privacy claims match code behavior accurately. |
| **CORS Policy & Security Headers** | **PASS** | Verified via cross-origin `OPTIONS` & `POST` (`Origin: https://evil.example.com`): `app.py` emits no `Access-Control-Allow-Origin` header (enforcing browser same-origin isolation) and sets `X-Detector-Version: 3.0`, `X-Detector-Model: dutton-v3-track_a-1.0`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`. |
| **Checksum Verification Enforcement** | **PASS** (w/ minor caveat) | HTTP endpoints use `DEFAULT_V3_PIPELINE` (`verify_checksum=True` hardcoded; zero client override params); tampering `v3_track_a.json` fails checksum & returns `503 Unable to analyse`. *Caveat:* Python internal helper `load_v3_artifact(..., verify_checksum=False)` retains an optional keyword argument for unit testing. |
| **Realistic Rate-Limit Burst** | **PASS** (single-instance caveat) | Sequential `50`-request burst under limit `45/60s` allowed `45` requests (`200`) and returned `HTTP 429` + `Retry-After` starting strictly at request `46`. *Caveat:* In-memory per-process limiter does not synchronize across scaled Vercel serverless instances, and `_client_key()` trusts `X-Forwarded-For` first IP. |
| **Error Handling & Information Disclosure** | **CONDITIONAL PASS / MINOR DEFECT** | `@app.errorhandler(500)` and `POST /api/v3/analyze/text` return generic errors cleanly. **Outstanding Defect:** `detector/v3/model_loader.py` line 111 stores `f"Failed to load V3 artifact ({type(exc).__name__}): {exc}"` returned inside `/api/v3/health` (`error` field), which could leak OS path details if an `OSError` occurs. |
| **Input Validation, Size Cap & Unicode** | **PASS** | Enforces `100,000`-char / `250 KB` limits (`413`), rejects malformed JSON / invalid field types (`400`), strips `\x00` and zero-width chars, handles emojis/RTL cleanly. |
| **Dependency Audit** | **PASS** | `py -m pip check` -> `No broken requirements found.`; zero unnecessary dependencies. |
| **Live Edge / SSO Inspection on Vercel** | **NOT VERIFIED** | Edge SSO (`302 -> vercel.com/sso-api`) prevented unauthenticated header/runtime inspection of the hosted Vercel Preview instance. |

## 2. Known Limitations & Outstanding Defects
1. Sanitize `load_v3_artifact` exception text in `/api/v3/health` so filesystem paths cannot surface on load errors.
2. Document / upgrade `SlidingWindowRateLimiterV3` to Redis/KV if global multi-lambda rate limiting is required at production scale.
3. Legacy V2 `_check_rate_limit()` bug in `app.py` (tuple truthiness check) remains unpatched on V2 routes to satisfy the V2 freeze rule.
