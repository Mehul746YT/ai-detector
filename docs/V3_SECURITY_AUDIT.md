# Dutton AI Detector 3.0 — Phase 10 Security & Reliability Audit

## 1. Security Controls Verified (`tests/test_v3_suite.py` & HTTP Checks)

| Control Area | Implementation | Verified Result |
| :--- | :--- | :--- |
| **Input-Size Limits** | Rejects HTTP `Content-Length > 250 KB` and `len(text) > 100,000` chars before inference; `preprocess_v3` also enforces `MAX_TEXT_CHARS = 100,000` directly. | `100,005`-char submission returned `HTTP 413` (`Unable to analyse`). |
| **Strict Request Validation** | Validates JSON object type, string `text`, non-whitespace content, and boolean `use_cache`; malformed JSON or invalid types return `HTTP 400`. | Verified across 6 malformed/type-invalid payloads (`6/6 HTTP 400`). |
| **Rate Limiting** | Dedicated `SlidingWindowRateLimiterV3` (`45` requests / `60s` per client key) properly unpacks `(allowed, retry_after)` tuple and sets `Retry-After`. *(Note: Audit observed V2's legacy `_check_rate_limit` in `app.py` receives a truthy tuple `(bool, int)`; left untouched per V2 freeze restriction, fixed in V3.)* | Verified `4th` request under test limit `3` returned `HTTP 429` with `Retry-After >= 1`. |
| **Artifact Integrity** | Computes file SHA-256 on load and compares against `EXPECTED_TRACK_A_SHA256` (`6d32f4088afc...`); rejects tampered or missing artifacts with `HTTP 503` + `Unable to analyse`. | Verified both missing path and tampered JSON trigger clean unavailability (`Never Human`). |
| **Privacy & No Text Logging** | `analyze_text_v3_route` logs only `request_id`, `word_count`, `classification`, `cached`, `latency_ms`, and `language_supported`. `SafeV3TTLCache` hashes normalized inputs via SHA-256 digests (`64`-hex keys). | Sentinel phrase injected into live request was absent from all captured `INFO` logs and cache keys. |
| **HTTP Security Headers** | V3 routes attach `X-Request-Id`, `X-Detector-Version: 3.0`, `X-Detector-Model`, `Cache-Control: no-store`, and `X-Content-Type-Options: nosniff`. | Verified via Flask test client and live HTTP responses. |
| **Unusual Unicode & Control Bytes** | Strips `\x00` NUL bytes, normalizes `NFKC`, strips zero-width characters (`\u200b`, `\u200c`, `\ufeff`), and handles emojis/RTL/accents without exceptions. | Verified safe processing and clean response on adversarial Unicode string. |
| **Concurrency & Timeout Bounds** | Thread-safe locks on artifact cache, TTL cache, and rate-limiter buckets; bounded thread timeout (`5.0s`) cancels timed-out futures cleanly (`shutdown(wait=False)`). | `12` concurrent requests passed (`179 ms` total); forced `1e-7s` timeout returned `Unable to analyse`. |
| **Dependency Health** | Pure Python + NumPy inference; zero new packages added; executed `py -m pip check`. | `No broken requirements found.` (`exit 0`). |

## 2. Deployment & Secret Hygiene
- Zero API keys, tokens, or credentials stored in repo files or logs.
- `benchmarks/data_v3/`, `benchmarks/data_v3_raw/`, `benchmarks/data/`, and `benchmarks/models_v3/` are excluded in `.gitignore`.
- Staging preview deployment on Vercel (`https://ai-detector-k2k4cb4lx-mehul-sharmas-projects-fa35c4d3.vercel.app`) is further gated by Vercel SSO Deployment Protection at the edge (`302 -> vercel.com/sso-api` for unauthenticated callers).
