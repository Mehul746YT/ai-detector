# Dutton AI Detector 3.0 — Phase 10/12/13 Privacy & Security Audit Report

- **Branch / Latest Pre-Push Baseline:** `detector-v3` (`91e53300ac07dd1a028c87619b88bce1ddc35ba0`, Deployment `8866019543` -> `https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app`)
- **Model Artifact SHA-256:** `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084` (`dutton-v3-track_a-1.0`)

## 1. Security, Privacy & Reliability Findings (Post-Phase 13 Remediation)

| Audit Check | Status | Observed Evidence & Assessment |
| :--- | :--- | :--- |
| **No Raw Text in Logs** | **PASS** | `app.py` logs only `request_id`, `word_count`, `classification`, `cached`, `latency_ms`, and `language_supported`. Sentinel token injected into live test absent from captured `INFO` logs. |
| **No Unintended Text Storage** | **PASS** | Stateless in-memory processing; `SafeV3TTLCache` hashes keys via SHA-256 (`64`-hex digests, `ttl=300s`). Zero disk writes; privacy UI claims match implementation. |
| **CORS Policy & Security Headers** | **PASS** | Cross-origin `OPTIONS`/`POST` emit no `Access-Control-Allow-Origin` header; sets `X-Detector-Version: 3.0`, `X-Detector-Model`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`. |
| **Unconditional Checksum Enforcement** | **PASS** *(remediated Phase 13)* | Removed `verify_checksum=False` parameter completely from `load_v3_artifact` & `TextDetectionPipelineV3` (`TypeError` verified); tampered artifacts fail SHA-256 (`503 Unable to analyse`). |
| **Error Handling & Path Sanitization** | **PASS** *(remediated Phase 13)* | Removed `meta["path"]` and raw `{exc}` strings; simulated `PermissionError` and `JSONDecodeError` carrying OS paths returned sanitized `503` JSON with zero path leakage. |
| **Rate Limiting & Edge Header Hardening** | **PASS** *(single-instance caveat)* | `_v3_client_key()` prioritizes `X-Vercel-Forwarded-For` / `X-Real-Ip` over spoofable `X-Forwarded-For`. `50`-burst (`45/60s`) allowed `45` and blocked `5`; `30` concurrent (`cap=20`) allowed `20` and blocked `10`. Per-instance in-memory scope without Upstash/KV credentials is explicitly disclosed via `scope: "in_memory_per_instance"`. |
| **Input Validation, Size Cap & Unicode** | **PASS** | Enforces `100,000`-char / `250 KB` limits (`413`), rejects malformed JSON/types (`400`), safely handles `\x00`, zero-width chars, emojis, RTL text. |
| **Dependency Audit** | **PASS** | `py -m pip check` -> `No broken requirements found.` (`0` new packages). |
| **Live Hosted Vercel Edge Verification** | **NOT VERIFIED** | Blocked by Vercel SSO (`vercel.com/sso-api` / `vercel.com/login`); security settings kept untouched. |
