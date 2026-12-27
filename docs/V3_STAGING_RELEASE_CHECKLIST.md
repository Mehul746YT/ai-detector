# Dutton AI Detector 3.0 — Staging Release Checklist & Deployment Architecture

## 1. Environment & Artifact Integrity
- **Production Branch (`main`):** Untouched at `a0e02791f8d829e925c0b76eaeec9fc8627c81c9` -> live at `https://aidetector.duttonco.tech/` (`/health` = `2.0`; `/api/v3/health` = `404`).
- **Backup Branch (`v1-backup`):** Untouched at `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`.
- **V2 Reference Branch (`detector-v2`):** Untouched at `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`.
- **Staging Branch (`detector-v3`):** Pre-Phase-13 audited commit `91e53300ac07dd1a028c87619b88bce1ddc35ba0` (Preview `8866019543`: `https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`) updated with Phase 13 security remediation commits.
- **Model Checksums:**
  - Track A (`dutton-v3-track_a-1.0`, `168,410` bytes): `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`
  - V2 (`detector/v2/model_weights.json`): `d57243f65663c36b3a78bb63e24fa92d3f41c8526194215c0b2ac65df1c7ff82`
  - Locked Test (`benchmarks/data_v3/locked_test.jsonl`): `dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`

## 2. Phase 13 Verification Checklist

| Check | Status | Evidence |
| :--- | :--- | :--- |
| V3 Security & Integrity Suite (`tests/test_v3_suite.py`) | **PASS** (`12/12`, `0.486s`) | Unconditional checksum, path/IO/corrupt sanitization, edge IP rate-limit |
| V2 Regression Suite (`tests/test_v2_suite.py`) | **PASS** (`15/15`, `0.305s`) | Zero regressions to V1/V2 routes or pipeline |
| Burst & Concurrent Rate-Limit Stress | **PASS** | `50`-burst `{200: 45, 429: 5}`; `30` conc `cap=20` `{200: 20, 429: 10}` |
| Local Staging HTTP & Desktop/Mobile UI (`127.0.0.1:5055`) | **PASS** | `/api/v3/health` `200`, `checksum_enforced=True`, `0` overflow, `0` console errors |
| Production Non-Interference (`aidetector.duttonco.tech`) | **PASS** | `/health` = `2.0`; `/api/v3/health` = `404` |
| Python Dependency Audit (`py -m pip check`) | **PASS** | `No broken requirements found.` |
| Live Hosted Vercel Preview (`*.vercel.app`) | **NOT VERIFIED** | Blocked by Vercel SSO (`https://vercel.com/login`); user auth unavailable |

## 3. Known Limitations & Gate Status
- **Status:** **`REMEDIATION COMPLETE – READY FOR OWNER REVIEW`** *(hold production promotion until owner signs in to inspect Vercel preview and explicitly approves promotion or any follow-up KV/model work)*.
- Cross-lambda shared rate limiting requires provisioning Upstash/Vercel KV env vars; Track A carries documented `informal` (`15.94%`), `short <60w` (`15.07%`), and `technical` (`8.77%`) FP risks plus lower `bloomz`/`mpt` recall.
