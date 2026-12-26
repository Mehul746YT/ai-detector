# Dutton AI Detector 3.0 — Staging Release Checklist & Deployment Architecture

## 1. Exact Git, Deployment & Artifact State
- **Production Branch (`main`):** Untouched at `a0e02791f8d829e925c0b76eaeec9fc8627c81c9` -> live at `https://aidetector.duttonco.tech/` (`/health` = `2.0`; `/api/v3/health` = `404`).
- **Backup Branch (`v1-backup`):** Untouched at `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`.
- **V2 Reference Branch (`detector-v2`):** Untouched at `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`.
- **Staging Branch (`detector-v3`) Verified Build Commit SHA:** `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` *(runtime integration commit `7e053866cdd562c50607a4576122f31a448eecf4`, corrected from earlier `7e053866`-only note)*.
- **Vercel Preview Deployment ID:** `8865568893` (state: `success`).
- **Staging URL:** `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3` *(gated by Vercel SSO; preview from `7e053866` was `8865514309` / `k2k4cb4lx`, superseded by `3c574f1` / `8865568893`)*.

## 2. Deployment Architecture & Model Checksums
- `vercel.json` -> `@vercel/python` -> `api/index.py` -> Flask `app.py`
  - **V2 Routes Preserved:** `/`, `/analyze/text`, `/api/v2/analyze/text`, `/analyze/code`, `/analyze/media`, `/verify/reverse`, `/health`, `/api/providers`.
  - **V3 Staging Routes Isolated:** `/v3`, `/api/v3/health`, `/api/v3/version`, `/api/v3/analyze/text`.
- **Track A Model Artifact:** `detector/v3/weights/v3_track_a.json` (`dutton-v3-track_a-1.0`, `168,410` bytes, `Isotonic`, thresholds `0.25 / 0.75`, SHA-256 `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`).
- **V2 Model Artifact (Untouched):** `detector/v2/model_weights.json` (SHA-256 `d57243f65663c36b3a78bb63e24fa92d3f41c8526194215c0b2ac65df1c7ff82`).
- **Locked Test Set (Untouched):** `benchmarks/data_v3/locked_test.jsonl` (SHA-256 `dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`).

## 3. Release Verification Checklist (Phase 12 Audited)

| Check | Result | Evidence |
| :--- | :--- | :--- |
| V2 Regression Suite (`tests/test_v2_suite.py`) | **PASS** (`15/15`, `0.287s`) | Zero modifications to V1/V2 behavior |
| V3 API, Integrity & Security Suite (`tests/test_v3_suite.py`) | **PASS** (`11/11`, `0.555s`) | Real inference, 5 states, 400/413/429/503/504, privacy |
| Local Staging HTTP & Perf Suite (`127.0.0.1:5055` + benchmark script) | **PASS** | Cold load `19.48 ms`, `150w` `p50=13.94 ms`, `39.6 req/s`, RSS `+1.25 MB` |
| Local Staging Browser UI Verification (`127.0.0.1:5055/v3`) | **PASS** | `1280x800` & `390x844`, `0` overflow, `0` console errors |
| Production Non-Interference Check (`aidetector.duttonco.tech`) | **PASS** | `/health` = `2.0`; `/api/v3/health` = `404` |
| Python Dependency Audit (`py -m pip check`) | **PASS** | `No broken requirements found.` |
| Live Vercel Preview End-to-End Check (`1lam0x054` URL) | **NOT VERIFIED** | Blocked by Vercel SSO (`302 -> vercel.com/sso-api` / `vercel.com/login`) |

## 4. Known Limitations & Outstanding Defects
1. **Remote Vercel Preview Verification (`NOT VERIFIED`):** Hosted `/v3`, `/api/v3/health`, `/api/v3/version`, and `/api/v3/analyze/text` behavior on `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app` was not tested live due to Vercel SSO Deployment Protection requiring interactive user sign-in.
2. **Remaining Accuracy Risks (Locked-Test Observed):** Short text `<60w` AUROC `0.5331` (`15.07%` discrete Human FPR even with `64.38%` abstention); `informal` discrete Human FPR `15.94%`; `technical_scientific` discrete Human FPR `8.77%`; unseen models `bloomz` (`score@0.50 = 28.9%`) and `mpt` (`43.8%`) lower recall; `human_edited_ai` `20.0%` Human / `27.6%` AI / `52.4%` Mixed+Inconclusive.
3. **Minor Code Defects:** `model_loader.py` line 111 health error formatting (`{exc}`) can include OS path strings on load error; V3 rate limiter is per-lambda RAM (`45 req / 60s`), not distributed across concurrent serverless containers.
4. **Production Gate:** **HOLD / NOT READY** — awaiting live Vercel preview sign-off and resolution of Phase 12 audit items before any promotion.
