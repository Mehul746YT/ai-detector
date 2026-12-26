# Dutton AI Detector 3.0 — Staging Release Checklist & Deployment Architecture

## 1. Environment & Branch State
- **Production Branch (`main`):** Preserved untouched at commit `a0e02791f8d829e925c0b76eaeec9fc8627c81c9` -> live on `https://aidetector.duttonco.tech/` (`/health` returns `version: "2.0"`; `/api/v3/health` returns `404`).
- **Backup Branch (`v1-backup`):** Preserved untouched at `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`.
- **V2 Reference Branch (`detector-v2`):** Preserved untouched at `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`.
- **Staging Branch (`detector-v3`):** Head commit `7e053866cdd562c50607a4576122f31a448eecf4` (pushed to `Mehul746YT/ai-detector` before final Phase 8–11 doc sync; deployment ID `8865514309`).
- **Vercel Preview / Staging URL:** `https://ai-detector-k2k4cb4lx-mehul-sharmas-projects-fa35c4d3.vercel.app` (Preview environment built cleanly with `status: success`; edge-protected by Vercel SSO Deployment Protection requiring team login to access remotely).

## 2. Deployment Architecture (Staging `detector-v3`)
- `vercel.json` -> `@vercel/python` -> `api/index.py` -> Flask `app.py`
  - **V2 Production Routes Preserved Unchanged:** `/`, `/analyze/text`, `/api/v2/analyze/text`, `/analyze/code`, `/analyze/media`, `/verify/reverse`, `/health`, `/api/providers`.
  - **V3 Staging Routes Isolated:** `/v3`, `/api/v3/health`, `/api/v3/version`, `/api/v3/analyze/text`.
- **Model Artifact Verified:**
  - Path: `detector/v3/weights/v3_track_a.json`
  - Model ID: `dutton-v3-track_a-1.0` (`Track A — Tier A MIT/CC-BY-4.0/Apache-2.0 only`)
  - Size: `168,410` bytes (`CAL: Isotonic`, `AI threshold: 0.75`, `Human threshold: 0.25`)
  - SHA-256: `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`
  - Locked-test `v2` weights (`d57243f65663c36b3a78bb63e24fa92d3f41c8526194215c0b2ac65df1c7ff82`) and `locked_test.jsonl` (`dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`) remain untouched.

## 3. Release Verification Checklist

| Check | Result | Evidence |
| :--- | :--- | :--- |
| V2 Regression Suite (`tests/test_v2_suite.py`) | **PASS** (`15/15`) | Zero modifications to V1/V2 behavior |
| V3 API, Integrity & Security Suite (`tests/test_v3_suite.py`) | **PASS** (`11/11`) | Real Track A inference, 5 states, 400/413/429/503/504, privacy |
| Live Local Staging HTTP Check (`127.0.0.1:5055`) | **PASS** | `10` live text cases + `12` concurrent threads (`179.1 ms`) |
| Interactive Staging Browser UI Verification (`/v3`) | **PASS** | `1280x800` & `390x844`, `0` overflow, `0` console errors |
| Production Non-Interference Check (`aidetector.duttonco.tech`) | **PASS** | `/health` reports `2.0`; `/api/v3/health` returns `404` |
| Python Dependency Audit (`py -m pip check`) | **PASS** | `No broken requirements found.` |

## 4. Known Outstanding Defects / Caveats Before Production Promotion
1. **Vercel Preview Edge SSO Protection:** `https://ai-detector-k2k4cb4lx-mehul-sharmas-projects-fa35c4d3.vercel.app` is accessible only after signing into the owner's Vercel session unless a shareable bypass token is generated or Preview Deployment Protection is relaxed in Vercel Project Settings.
2. **Domain / Model Limitations (Unchanged from Phase 7):** Short English texts (`<60` words) operate near chance underlying AUROC and depend heavily on `Inconclusive` abstention; informal human prose carries `15.94%` discrete FPR on Track A; Hindi/Punjabi intentionally abstain (`0.50`, `Inconclusive`); unseen base models such as `bloomz` / `mpt` show lower recall.
3. **Production Gate Status:** **HOLD** — Production promotion (`/` routing, DNS, or `main` branch update) awaits explicit user approval after reviewing staging.
