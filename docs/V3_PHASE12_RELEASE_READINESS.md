# Dutton AI Detector 3.0 — Phase 12 Independent Staging & Production Readiness Audit

**Final Recommendation:** **`NOT READY`** *(Ready only for owner-authenticated Vercel preview review; NOT ready for production promotion until hosted SSO verification is completed and remaining accuracy/operational caveats are accepted or remediated.)*

- **Audited Branch / Build Commit (`detector-v3`):** `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` *(Deployment ID: `8865568893`)*
- **Hosted Staging URL:** `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`
- **Production URL (`main` at `a0e0279`):** `https://aidetector.duttonco.tech/` (verified untouched)
- **Model Artifact Verified:** `dutton-v3-track_a-1.0` (`detector/v3/weights/v3_track_a.json`, `168,410` bytes, SHA-256 `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`)
- **Locked Test Set Integrity:** `dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e` (untouched; zero training/tuning applied)

---

## 1. Release Requirements Scorecard (`PASS` / `FAIL` / `NOT VERIFIED`)

| Category | Requirement | Classification | Evidence / Exact Observation |
| :--- | :--- | :--- | :--- |
| **1. Vercel Staging** | Vercel Preview deployment build exists for latest `detector-v3` code | **PASS** | GitHub Deployment `8865568893` (`3c574f1`) status `success`. |
| **1. Vercel Staging** | Live authenticated HTTP & UI check on `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app` (`/v3`, `/api/v3/health`, `/api/v3/version`, `/api/v3/analyze/text`) | **NOT VERIFIED** | Blocked by Vercel SSO (`302 -> vercel.com/sso-api`, browser `https://vercel.com/login`); security settings preserved untouched and user declined login. |
| **1. Production Safety** | Production `main` untouched & isolated (`/health` = V2, `/api/v3/health` = 404) | **PASS** | Verified directly against `https://aidetector.duttonco.tech/`. |
| **2. Accuracy Risks** | Domain/length/unseen/OOD/mixed risks investigated without touching `locked_test.jsonl` | **PASS** | Read-only audit complete (see Section 2 below); high informal (`15.94%`), short (`15.07%`), technical (`8.77%`) FPRs & weak `bloomz`/`mpt` recall remain real product limitations. |
| **3. Privacy** | Zero raw submitted text in logs, disk storage, analytics, or cache keys; UI disclosure accurate | **PASS** | Verified sentinel absence in `INFO` logs and SHA-256 `64`-char cache keys; zero disk writes. |
| **3. Security** | Request validation (`400`), size limit (`413` at `>100k` chars), no wildcard CORS, no secrets, pip clean | **PASS** | `OPTIONS` / `POST` cross-origin test returned zero `Access-Control-Allow-Origin` header; `py -m pip check` clean. |
| **3. Security** | Rate limiting (`429`) under 50-request burst | **PASS** *(per-instance)* | `45` allowed + `6` HTTP `429` (`Retry-After` set) locally; note per-lambda RAM scope on serverless. |
| **3. Security** | Checksum verification tamper protection & sanitized health error responses | **FAIL** *(minor)* | Tampered weights rejected cleanly (`503`), **but** `model_loader.py` line 111 health `error` string includes raw `{exc}` which can reveal internal OS paths on IO errors (plus internal `verify_checksum=False` flag exists). |
| **4. Performance** | Measured cold-start, warm latency, RSS/tracemalloc memory, concurrency, max input, recovery | **PASS** | Measured locally cleanly (Section 3); Vercel serverless runtime cold-start itself is `NOT VERIFIED` behind SSO. |
| **5. Automated & UI Tests** | `test_v2_suite.py` (`15/15`), `test_v3_suite.py` (`11/11`), local `127.0.0.1:5055` live HTTP & desktop/mobile browser check | **PASS** | All `26` unit/integration tests passed; desktop & `390x844` mobile browser checks passed with `0` console errors. |

---

## 2. Accuracy Risk Review (Track A on `locked_test.jsonl`, `n = 2,500`, Read-Only)
1. **Informal Human Writing False Positives (`n = 69` H / `64` AI):** Category `AUROC = 0.6787`, **`11/69` (`15.94%`)** discrete Human FPs (`9` from `HC3 reddit_eli5`), `18.84%` Human abstention. Driven by excluding ShareAlike `HC3` conversational data from Tier A commercial training.
2. **Technical / Scientific Human False Positives (`n = 171` H / `260` AI):** Category `AUROC = 0.7822`, **`15/171` (`8.77%`)** discrete Human FPs (`10` from `liamdugan/raid abstracts`, plus `HC3 wiki_csai`/`medicine`/`arxiv`), with `48.54%` Human abstention protecting borderline abstracts.
3. **Short-Text (`20–59` words, `n = 73` H / `23` AI):** Underlying **`AUROC = 0.5331`** (near random chance). Conservative abstention puts **`64.38%` Human into `Inconclusive`**, yet `11/73` (**`15.07%`**) still trigger `AI indicators detected` while AI discrete recall is `30.43%`.
4. **OOD Detection Behavior (`ood_rms_z > 3.2`):** Triggered on exactly **`8/1000` (`0.8%`) Human** docs (**`0` false positives!**) and **`8/1000` (`0.8%`) AI** docs in `locked_test.jsonl`, plus intentionally caught dense synthetic buzzword strings (`z = 5.942`).
5. **Seen vs. Unseen AI Model Recall (`n = 450` seen / `550` unseen):**
   - `seen_ai`: `AUROC = 0.8757`, `score@0.50 = 77.33%`, discrete recall `58.44%`.
   - `unseen_holdout_ai`: `AUROC = 0.8204`, `score@0.50 = 62.91%`, discrete recall `42.00%`. Specific gaps: `bloomz` (`n=97`: `28.87% @0.50`, `8.25%` discrete, `52.58%` inconclusive), `mpt` (`n=64`: `43.75% @0.50`, `7.81%` discrete, `78.12%` inconclusive), `claude-sonnet-4-20250514` (`n=50`: `56.0% @0.50`, `24.0%` discrete, `54.0%` inconclusive), `gemini-3-pro` (`n=90`: `65.56% @0.50`, `41.11%` discrete), `deepseek-v3` (`n=122`: `68.03% @0.50`, `49.18%` discrete).
6. **Mixed-Authorship Behavior (`250` + `250`):**
   - `human_edited_ai` (`n=250`): `69` AI (`27.6%`), `50` Human (`20.0%`), **`131` Mixed/Inconclusive (`52.4%`: `60` Mixed + `71` Inconclusive)**, mean `p = 0.5077`.
   - `ai_assisted_human` (`n=250` CoAuthor, human-first): **`28` AI (`11.2%`)**, **`154` Human (`61.6%`)**, `68` Mixed/Inconclusive (`27.2%`: `42` Mixed + `26` Inconclusive), mean `p = 0.2435` (vs V2's `46.4%` AI flag rate).

---

## 3. Measured Performance Audit (Actual Local Measurements)
- **Cold-start Artifact Load:** `19.48 ms` | **Cold First `264w` Inference:** `211.39 ms`
- **Memory Footprint:** Process `WorkingSet64` rose from `57.23 MB` (imported) to `58.48 MB` (`+1.25 MB` after model load & inference); `tracemalloc` peak `743.5 KB`.
- **Warm Uncached Inference Latency:**
  - `15w` (`114c`): `mean = 10.85 ms`, `p50 = 10.73 ms`, `p95 = 13.51 ms`
  - `150w` (`1,329c`): `mean = 14.56 ms`, `p50 = 13.94 ms`, `p95 = 15.63 ms`
  - `608w` (`5,129c`): `mean = 67.62 ms`, `p50 = 64.92 ms`, `p95 = 78.03 ms`
  - `19,998w` (`99,990c` near max cap): `mean = 877.56 ms`, `p50 = 875.05 ms`, `p95 = 890.25 ms`, `max = 938.94 ms`
- **Warm Cache Hit (`150w`):** `mean = 1.243 ms`, `p95 = 1.719 ms`
- **Concurrent Load (`32` uncached HTTP POSTs, `8` threads):** `807.7 ms` total (`39.6 req/s`), `p50 = 179.83 ms`, `p95 = 301.58 ms`, `0` failed requests.
- **Max Supported Input Enforcement:** `99,990`-char text processed cleanly (`HTTP 200`); `100,005`-char text rejected cleanly (`HTTP 413`).
- **Failure & Recovery:** Missing weights path returned `Unable to analyse` (`Unavailable`) immediately; healthy pipeline instance on subsequent call returned normal `200` inference (`0.3981` calibrated output on test probe).

---

## 4. Blocking Items Before Production Promotion
1. Complete authenticated verification of `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3`, `/api/v3/health`, `/api/v3/version`, and `/api/v3/analyze/text` in an authenticated Vercel owner browser session.
2. Sanitize exception string formatting in [model_loader.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/detector/v3/model_loader.py) (`meta["error"]`) so no OS path can leak via `/api/v3/health`.
3. Explicitly accept (or mitigate via an external retraining cycle on Tier A/approved conversational & short-text data) the documented `15.94%` informal human FPR, `15.07%` short-text FPR, `8.77%` technical FPR, and `bloomz`/`mpt` recall gaps before shipping V3 to `main`.
