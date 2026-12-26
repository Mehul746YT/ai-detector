# Dutton AI Detector 3.0 — Deployment Readiness Assessment

## 1. Acceptance & Readiness Checklist (End of Phase 7)
| Criterion | Target / Requirement | V2 Observed (Locked Test) | V3 Track A Observed (Locked Test) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **10,000-Doc Leakage-Free Benchmark** | `0` cross-split leaks | — | Verified (`sha=0`, `gid=0`, `p12=0/0/0`) | **PASS** |
| **Outperform V2 on AUROC & AUPRC** | Beat V2 `0.5999` / `0.5644` | `0.5999` / `0.5644` | **`0.8453` / `0.8477`** (`+0.245` / `+0.283`) | **PASS** |
| **Reduce Human False Positives** | Substantially lower than V2 `31.4%–45.6%` | `31.4%` discrete / `38.1%@0.62` | **`6.0%` discrete / `9.3%@0.75`** (`5.2x` reduction) | **PASS** |
| **Higher Recall at Comparable/Lower FPR** | Beat V2 recall with far lower FPR | `56.0%` (`@38.1%` FPR) | **`69.4%@23.9%`** / **`60.9%@9.3%`** | **PASS** |
| **Calibration Improvement** | Beat V2 `0.2355` ECE | `0.2355` ECE / `0.313` Brier | **`0.1181` ECE / `0.1707` Brier** | **PASS** |
| **Unseen Model Generalisation (`n=550`)** | Beat V2 `0.6348` | `0.6348` | **`0.8204`** (`Track A` > `Track B` `0.765`) | **PASS** |
| **Serverless Bundle & Speed Fit** | `< 250 MB`, `< 100ms`, zero new deps | `11.7 KB`, `~26 ms` | **`168.4 KB` (`~40 ms` p50)**, pure NumPy | **PASS** |
| **Commercial License Defensibility** | Clean commercial IP | Unaudited mix | **`Track A` (`MIT`/`CC-BY-4.0`/`Apache-2.0` ONLY)** | **PASS** |
| **Production Untouched & Isolated** | Zero prod changes prior to Phase 8+ approval | Live prod running V2 | V2 runtime & `locked_test.jsonl` untouched | **PASS** |

## 2. Recommendation
- **Recommended Production Candidate:** **`V3 Track A` (`dutton-v3-track_a-1.0`, `v3_track_a.json`, SHA-256 `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`)** using frozen `Isotonic` calibration + conservative 5-state abstention (`ai_threshold = 0.75`, `human_threshold = 0.25`).
- **Why Track A over Track B:** Track A provides clear commercial licensing (`MIT`/`CC-BY-4.0`/`Apache-2.0`), achieves higher overall locked-test AUROC (`0.8453` vs `0.8310`), stronger unseen-model generalisation (`0.8204` vs `0.7653`), nearly identical discrete Human FPR (`6.0%` vs `5.9%`), and lower over-flagging on collaborative `CoAuthor` human writers (`11.2%` vs `18.0%`).
- **Important Caveats Before Integration (Phases 8–11):**
  1. `Track A` requires explicit UI framing that non-English text (`hi`/`pa`), `<60`-word text, and borderline/mixed text return `Inconclusive` or `Mixed indicators` cleanly rather than guaranteed classifications.
  2. External APIs (`HF_TOKEN`, `SIGHTENGINE_*`) still require live credential verification (Phase 9) when tokens are supplied; local V3 operates cleanly with `0` external credentials.
  3. **Production Deployment Status:** **HOLD** — awaiting user approval of Phase 5–7 validation results before integrating `detector/v3/` into Flask/UI (Phases 8–11).
