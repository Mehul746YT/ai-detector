# Dutton AI Detector 3.0 — Calibration & Threshold Validation Report

## 1. Probability Calibration Selection (On `calibration.jsonl` ONLY)
Two post-hoc calibrators were compared cleanly per track on English calibration samples (`Track A n=700`, `Track B n=899`):

| Track | Calibrator | Calibration AUROC | Calibration Brier | Calibration ECE | Selected for Freeze |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Track A** | Uncalibrated Ensemble | `0.9616` | `0.0799` | `0.0645` | — |
| **Track A** | Platt Scaling | `0.9616` | `0.0752` | `0.0282` | — |
| **Track A** | Isotonic (PAVA) | `0.9616` | **`0.0735`** | **`0.0119`** | **Isotonic** (selected) |
| **Track B** | Uncalibrated Ensemble | `0.9421` | `0.0992` | `0.0673` | — |
| **Track B** | Platt Scaling | `0.9421` | `0.0952` | **`0.0229`** | **Platt** (selected) |
| **Track B** | Isotonic (PAVA) | `0.9419` | `0.0939` | `0.0122` | — |

## 2. Calibration Threshold Sweep (`calibration.jsonl` Discrete 5-State Policy)
Used to freeze Track A at **`0.75`** and Track B at **`0.65`** prior to locked test evaluation:

| Threshold | Track A Cal Disc. FPR | Track A Cal Disc. Rec | Track A Cal Abstain | Track B Cal Disc. FPR | Track B Cal Disc. Rec | Track B Cal Abstain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `0.0479` | `0.7700` | `0.2507` | `0.0858` | `0.7950` | `0.2573` |
| `0.55` | `0.0447` | `0.7676` | `0.2534` | `0.0813` | `0.7872` | `0.2635` |
| `0.60` | `0.0415` | `0.7627` | `0.2576` | `0.0790` | `0.7834` | `0.2667` |
| `0.62` | `0.0415` | `0.7627` | `0.2576` | `0.0745` | `0.7795` | `0.2708` |
| `0.65` | `0.0415` | `0.7627` | `0.2576` | **`0.0609`** | **`0.7737`** | `0.2802` |
| `0.70` | `0.0383` | `0.7603` | `0.2672` | `0.0564` | `0.7621` | `0.2969` |
| `0.75` | **`0.0351`** | **`0.7579`** | `0.2700` | `0.0474` | `0.7331` | `0.3292` |
| `0.80` | `0.0288` | `0.7312` | `0.2989` | `0.0361` | `0.7002` | `0.3677` |

## 3. Independent Locked Test Calibration Verification (`n = 2,000` Pure)
| System | Locked Test Brier (95% CI) | Locked Test ECE (95% CI) | English-Only Brier / ECE |
| :--- | :--- | :--- | :--- |
| **V2 Baseline** | `0.3130` (`[0.2969, 0.3289]`) | `0.2355` (`[0.2165, 0.2603]`) | `0.3058` / `0.2229` |
| **V3 Track A (`Isotonic`)** | **`0.1707`** (`[0.1592, 0.1823]`) | `0.1181` (`[0.1020, 0.1353]`) | `0.1649` / `0.1083` |
| **V3 Track B (`Platt`)** | `0.1763` (`[0.1650, 0.1877]`) | **`0.1144`** (`[0.1002, 0.1323]`) | `0.1710` / **`0.1012`** |

### Locked Test 10-Bin Reliability Diagram (`Track A` vs `Track B`)
- **Track A (`ECE = 0.1181`):** `[0.0–0.1]`: `n=420, pred=0.0349, emp=0.0929`; `[0.5–0.6]`: `n=197, pred=0.5170, emp=0.3096` (driven largely by `135` Hindi/Punjabi documents clamped cleanly to neutral `0.50`!); `[0.8–0.9]`: `n=134, pred=0.8608, emp=0.7910`; **`[0.9–1.0]`: `n=509, pred=0.9651, emp=0.9116`** (vs V2's `0.6086`!).
- **Track B (`ECE = 0.1144`):** `[0.0–0.1]`: `n=568, pred=0.0392, emp=0.1673`; `[0.5–0.6]`: `n=221, pred=0.5193, emp=0.3213` (includes `0.50` non-English abstentions); **`[0.9–1.0]`: `n=396, pred=0.9643, emp=0.9369`**!

*(Important Calibration Observation: Even after cutting ECE in half relative to V2, `0.10–0.12` locked-test ECE proves probability estimates under multi-model shift remain imperfect statistical indicators—never exact certainties.)*
