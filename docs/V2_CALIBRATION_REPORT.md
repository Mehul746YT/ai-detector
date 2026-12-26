# Dutton AI Detector 3.0 — V2 Calibration Analysis Report (Locked Test `n = 2,000` Pure)

Evaluated using untouched `dutton-v2-logreg-cal-1.0` (`platt_scale = 1.714477`, `platt_bias = 0.126392`).

## 1. Aggregate Calibration Metrics
- **Pure Binary Overall (`n = 2,000`):**
  - **Brier Score:** `0.3130` (95% bootstrap CI `[0.2969, 0.3289]`) — worse than naive `0.50` constant baseline (`0.2500`).
  - **Expected Calibration Error (ECE, 10 bins):** `0.2355` (95% bootstrap CI `[0.2165, 0.2603]`).
- **Pure English Only (`n = 1,865`):**
  - **Brier Score:** `0.3058` (`[0.2907, 0.3225]`)
  - **ECE:** `0.2229` (`[0.2051, 0.2492]`)

## 2. Observed 10-Bin Reliability Diagram (`n = 2,000`)

| Probability Bin | Count | Mean Predicted Prob | Empirical AI Rate | Calibration Gap (`|Pred - Emp|`) |
| :--- | ---: | ---: | ---: | ---: |
| `0.0–0.1` | 368 | `0.0342` | `0.4022` | `0.3680` (severely under-confident / false negatives) |
| `0.1–0.2` | 154 | `0.1501` | `0.3571` | `0.2070` |
| `0.2–0.3` | 141 | `0.2481` | `0.4468` | `0.1987` |
| `0.3–0.4` | 120 | `0.3504` | `0.3500` | `0.0004` |
| `0.4–0.5` | 129 | `0.4521` | `0.4651` | `0.0130` |
| `0.5–0.6` | 117 | `0.5498` | `0.4615` | `0.0883` |
| `0.6–0.7` | 143 | `0.6524` | `0.5455` | `0.1069` |
| `0.7–0.8` | 135 | `0.7522` | `0.5630` | `0.1892` |
| `0.8–0.9` | 182 | `0.8542` | `0.6209` | `0.2333` |
| `0.9–1.0` | **511** | `0.9614` | `0.6086` | **`0.3528`** (severely over-confident / false positives) |

## 3. Root-Cause Diagnosis for Phase 5–6 V3 Design
1. **Sigmoid Saturation (`0.0–0.1` & `0.9–1.0` hold `43.95%` of predictions):** `879 / 2,000` test predictions fell into the extreme `<0.10` or `>=0.90` tails despite empirical AI accuracy hovering between `40%` and `61%`. High-dimensional `512`-dim hashed n-gram weights combined with `platt_scale = 1.7145` drove huge logit magnitudes on unseen domains (`creative`, `enron_email`, `abstracts`, `amazon_reviews`).
2. **Calibration Generalisation Failure:** Platt scaling fit cleanly on a `400`-row `dmitva`/`artem9k` split (`ECE=0.0276` there) completely failed to generalize under multi-domain shift (`ECE=0.2355`).
3. **V3 Architectural Implication:** V3 must prioritize **domain-generalizable linguistic/structural representations**, stronger L2/group regularization against topic & domain memorization, explicit temperature/isotonic calibration on multi-domain `calibration.jsonl` (`n=1,500`), and **wider calibrated abstention** (`Inconclusive`) when domain/length confidence is low—targeting `< 5–10%` human FPR rather than chasing aggressive confidence tails.
