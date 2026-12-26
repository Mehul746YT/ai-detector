# Dutton AI Detector 3.0 — Phase 7 Final Locked Test Evaluation Report

Independent evaluation run ONCE on frozen candidate artifacts ([v3_track_a.json](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/models_v3/v3_track_a.json) and [v3_track_b.json](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/models_v3/v3_track_b.json)) via [eval_v3_locked_test.py](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/benchmarks/v3_research/eval_v3_locked_test.py).

## 1. Integrity & Artifact Hashes
- `benchmarks/data_v3/locked_test.jsonl`: `2,500` docs, `6,426,402` bytes, SHA-256 **`dd3d07997a4f7e7872a084069af374f6675f60b63305d272fe488cff6d6e686e`** (verified identical before & after evaluation).
- Track A Artifact (`v3_track_a.json`): `168,410` bytes, SHA-256 `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`
- Track B Artifact (`v3_track_b.json`): `173,066` bytes, SHA-256 `2b998ac15243b1d5128ab02fe8a607a59d29ec9e79d29289936ce99ec1fe1adc`

## 2. Binary Benchmark Results (`n = 2,000` Pure Human vs AI, With 95% CIs)

| Metric | V2 Baseline (`@0.62` op) | V3 Track A (`@0.50` / `@0.75` op) | V3 Track B (`@0.50` / `@0.65` op) |
| :--- | :--- | :--- | :--- |
| **AUROC** | `0.5999` (`[0.574, 0.625]`) | **`0.8453`** (`[0.828, 0.862]`) | `0.8310` (`[0.813, 0.848]`) |
| **AUPRC** | `0.5644` (`[0.578, 0.627]`) | `0.8477` (`[0.843, 0.875]`) | **`0.8511`** (`[0.835, 0.867]`) |
| **Brier / ECE** | `0.3130` / `0.2355` | **`0.1707`** / `0.1181` | `0.1763` / **`0.1144`** |
| **Score Accuracy** | `0.5895` (`@0.62`) | **`0.7580`** (`@0.75`, `[0.739, 0.776]`) | `0.7545` (`@0.65`, `[0.735, 0.773]`) |
| **Score Precision** | `0.5951` (`@0.62`) | `0.8675` (`@0.75`, `[0.840, 0.891]`) | **`0.8715`** (`@0.65`, `[0.844, 0.895]`) |
| **Score Recall** | `0.5600` (`@0.62`) | `0.6940` (`@0.50`) / `0.6090` (`@0.75`) | `0.6930` (`@0.50`) / `0.5970` (`@0.65`) |
| **Score FPR** | `0.4560` (`@0.50`) / `0.3810` (`@0.62`) | `0.2390` (`@0.50`) / `0.0930` (`@0.75`) | `0.2630` (`@0.50`) / **`0.0880`** (`@0.65`) |
| **Discrete 5-State FPR** | `0.3140` (`314/1000`) | `0.0600` (`60/1000`) | **`0.0590`** (`59/1000`) |
| **Discrete 5-State Recall** | `0.5110` (`511/1000`) | `0.4940` (`494/1000`) | **`0.5310`** (`531/1000`) |
| **Discrete 5-State Precision** | `0.6194` | `0.8917` | **`0.9000`** |

*(English-only `n = 1,865` pure subset AUROC: V2 `0.6044`, **Track A `0.8664` (`[0.850, 0.882]`)**, **Track B `0.8506` (`[0.833, 0.867]`)**; median latency: Track A `39.9 ms`, Track B `37.1 ms`.)*

## 3. Threshold Sweep Comparison on Locked Test (Report-Only, Non-Tuned)
*(Reported cleanly across all 8 required thresholds showing raw score FPR, Recall, Precision, F1, and symmetric-band inconclusive rate.)*

| Threshold | Track A Score FPR / Rec / Prec / Abstain | Track B Score FPR / Rec / Prec / Abstain |
| :--- | :--- | :--- |
| `0.50` | `0.2390` / `0.6940` / `0.7438` / `0.1255` | `0.2630` / `0.6930` / `0.7249` / `0.1340` |
| `0.55` | `0.1180` / `0.6600` / `0.8483` / `0.1355` | `0.1260` / `0.6490` / `0.8374` / `0.1570` |
| `0.60` | `0.1030` / `0.6330` / `0.8601` / `0.1565` | `0.1130` / `0.6220` / `0.8463` / `0.1770` |
| `0.62` | `0.1030` / `0.6310` / `0.8597` / `0.1575` | `0.1030` / `0.6160` / `0.8567` / `0.1850` |
| `0.65` | `0.1020` / `0.6250` / `0.8597` / `0.1610` | `0.0880` / `0.5970` / `0.8715` / `0.2020` |
| `0.70` | `0.0980` / `0.6140` / `0.8624` / `0.1880` | `0.0800` / `0.5630` / `0.8756` / `0.2510` |
| `0.75` | `0.0930` / `0.6090` / `0.8675` / `0.2175` | `0.0720` / `0.5350` / `0.8814` / `0.2915` |
| `0.80` | `0.0730` / `0.5700` / `0.8865` / `0.2710` | `0.0610` / `0.4940` / `0.8901` / `0.3445` |

## 4. Mixed-Authorship Locked Test Results (`250` + `250`, Unforced)
- **`human_edited_ai` (`n=250`):**
  - V2 Baseline: `72.8%` AI, `12.8%` Human, `14.4%` Mixed/Inconclusive
  - **V3 Track A:** `27.6%` AI (`69`), `20.0%` Human (`50`), **`52.4%` Mixed/Inconclusive (`60` Mixed + `71` Inconclusive)**
  - **V3 Track B:** `22.4%` AI (`56`), `32.4%` Human (`81`), `45.2%` Mixed/Inconclusive (`38` Mixed + `75` Inconclusive)
- **`ai_assisted_human` (`n=250` CoAuthor, human-first):**
  - V2 Baseline: **`46.4%` (`116`) wrongly flagged AI**, `22.0%` Human, `31.6%` Mixed/Inconclusive
  - **V3 Track A:** **`11.2%` (`28`) AI**, **`61.6%` (`154`) Human**, `27.2%` Mixed/Inconclusive (`42` Mixed + `26` Inconclusive)
  - **V3 Track B:** `18.0%` (`45`) AI, `55.6%` (`139`) Human, `26.4%` Mixed/Inconclusive (`39` Mixed + `27` Inconclusive)

## 5. Honest Failure & Limitation Disclosure (Zero Concealment)
1. **Short-Text Discrimination Limit (`20–59` words):** Track A (`AUROC 0.5331`) and Track B (`0.5125`) cannot reliably separate short snippets; abstention (`52–64%` Inconclusive) keeps Human FPR restrained (`6.85%` Track B / `15.07%` Track A) at the cost of low short-text recall.
2. **Hardest Unseen Models (`bloomz`, `mpt`, `claude-sonnet-4`):** Even Track A achieved only `28.9%` (`score@0.50` / `8.25%` discrete) on `bloomz` and `43.8%` (`7.81%` discrete) on `mpt`, and `56.0%` (`24.0%` discrete, `54.0%` Inconclusive) on `claude-sonnet-4-20250514`, whereas `gpt4` (`100%`), `cohere` (`100%`), `cohere-chat` (`88.2%`), `mpt-chat` (`79.7%`), and `deepseek-v3` (`49.2%` discrete, `68.0%` `@0.50`) were detected far more strongly.
3. **Informal Human Prose (`Track A FPR = 15.94%`):** Because Tier A excludes `HC3` conversational Reddit data, Track A flags `15.94%` of informal human prose vs Track B's `8.70%`.
4. **Pure AI Discrete Recall vs Abstention:** To slash Human FPR from `31.4%` down to `6.0%`, Track A abstains (`Mixed`/`Inconclusive`) on `37.3%` of pure AI docs, catching `49.4%` definitively (`69.4%` at raw `0.50`).
