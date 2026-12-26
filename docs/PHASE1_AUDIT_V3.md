# Phase 1 Audit & Preservation Record (Dutton AI Detector 3.0)

Recorded at start of V3 overhaul prior to dataset collection or code modifications.

## 1. Preserved Branches & Deployment State
- Repository: `Mehul746YT/ai-detector` (note: local workspace has no `.git` metadata; remote branches managed via GitHub API `gh api`).
- `v1-backup`: `b05aa0654b1f2ed58f92917dbf749afcdc06d98d` (preserved intact).
- `detector-v2`: `a0e02791f8d829e925c0b76eaeec9fc8627c81c9` (preserved intact).
- `main` (Production): `a0e02791f8d829e925c0b76eaeec9fc8627c81c9` (preserved intact).
- `detector-v3`: created from `a0e02791f8d829e925c0b76eaeec9fc8627c81c9`.
- Live Production Health Check (`GET https://aidetector.duttonco.tech/health`):
  - HTTP `200`
  - Payload: `{"local_model_loaded":true,"open_circuits":[],"provider_count":7,"server_hf_configured":false,"server_se_configured":false,"status":"ok","version":"2.0"}`

## 2. Existing Implementation Inventory
- **Deployment / WSGI Entrypoint:** `vercel.json`, `api/index.py`, `app.py`, `requirements.txt` (`flask>=3.0.0`, `requests>=2.31.0`, `Pillow>=10.0.0`, `numpy>=1.26.0`, `pypdf>=4.0.0`, `python-docx>=1.1.0`).
- **V1 Baseline Preserved Code:** `benchmarks/v1_baseline_text.py` (snapshot of V1 `text_detector.py`), alongside modality modules `detector/image_detector.py`, `detector/audio_detector.py`, `detector/video_detector.py`, `detector/code_detector.py`, `detector/document_detector.py`.
- **V2 Active Text Pipeline (`detector/v2/`):** `schemas.py`, `preprocessing.py`, `features.py`, `calibration.py`, `reliability.py`, `decision.py`, `cache.py`, `pipeline.py`, and adapters (`base.py`, `local_engine.py`, `hf_text.py`, `hf_media.py`, `sightengine.py`).
- **V2 Frontend:** `templates/index.html` (`94,608` bytes).

## 3. Recorded V2 Weights, Config & Benchmark Metrics
- **Model Artifact (`detector/v2/model_weights.json`, `11,697` bytes):**
  - `model_version`: `dutton-v2-logreg-cal-1.0`
  - `train_samples`: `1872` (`1592` base + `280` train-only short crops)
  - `calibration_samples`: `400`
  - Hyperparameters: `l2_dense=0.005`, `l2_hash=0.01`, `dense_dim=24`, `hash_dim=512`, `platt_scale=1.714477`, `platt_bias=0.126392`
  - Calibration Split Metrics (`0.50`): `AUROC=0.8944`, `ECE=0.0276`, `Brier=0.1314`, `F1=0.805`, `Recall=0.805`, `FPR=0.195`
- **V2 Held-Out Test Benchmark (`benchmarks/results_v1_vs_v2.json`, `n=1000`):**
  - At `0.50`: Accuracy `0.813`, Precision `0.8162`, Recall `0.808`, FPR `0.182`, FNR `0.192`, F1 `0.8121`, AUROC `0.8738`, Brier `0.1383`, ECE `0.0494`.
  - At `0.62` (`AI indicators detected` threshold): Accuracy `0.805`, Precision `0.8605`, Recall `0.728`, FPR `0.118`, FNR `0.272`, F1 `0.7887`.
- **Automated Regression Suite (`tests/test_v2_suite.py`):** `15/15` tests passed (`OK` in `0.406s`).

## 4. Rollback Verification
- `docs/ROLLBACK.md` documents zero-build rollback via Vercel Deployment promotion or `gh api repos/Mehul746YT/ai-detector/git/refs/heads/main --method PATCH` to either `v1-backup` (`b05aa0654b1f2ed58f92917dbf749afcdc06d98d`) or `detector-v2` (`a0e02791f8d829e925c0b76eaeec9fc8627c81c9`).
