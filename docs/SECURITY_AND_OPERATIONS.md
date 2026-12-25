# Security, Privacy, Deployment & Operations (Dutton AI Detector 2.0)

## 1. Security & Data Retention Practices
- **Zero Persistent Text Storage:** Submitted texts and uploaded files are processed strictly in volatile request memory inside Vercel Python serverless functions. No database stores user submissions.
- **No Raw Content Logging:** Structured application logs record only `request_id`, word count, decision label, cache status, and latency (`text request_id=... words=... class=...`), never raw submitted prose or API keys.
- **Secret Handling:** Server-side credentials are read exclusively from environment variables (`HF_TOKEN`, `SIGHTENGINE_API_USER`, `SIGHTENGINE_API_SECRET`). Client-provided optional credentials use request headers/local browser storage and are never persisted server-side.
- **Rate Limiting & Payload Limits:** Flask enforces a `64 MB` maximum payload limit (`413`) and an in-memory per-IP sliding window limit of `60 requests / 60s` (`429`) across `/analyze/*` and `/api/v2/analyze/*`.
- **Pre-Submit Transparency:** Before submitting, each tab clearly discloses whether data stays local in memory or transmits sampled excerpts/bytes to configured third-party providers.

## 2. Deployment Procedure
1. Ensure tests pass locally: `python tests/test_v2_suite.py` and JS check passes on `templates/index.html`.
2. Sync to staging branch `detector-v2` on `Mehul746YT/ai-detector` (keeping `v1-backup` at `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`).
3. Verify Vercel preview build health (`/health`, `/api/providers`, `/api/v2/analyze/text`).
4. Promote/sync to `main` for production at `https://aidetector.duttonco.tech/`.
5. Run production smoke checks on `/`, `/health`, `/api/providers`, and `/analyze/text`.

## 3. Rollback
See [ROLLBACK.md](ROLLBACK.md) for instant GitHub API branch reset to `v1-backup` (`b05aa0654b1f2ed58f92917dbf749afcdc06d98d`) or Vercel Deployment promotion.
