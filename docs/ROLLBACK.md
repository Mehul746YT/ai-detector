# Rollback & Production Protection Procedure (Dutton AI Detector 2.0)

## 1. Preserved Backup References
- **Immutable V1 Backup Branch:** `v1-backup` on `Mehul746YT/ai-detector`
  - **Commit SHA:** `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`
- **Development Branch:** `detector-v2` (branched from `b05aa0654b1f2ed58f92917dbf749afcdc06d98d`)
- **Production Branch:** `main` -> deploys to `https://aidetector.duttonco.tech/` via Vercel (`vercel.json` -> `api/index.py`).

## 2. Preserved Environment Variables & Routes
All existing environment variable names remain unchanged:
- `HF_TOKEN`
- `SIGHTENGINE_API_USER`
- `SIGHTENGINE_API_SECRET`

All existing HTTP routes remain preserved:
- `GET /`
- `POST /analyze/text`
- `POST /analyze/code`
- `POST /analyze/media`
- `POST /verify/reverse`

## 3. Instant Rollback Procedure

### Option A: Roll Back `main` via GitHub CLI (`gh`)
If `main` experiences any regression after V2 deployment, reset `main` directly back to the preserved `v1-backup` SHA (`b05aa0654b1f2ed58f92917dbf749afcdc06d98d`):

```powershell
gh api repos/Mehul746YT/ai-detector/git/refs/heads/main --method PATCH -f sha="b05aa0654b1f2ed58f92917dbf749afcdc06d98d" -F force=true
```
Vercel automatically triggers a production rebuild of `main` within ~30 seconds.

### Option B: Roll Back via Vercel Dashboard
1. Open Vercel Project -> Deployments.
2. Locate the V1 deployment from commit `b05aa06`.
3. Click **Promote to Production** for immediate zero-build rollback.

### Option C: Git CLI Rollback
```bash
git checkout main
git reset --hard v1-backup
git push --force-with-lease origin main
```

## 4. Verification After Rollback
```powershell
curl.exe -sI https://aidetector.duttonco.tech/
```
Confirm `HTTP/1.1 200 OK` and verify `/analyze/text` responds cleanly.
