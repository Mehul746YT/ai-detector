# Dutton AI Detector 3.0 — Phase 11/12 UI Verification Report

- **Commit Reference:** `3c574f1eade53c90a2c8c4855e8b39080ddc5b08` | **Deployment ID:** `8865568893`
- **Hosted Staging URL:** `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3` *(gated by Vercel SSO; live hosted browser verification = `NOT VERIFIED`)*
- **Local Staging UI Verification URL:** `http://127.0.0.1:5055/v3` (`templates/v3.html`, **PASS**)
- **Model SHA-256:** `6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084`

## 1. Local Interactive Browser Verification Summary (`http://127.0.0.1:5055/v3`)
Verified in headless Chromium across desktop (`1280x800`) and mobile (`390x844`) viewports with **`0` horizontal overflow** and **`0` console/page errors**:
1. **Staging Identity & Metadata Pills:** Shows staging bar, `Dutton AI Detector 3.0`, `Model: dutton-v3-track_a-1.0`, `Artifact SHA-256: 6d32f4088afc...`, `Engine Status: Ready (10ms)`.
2. **Pre-Submit Disclosures:** Privacy & Processing Disclosure (`detector/v3` local memory only, no disk/log retention, no third-party sends, 5-min SHA-256 cache), live word/character counter (`100,000`-char cap), evidence-strength indicator, and 5-state guide all visible before submitting.
3. **Interactive Preset Results:**
   - **Sample: Informal Human (`72w`):** `Human indicators detected` | `14.8% AI Indicator` (`0% – 42% · Probabilistic estimate only`) | `Moderate` / `Moderate` | `11 ms`.
   - **Sample: Polished Essay (`110w`):** `AI indicators detected` | `98.5% AI Indicator` (`80% – 100%`) | `Moderate` / `High` | `33 ms`.
   - **Sample: Hindi Script (`41w`):** `Inconclusive` | `50.0% AI Indicator` (`10% – 90%`) | `Low` / `Language Abstention` | `1 ms`.
4. **Warnings & Non-Accusatory Language:** Permanent limitations notice explicitly states results are probabilistic indicators, not proof of authorship, and must never solely ground academic, professional, or disciplinary decisions; automated assertion check in `tests/test_v3_suite.py` (`test_v3_staging_ui_renders_required_notices`) also PASSES (`11/11` overall).

## 2. Hosted Vercel Preview UI Status (`NOT VERIFIED`)
- Opening `https://ai-detector-1lam0x054-mehul-sharmas-projects-fa35c4d3.vercel.app/v3` redirected to `https://vercel.com/login` (`Login – Vercel`) due to Vercel team SSO deployment protection; rendered remote preview verification was therefore not executed and is recorded as **`NOT VERIFIED`**.
