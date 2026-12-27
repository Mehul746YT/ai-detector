# Dutton AI Detector 3.0 — Phase 11/12/13 UI Verification Report

- **Target Preview Deployment (Auth Blocked):** `https://ai-detector-ckvzr4r28-mehul-sharmas-projects-fa35c4d3.vercel.app/v3` (Deployment `8866019543`, commit `91e53300ac07dd1a028c87619b88bce1ddc35ba0`) — **`NOT VERIFIED`** due to Vercel SSO redirect to `https://vercel.com/login`.
- **Local Phase 13 Hardened UI Regression (`http://127.0.0.1:5055/v3`):** **PASS** (desktop `1280x800` and mobile `390x844`, `0` horizontal overflow, `0` console/page errors).

## Observed Local Regression Results ([templates/v3.html](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/templates/v3.html))
1. **Header & Health Pills:** `Engine Status: Ready (6ms)`, `Model: dutton-v3-track_a-1.0`, `Artifact SHA-256: 6d32f4088afc...`.
2. **Sample: Informal Human (`72w`):** `Human indicators detected`, `14.8% AI Indicator` (`0% – 42%`), `Moderate` / `Moderate`, `12 ms`.
3. **Sample: Polished Essay (`110w`):** `AI indicators detected`, `98.5% AI Indicator` (`80% – 100%`), `Moderate` / `High`, `38 ms`.
4. **Sample: Short (`<60w`, `21w`):** Returned `Mixed indicators` (`38.5%`, `0% – 78%`, `Evidence: Low`, `Agreement: Low`, `19 ms`) with `M1=4.8% / M2=62.7% / M3=49.2%` (`spread=58%`) and explanation explicitly citing submodel disagreement + low-word-count variance rather than making a binary accusation.
5. **Pre-Submit Disclosures, Non-Accusatory Framing & Mobile Wrapping:** Verified present cleanly; sample chips and cards wrap without clipping at `390x844`.
