# Dutton AI Detector 3.0 — Phase 11 UI Verification Report

Verified interactively on the running Staging UI at `http://127.0.0.1:5055/v3` ([templates/v3.html](file:///C:/Users/ASUS/.gemini/antigravity/scratch/ai-detector-py/templates/v3.html)) across real browser sessions at both desktop (`1280x800`) and mobile (`390x844`) viewports, plus Flask response assertions in `tests/test_v3_suite.py`.

## 1. Required Staging UI Elements Verified
1. **Staging Identity & Production Isolation Banner:** Displays `STAGING ENVIRONMENT (Dutton AI Detector 3.0 — Track A)` with link back to `/ (Production V2)` and `h1` **Dutton AI Detector 3.0**.
2. **Live Health & Provenance Pills:** Populated from `/api/v3/health` showing `Model: dutton-v3-track_a-1.0`, `Artifact SHA-256: 6d32f4088afc...`, and `Engine Status: Ready (10ms)`.
3. **Pre-Submit Privacy Disclosure & Input Counters:** Visible prior to analysis (`detector/v3` runs in memory, no disk/log retention, no third-party sends, 5-minute SHA-256 ephemeral cache) alongside live word/character (`100,000` limit) and evidence-strength indicator.
4. **All 5 Decision States Documented & Tested:**
   - **Sample: Informal Human (`72w`):** Returned badge `Human indicators detected`, `14.8% AI Indicator`, uncertainty interval `0% – 42% · Probabilistic estimate only`, Evidence `Moderate`, Agreement `Moderate`, Language `English`, `11 ms`, plus submodel breakdown (`M1 0.3%`, `M2 11.0%`, `M3 25.5%`, `Raw Blend 16.8%`, `OOD z=1.78`).
   - **Sample: Polished Essay (`110w`):** Returned badge `AI indicators detected`, `98.5% AI Indicator`, interval `80% – 100%`, Evidence `Moderate`, Agreement `High`, `33 ms` (`M1 83.3%`, `M2 84.6%`, `M3 97.0%`).
   - **Sample: Hindi Script (`41w`):** Returned badge `Inconclusive`, `50.0% AI Indicator`, interval `10% – 90%`, Agreement `Language Abstention`, Language `Hindi (Devanagari — unsupported by English calibration)`, `1 ms`, and explicit abstention explanation.
   - **`<10`-word / Short (`<60w`) / Mixed Indicators:** Documented cleanly in the permanent 5-state guide and verified via `/api/v3/analyze/text` (`Unable to analyse` for `5w`, `Inconclusive` for `22w`, `Mixed indicators` for `mixed` draft).
5. **Non-Accusatory Framing & Limitations Notice:** Explicitly warns users that *"AI detection results are probabilistic indicators, not definitive proof of authorship. False positives and false negatives are possible... Results must never be used as the sole basis for academic, professional, or disciplinary decisions."* Avoids cheating/misconduct terminology entirely.
6. **Export Controls:** Includes `Download JSON Report` and `Copy Summary`.

## 2. Desktop & Mobile Responsiveness & Console Health
- **Desktop (`1280x800`):** Zero horizontal overflow (`overflowCount = 0`), zero console/page errors.
- **Mobile (`390x844`):** Clean vertical stacking (`overflowCount = 0`), sample chips and analysis CTA fully clickable and legible (`width = 375.2px` body, `301.6px` textarea).
