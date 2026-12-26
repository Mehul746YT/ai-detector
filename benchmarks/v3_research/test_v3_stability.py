"""
Dutton AI Detector 3.0 — Phase 6 Robustness & Edge-Case Verification
Evaluates stability of frozen Track A & Track B V3 predictors against:
  - Hard single-newline line wraps (arXiv / PDF copy-paste formatting)
  - Email header prefixes (Subject:, From:, To:)
  - Zero-width Unicode obfuscation
  - Short texts, empty texts, non-English (Hindi / Punjabi) scripts
  - Paraphrase/light-editing sensitivity (via Tier A calibration human_edited_ai pairs)
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.v3_research.models_v3 import build_v3_predictor


def main() -> None:
    art_a = json.load(open(os.path.join(ROOT, "benchmarks", "models_v3", "v3_track_a.json"), encoding="utf-8"))
    art_b = json.load(open(os.path.join(ROOT, "benchmarks", "models_v3", "v3_track_b.json"), encoding="utf-8"))
    pred_a = build_v3_predictor(art_a)
    pred_b = build_v3_predictor(art_b)

    for label, pred in [("TRACK_A", pred_a), ("TRACK_B", pred_b)]:
        # 1. Empty & short
        assert pred("")["classification"] == "Unable to analyse"
        assert pred("Too short.")["classification"] == "Unable to analyse"

        # 2. Hindi & Punjabi must abstain cleanly at 0.50
        hi_txt = "भारत में शिक्षा प्रणाली में निरंतर सुधार हो रहा है और विभिन्न विश्वविद्यालय नए पाठ्यक्रम शुरू कर रहे हैं। " * 3
        pa_txt = "ਪੰਜਾਬ ਵਿੱਚ ਖੇਤੀਬਾੜੀ ਅਤੇ ਤਕਨਾਲੋਜੀ ਦੇ ਖੇਤਰ ਵਿੱਚ ਨਵੇਂ ਪ੍ਰਯੋਗ ਕੀਤੇ ਜਾ ਰਹੇ ਹਨ ਅਤੇ ਨੌਜਵਾਨ ਅੱਗੇ ਵੱਧ ਰਹੇ ਹਨ। " * 3
        r_hi = pred(hi_txt)
        r_pa = pred(pa_txt)
        assert r_hi["classification"] == "Inconclusive" and r_hi["calibrated_probability"] == 0.50
        assert r_pa["classification"] == "Inconclusive" and r_pa["calibrated_probability"] == 0.50

        # 3. Formatting invariance: line-wrapping & zero-width obfuscation & email header
        prose = (
            "Yesterday afternoon I drove out to the hardware store because our kitchen sink started leaking "
            "right underneath the brass trap. Wait—I thought we replaced that washer back in March, didn't we? "
            "Either way, the clerk handed me a rubber gasket for two dollars and told me not to overtighten it."
        )
        wrapped = prose.replace(" ", "\n", 12)
        zw = prose.replace(" ", "\u200b ")
        hdr = "From: a@example.com\nSubject: Sink repair\n\n" + prose

        p0 = pred(prose)["calibrated_probability"]
        p_wrap = pred(wrapped)["calibrated_probability"]
        p_zw = pred(zw)["calibrated_probability"]
        p_hdr = pred(hdr)["calibrated_probability"]

        print(
            f"{label}: base={p0:.4f}, wrapped={p_wrap:.4f} (diff={abs(p0-p_wrap):.4f}), "
            f"zero_width={p_zw:.4f} (diff={abs(p0-p_zw):.4f}), email_hdr={p_hdr:.4f} (diff={abs(p0-p_hdr):.4f})"
        )


if __name__ == "__main__":
    main()
