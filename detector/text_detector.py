"""
Dutton AI Detector 2.0 — Public Text Analysis Entrypoint
Delegates to detector.v2.pipeline.DEFAULT_TEXT_PIPELINE while preserving
backward-compatible TextSignal / TextResult attributes for document_detector.py
and existing callers.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from detector.v2.pipeline import DEFAULT_TEXT_PIPELINE


@dataclass
class TextSignal:
    name: str
    ai_score: float
    weight: float
    label: str


@dataclass
class TextResult:
    final_score: float
    verdict: str
    word_count: int
    signals: list[TextSignal] = field(default_factory=list)
    api_used: Optional[str] = None
    api_note: Optional[str] = None
    error: Optional[str] = None
    v2_data: Optional[dict[str, Any]] = None


def analyze_text(
    text: str,
    hf_token: Optional[str] = None,
    use_cache: bool = True,
    enable_external: bool = True,
) -> TextResult:
    v2_resp = DEFAULT_TEXT_PIPELINE.analyze(
        raw_text=text,
        hf_token=hf_token,
        use_cache=use_cache,
        enable_external=enable_external,
    )
    payload = v2_resp.to_dict()

    signals = [
        TextSignal(
            name=str(s.get("name", "Signal")),
            ai_score=float(s.get("ai_score", 0.5)),
            weight=float(s.get("weight", 1.0)),
            label=str(s.get("label", "")),
        )
        for s in v2_resp.signals
    ]

    ext_ok = [
        p["model_version"]
        for p in v2_resp.providers
        if p.get("provider") != "local_calibrated_v2" and p.get("status") == "success"
    ]
    ext_errs = [
        f"{p.get('provider')}: {p.get('status')}"
        + (f" ({p.get('error')})" if p.get("error") else "")
        for p in v2_resp.providers
        if p.get("provider") != "local_calibrated_v2" and p.get("status") != "success"
    ]

    prob = v2_resp.calibrated_probability
    return TextResult(
        final_score=round(float(prob), 4) if prob is not None else 0.5,
        verdict=v2_resp.classification,
        word_count=v2_resp.word_count,
        signals=signals,
        api_used=", ".join(ext_ok) if ext_ok else "Dutton Local Calibrated V2",
        api_note="; ".join(ext_errs) if ext_errs else None,
        error=v2_resp.error,
        v2_data=payload,
    )
