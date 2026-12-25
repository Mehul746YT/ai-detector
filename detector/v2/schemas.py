"""
Dutton AI Detector 2.0 — Core Data Schemas
Defines standardized provider adapter outputs, quality assessments,
calibration outputs, and 5-state decision engine reports.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


VALID_SCORE_TYPES = {
    "ai_probability",
    "human_probability",
    "classification_label",
    "confidence_score",
    "proprietary_risk_score",
}

VALID_DECISION_CATEGORIES = {
    "AI indicators detected",
    "Human indicators detected",
    "Mixed indicators",
    "Inconclusive",
    "Unable to analyse",
}


@dataclass
class ProviderResult:
    provider: str
    status: str  # "success" | "failed" | "unavailable" | "rate_limited" | "timeout" | "auth_error" | "circuit_open"
    score: Optional[float]  # Normalized AI probability in [0.0, 1.0] ONLY when status == "success"
    score_type: str
    model_version: str
    latency_ms: int
    error: Optional[str] = None
    raw_score: Optional[float] = None
    raw_label: Optional[str] = None
    segment_scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "status": self.status,
            "score": round(self.score, 4) if self.score is not None else None,
            "raw_score": round(self.raw_score, 4) if self.raw_score is not None else None,
            "raw_label": self.raw_label,
            "score_type": self.score_type,
            "model_version": self.model_version,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "segment_scores": [round(s, 4) for s in self.segment_scores],
            "metadata": self.metadata,
        }


@dataclass
class TextQualityReport:
    valid: bool
    word_count: int
    char_count: int
    sentence_count: int
    english_confidence: float
    language_supported: bool
    detected_language: str
    quote_ratio: float
    code_ratio: float
    invisible_char_count: int
    evidence_level: str  # "High" | "Moderate" | "Low" | "Insufficient"
    warnings: list[str] = field(default_factory=list)
    rejection_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "sentence_count": self.sentence_count,
            "english_confidence": round(self.english_confidence, 3),
            "language_supported": self.language_supported,
            "detected_language": self.detected_language,
            "quote_ratio": round(self.quote_ratio, 3),
            "code_ratio": round(self.code_ratio, 3),
            "invisible_char_count": self.invisible_char_count,
            "evidence_level": self.evidence_level,
            "warnings": self.warnings,
            "rejection_reason": self.rejection_reason,
        }


@dataclass
class SignalBreakdown:
    name: str
    ai_score: float
    weight: float
    label: str
    source: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ai_score": round(self.ai_score, 4),
            "weight": round(self.weight, 3),
            "label": self.label,
            "source": self.source,
        }


@dataclass
class DetectionResponseV2:
    request_id: str
    classification: str  # One of VALID_DECISION_CATEGORIES
    calibrated_probability: Optional[float]
    uncertainty_interval: Optional[list[float]]
    evidence_quality: str
    provider_agreement: str
    word_count: int
    quality: dict[str, Any]
    providers: list[dict[str, Any]]
    signals: list[dict[str, Any]]
    explanation: list[str]
    limitations_notice: str
    cached: bool = False
    total_latency_ms: int = 0
    error: Optional[str] = None

    # Backward-compatible fields for existing clients
    @property
    def final_score(self) -> float:
        return self.calibrated_probability if self.calibrated_probability is not None else 0.5

    @property
    def verdict(self) -> str:
        return self.classification

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "2.0",
            "request_id": self.request_id,
            "classification": self.classification,
            "verdict": self.classification,
            "final_score": round(self.final_score, 4),
            "calibrated_probability": (
                round(self.calibrated_probability, 4)
                if self.calibrated_probability is not None
                else None
            ),
            "uncertainty_interval": (
                [round(x, 4) for x in self.uncertainty_interval]
                if self.uncertainty_interval is not None
                else None
            ),
            "evidence_quality": self.evidence_quality,
            "provider_agreement": self.provider_agreement,
            "word_count": self.word_count,
            "quality": self.quality,
            "providers": self.providers,
            "signals": self.signals,
            "explanation": self.explanation,
            "limitations_notice": self.limitations_notice,
            "cached": self.cached,
            "total_latency_ms": self.total_latency_ms,
            "error": self.error,
        }
