"""
Dutton AI Detector 3.0 — Core Data Schemas & Constants
Completely isolated from detector.v2.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

V3_CODE_VERSION = "3.0.0"
V3_MODEL_ID = "dutton-v3-track_a-1.0"
V3_TRACK = "track_a"
V3_LICENSE_TIER = "Tier A (MIT / CC-BY-4.0 / Apache-2.0 only)"
EXPECTED_TRACK_A_SHA256 = "6d32f4088afcdd4fc7922e391855a7a5fb0ae9176644437c3c926d19fec51084"

VALID_DECISION_STATES_V3 = (
    "AI indicators detected",
    "Human indicators detected",
    "Mixed indicators",
    "Inconclusive",
    "Unable to analyse",
)

LIMITATIONS_NOTICE_V3 = (
    "AI detection results are probabilistic indicators, not definitive proof of authorship. "
    "False positives and false negatives are possible—particularly on short (<60 words), formal/technical, "
    "or non-English writing. Results must never be used as the sole basis for academic, professional, "
    "or disciplinary decisions."
)


@dataclass
class TextQualityV3:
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
            "english_confidence": round(self.english_confidence, 4),
            "language_supported": self.language_supported,
            "detected_language": self.detected_language,
            "quote_ratio": round(self.quote_ratio, 4),
            "code_ratio": round(self.code_ratio, 4),
            "invisible_char_count": self.invisible_char_count,
            "evidence_level": self.evidence_level,
            "warnings": list(self.warnings),
            "rejection_reason": self.rejection_reason,
        }


@dataclass
class DetectionResponseV3:
    request_id: str
    classification: str
    calibrated_probability: Optional[float]
    uncertainty_interval: Optional[list[float]]
    evidence_quality: str
    submodel_agreement: str
    word_count: int
    char_count: int
    sentence_count: int
    detected_language: str
    language_supported: bool
    quality: dict[str, Any]
    submodels: dict[str, Any]
    signals: list[dict[str, Any]]
    explanation: list[str]
    limitations_notice: str
    model_version: str = V3_MODEL_ID
    code_version: str = V3_CODE_VERSION
    track: str = V3_TRACK
    artifact_sha256: str = EXPECTED_TRACK_A_SHA256
    cached: bool = False
    latency_ms: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "3.0",
            "code_version": self.code_version,
            "model_version": self.model_version,
            "track": self.track,
            "artifact_sha256": self.artifact_sha256,
            "request_id": self.request_id,
            "classification": self.classification,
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
            "submodel_agreement": self.submodel_agreement,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "sentence_count": self.sentence_count,
            "detected_language": self.detected_language,
            "language_supported": self.language_supported,
            "quality": self.quality,
            "submodels": self.submodels,
            "signals": self.signals,
            "explanation": self.explanation,
            "limitations_notice": self.limitations_notice,
            "cached": self.cached,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }
