"""
Dutton AI Detector 3.0 — Isolated Experimental Package (Track A)
Preserves detector.v2 completely unchanged.
"""

from detector.v3.pipeline import DEFAULT_V3_PIPELINE, TextDetectionPipelineV3
from detector.v3.schemas import (
    EXPECTED_TRACK_A_SHA256,
    LIMITATIONS_NOTICE_V3,
    VALID_DECISION_STATES_V3,
    V3_CODE_VERSION,
    V3_LICENSE_TIER,
    V3_MODEL_ID,
    V3_TRACK,
)

__all__ = [
    "DEFAULT_V3_PIPELINE",
    "TextDetectionPipelineV3",
    "V3_CODE_VERSION",
    "V3_MODEL_ID",
    "V3_TRACK",
    "V3_LICENSE_TIER",
    "EXPECTED_TRACK_A_SHA256",
    "LIMITATIONS_NOTICE_V3",
    "VALID_DECISION_STATES_V3",
]
