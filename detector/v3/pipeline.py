"""
Dutton AI Detector 3.0 — End-to-End Isolated Text Pipeline (Track A)
Orchestrates validation -> preprocessing -> hash-only cache -> bounded-timeout inference
-> calibrated 5-state response. Never shares state with detector.v2.
"""

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional

from detector.v3.cache import SafeV3TTLCache
from detector.v3.inference import evaluate_v3_document
from detector.v3.model_loader import load_v3_artifact
from detector.v3.preprocessing import preprocess_v3
from detector.v3.schemas import (
    DetectionResponseV3,
    EXPECTED_TRACK_A_SHA256,
    LIMITATIONS_NOTICE_V3,
    V3_CODE_VERSION,
    V3_MODEL_ID,
    V3_TRACK,
)

GLOBAL_V3_CACHE = SafeV3TTLCache(max_entries=256, ttl_seconds=300)


class TextDetectionPipelineV3:
    def __init__(
        self,
        weights_path: Optional[str] = None,
        cache: Optional[SafeV3TTLCache] = None,
        inference_timeout_sec: float = 5.0,
        verify_checksum: bool = True,
    ):
        self.weights_path = weights_path
        self.cache = cache if cache is not None else GLOBAL_V3_CACHE
        self.inference_timeout_sec = inference_timeout_sec
        self.verify_checksum = verify_checksum

    def health(self) -> dict:
        artifact, meta = load_v3_artifact(
            path=self.weights_path,
            verify_checksum=self.verify_checksum,
        )
        return {
            "status": "ok" if artifact is not None else "unavailable",
            "version": "3.0",
            "code_version": V3_CODE_VERSION,
            "model_version": meta.get("model_version", V3_MODEL_ID),
            "track": V3_TRACK,
            "artifact_sha256": meta.get("artifact_sha256"),
            "expected_sha256": EXPECTED_TRACK_A_SHA256,
            "integrity_ok": bool(meta.get("integrity_ok")),
            "model_loaded": artifact is not None,
            "load_ms": meta.get("load_ms", 0),
            "calibrator_type": meta.get("calibrator_type"),
            "ai_threshold": meta.get("ai_threshold"),
            "human_threshold": meta.get("human_threshold"),
            "error": meta.get("error"),
            "cache": self.cache.stats(),
            "isolated_from_v2": True,
        }

    def analyze(self, raw_text: str, use_cache: bool = True) -> DetectionResponseV3:
        t0 = time.monotonic()
        request_id = f"req3_{uuid.uuid4().hex[:12]}"

        prep = preprocess_v3(raw_text)
        q = prep.quality
        if not q.valid:
            elapsed = int((time.monotonic() - t0) * 1000)
            return DetectionResponseV3(
                request_id=request_id,
                classification="Unable to analyse",
                calibrated_probability=None,
                uncertainty_interval=None,
                evidence_quality="Insufficient",
                submodel_agreement="Unavailable",
                word_count=q.word_count,
                char_count=q.char_count,
                sentence_count=q.sentence_count,
                detected_language=q.detected_language,
                language_supported=q.language_supported,
                quality=q.to_dict(),
                submodels={},
                signals=[],
                explanation=[q.rejection_reason or "Input failed validation."],
                limitations_notice=LIMITATIONS_NOTICE_V3,
                cached=False,
                latency_ms=elapsed,
                error=q.rejection_reason,
            )

        artifact, meta = load_v3_artifact(
            path=self.weights_path,
            verify_checksum=self.verify_checksum,
        )
        if artifact is None:
            elapsed = int((time.monotonic() - t0) * 1000)
            err = meta.get("error") or "V3 Track A model weights unavailable."
            return DetectionResponseV3(
                request_id=request_id,
                classification="Unable to analyse",
                calibrated_probability=None,
                uncertainty_interval=None,
                evidence_quality="Unavailable",
                submodel_agreement="Unavailable",
                word_count=q.word_count,
                char_count=q.char_count,
                sentence_count=q.sentence_count,
                detected_language=q.detected_language,
                language_supported=q.language_supported,
                quality=q.to_dict(),
                submodels={},
                signals=[],
                explanation=[f"Track A local inference engine unavailable: {err}"],
                limitations_notice=LIMITATIONS_NOTICE_V3,
                artifact_sha256=meta.get("artifact_sha256") or "",
                cached=False,
                latency_ms=elapsed,
                error=err,
            )

        cache_key = SafeV3TTLCache.make_key("v3_track_a", V3_MODEL_ID, prep.normalized_text)
        if use_cache:
            cached_dict = self.cache.get(cache_key)
            if cached_dict is not None:
                return DetectionResponseV3(
                    request_id=request_id,
                    classification=cached_dict["classification"],
                    calibrated_probability=cached_dict["calibrated_probability"],
                    uncertainty_interval=cached_dict["uncertainty_interval"],
                    evidence_quality=cached_dict["evidence_quality"],
                    submodel_agreement=cached_dict["submodel_agreement"],
                    word_count=cached_dict["word_count"],
                    char_count=cached_dict["char_count"],
                    sentence_count=cached_dict["sentence_count"],
                    detected_language=cached_dict["detected_language"],
                    language_supported=cached_dict["language_supported"],
                    quality=cached_dict["quality"],
                    submodels=cached_dict["submodels"],
                    signals=cached_dict["signals"],
                    explanation=cached_dict["explanation"],
                    limitations_notice=cached_dict["limitations_notice"],
                    model_version=cached_dict["model_version"],
                    artifact_sha256=cached_dict["artifact_sha256"],
                    cached=True,
                    latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
                )

        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(evaluate_v3_document, prep, artifact)
        try:
            decision = fut.result(timeout=self.inference_timeout_sec)
            pool.shutdown(wait=True)
        except FuturesTimeoutError:
            fut.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            elapsed = int((time.monotonic() - t0) * 1000)
            return DetectionResponseV3(
                request_id=request_id,
                classification="Unable to analyse",
                calibrated_probability=None,
                uncertainty_interval=None,
                evidence_quality="Unavailable",
                submodel_agreement="Unavailable",
                word_count=q.word_count,
                char_count=q.char_count,
                sentence_count=q.sentence_count,
                detected_language=q.detected_language,
                language_supported=q.language_supported,
                quality=q.to_dict(),
                submodels={},
                signals=[],
                explanation=[f"V3 inference exceeded timeout guard ({self.inference_timeout_sec:.1f}s)."],
                limitations_notice=LIMITATIONS_NOTICE_V3,
                artifact_sha256=meta.get("artifact_sha256") or EXPECTED_TRACK_A_SHA256,
                cached=False,
                latency_ms=elapsed,
                error="Inference timed out.",
            )
        except Exception as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            elapsed = int((time.monotonic() - t0) * 1000)
            return DetectionResponseV3(
                request_id=request_id,
                classification="Unable to analyse",
                calibrated_probability=None,
                uncertainty_interval=None,
                evidence_quality="Unavailable",
                submodel_agreement="Unavailable",
                word_count=q.word_count,
                char_count=q.char_count,
                sentence_count=q.sentence_count,
                detected_language=q.detected_language,
                language_supported=q.language_supported,
                quality=q.to_dict(),
                submodels={},
                signals=[],
                explanation=[f"Unexpected V3 inference error ({type(exc).__name__})."],
                limitations_notice=LIMITATIONS_NOTICE_V3,
                artifact_sha256=meta.get("artifact_sha256") or EXPECTED_TRACK_A_SHA256,
                cached=False,
                latency_ms=elapsed,
                error=f"Inference failure ({type(exc).__name__}).",
            )

        elapsed = max(1, int((time.monotonic() - t0) * 1000))
        resp = DetectionResponseV3(
            request_id=request_id,
            classification=decision["classification"],
            calibrated_probability=decision["calibrated_probability"],
            uncertainty_interval=decision["uncertainty_interval"],
            evidence_quality=decision["evidence_quality"],
            submodel_agreement=decision["submodel_agreement"],
            word_count=q.word_count,
            char_count=q.char_count,
            sentence_count=q.sentence_count,
            detected_language=q.detected_language,
            language_supported=q.language_supported,
            quality=q.to_dict(),
            submodels=decision["submodels"],
            signals=decision["signals"],
            explanation=decision["explanation"],
            limitations_notice=LIMITATIONS_NOTICE_V3,
            artifact_sha256=meta.get("artifact_sha256") or EXPECTED_TRACK_A_SHA256,
            cached=False,
            latency_ms=elapsed,
        )

        if use_cache and resp.classification != "Unable to analyse":
            self.cache.set(cache_key, resp.to_dict())

        return resp


DEFAULT_V3_PIPELINE = TextDetectionPipelineV3()
