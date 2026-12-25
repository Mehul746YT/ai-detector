"""
Dutton AI Detector 2.0 — End-to-End Text Detection Pipeline
Orchestrates validation -> preprocessing -> caching -> concurrent providers ->
normalization -> reliability registry -> calibration & 5-state decision engine.
"""

import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from detector.v2.adapters.hf_text import HFFakespotAdapter, HFSuperAnnotateAdapter
from detector.v2.adapters.local_engine import LocalCalibratedAdapter
from detector.v2.cache import SafeTTLCache
from detector.v2.decision import LIMITATIONS_NOTICE, evaluate_decision
from detector.v2.preprocessing import preprocess_text
from detector.v2.reliability import GLOBAL_REGISTRY, ProviderReliabilityRegistry
from detector.v2.schemas import DetectionResponseV2, ProviderResult

GLOBAL_TEXT_CACHE = SafeTTLCache(max_entries=256, ttl_seconds=300)


class TextDetectionPipelineV2:
    def __init__(
        self,
        registry: Optional[ProviderReliabilityRegistry] = None,
        cache: Optional[SafeTTLCache] = None,
        local_adapter: Optional[LocalCalibratedAdapter] = None,
        hf_superannotate: Optional[HFSuperAnnotateAdapter] = None,
        hf_fakespot: Optional[HFFakespotAdapter] = None,
    ):
        self.registry = registry or GLOBAL_REGISTRY
        self.cache = cache if cache is not None else GLOBAL_TEXT_CACHE
        self.local_adapter = local_adapter or LocalCalibratedAdapter(registry=self.registry)
        self.hf_superannotate = hf_superannotate or HFSuperAnnotateAdapter(registry=self.registry)
        self.hf_fakespot = hf_fakespot or HFFakespotAdapter(registry=self.registry)

    def analyze(
        self,
        raw_text: str,
        hf_token: Optional[str] = None,
        use_cache: bool = True,
        enable_external: bool = True,
    ) -> DetectionResponseV2:
        t0 = time.monotonic()
        request_id = f"req_{uuid.uuid4().hex[:12]}"

        prep = preprocess_text(raw_text)
        if not prep.quality.valid:
            elapsed = int((time.monotonic() - t0) * 1000)
            return DetectionResponseV2(
                request_id=request_id,
                classification="Unable to analyse",
                calibrated_probability=None,
                uncertainty_interval=None,
                evidence_quality="Insufficient",
                provider_agreement="Unavailable",
                word_count=prep.quality.word_count,
                quality=prep.quality.to_dict(),
                providers=[],
                signals=[],
                explanation=[prep.quality.rejection_reason or "Invalid input."],
                limitations_notice=LIMITATIONS_NOTICE,
                cached=False,
                total_latency_ms=elapsed,
                error=prep.quality.rejection_reason,
            )

        effective_hf = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
        ext_flag = "hf_on" if (enable_external and effective_hf) else "local_only"
        cache_key = SafeTTLCache.make_key("v2_text", prep.normalized_text, ext_flag)

        if use_cache:
            cached_dict = self.cache.get(cache_key)
            if cached_dict is not None:
                # Clone with fresh request_id and cached=True
                return DetectionResponseV2(
                    request_id=request_id,
                    classification=cached_dict["classification"],
                    calibrated_probability=cached_dict["calibrated_probability"],
                    uncertainty_interval=cached_dict["uncertainty_interval"],
                    evidence_quality=cached_dict["evidence_quality"],
                    provider_agreement=cached_dict["provider_agreement"],
                    word_count=cached_dict["word_count"],
                    quality=cached_dict["quality"],
                    providers=cached_dict["providers"],
                    signals=cached_dict["signals"],
                    explanation=cached_dict["explanation"],
                    limitations_notice=cached_dict["limitations_notice"],
                    cached=True,
                    total_latency_ms=int((time.monotonic() - t0) * 1000),
                )

        # Always run local calibrated engine; run external HF adapters concurrently if token is active
        local_res, local_signals, stats = self.local_adapter.analyze(prep)
        provider_results: list[ProviderResult] = [local_res]

        if enable_external and effective_hf:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_sa = pool.submit(self.hf_superannotate.analyze, prep.segments, effective_hf)
                fut_fs = pool.submit(self.hf_fakespot.analyze, prep.segments, effective_hf)
                provider_results.append(fut_sa.result())
                provider_results.append(fut_fs.result())

        decision = evaluate_decision(
            quality=prep.quality,
            provider_results=provider_results,
            local_signals=local_signals,
            stats=stats,
            registry=self.registry,
        )

        elapsed = int((time.monotonic() - t0) * 1000)
        resp = DetectionResponseV2(
            request_id=request_id,
            classification=decision["classification"],
            calibrated_probability=decision["calibrated_probability"],
            uncertainty_interval=decision["uncertainty_interval"],
            evidence_quality=decision["evidence_quality"],
            provider_agreement=decision["provider_agreement"],
            word_count=prep.quality.word_count,
            quality=prep.quality.to_dict(),
            providers=[r.to_dict() for r in provider_results],
            signals=decision["signals"],
            explanation=decision["explanation"],
            limitations_notice=LIMITATIONS_NOTICE,
            cached=False,
            total_latency_ms=elapsed,
        )

        if use_cache and resp.classification != "Unable to analyse":
            self.cache.set(cache_key, resp.to_dict())

        return resp


DEFAULT_TEXT_PIPELINE = TextDetectionPipelineV2()
