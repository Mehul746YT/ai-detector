"""
Dutton AI Detector 2.0 — Hugging Face Text Classification Adapters
Independent, resilient adapters for cloud transformer models via HF Inference Router.
Evaluates segmented text windows (up to 3) rather than blindly truncating long essays.
"""

import os
from typing import Optional

import requests

from detector.v2.adapters.base import BaseProviderAdapter
from detector.v2.calibration import normalize_provider_score
from detector.v2.reliability import ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult


class _HFSequenceClassifierAdapter(BaseProviderAdapter):
    score_type = "ai_probability"
    endpoint_base = "https://router.huggingface.co/hf-inference/models"

    def __init__(
        self,
        provider_name: str,
        model_id: str,
        timeout_sec: float = 7.0,
        max_retries: int = 2,
        registry: Optional[ProviderReliabilityRegistry] = None,
    ):
        super().__init__(timeout_sec=timeout_sec, max_retries=max_retries, registry=registry)
        self.provider_name = provider_name
        self.model_id = model_id
        self.model_version = model_id

    def _query_segment(self, segment: str, token: str) -> ProviderResult:
        url = f"{self.endpoint_base}/{self.model_id}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token.strip()}",
        }

        def _req() -> requests.Response:
            return requests.post(
                url,
                headers=headers,
                json={"inputs": segment[:1000]},
                timeout=self.timeout_sec,
            )

        def _parse(resp: requests.Response) -> ProviderResult:
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                return ProviderResult(
                    provider=self.provider_name,
                    status="failed",
                    score=None,
                    score_type=self.score_type,
                    model_version=self.model_version,
                    latency_ms=0,
                    error=str(data["error"])[:160],
                )
            if not isinstance(data, list) or len(data) == 0:
                raise ValueError("Empty or non-list JSON payload")

            items = data[0] if isinstance(data[0], list) else data
            if not isinstance(items, list) or not items:
                raise ValueError("Missing label predictions")

            # Find highest-confidence or explicit AI/Human label
            best_ai: Optional[float] = None
            top_item = max(items, key=lambda x: float(x.get("score", 0.0)))
            raw_lbl = str(top_item.get("label", ""))
            raw_sc = float(top_item.get("score", 0.0))

            for item in items:
                lbl = str(item.get("label", ""))
                sc = float(item.get("score", 0.0))
                mapped = normalize_provider_score(sc, "classification_label", lbl)
                if mapped is not None:
                    best_ai = mapped
                    raw_lbl = lbl
                    raw_sc = sc
                    break

            if best_ai is None:
                best_ai = normalize_provider_score(raw_sc, "classification_label", raw_lbl)

            if best_ai is None:
                return ProviderResult(
                    provider=self.provider_name,
                    status="failed",
                    score=None,
                    score_type="classification_label",
                    model_version=self.model_version,
                    latency_ms=0,
                    raw_score=raw_sc,
                    raw_label=raw_lbl,
                    error=f"Unrecognized classification label '{raw_lbl}'.",
                )

            return ProviderResult(
                provider=self.provider_name,
                status="success",
                score=best_ai,
                raw_score=raw_sc,
                raw_label=raw_lbl,
                score_type="ai_probability",
                model_version=self.model_version,
                latency_ms=0,
            )

        return self._execute_http_with_retries(_req, _parse)

    def analyze(self, segments: list[str], hf_token: Optional[str] = None) -> ProviderResult:
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token or not token.strip():
            return self._unavailable("No Hugging Face token configured.", status="unavailable")
        if not segments:
            return self._unavailable("No valid text segments to evaluate.", status="unavailable")

        # Evaluate up to 3 segments (with a single fast segment if short, or up to 3 if long)
        seg_results: list[ProviderResult] = []
        for seg in segments[:3]:
            res = self._query_segment(seg, token)
            seg_results.append(res)
            if res.status in ("auth_error", "circuit_open", "rate_limited"):
                return res

        successful = [r for r in seg_results if r.status == "success" and r.score is not None]
        if not successful:
            return seg_results[0]

        scores = [float(r.score) for r in successful if r.score is not None]
        avg_score = sum(scores) / len(scores)
        total_lat = sum(r.latency_ms for r in seg_results)
        return ProviderResult(
            provider=self.provider_name,
            status="success",
            score=avg_score,
            raw_score=avg_score,
            raw_label=successful[0].raw_label,
            score_type="ai_probability",
            model_version=self.model_version,
            latency_ms=total_lat,
            segment_scores=scores,
            metadata={"segments_evaluated": len(successful), "segments_attempted": len(seg_results)},
        )


class HFSuperAnnotateAdapter(_HFSequenceClassifierAdapter):
    def __init__(self, timeout_sec: float = 7.0, max_retries: int = 2, registry: Optional[ProviderReliabilityRegistry] = None):
        super().__init__(
            provider_name="hf_superannotate",
            model_id="SuperAnnotate/ai-detector",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            registry=registry,
        )


class HFFakespotAdapter(_HFSequenceClassifierAdapter):
    def __init__(self, timeout_sec: float = 7.0, max_retries: int = 2, registry: Optional[ProviderReliabilityRegistry] = None):
        super().__init__(
            provider_name="hf_fakespot",
            model_id="fakespot-ai/roberta-base-ai-text-detection-v1",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            registry=registry,
        )
