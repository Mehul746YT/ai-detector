"""
Dutton AI Detector 2.0 — Sightengine Image & Video GenAI Adapters
"""

import os
from typing import Optional

import requests

from detector.v2.adapters.base import BaseProviderAdapter
from detector.v2.calibration import normalize_provider_score
from detector.v2.reliability import ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult


class SightengineImageAdapter(BaseProviderAdapter):
    provider_name = "sightengine_image"
    model_version = "sightengine-genai-v1"
    score_type = "ai_probability"

    def analyze(
        self,
        image_bytes: bytes,
        api_user: Optional[str] = None,
        api_secret: Optional[str] = None,
    ) -> ProviderResult:
        user = api_user or os.environ.get("SIGHTENGINE_API_USER")
        secret = api_secret or os.environ.get("SIGHTENGINE_API_SECRET")
        if not user or not secret:
            return self._unavailable("No Sightengine credentials configured.", status="unavailable")

        def _req() -> requests.Response:
            return requests.post(
                "https://api.sightengine.com/1.0/check.json",
                files={"media": ("image.jpg", image_bytes, "image/jpeg")},
                data={"models": "genai", "api_user": user.strip(), "api_secret": secret.strip()},
                timeout=self.timeout_sec,
            )

        def _parse(resp: requests.Response) -> ProviderResult:
            payload = resp.json()
            if payload.get("status") != "success":
                err_msg = payload.get("error", {}).get("message", "Sightengine returned failure status")
                return self._unavailable(str(err_msg), status="failed")
            raw = payload.get("type", {}).get("ai_generated")
            norm = normalize_provider_score(raw, "ai_probability")
            if norm is None:
                raise ValueError("Missing type.ai_generated field")
            return ProviderResult(
                provider=self.provider_name,
                status="success",
                score=norm,
                raw_score=float(raw),
                score_type="ai_probability",
                model_version=self.model_version,
                latency_ms=0,
            )

        return self._execute_http_with_retries(_req, _parse)


class SightengineVideoAdapter(BaseProviderAdapter):
    provider_name = "sightengine_video"
    model_version = "sightengine-video-genai-v1"
    score_type = "ai_probability"

    def __init__(self, timeout_sec: float = 25.0, max_retries: int = 1, registry: Optional[ProviderReliabilityRegistry] = None):
        super().__init__(timeout_sec=timeout_sec, max_retries=max_retries, registry=registry)

    def analyze(
        self,
        video_bytes: bytes,
        filename: str = "video.mp4",
        api_user: Optional[str] = None,
        api_secret: Optional[str] = None,
    ) -> ProviderResult:
        user = api_user or os.environ.get("SIGHTENGINE_API_USER")
        secret = api_secret or os.environ.get("SIGHTENGINE_API_SECRET")
        if not user or not secret:
            return self._unavailable("No Sightengine credentials configured.", status="unavailable")

        def _req() -> requests.Response:
            return requests.post(
                "https://api.sightengine.com/1.0/video/check-sync.json",
                files={"media": (filename, video_bytes, "video/mp4")},
                data={
                    "models": "genai",
                    "api_user": user.strip(),
                    "api_secret": secret.strip(),
                    "interval": "1.0",
                },
                timeout=self.timeout_sec,
            )

        def _parse(resp: requests.Response) -> ProviderResult:
            payload = resp.json()
            if payload.get("status") != "success":
                err_msg = payload.get("error", {}).get("message", "Sightengine video returned failure status")
                return self._unavailable(str(err_msg), status="failed")
            raw = payload.get("type", {}).get("ai_generated")
            norm = normalize_provider_score(raw, "ai_probability")
            if norm is None:
                raise ValueError("Missing type.ai_generated field")
            frames = payload.get("frames", [])
            frame_scores = [
                float(f.get("type", {}).get("ai_generated"))
                for f in frames
                if isinstance(f, dict) and f.get("type", {}).get("ai_generated") is not None
            ]
            return ProviderResult(
                provider=self.provider_name,
                status="success",
                score=norm,
                raw_score=float(raw),
                score_type="ai_probability",
                model_version=self.model_version,
                latency_ms=0,
                segment_scores=frame_scores,
                metadata={"frame_intervals": len(frames)},
            )

        return self._execute_http_with_retries(_req, _parse)
