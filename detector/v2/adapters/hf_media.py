"""
Dutton AI Detector 2.0 — Hugging Face Image & Audio Testing Adapters
"""

import os
from typing import Optional

import requests

from detector.v2.adapters.base import BaseProviderAdapter
from detector.v2.calibration import normalize_provider_score
from detector.v2.reliability import ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult


class _HFMediaBinaryAdapter(BaseProviderAdapter):
    score_type = "ai_probability"

    def __init__(
        self,
        provider_name: str,
        model_id: str,
        timeout_sec: float = 10.0,
        max_retries: int = 2,
        registry: Optional[ProviderReliabilityRegistry] = None,
    ):
        super().__init__(timeout_sec=timeout_sec, max_retries=max_retries, registry=registry)
        self.provider_name = provider_name
        self.model_id = model_id
        self.model_version = model_id

    def analyze(self, payload_bytes: bytes, hf_token: Optional[str] = None) -> ProviderResult:
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token or not token.strip():
            return self._unavailable("No Hugging Face token configured.", status="unavailable")

        url = f"https://router.huggingface.co/hf-inference/models/{self.model_id}"
        headers = {"Authorization": f"Bearer {token.strip()}"}
        chunk = payload_bytes[:1500000]

        def _req() -> requests.Response:
            return requests.post(url, headers=headers, data=chunk, timeout=self.timeout_sec)

        def _parse(resp: requests.Response) -> ProviderResult:
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                return self._unavailable(str(data["error"])[:160], status="failed")
            if not isinstance(data, list) or not data:
                raise ValueError("Empty or invalid prediction list")
            items = data[0] if isinstance(data[0], list) else data
            for item in items:
                lbl = str(item.get("label", ""))
                sc = float(item.get("score", 0.0))
                mapped = normalize_provider_score(sc, "classification_label", lbl)
                if mapped is not None:
                    return ProviderResult(
                        provider=self.provider_name,
                        status="success",
                        score=mapped,
                        raw_score=sc,
                        raw_label=lbl,
                        score_type="ai_probability",
                        model_version=self.model_version,
                        latency_ms=0,
                    )
            first = items[0]
            return self._unavailable(
                f"Unrecognized media classification label '{first.get('label', '')}'.",
                status="failed",
            )

        return self._execute_http_with_retries(_req, _parse)


class HFOrganikaSDXLAdapter(_HFMediaBinaryAdapter):
    def __init__(self, timeout_sec: float = 10.0, max_retries: int = 2, registry: Optional[ProviderReliabilityRegistry] = None):
        super().__init__(
            provider_name="hf_organika_sdxl",
            model_id="Organika/sdxl-detector",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            registry=registry,
        )


class HFDeepfakeAudioAdapter(_HFMediaBinaryAdapter):
    def __init__(self, timeout_sec: float = 10.0, max_retries: int = 2, registry: Optional[ProviderReliabilityRegistry] = None):
        super().__init__(
            provider_name="hf_deepfake_audio",
            model_id="mo-thecreator/Deepfake-audio-detection",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            registry=registry,
        )
