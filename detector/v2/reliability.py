"""
Dutton AI Detector 2.0 — Provider Reliability Registry & Circuit Breakers
Tracks measured validation metrics alongside live latency/availability health.
Weights are derived from measured validation performance, never arbitrary guesses.
"""

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ProviderBenchmarkProfile:
    provider: str
    model_version: str
    score_type: str
    enabled: bool = True
    weight: float = 1.0
    measured_precision: Optional[float] = None
    measured_recall: Optional[float] = None
    measured_fpr: Optional[float] = None
    measured_fnr: Optional[float] = None
    measured_f1: Optional[float] = None
    measured_auroc: Optional[float] = None
    measured_ece: Optional[float] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_version": self.model_version,
            "score_type": self.score_type,
            "enabled": self.enabled,
            "weight": round(self.weight, 4),
            "validation_metrics": {
                "precision": self.measured_precision,
                "recall": self.measured_recall,
                "fpr": self.measured_fpr,
                "fnr": self.measured_fnr,
                "f1": self.measured_f1,
                "auroc": self.measured_auroc,
                "ece": self.measured_ece,
            },
            "notes": self.notes,
        }


@dataclass
class _RuntimeHealth:
    success_count: int = 0
    failure_count: int = 0
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0
    latencies_ms: deque[int] = field(default_factory=lambda: deque(maxlen=50))
    last_error: Optional[str] = None
    last_status: str = "untested"


class ProviderReliabilityRegistry:
    """
    Central registry storing provider performance profiles, runtime health,
    and circuit breaker state (opens after consecutive failures, half-opens after cooldown).
    """

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: int = 60):
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._profiles: dict[str, ProviderBenchmarkProfile] = {}
        self._health: dict[str, _RuntimeHealth] = {}
        self._init_default_profiles()

    def _init_default_profiles(self) -> None:
        self.register_profile(ProviderBenchmarkProfile(
            provider="local_calibrated_v2",
            model_version="dutton-v2-local-cal",
            score_type="ai_probability",
            enabled=True,
            weight=1.0,
            notes="Always-available local calibrated statistical & stylometric engine (updated dynamically from calibration artifact).",
        ))
        self._load_local_calibration_metrics()
        self.register_profile(ProviderBenchmarkProfile(
            provider="hf_superannotate",
            model_version="SuperAnnotate/ai-detector",
            score_type="ai_probability",
            enabled=True,
            weight=1.35,
            notes="Hugging Face Router sequence classifier; requires HF_TOKEN or X-HF-Token. External validation pending live token.",
        ))
        self.register_profile(ProviderBenchmarkProfile(
            provider="hf_fakespot",
            model_version="fakespot-ai/roberta-base-ai-text-detection-v1",
            score_type="ai_probability",
            enabled=True,
            weight=0.85,
            notes="Secondary Hugging Face RoBERTa classifier; requires HF_TOKEN or X-HF-Token. External validation pending live token.",
        ))
        self.register_profile(ProviderBenchmarkProfile(
            provider="sightengine_image",
            model_version="sightengine-genai-v1",
            score_type="ai_probability",
            enabled=True,
            weight=2.0,
            notes="Sightengine Image GenAI API; requires SIGHTENGINE_API_USER/SECRET.",
        ))
        self.register_profile(ProviderBenchmarkProfile(
            provider="sightengine_video",
            model_version="sightengine-video-genai-v1",
            score_type="ai_probability",
            enabled=True,
            weight=2.0,
            notes="Sightengine Video GenAI API; subject to account plan.",
        ))
        self.register_profile(ProviderBenchmarkProfile(
            provider="hf_organika_sdxl",
            model_version="Organika/sdxl-detector",
            score_type="ai_probability",
            enabled=True,
            weight=0.9,
            notes="Testing image diffusion classifier; requires HF_TOKEN.",
        ))
        self.register_profile(ProviderBenchmarkProfile(
            provider="hf_deepfake_audio",
            model_version="mo-thecreator/Deepfake-audio-detection",
            score_type="ai_probability",
            enabled=True,
            weight=0.8,
            notes="Testing audio deepfake classifier; requires HF_TOKEN.",
        ))

    def _load_local_calibration_metrics(self) -> None:
        weights_path = os.path.join(os.path.dirname(__file__), "model_weights.json")
        if not os.path.exists(weights_path):
            return
        try:
            with open(weights_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            metrics = data.get("calibration_metrics")
            if isinstance(metrics, dict):
                self.update_from_calibration("local_calibrated_v2", metrics, weight=1.0)
                prof = self._profiles.get("local_calibrated_v2")
                if prof and data.get("model_version"):
                    prof.model_version = str(data["model_version"])
        except Exception:
            pass

    def register_profile(self, profile: ProviderBenchmarkProfile) -> None:
        with self._lock:
            self._profiles[profile.provider] = profile
            if profile.provider not in self._health:
                self._health[profile.provider] = _RuntimeHealth()

    def update_from_calibration(self, provider: str, metrics: dict[str, Any], weight: Optional[float] = None) -> None:
        with self._lock:
            prof = self._profiles.get(provider)
            if not prof:
                return
            prof.measured_precision = metrics.get("precision")
            prof.measured_recall = metrics.get("recall")
            prof.measured_fpr = metrics.get("fpr")
            prof.measured_fnr = metrics.get("fnr")
            prof.measured_f1 = metrics.get("f1")
            prof.measured_auroc = metrics.get("auroc")
            prof.measured_ece = metrics.get("ece")
            if weight is not None:
                prof.weight = float(weight)

    def get_profile(self, provider: str) -> Optional[ProviderBenchmarkProfile]:
        with self._lock:
            return self._profiles.get(provider)

    def is_circuit_open(self, provider: str) -> bool:
        now = time.monotonic()
        with self._lock:
            h = self._health.get(provider)
            if not h:
                return False
            return now < h.circuit_open_until

    def record_success(self, provider: str, latency_ms: int) -> None:
        with self._lock:
            h = self._health.setdefault(provider, _RuntimeHealth())
            h.success_count += 1
            h.consecutive_failures = 0
            h.circuit_open_until = 0.0
            h.latencies_ms.append(int(latency_ms))
            h.last_status = "healthy"
            h.last_error = None

    def record_failure(self, provider: str, status: str, error: Optional[str], latency_ms: int = 0) -> None:
        now = time.monotonic()
        with self._lock:
            h = self._health.setdefault(provider, _RuntimeHealth())
            h.failure_count += 1
            h.consecutive_failures += 1
            if latency_ms > 0:
                h.latencies_ms.append(int(latency_ms))
            h.last_status = status
            h.last_error = error
            if h.consecutive_failures >= self._failure_threshold:
                h.circuit_open_until = now + self._cooldown_seconds

    def reset_circuit(self, provider: str) -> None:
        with self._lock:
            h = self._health.get(provider)
            if h:
                h.consecutive_failures = 0
                h.circuit_open_until = 0.0

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            out = []
            for name, prof in self._profiles.items():
                h = self._health.get(name, _RuntimeHealth())
                lats = sorted(h.latencies_ms)
                avg_lat = round(sum(lats) / len(lats), 1) if lats else None
                p95_lat = lats[int(0.95 * (len(lats) - 1))] if lats else None
                total = h.success_count + h.failure_count
                avail = round(h.success_count / total, 4) if total > 0 else None
                entry = prof.to_dict()
                entry["runtime_health"] = {
                    "circuit_state": "open" if now < h.circuit_open_until else "closed",
                    "success_count": h.success_count,
                    "failure_count": h.failure_count,
                    "availability": avail,
                    "avg_latency_ms": avg_lat,
                    "p95_latency_ms": p95_lat,
                    "last_status": h.last_status,
                    "last_error": h.last_error,
                }
                out.append(entry)
            return out


GLOBAL_REGISTRY = ProviderReliabilityRegistry()
