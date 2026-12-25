"""
Dutton AI Detector 2.0 — Base Resilient HTTP Provider Adapter
Provides strict timeouts, controlled retries with exponential backoff,
rate-limit / auth / malformed response handling, latency measurement,
and integration with ProviderReliabilityRegistry circuit breakers.
"""

import random
import time
from typing import Any, Callable, Optional

import requests

from detector.v2.reliability import GLOBAL_REGISTRY, ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult


class BaseProviderAdapter:
    provider_name: str = "base"
    model_version: str = "unknown"
    score_type: str = "ai_probability"

    def __init__(
        self,
        timeout_sec: float = 8.0,
        max_retries: int = 2,
        backoff_base_sec: float = 0.5,
        registry: Optional[ProviderReliabilityRegistry] = None,
    ):
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec
        self.registry = registry or GLOBAL_REGISTRY

    def _unavailable(self, reason: str, status: str = "unavailable", latency_ms: int = 0) -> ProviderResult:
        return ProviderResult(
            provider=self.provider_name,
            status=status,
            score=None,
            score_type=self.score_type,
            model_version=self.model_version,
            latency_ms=latency_ms,
            error=reason,
        )

    def _execute_http_with_retries(
        self,
        request_fn: Callable[[], requests.Response],
        parse_fn: Callable[[requests.Response], ProviderResult],
    ) -> ProviderResult:
        if self.registry.is_circuit_open(self.provider_name):
            return self._unavailable(
                f"Circuit breaker open for {self.provider_name}; temporarily skipping calls.",
                status="circuit_open",
            )

        start = time.monotonic()
        last_status = "failed"
        last_err = "Unknown error"

        for attempt in range(self.max_retries + 1):
            try:
                resp = request_fn()
                elapsed_ms = int((time.monotonic() - start) * 1000)

                if resp.status_code in (401, 403):
                    msg = f"Authentication failed (HTTP {resp.status_code})."
                    self.registry.record_failure(self.provider_name, "auth_error", msg, elapsed_ms)
                    return self._unavailable(msg, status="auth_error", latency_ms=elapsed_ms)

                if resp.status_code == 429:
                    last_status = "rate_limited"
                    last_err = "Provider rate limit exceeded (HTTP 429)."
                    if attempt < self.max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = float(retry_after) if (retry_after and retry_after.isdigit()) else self.backoff_base_sec * (2 ** attempt)
                        time.sleep(min(delay, 3.0))
                        continue
                    self.registry.record_failure(self.provider_name, last_status, last_err, elapsed_ms)
                    return self._unavailable(last_err, status=last_status, latency_ms=elapsed_ms)

                if resp.status_code in (500, 502, 503, 504):
                    last_status = "unavailable" if resp.status_code == 503 else "failed"
                    last_err = f"Provider temporary error (HTTP {resp.status_code})."
                    if attempt < self.max_retries:
                        delay = self.backoff_base_sec * (2 ** attempt) + random.uniform(0.0, 0.15)
                        time.sleep(min(delay, 3.0))
                        continue
                    self.registry.record_failure(self.provider_name, last_status, last_err, elapsed_ms)
                    return self._unavailable(last_err, status=last_status, latency_ms=elapsed_ms)

                if resp.status_code != 200:
                    msg = f"Provider returned unexpected HTTP {resp.status_code}."
                    self.registry.record_failure(self.provider_name, "failed", msg, elapsed_ms)
                    return self._unavailable(msg, status="failed", latency_ms=elapsed_ms)

                parsed = parse_fn(resp)
                parsed.latency_ms = elapsed_ms
                if parsed.status == "success" and parsed.score is not None:
                    self.registry.record_success(self.provider_name, elapsed_ms)
                else:
                    self.registry.record_failure(self.provider_name, parsed.status, parsed.error, elapsed_ms)
                return parsed

            except requests.Timeout:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                last_status = "timeout"
                last_err = f"Request timed out after {self.timeout_sec:.1f}s."
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_sec * (2 ** attempt))
                    continue
                self.registry.record_failure(self.provider_name, last_status, last_err, elapsed_ms)
                return self._unavailable(last_err, status=last_status, latency_ms=elapsed_ms)

            except requests.RequestException as exc:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                last_status = "failed"
                last_err = f"Network error: {type(exc).__name__}"
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_sec * (2 ** attempt))
                    continue
                self.registry.record_failure(self.provider_name, last_status, last_err, elapsed_ms)
                return self._unavailable(last_err, status=last_status, latency_ms=elapsed_ms)

            except (ValueError, KeyError, TypeError) as exc:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                msg = f"Malformed provider response: {type(exc).__name__}"
                self.registry.record_failure(self.provider_name, "failed", msg, elapsed_ms)
                return self._unavailable(msg, status="failed", latency_ms=elapsed_ms)

        return self._unavailable(last_err, status=last_status)
