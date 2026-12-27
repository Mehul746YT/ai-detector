"""
Dutton AI Detector 3.0 — Isolated Hash-Keyed Cache & Sliding-Window Rate Limiter
Strictly avoids storing raw submitted text in cache keys, memory inspection, or logs.
"""

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Optional


class SafeV3TTLCache:
    """Thread-safe bounded LRU cache keyed strictly by SHA-256 digests."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 300):
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(*parts: str) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(p.encode("utf-8", errors="replace"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            expires_at, val = item
            if now > expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def set(self, key: str, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now + self._ttl_seconds, value)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._store),
                "max_entries": self._max_entries,
                "ttl_seconds": self._ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
            }


class SlidingWindowRateLimiterV3:
    """Thread-safe sliding window rate limiter with Retry-After calculation."""

    def __init__(self, max_requests: int = 45, window_seconds: int = 60):
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            q = self._buckets.get(client_key)
            if q is None:
                q = deque()
                self._buckets[client_key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            if len(self._buckets) > 2000:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale[:500]:
                    del self._buckets[k]
            return True, 0

    def config(self) -> dict[str, Any]:
        shared_configured = bool(
            (os.environ.get("UPSTASH_REDIS_REST_URL") and os.environ.get("UPSTASH_REDIS_REST_TOKEN"))
            or (os.environ.get("KV_REST_API_URL") and os.environ.get("KV_REST_API_TOKEN"))
        )
        return {
            "max_requests": self._max_requests,
            "window_seconds": self._window_seconds,
            "scope": "in_memory_per_instance",
            "shared_store_configured": shared_configured,
        }
