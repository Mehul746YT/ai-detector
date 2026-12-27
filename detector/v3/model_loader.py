"""
Dutton AI Detector 3.0 — Track A Artifact Loader & SHA-256 Integrity Verifier
Serverless-friendly lazy loader with unconditional SHA-256 verification and
sanitized public error reporting (no filesystem paths or raw tracebacks exposed).
"""

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Optional

from detector.v3.features import DENSE_V3_NAMES
from detector.v3.schemas import EXPECTED_TRACK_A_SHA256, V3_MODEL_ID

logger = logging.getLogger("dutton.detector.v3.loader")

_DEFAULT_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "weights", "v3_track_a.json"
)
_LOAD_LOCK = threading.Lock()
_CACHED_STATE: dict[str, Any] = {}

_REQUIRED_KEYS = (
    "model_version",
    "track",
    "dense_mean",
    "dense_std",
    "ensemble_weights",
    "m1_syntactic_lr",
    "m2_dense_mlp",
    "m3_gbdt",
    "calibrator_type",
    "ai_threshold",
    "human_threshold",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_v3_artifact(
    path: Optional[str] = None,
    force_reload: bool = False,
) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """
    Loads the frozen Track A artifact lazily and unconditionally enforces
    SHA-256 integrity verification and schema validation.
    Returns (artifact_dict_or_none, sanitized_load_metadata).
    """
    target_path = os.path.abspath(
        path or os.environ.get("DUTTON_V3_WEIGHTS_PATH") or _DEFAULT_WEIGHTS_PATH
    )
    use_cache = target_path == os.path.abspath(_DEFAULT_WEIGHTS_PATH)

    with _LOAD_LOCK:
        if use_cache and not force_reload and _CACHED_STATE.get("artifact") is not None:
            return _CACHED_STATE["artifact"], dict(_CACHED_STATE["meta"])

        t0 = time.monotonic()
        meta: dict[str, Any] = {
            "artifact_id": "v3_track_a",
            "model_version": V3_MODEL_ID,
            "expected_sha256": EXPECTED_TRACK_A_SHA256,
            "artifact_sha256": None,
            "integrity_ok": False,
            "checksum_enforced": True,
            "loaded": False,
            "load_ms": 0,
            "error": None,
        }

        if not os.path.exists(target_path):
            logger.warning("v3_artifact_missing artifact_id=v3_track_a")
            meta["error"] = "Track A model weights file missing."
            meta["load_ms"] = int((time.monotonic() - t0) * 1000)
            return None, meta

        try:
            digest = _sha256_file(target_path)
            meta["artifact_sha256"] = digest
            if digest.lower() != EXPECTED_TRACK_A_SHA256.lower():
                logger.error("v3_artifact_checksum_mismatch observed=%s", digest[:16])
                meta["error"] = "Track A artifact SHA-256 mismatch (integrity check failed)."
                meta["load_ms"] = int((time.monotonic() - t0) * 1000)
                return None, meta

            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                raise ValueError("root_not_object")
            for k in _REQUIRED_KEYS:
                if k not in data:
                    raise ValueError("missing_required_key")
            if (
                len(data["dense_mean"]) != len(DENSE_V3_NAMES)
                or len(data["dense_std"]) != len(DENSE_V3_NAMES)
            ):
                raise ValueError("dimension_mismatch")
            if data.get("model_version") != V3_MODEL_ID:
                raise ValueError("version_mismatch")

            meta["integrity_ok"] = True
            meta["loaded"] = True
            meta["model_version"] = data["model_version"]
            meta["calibrator_type"] = data.get("calibrator_type", "isotonic")
            meta["ai_threshold"] = float(data.get("ai_threshold", 0.75))
            meta["human_threshold"] = float(data.get("human_threshold", 0.25))
            meta["load_ms"] = max(1, int((time.monotonic() - t0) * 1000))

            if use_cache:
                _CACHED_STATE["artifact"] = data
                _CACHED_STATE["meta"] = dict(meta)
            return data, meta
        except (PermissionError, IsADirectoryError, OSError) as exc:
            logger.error("v3_artifact_io_error error_type=%s", type(exc).__name__)
            meta["error"] = "Track A model weights file is unreadable due to a storage or permission error."
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.error("v3_artifact_parse_error error_type=%s", type(exc).__name__)
            meta["error"] = "Track A model weights file is corrupted (invalid JSON format)."
        except (ValueError, KeyError, TypeError) as exc:
            logger.error("v3_artifact_schema_error error_type=%s", type(exc).__name__)
            meta["error"] = "Track A model artifact failed schema validation."
        except Exception as exc:
            logger.error("v3_artifact_unexpected_error error_type=%s", type(exc).__name__)
            meta["error"] = "Track A model artifact failed internal verification."

        meta["load_ms"] = int((time.monotonic() - t0) * 1000)
        return None, meta


def clear_v3_artifact_cache() -> None:
    with _LOAD_LOCK:
        _CACHED_STATE.clear()
