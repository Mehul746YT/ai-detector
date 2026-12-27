"""
Dutton AI Detector 3.0 — Phase 8–11 Real API, Security & Reliability Suite
Tests real V3 Track A inference without mocking model predictions.
Covers:
  - Artifact SHA-256 integrity verification, missing weights & tampering safeguards
  - All 5 decision states (Human, AI, Mixed, Inconclusive, Unable to analyse)
  - Business, creative, technical, and informal domain submissions
  - Short-text (<60w), <10w, empty, and Hindi/Punjabi abstention
  - Request validation, malformed JSON, input-size limits (>100k chars -> 413)
  - Rate limiting (429 + Retry-After), concurrent requests, timeout guard, cold reload
  - Unusual Unicode (zero-width, emojis, NUL bytes, accents, RTL marks)
  - Zero raw text in logs or cache keys; zero V2/V3 cross-contamination
  - /v3 staging UI delivery & headers
"""

import json
import logging
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as flask_module
from detector.v2.cache import SlidingWindowRateLimiter
from detector.v3.cache import SlidingWindowRateLimiterV3
from detector.v3.model_loader import clear_v3_artifact_cache, load_v3_artifact
from detector.v3.pipeline import TextDetectionPipelineV3
from detector.v3.schemas import EXPECTED_TRACK_A_SHA256, V3_MODEL_ID


HUMAN_INFORMAL = (
    "Honestly I wasn't planning on fixing the bike chain myself today, but the shop down 4th street "
    "closed at five and I still had to ride back before dinner. Dropped two master links in the "
    "driveway gravel before finally spotting one near the rain drain. It still clicks a bit in third "
    "gear—probably because I didn't wipe the old grit off the derailleur pulleys properly—but at "
    "least I didn't have to walk three miles home carrying groceries in the dark."
)

AI_FORMAL = (
    "Modern organizations increasingly rely on distributed telemetry pipelines to maintain reliable "
    "visibility across hybrid cloud environments. By collecting structured metrics from application "
    "runtimes, storage layers, and edge gateways, engineering teams can identify latency regressions "
    "before they disrupt customer workflows.\n\n"
    "In addition to centralized logging, automated anomaly detection helps operators prioritize "
    "high-impact incidents without overwhelming on-call personnel. When alerts are correlated with "
    "recent configuration changes and dependency graphs, incident responders can isolate root causes "
    "faster and restore normal capacity with minimal downtime.\n\n"
    "Establishing clear service-level objectives alongside routine resilience testing further "
    "strengthens operational governance. Teams that document post-incident lessons consistently "
    "translate reactive fixes into durable architectural improvements across future software releases."
)

BUSINESS_HUMAN = (
    "Hi Priya, attached is the Q3 vendor reconciliation sheet after today's call with Logistics. "
    "Notice invoice #4418 got billed twice under warehouse storage, so hold Tuesday's wire until "
    "Dana sends the credit memo. Also, the Chicago pallet rate jumped 6% without notice—I'll call "
    "their rep tomorrow morning to push back before we sign the renewal."
)

CREATIVE_HUMAN = (
    "The brass kettle started whistling before Marta even finished lacing her boots. Outside, fog "
    "hung low across the salt marsh, swallowing the wooden pilings one by one until the bay looked "
    "like a blank sheet of tin. She pocketed her grandfather's compass—cracked glass and all—and "
    "pulled the shed latch quietly so the hinges wouldn't wake her sister."
)

TECHNICAL_HUMAN = (
    "We evaluated 14-bit SAR ADC settling errors under asymmetric clock duty-cycle distortion from "
    "45% to 55% using a 65 nm CMOS test chip. Measured INL degraded from 0.8 LSB to 2.9 LSB above "
    "80 MS/s when bottom-plate sampling switches lacked bootstrapped overdrive, whereas adding a "
    "two-stage foreground capacitor calibration loop recovered SNDR above 71.4 dB across corners."
)


class _ListLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(self.format(record))


class TestV3IsolationAndIntegrity(unittest.TestCase):
    def test_v2_and_v3_routes_isolated(self):
        client = flask_module.app.test_client()
        h2 = client.get("/health")
        h3 = client.get("/api/v3/health")
        self.assertEqual(h2.status_code, 200)
        self.assertEqual(h3.status_code, 200)
        self.assertEqual(h2.headers.get("X-Detector-Version"), "2.0")
        self.assertEqual(h3.headers.get("X-Detector-Version"), "3.0")
        d2 = h2.get_json()
        d3 = h3.get_json()
        self.assertEqual(d2["version"], "2.0")
        self.assertEqual(d3["model_version"], V3_MODEL_ID)
        self.assertEqual(d3["artifact_sha256"], EXPECTED_TRACK_A_SHA256)
        self.assertTrue(d3["integrity_ok"])
        self.assertTrue(d3["isolated_from_v2"])

    def test_cold_reload_and_missing_corrupted_weights(self):
        clear_v3_artifact_cache()
        art, meta = load_v3_artifact(force_reload=True)
        self.assertIsNotNone(art)
        self.assertTrue(meta["loaded"])
        self.assertGreaterEqual(meta["load_ms"], 1)

        # Missing weights file -> Unable to analyse (never Human!), no OS path leaked
        secret_path = "/secret/internal/deploy/v3_missing.json"
        p_missing = TextDetectionPipelineV3(weights_path=secret_path)
        r_missing = p_missing.analyze(HUMAN_INFORMAL)
        self.assertEqual(r_missing.classification, "Unable to analyse")
        self.assertIsNone(r_missing.calibrated_probability)
        self.assertEqual(r_missing.evidence_quality, "Unavailable")
        self.assertNotIn("secret", json.dumps(r_missing.to_dict()).lower())
        self.assertNotIn("secret", json.dumps(p_missing.health()).lower())

        # Tampered checksum mismatch -> rejected cleanly, and verify_checksum bypass cannot exist
        with self.assertRaises(TypeError):
            load_v3_artifact(verify_checksum=False)
        with self.assertRaises(TypeError):
            TextDetectionPipelineV3(verify_checksum=False)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump({"version": "tampered"}, tmp)
            tmp_path = tmp.name
        try:
            p_bad = TextDetectionPipelineV3(weights_path=tmp_path)
            r_bad = p_bad.analyze(HUMAN_INFORMAL)
            self.assertEqual(r_bad.classification, "Unable to analyse")
            self.assertIsNone(r_bad.calibrated_probability)
            self.assertIn("integrity", (r_bad.error or "").lower())
            self.assertNotIn(os.path.basename(tmp_path), json.dumps(p_bad.health()))
        finally:
            os.remove(tmp_path)

    def test_filesystem_io_error_and_corrupted_json_sanitized_in_health_and_api(self):
        client = flask_module.app.test_client()
        clear_v3_artifact_cache()
        try:
            # 1. Simulate PermissionError carrying sensitive OS path inside exception message
            with patch(
                "detector.v3.model_loader._sha256_file",
                side_effect=PermissionError(r"C:\private\server\secrets\v3_track_a.json"),
            ):
                h_io = client.get("/api/v3/health")
                self.assertEqual(h_io.status_code, 503)
                body = h_io.get_data(as_text=True)
                self.assertNotIn("private", body)
                self.assertNotIn("C:\\", body)
                self.assertIn("unreadable", body.lower())

                r_io = client.post("/api/v3/analyze/text", json={"text": HUMAN_INFORMAL, "use_cache": False})
                self.assertEqual(r_io.status_code, 503)
                self.assertEqual(r_io.get_json()["classification"], "Unable to analyse")
                self.assertNotIn("private", r_io.get_data(as_text=True))

            # 2. Simulate corrupted JSON when SHA check passes
            clear_v3_artifact_cache()
            with patch("detector.v3.model_loader._sha256_file", return_value=EXPECTED_TRACK_A_SHA256), \
                 patch("detector.v3.model_loader.json.load", side_effect=json.JSONDecodeError("bad json", r"/var/task/detector/v3/weights/v3_track_a.json", 0)):
                h_corrupt = client.get("/api/v3/health")
                self.assertEqual(h_corrupt.status_code, 503)
                cbody = h_corrupt.get_data(as_text=True)
                self.assertNotIn("/var/task", cbody)
                self.assertIn("corrupted", cbody.lower())
        finally:
            clear_v3_artifact_cache()


class TestV3RealApiAndFiveStates(unittest.TestCase):
    def setUp(self):
        flask_module._V3_RATE_LIMITER = SlidingWindowRateLimiterV3(max_requests=200, window_seconds=60)
        self.client = flask_module.app.test_client()

    def test_five_states_real_inference(self):
        # 1. Human indicators detected
        r_h = self.client.post("/api/v3/analyze/text", json={"text": HUMAN_INFORMAL, "use_cache": False})
        self.assertEqual(r_h.status_code, 200)
        dh = r_h.get_json()
        self.assertEqual(dh["version"], "3.0")
        self.assertEqual(dh["classification"], "Human indicators detected")
        self.assertLessEqual(dh["calibrated_probability"], 0.25)

        # 2. AI indicators detected
        r_ai = self.client.post("/api/v3/analyze/text", json={"text": AI_FORMAL, "use_cache": False})
        self.assertEqual(r_ai.status_code, 200)
        da = r_ai.get_json()
        self.assertEqual(da["classification"], "AI indicators detected")
        self.assertGreaterEqual(da["calibrated_probability"], 0.75)

        # 3. Mixed indicators (long human first half + AI second half >= 160w)
        mixed_text = f"{HUMAN_INFORMAL} {CREATIVE_HUMAN}\n\n{AI_FORMAL}"
        r_mix = self.client.post("/api/v3/analyze/text", json={"text": mixed_text, "use_cache": False})
        self.assertEqual(r_mix.status_code, 200)
        dm = r_mix.get_json()
        self.assertEqual(dm["classification"], "Mixed indicators")

        # 4. Inconclusive (short <60w + Hindi + Punjabi)
        short_25w = "Just checking whether a twenty-word note produces an overly confident prediction or properly abstains due to insufficient statistical stylometric evidence."
        r_short = self.client.post("/api/v3/analyze/text", json={"text": short_25w, "use_cache": False})
        self.assertEqual(r_short.status_code, 200)
        self.assertEqual(r_short.get_json()["classification"], "Inconclusive")

        hindi = "आज सुबह से ही मौसम काफी सुहावना रहा है और स्थानीय बाजार में लोगों की भीड़ सामान्य दिनों से अधिक दिखाई दे रही है और विद्यालयों में नए पुस्तकालय खुल रहे हैं।"
        r_hi = self.client.post("/api/v3/analyze/text", json={"text": hindi, "use_cache": False})
        self.assertEqual(r_hi.status_code, 200)
        dhi = r_hi.get_json()
        self.assertEqual(dhi["classification"], "Inconclusive")
        self.assertEqual(dhi["calibrated_probability"], 0.5)
        self.assertFalse(dhi["language_supported"])

        punjabi = "ਅੱਜ ਸਵੇਰ ਤੋਂ ਹੀ ਮੌਸਮ ਬਹੁਤ ਸੁਹਾਵਣਾ ਹੈ ਅਤੇ ਸਥਾਨਕ ਬਾਜ਼ਾਰ ਵਿੱਚ ਲੋਕਾਂ ਦੀ ਭੀੜ ਆਮ ਦਿਨਾਂ ਨਾਲੋਂ ਵੱਧ ਨਜ਼ਰ ਆ ਰਹੀ ਹੈ ਅਤੇ ਕਈ ਨਵੇਂ ਸਕੂਲ ਖੁੱਲ੍ਹ ਰਹੇ ਹਨ।"
        r_pa = self.client.post("/api/v3/analyze/text", json={"text": punjabi, "use_cache": False})
        self.assertEqual(r_pa.status_code, 200)
        dpa = r_pa.get_json()
        self.assertEqual(dpa["classification"], "Inconclusive")
        self.assertEqual(dpa["calibrated_probability"], 0.5)

        # 5. Unable to analyse (< 10 words)
        r_tiny = self.client.post("/api/v3/analyze/text", json={"text": "Only five short words here."})
        self.assertEqual(r_tiny.status_code, 200)
        dt = r_tiny.get_json()
        self.assertEqual(dt["classification"], "Unable to analyse")
        self.assertIsNone(dt["calibrated_probability"])

    def test_domains_business_creative_technical(self):
        for txt in (BUSINESS_HUMAN, CREATIVE_HUMAN, TECHNICAL_HUMAN):
            res = self.client.post("/api/v3/analyze/text", json={"text": txt, "use_cache": False})
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertNotEqual(body["classification"], "AI indicators detected")

    def test_no_v2_v3_cross_contamination(self):
        r3 = self.client.post("/api/v3/analyze/text", json={"text": AI_FORMAL, "use_cache": True})
        r2 = self.client.post("/api/v2/analyze/text", json={"text": AI_FORMAL, "use_cache": True, "enable_external": False})
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        d3, d2 = r3.get_json(), r2.get_json()
        self.assertEqual(d3["model_version"], V3_MODEL_ID)
        self.assertEqual(d2["version"], "2.0")
        self.assertNotEqual(d3["request_id"], d2["request_id"])


class TestV3SecurityAndReliability(unittest.TestCase):
    def setUp(self):
        flask_module._V3_RATE_LIMITER = SlidingWindowRateLimiterV3(max_requests=200, window_seconds=60)
        self.client = flask_module.app.test_client()

    def test_malformed_and_invalid_inputs(self):
        for payload, headers in [
            ("not-json{{{", {"Content-Type": "application/json"}),
            (json.dumps(["array", "not", "object"]), {"Content-Type": "application/json"}),
            (json.dumps({"wrong_key": "hello"}), {"Content-Type": "application/json"}),
            (json.dumps({"text": 12345}), {"Content-Type": "application/json"}),
            (json.dumps({"text": "   \n\t  "}), {"Content-Type": "application/json"}),
            (json.dumps({"text": HUMAN_INFORMAL, "use_cache": "yes"}), {"Content-Type": "application/json"}),
        ]:
            r = self.client.post("/api/v3/analyze/text", data=payload, headers=headers)
            self.assertEqual(r.status_code, 400)
            self.assertEqual(r.get_json()["classification"], "Unable to analyse")

    def test_input_size_limits_413(self):
        huge_text = "word " * 25_000  # 125,000 chars > 100,000 char cap
        r = self.client.post("/api/v3/analyze/text", json={"text": huge_text})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()["classification"], "Unable to analyse")

    def test_rate_limiting_enforced_429(self):
        flask_module._V3_RATE_LIMITER = SlidingWindowRateLimiterV3(max_requests=3, window_seconds=60)
        try:
            # Spoofing X-Forwarded-For must NOT bypass Vercel trusted X-Vercel-Forwarded-For
            for spoof in ("10.0.0.1", "10.0.0.2", "10.0.0.3"):
                ok = self.client.post(
                    "/api/v3/analyze/text",
                    json={"text": HUMAN_INFORMAL},
                    headers={"X-Vercel-Forwarded-For": "203.0.113.9", "X-Forwarded-For": spoof},
                )
                self.assertEqual(ok.status_code, 200)
            blocked = self.client.post(
                "/api/v3/analyze/text",
                json={"text": HUMAN_INFORMAL},
                headers={"X-Vercel-Forwarded-For": "203.0.113.9", "X-Forwarded-For": "10.0.0.4"},
            )
            self.assertEqual(blocked.status_code, 429)
            self.assertTrue(int(blocked.headers.get("Retry-After", "0")) >= 1)
            self.assertEqual(blocked.get_json()["classification"], "Unable to analyse")
            health = self.client.get("/api/v3/health").get_json()
            self.assertEqual(health["rate_limiter"]["scope"], "in_memory_per_instance")
            self.assertFalse(health["rate_limiter"]["shared_store_configured"])
        finally:
            flask_module._V3_RATE_LIMITER = SlidingWindowRateLimiterV3(max_requests=45, window_seconds=60)

    def test_unusual_unicode_and_privacy_no_raw_text_logged(self):
        sentinel = "UNIQUE_PRIVATE_USER_TOKEN_998123"
        unusual = (
            f"{HUMAN_INFORMAL} {sentinel} \u200b\u200c\ufeff \x00 \u202e café naïve résumé 🚀🔬 "
            "Testing accented characters and control/zero-width normalization safely."
        )
        cap = _ListLogHandler()
        flask_module.logger.addHandler(cap)
        old_level = flask_module.logger.level
        flask_module.logger.setLevel(logging.INFO)
        try:
            res = self.client.post("/api/v3/analyze/text", json={"text": unusual, "use_cache": True})
            self.assertEqual(res.status_code, 200)
            joined_logs = "\n".join(cap.messages)
            self.assertNotIn(sentinel, joined_logs)
            # Cache keys must strictly be 64-char SHA-256 digests
            for k in flask_module.DEFAULT_V3_PIPELINE.cache._store.keys():
                self.assertEqual(len(k), 64)
                self.assertNotIn(sentinel, k)
        finally:
            flask_module.logger.removeHandler(cap)
            flask_module.logger.setLevel(old_level)

    def test_concurrent_requests_and_timeout_guard(self):
        def _worker(i: int):
            txt = AI_FORMAL if i % 2 == 0 else HUMAN_INFORMAL
            return self.client.post("/api/v3/analyze/text", json={"text": txt, "use_cache": (i >= 4)})

        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(_worker, range(12)))
        for r in responses:
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.get_json()["model_version"], V3_MODEL_ID)

        # Timeout guard forces timeout path cleanly without blocking on worker shutdown
        p_slow = TextDetectionPipelineV3(inference_timeout_sec=0.01)
        with patch("detector.v3.pipeline.evaluate_v3_document", side_effect=lambda *a, **k: time.sleep(0.08)):
            r_to = p_slow.analyze(AI_FORMAL, use_cache=False)
        self.assertEqual(r_to.classification, "Unable to analyse")
        self.assertEqual(r_to.evidence_quality, "Unavailable")
        self.assertIn("timed out", (r_to.error or "").lower())

    def test_v3_staging_ui_renders_required_notices(self):
        page = self.client.get("/v3")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers.get("X-Detector-Version"), "3.0")
        self.assertEqual(page.headers.get("Cache-Control"), "no-store")
        html = page.get_data(as_text=True)
        for required_phrase in (
            "Dutton AI Detector",
            "Track A",
            "AI indicators detected",
            "Human indicators detected",
            "Mixed indicators",
            "Inconclusive",
            "Unable to analyse",
            "not definitive proof of authorship",
            "academic, professional, or disciplinary",
        ):
            self.assertIn(required_phrase, html)


if __name__ == "__main__":
    unittest.main()
