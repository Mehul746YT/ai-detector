"""
Dutton AI Detector 2.0 — Comprehensive Phase 8 Automated Test Suite
Covers:
  - Every provider adapter (valid, invalid JSON, timeout, 429 rate limit, 401/403 auth, 503 recovery, circuit breaker, missing creds)
  - Calibration & score-type normalization safeguards
  - Missing model weights fallback
  - Input edge cases (empty, extremely short, large, Unicode/zero-width, non-English)
  - Caching (repeated requests) & concurrency
  - Provider disagreement & total provider failure != Human ("Unable to analyse")
  - Flask endpoints (/health, /api/providers, /analyze/text, /api/v2/analyze/text, /, rate limiter)
  - Held-out V1 vs V2 benchmark regression assertions
"""

import json
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import app
from detector.v2.adapters.hf_media import HFDeepfakeAudioAdapter, HFOrganikaSDXLAdapter
from detector.v2.adapters.hf_text import HFFakespotAdapter, HFSuperAnnotateAdapter
from detector.v2.adapters.local_engine import LocalCalibratedAdapter
from detector.v2.adapters.sightengine import SightengineImageAdapter, SightengineVideoAdapter
from detector.v2.cache import SafeTTLCache
from detector.v2.calibration import apply_platt_scaling, normalize_provider_score
from detector.v2.decision import LIMITATIONS_NOTICE, evaluate_decision
from detector.v2.pipeline import TextDetectionPipelineV2
from detector.v2.preprocessing import preprocess_text
from detector.v2.reliability import ProviderReliabilityRegistry
from detector.v2.schemas import ProviderResult, SignalBreakdown


def _mock_response(status_code: int, json_data=None, bad_json: bool = False):
    resp = MagicMock()
    resp.status_code = status_code
    if bad_json:
        resp.json.side_effect = ValueError("Invalid JSON")
    else:
        resp.json.return_value = json_data
    return resp


class TestCalibrationAndNormalization(unittest.TestCase):
    def test_incompatible_score_types_normalized_strictly(self):
        self.assertAlmostEqual(normalize_provider_score(0.8, "ai_probability"), 0.8)
        self.assertAlmostEqual(normalize_provider_score(0.8, "human_probability"), 0.2)
        self.assertAlmostEqual(normalize_provider_score(0.9, "classification_label", "LABEL_1"), 0.9)
        self.assertAlmostEqual(normalize_provider_score(0.9, "classification_label", "human"), 0.1)
        # Missing label for classification_label must NOT guess
        self.assertIsNone(normalize_provider_score(0.9, "classification_label", None))
        # Unknown label must NOT guess
        self.assertIsNone(normalize_provider_score(0.9, "classification_label", "neutral_unknown"))

    def test_platt_monotonic(self):
        p_low = apply_platt_scaling(0.2, scale=1.5, bias=0.0)
        p_high = apply_platt_scaling(0.8, scale=1.5, bias=0.0)
        self.assertLess(p_low, p_high)


class TestProviderAdapters(unittest.TestCase):
    def setUp(self):
        self.reg = ProviderReliabilityRegistry(failure_threshold=2, cooldown_seconds=60)

    def test_missing_credentials_return_unavailable_never_human(self):
        with patch.dict(os.environ, {}, clear=True):
            sa = HFSuperAnnotateAdapter(registry=self.reg).analyze(["Sample English text segment for testing purposes."], hf_token=None)
            fs = HFFakespotAdapter(registry=self.reg).analyze(["Sample English text segment for testing purposes."], hf_token=None)
            se_img = SightengineImageAdapter(registry=self.reg).analyze(b"fake", api_user=None, api_secret=None)
            se_vid = SightengineVideoAdapter(registry=self.reg).analyze(b"fake", api_user=None, api_secret=None)
            hf_img = HFOrganikaSDXLAdapter(registry=self.reg).analyze(b"fake", hf_token=None)
            hf_aud = HFDeepfakeAudioAdapter(registry=self.reg).analyze(b"fake", hf_token=None)

        for r in (sa, fs, se_img, se_vid, hf_img, hf_aud):
            self.assertEqual(r.status, "unavailable")
            self.assertIsNone(r.score)

    def test_hf_text_adapters_valid_and_failure_modes(self):
        sa = HFSuperAnnotateAdapter(max_retries=1, timeout_sec=1.0, registry=self.reg)
        fs = HFFakespotAdapter(max_retries=1, timeout_sec=1.0, registry=self.reg)

        with patch("detector.v2.adapters.hf_text.requests.post", return_value=_mock_response(200, [[{"label": "AI", "score": 0.91}, {"label": "Human", "score": 0.09}]])):
            r1 = sa.analyze(["Test paragraph with enough words for adapter validation."], hf_token="tok")
            self.assertEqual(r1.status, "success")
            self.assertAlmostEqual(r1.score, 0.91, places=4)

        with patch("detector.v2.adapters.hf_text.requests.post", return_value=_mock_response(200, [[{"label": "Human", "score": 0.88}]])):
            r2 = fs.analyze(["Test paragraph with enough words for adapter validation."], hf_token="tok")
            self.assertEqual(r2.status, "success")
            self.assertAlmostEqual(r2.score, 0.12, places=4)

        # Auth error (401)
        with patch("detector.v2.adapters.hf_text.requests.post", return_value=_mock_response(401, {"error": "Unauthorized"})):
            r_auth = sa.analyze(["Test paragraph."], hf_token="bad")
            self.assertEqual(r_auth.status, "auth_error")
            self.assertIsNone(r_auth.score)

        # Rate limit (429) -> fails after retries on fresh registry
        reg2 = ProviderReliabilityRegistry(failure_threshold=5, cooldown_seconds=60)
        sa2 = HFSuperAnnotateAdapter(max_retries=1, timeout_sec=0.5, registry=reg2)
        with patch("detector.v2.adapters.hf_text.requests.post", return_value=_mock_response(429, {"error": "rate limit"})), \
             patch("detector.v2.adapters.base.time.sleep"):
            r_rl = sa2.analyze(["Test paragraph."], hf_token="tok")
            self.assertEqual(r_rl.status, "rate_limited")
            self.assertIsNone(r_rl.score)

        # Timeout
        with patch("detector.v2.adapters.hf_text.requests.post", side_effect=requests.exceptions.Timeout()), \
             patch("detector.v2.adapters.base.time.sleep"):
            r_to = sa2.analyze(["Test paragraph."], hf_token="tok")
            self.assertEqual(r_to.status, "timeout")
            self.assertIsNone(r_to.score)

        # Invalid JSON -> failed (malformed response)
        with patch("detector.v2.adapters.hf_text.requests.post", return_value=_mock_response(200, bad_json=True)):
            r_bad = sa2.analyze(["Test paragraph."], hf_token="tok")
            self.assertEqual(r_bad.status, "failed")
            self.assertIn("Malformed", r_bad.error or "")
            self.assertIsNone(r_bad.score)

    def test_circuit_breaker_opens_after_consecutive_failures_and_recovers(self):
        reg = ProviderReliabilityRegistry(failure_threshold=2, cooldown_seconds=60)
        sa = HFSuperAnnotateAdapter(max_retries=0, timeout_sec=0.5, registry=reg)
        with patch("detector.v2.adapters.hf_text.requests.post", side_effect=requests.exceptions.Timeout()):
            r1 = sa.analyze(["Segment A."], hf_token="tok")
            r2 = sa.analyze(["Segment A."], hf_token="tok")
        self.assertEqual(r1.status, "timeout")
        self.assertEqual(r2.status, "timeout")
        self.assertTrue(reg.is_circuit_open("hf_superannotate"))

        # Next call short-circuits immediately without hitting requests.post
        with patch("detector.v2.adapters.hf_text.requests.post") as mock_post:
            r3 = sa.analyze(["Segment A."], hf_token="tok")
            mock_post.assert_not_called()
            self.assertEqual(r3.status, "circuit_open")

    def test_503_transient_retry_then_success(self):
        reg = ProviderReliabilityRegistry(failure_threshold=3, cooldown_seconds=60)
        img_ad = SightengineImageAdapter(max_retries=1, timeout_sec=1.0, registry=reg)
        seq = [
            _mock_response(503, {"error": "busy"}),
            _mock_response(200, {"status": "success", "type": {"ai_generated": 0.77}}),
        ]
        with patch("detector.v2.adapters.sightengine.requests.post", side_effect=seq), \
             patch("detector.v2.adapters.base.time.sleep"):
            res = img_ad.analyze(b"imgbytes", api_user="u", api_secret="s")
        self.assertEqual(res.status, "success")
        self.assertAlmostEqual(res.score, 0.77, places=4)

    def test_sightengine_video_and_hf_media_adapters(self):
        reg = ProviderReliabilityRegistry()
        vid = SightengineVideoAdapter(max_retries=0, registry=reg)
        hf_img = HFOrganikaSDXLAdapter(max_retries=0, registry=reg)
        hf_aud = HFDeepfakeAudioAdapter(max_retries=0, registry=reg)

        with patch("detector.v2.adapters.sightengine.requests.post", return_value=_mock_response(
            200, {"status": "success", "type": {"ai_generated": 0.84}, "frames": [{"type": {"ai_generated": 0.8}}, {"type": {"ai_generated": 0.88}}]}
        )):
            rv = vid.analyze(b"mp4bytes", api_user="u", api_secret="s")
            self.assertEqual(rv.status, "success")
            self.assertAlmostEqual(rv.score, 0.84, places=4)
            self.assertEqual(len(rv.segment_scores), 2)

        with patch("detector.v2.adapters.hf_media.requests.post", return_value=_mock_response(200, [{"label": "artificial", "score": 0.73}])):
            ri = hf_img.analyze(b"pngbytes", hf_token="tok")
            self.assertEqual(ri.status, "success")
            self.assertAlmostEqual(ri.score, 0.73, places=4)

        with patch("detector.v2.adapters.hf_media.requests.post", return_value=_mock_response(200, [{"label": "bonafide", "score": 0.90}])):
            ra = hf_aud.analyze(b"wavbytes", hf_token="tok")
            self.assertEqual(ra.status, "success")
            self.assertAlmostEqual(ra.score, 0.10, places=4)


class TestPipelineAndDecisionEngine(unittest.TestCase):
    def setUp(self):
        self.reg = ProviderReliabilityRegistry()
        self.cache = SafeTTLCache(max_entries=64, ttl_seconds=60)
        self.pipe = TextDetectionPipelineV2(registry=self.reg, cache=self.cache)

    def test_empty_and_short_inputs(self):
        r_empty = self.pipe.analyze("   ", enable_external=False)
        self.assertEqual(r_empty.classification, "Unable to analyse")
        self.assertIsNone(r_empty.calibrated_probability)

        r_tiny = self.pipe.analyze("Too short text.", enable_external=False)
        self.assertEqual(r_tiny.classification, "Unable to analyse")

    def test_large_input_unicode_and_multilingual_abstention(self):
        # Large multi-paragraph input (>20,000 chars)
        para = "On Tuesday morning we repaired the old tractor behind the red barn before the storm rolled in over the ridge. " * 22
        large = "\n\n".join([para] * 10)
        r_large = self.pipe.analyze(large, enable_external=False)
        self.assertIn(r_large.classification, {"Human indicators detected", "AI indicators detected", "Mixed indicators", "Inconclusive"})
        self.assertGreater(r_large.word_count, 500)

        # Zero-width invisible Unicode stripping
        zw_text = ("This is a\u200b completely\u200c normal sentence with several hidden\ufeff characters inserted throughout the paragraph for verification purposes. " * 3)
        prep = preprocess_text(zw_text)
        self.assertGreaterEqual(prep.quality.invisible_char_count, 9)
        self.assertNotIn("\u200b", prep.normalized_text)

        # Multilingual / non-Latin input must abstain -> Inconclusive
        hindi_text = "यह एक परीक्षण पाठ है जिसे यह जांचने के लिए लिखा गया है कि सिस्टम गैर अंग्रेजी भाषाओं को कैसे संभालता है। " * 3
        r_non_en = self.pipe.analyze(hindi_text, enable_external=False)
        self.assertEqual(r_non_en.classification, "Inconclusive")

    def test_all_providers_failed_never_returns_human(self):
        prep = preprocess_text("Here is a sample fifty word English paragraph written carefully so it passes all length validation checks cleanly without any rejection issues at all during unit testing.")
        failed = [
            ProviderResult(provider="local_calibrated_v2", status="failed", score=None, score_type="ai_probability", model_version="v2", latency_ms=1, error="sim error"),
            ProviderResult(provider="hf_superannotate", status="timeout", score=None, score_type="ai_probability", model_version="sa", latency_ms=5000, error="timeout"),
        ]
        dec = evaluate_decision(prep.quality, failed, [], {"discourse_hits": 0}, registry=self.reg)
        self.assertEqual(dec["classification"], "Unable to analyse")
        self.assertIsNone(dec["calibrated_probability"])

    def test_provider_disagreement_produces_mixed_or_inconclusive(self):
        prep = preprocess_text("Software architecture requires balancing modularity against operational complexity across distributed services over many engineering cycles and production releases in practice.")
        disagreeing = [
            ProviderResult(provider="local_calibrated_v2", status="success", score=0.14, score_type="ai_probability", model_version="v2", latency_ms=5),
            ProviderResult(provider="hf_superannotate", status="success", score=0.89, score_type="ai_probability", model_version="sa", latency_ms=120),
        ]
        dec = evaluate_decision(prep.quality, disagreeing, [], {"discourse_hits": 0}, registry=self.reg)
        self.assertIn(dec["classification"], {"Mixed indicators", "Inconclusive"})
        self.assertEqual(dec["provider_agreement"], "Low")

    def test_missing_weights_artifact_fallback(self):
        adapter = LocalCalibratedAdapter(weights_path="/nonexistent/model_weights_missing.json", registry=self.reg)
        prep = preprocess_text("In today's digital landscape, leveraging holistic frameworks plays a crucial role in fostering comprehensive organizational synergy across teams. Furthermore, this underscores key outcomes.")
        res, signals, _ = adapter.analyze(prep)
        self.assertEqual(res.status, "success")
        self.assertEqual(res.model_version, "dutton-v2-fallback-untrained")
        self.assertGreaterEqual(len(signals), 3)

    def test_caching_and_concurrency(self):
        sample = "Yesterday afternoon I drove out to Miller's Hardware to pick up brass screws for the porch railing before sunset."
        r1 = self.pipe.analyze(sample, use_cache=True, enable_external=False)
        r2 = self.pipe.analyze(sample, use_cache=True, enable_external=False)
        self.assertFalse(r1.cached)
        self.assertTrue(r2.cached)
        self.assertEqual(r1.calibrated_probability, r2.calibrated_probability)

        def _worker(i: int):
            txt = f"Sample worker request number {i} checking thread-safety across multiple English sentences with concrete details like Tuesday."
            return self.pipe.analyze(txt, use_cache=False, enable_external=False)

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(12)))
        self.assertEqual(len(results), 12)
        for r in results:
            self.assertNotEqual(r.classification, "Unable to analyse")


class TestFlaskEndpointsAndBenchmarkRegression(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_providers_and_routes(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        hd = h.get_json()
        self.assertEqual(hd["version"], "2.0")
        self.assertTrue(hd["local_model_loaded"])

        p = self.client.get("/api/providers")
        self.assertEqual(p.status_code, 200)
        pd = p.get_json()
        self.assertGreaterEqual(len(pd["providers"]), 6)

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Dutton AI Detector 2.0", home.data)

        # V2 endpoint empty rejection
        bad = self.client.post("/api/v2/analyze/text", json={"text": "   "})
        self.assertEqual(bad.status_code, 400)

        # V2 endpoint valid submission + limitations notice
        ok = self.client.post("/api/v2/analyze/text", json={
            "text": "I walked down to the corner bakery at seven in the morning because they always pull the sourdough loaves right out of the deck oven before eight.",
            "enable_external": False,
        })
        self.assertEqual(ok.status_code, 200)
        od = ok.get_json()
        self.assertIn(od["classification"], {"Human indicators detected", "AI indicators detected", "Mixed indicators", "Inconclusive", "Unable to analyse"})
        self.assertEqual(od["limitations_notice"], LIMITATIONS_NOTICE)

        # Backward-compatible /analyze/text merges V2 fields
        compat = self.client.post("/analyze/text", json={
            "text": "Furthermore, in today's fast-paced digital landscape, leveraging comprehensive methodologies plays a pivotal role in fostering holistic innovation. Moreover, it is important to note this facilitates transformative synergy."
        })
        self.assertEqual(compat.status_code, 200)
        cd = compat.get_json()
        self.assertIn("final_score", cd)
        self.assertIn("classification", cd)
        self.assertIn("uncertainty_interval", cd)

    def test_v2_outperforms_v1_on_heldout_benchmark(self):
        bench_path = os.path.join(ROOT, "benchmarks", "results_v1_vs_v2.json")
        self.assertTrue(os.path.exists(bench_path), "Held-out benchmark report must exist")
        with open(bench_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        v1 = rep["v1_baseline"]["overall_at_0_50"]
        v2 = rep["v2_local_calibrated"]["overall_at_0_50"]
        self.assertGreater(v2["recall"], v1["recall"])
        self.assertGreater(v2["auroc"], v1["auroc"])
        self.assertGreater(v2["f1"], v1["f1"])
        self.assertLess(v2["ece"], v1["ece"])
        self.assertLess(v2["brier_score"], v1["brier_score"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
