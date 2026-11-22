import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.models import load_spec
from researchcheck.provider import extract_candidates, validate_claims
from researchcheck.store import Store


class ProviderTests(unittest.TestCase):
    def test_fake_response_citations_are_validated_not_model_quality(self):
        evidence = [{"id": "p1", "source_type": "paper", "text": "top_k: 2"}]
        valid = {"key": "top_k", "source": "paper", "evidence_id": "p1", "quote": "top_k: 2", "value": "2"}
        bad = [dict(valid, quote="top_k: 4"), dict(valid, source="code"),
               dict(valid, value=""), dict(valid, evidence_id="fake"), dict(valid, key="not_requested"),
               dict(valid, evidence_id=[]), dict(valid, key=[])]
        output = validate_claims({"claims": [valid] + bad}, evidence, [{"key": "top_k"}])
        self.assertEqual(output["claims"], [valid])
        self.assertEqual(output["rejected_count"], 7)

    def test_failed_api_dispatch_is_counted_and_never_auto_retried(self):
        path = Path(__file__).resolve().parents[1] / "examples/toy_memory/task.json"
        spec = load_spec(path)
        spec["provider"] = "api"
        spec["budget"].update(max_api_calls=1, max_api_cost_usd=0.1)
        spec["api"] = {"model": "test-transport-only", "max_output_tokens": 20,
                       "input_price_per_million": 1, "output_price_per_million": 1}
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp).resolve())
            tid = store.create(spec)["id"]
            with patch.dict("os.environ", {"RESEARCHCHECK_API_KEY": "fake-test-key"}), patch(
                    "urllib.request.OpenerDirector.open", side_effect=TimeoutError("mock timeout")) as transport:
                with self.assertRaisesRegex(ValueError, "未自动重试"):
                    extract_candidates(spec, [], store, tid)
                with self.assertRaisesRegex(ValueError, "预算"):
                    extract_candidates(spec, [], store, tid)
                self.assertEqual(transport.call_count, 1)
            self.assertNotIn("fake-test-key", str(store.events(tid)))
            store.close()

    def test_preflight_zero_cost_blocks_before_network(self):
        path = Path(__file__).resolve().parents[1] / "examples/toy_memory/task.json"
        spec = load_spec(path)
        spec["api"] = {"model": "transport-test", "input_price_per_million": 1, "output_price_per_million": 1}
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp).resolve())
            tid = store.create(spec)["id"]
            with patch.dict("os.environ", {"RESEARCHCHECK_API_KEY": "fake"}), patch("urllib.request.OpenerDirector.open") as op:
                with self.assertRaisesRegex(ValueError, "预算"):
                    extract_candidates(spec, [], store, tid)
                op.assert_not_called()
            store.close()
