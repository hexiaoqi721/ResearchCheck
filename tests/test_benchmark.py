import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from researchcheck.benchmark import (DEFAULT_EVALS, aggregate, check_citation_integrity,
                                     check_literal_locations, load_cases, materialize,
                                     score_case)


class BenchmarkTests(unittest.TestCase):
    def test_fixed_split_hashes_and_distinct_field_targets(self):
        # Inspect protocol integrity without executing the independent test set.
        dev, manifest = load_cases("dev")
        test = json.loads((DEFAULT_EVALS / "test" / "cases.json").read_text())["cases"]
        self.assertGreaterEqual(len(dev), 4)
        self.assertGreaterEqual(len(test), 4)
        self.assertFalse({case["id"] for case in dev} & {case["id"] for case in test})
        self.assertFalse({case["input"]["check"]["key"] for case in dev}
                         & {case["input"]["check"]["key"] for case in test})
        self.assertEqual(manifest["freeze_policy"], "freeze before any split execution; never tune on test")

    def test_modified_fixture_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "evals"
            shutil.copytree(str(DEFAULT_EVALS), str(root))
            path = root / "dev" / "cases.json"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "fixture hash mismatch"):
                load_cases("dev", root)

    def test_runtime_materialization_cannot_access_or_leak_gold(self):
        cases, _ = load_cases("dev")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Pass only the input object. Independent expected statuses and
            # values are intentionally absent from the materializer interface.
            spec = json.loads(materialize(cases[1]["input"], root).read_text())
            self.assertEqual(spec["provider"], "offline")
            self.assertEqual(spec["budget"]["max_api_calls"], 0)
            for path in root.rglob("*"):
                if path.is_file():
                    self.assertNotIn('"gold"', path.read_text())
                    self.assertNotIn('"status": "different"', path.read_text())

    def test_unknown_and_conflict_are_excluded_from_binary_denominators(self):
        results = []
        for expected in ("consistent", "different", "missing", "uncertain"):
            gold = {"status": expected, "paper_values": ["6"], "code_values": ["6"],
                    "evaluation_completed": True}
            observed = {"status": expected, "paper_values": ["6"], "code_values": ["6"]}
            results.append({"origin": "synthetic_normal" if expected == "consistent" else "synthetic_unknown",
                            "gold": gold, "scores": score_case(gold, observed,
                            {"evaluation_completed": True}, "completed"),
                            "location_checks": [True], "citation_checks": [True],
                            "usage": {"api_calls": 0}})
        metrics = aggregate(results)
        self.assertEqual(metrics["difference_accuracy_known_gold_only"]["denominator"], 2)
        self.assertEqual(metrics["normal_false_positive_rate"]["denominator"], 1)
        self.assertEqual(metrics["unknown_or_conflict_gold_count"], 2)
        self.assertIsNone(metrics["semantic_evidence_support"])
        self.assertIsNone(metrics["effective_repair_rate"])

    def test_normal_false_positive_denominator_excludes_injected_faults(self):
        row = {"origin": "injected_fault", "gold": {"status": "consistent"},
               "scores": score_case({"status": "consistent", "paper_values": ["1"], "code_values": ["1"],
                                      "evaluation_completed": False},
                                     {"status": "different", "paper_values": ["1"], "code_values": ["2"]}, {}, "needs_attention"),
               "location_checks": [], "citation_checks": [], "usage": {"api_calls": 0}}
        self.assertEqual(aggregate([row])["normal_false_positive_rate"]["denominator"], 0)

    def test_abstention_is_not_a_correct_difference_prediction(self):
        gold = {"status": "different", "paper_values": ["8"], "code_values": ["7"],
                "evaluation_completed": True}
        observed = {"status": "missing", "paper_values": ["8"], "code_values": []}
        score = score_case(gold, observed, {"evaluation_completed": True}, "completed")
        self.assertFalse(score["difference_correct"])
        self.assertFalse(score["comparable_prediction"])
        self.assertFalse(score["code_condition_exact"])

    def test_dangling_and_missing_citations_fail_integrity(self):
        audit = {"evidence": [{"id": "e1"}],
                 "checks": [{"paper_evidence": ["missing"], "code_evidence": ["e1"]}],
                 "findings": [{"evidence_ids": []}]}
        self.assertEqual(check_citation_integrity(audit), [False, True, False])

    def test_location_checks_detect_wrong_lines_and_stale_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paper = root / "paper.md"
            paper.write_text("Header\nwindow: 6\n")
            evidence = {"id": "e1", "path": str(paper), "source_type": "paper",
                        "version": hashlib.sha256(paper.read_bytes()).hexdigest(),
                        "text": "window: 6", "locator": {"line_start": 2, "line_end": 2,
                        "coordinate_system": "source_lines"}}
            wrong = copy.deepcopy(evidence)
            wrong["locator"]["line_start"] = 1
            self.assertEqual(check_literal_locations([evidence, wrong], paper, root / "repo"), [True, False])
            paper.write_text("Header\nwindow: 7\n")
            self.assertEqual(check_literal_locations([evidence], paper, root / "repo"), [False])


if __name__ == "__main__":
    unittest.main()
