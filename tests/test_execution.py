import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from researchcheck.execution import (
    _bounded_process,
    _docker_command,
    _safe_env,
    recompute_metrics,
    run_builtin,
    run_docker,
)


class MetricTests(unittest.TestCase):
    def test_exact_match_is_recomputed_with_unicode_normalization(self):
        rows = [{"id": "q1", "prediction": " Ａ  B\n", "target": "a b", "accuracy": 0},
                {"id": "q2", "prediction": "wrong", "target": "right", "accuracy": 1}]
        metrics = recompute_metrics(rows)
        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_retrieval_macro_recall(self):
        metrics = recompute_metrics([
            {"id": "q1", "retrieved_ids": ["a", "b"], "relevant_ids": ["b", "c"]},
            {"id": "q2", "retrieved_ids": [], "relevant_ids": ["a"]},
        ])
        self.assertEqual(metrics["recall_at_k"], 0.25)
        self.assertEqual(metrics["observed_k_max"], 2)

    def test_bad_predictions_never_turn_into_a_score(self):
        invalid = [[], [{"id": "x", "prediction": "yes"}],
                   [{"id": "x", "prediction": "", "target": " "}],
                   [{"id": "x", "prediction": "yes", "target": "yes"}] * 2,
                   [{"id": "x", "retrieved_ids": ["a", "a"], "relevant_ids": ["a"]}],
                   [{"id": "x", "retrieved_ids": ["a"], "relevant_ids": []}],
                   [{"id": "x", "prediction": "yes", "target": "yes"},
                    {"id": "y", "retrieved_ids": [], "relevant_ids": ["a"]}]]
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                recompute_metrics(rows)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.output = self.root / "outputs"
        self.corpus = [{"id": "a", "text": "memory retrieval vector"},
                       {"id": "b", "text": "memory graph relation"},
                       {"id": "c", "text": "evaluation accuracy score"}]
        self.dataset = [{"id": "q1", "query": "memory", "relevant_ids": ["b"]},
                        {"id": "q2", "query": "accuracy", "relevant_ids": ["c"]}]
        (self.repo / "corpus.json").write_text(json.dumps(self.corpus))
        (self.repo / "dataset.json").write_text(json.dumps(self.dataset))
        self.config = {"corpus": "corpus.json", "dataset": "dataset.json", "top_k": 2}

    def tearDown(self):
        self.temporary.cleanup()

    def test_real_bounded_subprocess_artifacts_and_metrics(self):
        with patch.dict(os.environ, {"RESEARCHCHECK_SECRET_TEST": "do-not-forward"}):
            record = run_builtin(self.repo, self.config, self.output)
        self.assertEqual(record["status"], "succeeded", record)
        self.assertTrue(record["command_succeeded"])
        self.assertTrue(record["evaluation_completed"])
        self.assertFalse(record["paper_reproduced"])
        self.assertEqual(record["metrics"]["baseline"]["recall_at_k"], 0.5)
        self.assertEqual(record["metrics"]["candidate"]["recall_at_k"], 1)
        self.assertEqual(record["usage"]["api_calls"], 0)
        self.assertTrue(all(Path(item["path"]).is_file() for item in record["artifacts"]))
        raw = json.dumps(record)
        self.assertNotIn("do-not-forward", raw)
        self.assertNotIn("RESEARCHCHECK_SECRET_TEST", _safe_env(self.root))
        prediction = next(a for a in record["artifacts"] if a["path"].endswith("predictions.json"))
        outputs = json.loads(Path(prediction["path"]).read_text())
        self.assertEqual(recompute_metrics(outputs["candidate"])["recall_at_k"], 1)

    def test_no_repository_code_is_executed(self):
        marker = self.root / "must-not-exist"
        (self.repo / "sitecustomize.py").write_text("open(%r, 'w').write('unsafe')" % str(marker))
        (self.repo / "main.py").write_text("raise Exception('must never run')")
        record = run_builtin(self.repo, self.config, self.output)
        self.assertTrue(record["evaluation_completed"], record)
        self.assertFalse(marker.exists())

    def test_input_path_and_symlink_rejected(self):
        for path in ("../dataset.json", str((self.repo / "dataset.json").absolute()), "missing.json"):
            with self.subTest(path=path):
                config = dict(self.config, dataset=path)
                record = run_builtin(self.repo, config, self.output)
                self.assertFalse(record["command_succeeded"])
                self.assertFalse(record["evaluation_completed"])
        (self.repo / "linked.json").symlink_to(self.repo / "dataset.json")
        record = run_builtin(self.repo, dict(self.config, dataset="linked.json"), self.output)
        self.assertIn("symlink", record["failure"])

    def test_invalid_budget_and_bad_ground_truth(self):
        record = run_builtin(self.repo, self.config, self.output, timeout_seconds=0)
        self.assertIn("timeout_seconds", record["failure"])
        self.dataset[0]["relevant_ids"] = ["not-in-corpus"]
        (self.repo / "dataset.json").write_text(json.dumps(self.dataset))
        record = run_builtin(self.repo, self.config, self.output)
        self.assertIn("unknown corpus", record["failure"])
        self.assertFalse(record["evaluation_completed"])

    def test_successful_command_missing_output_is_incomplete(self):
        with patch("researchcheck.execution._bounded_process", return_value={"exit_code": 0, "failure": None}):
            record = run_builtin(self.repo, self.config, self.output)
        self.assertTrue(record["command_succeeded"])
        self.assertFalse(record["evaluation_completed"])
        self.assertEqual(record["status"], "failed")

    def test_forged_summary_is_overwritten_from_predictions(self):
        def fake_process(command, cwd, env, log, timeout):
            predictions = {
                "baseline": [{"id": row["id"], "retrieved_ids": [], "relevant_ids": row["relevant_ids"]}
                             for row in self.dataset],
                "candidate": [{"id": row["id"], "retrieved_ids": row["relevant_ids"], "relevant_ids": row["relevant_ids"]}
                              for row in self.dataset],
            }
            (cwd / "predictions.json").write_text(json.dumps(predictions))
            (cwd / "metrics.json").write_text(json.dumps({"candidate": {"recall_at_k": 99}}))
            return {"exit_code": 0, "failure": None}

        with patch("researchcheck.execution._bounded_process", side_effect=fake_process):
            record = run_builtin(self.repo, self.config, self.output)
        self.assertTrue(record["evaluation_completed"], record)
        self.assertEqual(record["metrics"]["candidate"]["recall_at_k"], 1)
        artifact = next(a for a in record["artifacts"] if a["path"].endswith("metrics.json"))
        self.assertEqual(json.loads(Path(artifact["path"]).read_text())["candidate"]["recall_at_k"], 1)

    def test_changed_ground_truth_in_output_is_rejected(self):
        def fake_process(command, cwd, env, log, timeout):
            rows = [{"id": row["id"], "retrieved_ids": ["a"], "relevant_ids": ["a"]}
                    for row in self.dataset]
            (cwd / "predictions.json").write_text(json.dumps({"baseline": rows, "candidate": rows}))
            return {"exit_code": 0, "failure": None}

        with patch("researchcheck.execution._bounded_process", side_effect=fake_process):
            record = run_builtin(self.repo, self.config, self.output)
        self.assertTrue(record["command_succeeded"])
        self.assertFalse(record["evaluation_completed"])
        self.assertIn("ground truth", record["failure"])

    def test_repeated_runs_do_not_reuse_stale_outputs(self):
        first = run_builtin(self.repo, self.config, self.output)
        with patch("researchcheck.execution._bounded_process", return_value={"exit_code": 0, "failure": None}):
            second = run_builtin(self.repo, self.config, self.output)
        self.assertNotEqual(first["working_directory"], second["working_directory"])
        self.assertTrue(first["evaluation_completed"])
        self.assertFalse(second["evaluation_completed"])

    def test_selected_prefix_is_explicit(self):
        record = run_builtin(self.repo, dict(self.config, max_samples=1), self.output)
        self.assertEqual(record["sample_count"], 1)
        self.assertEqual(record["metrics"]["candidate"]["sample_count"], 1)
        self.assertIn("first", record["subset_policy"])

    def test_real_timeout_kills_process(self):
        result = _bounded_process([sys.executable, "-I", "-c", "import time; time.sleep(10)"],
                                  self.root, _safe_env(self.root), self.root / "timeout.log", 0.1)
        self.assertIn("wall-time", result["failure"])
        self.assertNotEqual(result["exit_code"], 0)

    def test_log_budget_is_enforced(self):
        result = _bounded_process([sys.executable, "-I", "-c", "import sys; sys.stdout.write('x' * 2000000)"],
                                  self.root, _safe_env(self.root), self.root / "large.log", 10)
        self.assertIn("log-size", result["failure"])
        self.assertEqual((self.root / "large.log").stat().st_size, 1024 * 1024)

    def test_docker_command_has_isolation_and_no_secret_env(self):
        command = _docker_command("test", self.root / "snapshot", self.root / "out", "python:3.11-slim",
                                  ["python", "check.py"], 20, 512, 1)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--read-only", command)
        self.assertIn("no-new-privileges", command)
        self.assertIn("--pull=never", command)
        self.assertIn("65534:65534", command)
        self.assertNotIn(str(Path.home()), " ".join(command))
        self.assertEqual(command[-2:], ["python", "check.py"])
        with self.assertRaises(ValueError):
            _docker_command("test", self.root, self.root, "--privileged", ["sh"], 20, 512, 1)

    def test_missing_docker_is_blocked_without_host_fallback(self):
        with patch("researchcheck.execution.shutil.which", return_value=None), patch("researchcheck.execution._bounded_process") as process:
            record = run_docker(self.repo, ["python", "check.py"], "python:3.11-slim", self.output)
        self.assertEqual(record["status"], "blocked")
        self.assertFalse(record["command_succeeded"])
        self.assertFalse(record["evaluation_completed"])
        process.assert_not_called()

    def test_docker_stays_disabled_even_when_installed(self):
        with patch("researchcheck.execution.shutil.which", return_value="/usr/bin/docker"), patch("researchcheck.execution._bounded_process") as process:
            record = run_docker(self.repo, ["python", "check.py"], "python:3.11-slim", self.output)
        self.assertEqual(record["status"], "blocked")
        self.assertEqual(record["command"], [])
        self.assertIn("quota", record["failure"])
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
