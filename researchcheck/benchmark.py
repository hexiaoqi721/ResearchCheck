"""Fixed synthetic engineering checks; never a model-quality benchmark.

The manifest pins independent development/test inputs before running a split.
Only ``input`` is materialized as runtime data. Gold labels remain in this
scorer, and are never passed to the workflow, a model, or retrieved documents.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from . import __version__
from .models import load_spec, now
from .store import Store
from .workflow import run_task


BENCHMARK_VERSION = "synthetic-engineering-v1"
DEFAULT_EVALS = Path(__file__).resolve().parents[1] / "evals"
KNOWN_STATUSES = {"consistent", "different"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cases(split, evals_root=DEFAULT_EVALS):
    """Validate both locked files before returning only the requested split."""
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    root = Path(evals_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("benchmark_version") != BENCHMARK_VERSION:
        raise ValueError("unsupported benchmark manifest version")
    for name in ("dev", "test"):
        relative = name + "/cases.json"
        if _sha(root / relative) != manifest["files"][relative]["sha256"]:
            raise ValueError("fixture hash mismatch: " + relative)
    payload = json.loads((root / split / "cases.json").read_text(encoding="utf-8"))
    cases = payload["cases"]
    if payload.get("split") != split or len(cases) < 4:
        raise ValueError("invalid fixed split")
    ids = set()
    for case in cases:
        case_id = case.get("id", "")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", case_id) or case_id in ids:
            raise ValueError("invalid or duplicate case id")
        ids.add(case_id)
        if case.get("origin") not in ("synthetic_normal", "injected_fault", "synthetic_unknown"):
            raise ValueError("case origin must be explicit")
        if not isinstance(case.get("input"), dict) or not isinstance(case.get("gold"), dict):
            raise ValueError("input and independent scorer gold are required")
    return cases, manifest


def materialize(case_input, root):
    """Build a tiny local document/repository using inputs alone, never gold."""
    root = Path(root)
    repo = root / "repo"
    repo.mkdir(parents=True)
    (root / "paper.md").write_text(case_input["paper_text"], encoding="utf-8")
    # The same deterministic retrieval scenario is used to check execution,
    # not to claim a new retrieval method or compare Agent architectures.
    _write(repo / "corpus.json", [
        {"id": "a", "text": "archival memory project preference amber"},
        {"id": "b", "text": "archival memory project preference bronze"},
        {"id": "c", "text": "evaluation citation provenance"},
    ])
    _write(repo / "queries.json", [
        {"id": "q1", "query": "archival memory preference", "relevant_ids": ["a", "b"]},
        {"id": "q2", "query": "citation provenance", "relevant_ids": ["c"]},
    ])
    config = {"corpus": "corpus.json", "dataset": "queries.json", "top_k": 2,
              "max_samples": 2}
    config.update(case_input["repo_config"])
    _write(repo / "config.json", config)
    spec = {
        "question": case_input["question"], "paper": "paper.md", "repo": "repo",
        "mode": "full", "provider": "offline", "checks": [case_input["check"]],
        "budget": {"max_search_rounds": 2, "top_k": 3, "max_context_chars": 12000,
                   "timeout_seconds": 10, "max_api_calls": 0, "max_api_cost_usd": 0},
        "verification": {"backend": "builtin", "config": "config.json"},
    }
    _write(root / "task.json", spec)
    return root / "task.json"


def check_literal_locations(evidence, paper_path, repo_path):
    """Check line slices and content hashes; this does not score relevance."""
    result = []
    repo = Path(repo_path).resolve()
    paper = Path(paper_path).resolve()
    for item in evidence:
        correct = False
        try:
            locator = item["locator"]
            path = paper if item["source_type"] == "paper" else (repo / item["path"]).resolve()
            if item["source_type"] == "paper" and Path(item["path"]).resolve() != paper:
                raise ValueError("unexpected paper identity")
            if item["source_type"] != "paper" and repo not in path.parents:
                raise ValueError("evidence escapes source repository")
            raw = path.read_bytes()
            lines = raw.decode("utf-8-sig").splitlines()
            start, end = locator["line_start"], locator["line_end"]
            correct = (locator.get("coordinate_system") == "source_lines"
                       and type(start) is int and type(end) is int
                       and 1 <= start <= end <= len(lines)
                       and "\n".join(lines[start - 1:end]) == item["text"]
                       and hashlib.sha256(raw).hexdigest() == item["version"])
        except (KeyError, ValueError, OSError, TypeError):
            pass
        result.append(bool(correct))
    return result


def check_citation_integrity(audit):
    """Resolve references only; existence is explicitly not semantic support."""
    known = {item["id"] for item in audit.get("evidence", [])}
    results = []
    for check in audit.get("checks", []):
        results.extend(ref in known for side in ("paper_evidence", "code_evidence")
                       for ref in check.get(side, []))
    for finding in audit.get("findings", []):
        refs = finding.get("evidence_ids", [])
        # A factual finding without even a reference fails the integrity check.
        results.extend([ref in known for ref in refs] if refs else [False])
    return results


def score_case(gold, observed, run, task_status):
    """Independent exact scorer; unknown/conflict gold never becomes negative."""
    status = observed.get("status")
    expected = gold["status"]
    return {
        "paper_condition_exact": (sorted(observed.get("paper_values", [])) == sorted(gold["paper_values"]))
        if gold["paper_values"] else None,
        "code_condition_exact": (sorted(observed.get("code_values", [])) == sorted(gold["code_values"]))
        if gold["code_values"] else None,
        "status_exact": status == expected,
        "difference_correct": status == expected if expected in KNOWN_STATUSES else None,
        "comparable_prediction": status in KNOWN_STATUSES if expected in KNOWN_STATUSES else None,
        "normal_false_positive": status == "different" if expected == "consistent" else None,
        "expected_execution_behavior": run.get("evaluation_completed", False) == gold["evaluation_completed"],
        "workflow_completed": task_status == "completed",
    }


def _fraction(values):
    values = [value for value in values if value is not None]
    return {"value": sum(bool(x) for x in values) / len(values) if values else None,
            "numerator": sum(bool(x) for x in values), "denominator": len(values)}


def aggregate(results):
    names = {
        "paper_condition_exact_accuracy": "paper_condition_exact",
        "code_condition_exact_accuracy": "code_condition_exact",
        "check_status_accuracy": "status_exact",
        "difference_accuracy_known_gold_only": "difference_correct",
        "known_comparison_coverage": "comparable_prediction",
        "normal_false_positive_rate": "normal_false_positive",
        "execution_expected_behavior_accuracy": "expected_execution_behavior",
        "workflow_completion_rate": "workflow_completed",
    }
    metrics = {name: _fraction([row["scores"][key] for row in results]) for name, key in names.items()}
    metrics["normal_false_positive_rate"] = _fraction([
        row["scores"]["normal_false_positive"] for row in results
        if row.get("origin") == "synthetic_normal"])
    metrics["source_location_literal_consistency"] = _fraction(
        [value for row in results for value in row["location_checks"]])
    metrics["citation_integrity"] = _fraction(
        [value for row in results for value in row["citation_checks"]])
    metrics["known_comparison_gold_count"] = sum(row["gold"]["status"] in KNOWN_STATUSES for row in results)
    metrics["unknown_or_conflict_gold_count"] = sum(row["gold"]["status"] not in KNOWN_STATUSES for row in results)
    metrics["actual_api_calls"] = sum(row["usage"]["api_calls"] for row in results)
    metrics["actual_input_tokens"] = 0
    metrics["actual_output_tokens"] = 0
    metrics["actual_api_cost_usd"] = 0.0
    metrics["effective_repair_rate"] = None
    metrics["repairs_attempted"] = 0
    metrics["semantic_evidence_support"] = None
    return metrics


def evaluate_case(case, case_dir):
    started = time.monotonic()
    spec_path = materialize(case["input"], Path(case_dir) / "input")
    spec = load_spec(spec_path)
    store = Store(Path(case_dir) / "state")
    error = None
    try:
        task_id = store.create(spec)["id"]
        try:
            run_task(store, task_id)
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
        audit = store.stage(task_id, "audit") or {"checks": [], "evidence": [], "findings": []}
        run = store.stage(task_id, "verify") or {}
        observed = audit["checks"][0] if audit["checks"] else {}
        status = store.get(task_id)["status"]
        dispatches = sum(event["kind"] == "api_dispatch" for event in store.events(task_id))
        return {
            "id": case["id"], "origin": case["origin"], "fault_type": case.get("fault_type"),
            "gold": case["gold"], "observed_check": observed, "task_status": status,
            "error": error, "task_id": task_id,
            "report": str(store.task_dir(task_id) / "report.md"),
            "scores": score_case(case["gold"], observed, run, status),
            "location_checks": check_literal_locations(audit["evidence"], spec["paper"], spec["repo"]),
            "citation_checks": check_citation_integrity(audit),
            "run": run, "usage": {"api_calls": dispatches, "input_tokens": 0,
                                   "output_tokens": 0, "actual_api_cost_usd": 0.0},
            "duration_seconds": round(time.monotonic() - started, 6),
        }
    finally:
        store.close()


def run_benchmark(split, output, evals_root=DEFAULT_EVALS):
    cases, manifest = load_cases(split, evals_root)
    output = Path(output).expanduser().resolve()
    artifacts = output.with_name(output.stem + "-artifacts")
    if output.exists() or artifacts.exists():
        raise ValueError("output or artifacts already exists; choose a new output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir()
    started = time.monotonic()
    started_at = now()
    # Persist the frozen protocol before executing any case.
    _write(artifacts / "fixture-manifest.json", manifest)
    results = [evaluate_case(case, artifacts / case["id"]) for case in cases]
    source_files = ["benchmark.py", "models.py", "workflow.py", "analysis.py",
                    "evidence.py", "execution.py", "provider.py", "report.py", "store.py"]
    result = {
        "benchmark_version": BENCHMARK_VERSION, "project_version": __version__,
        "split": split, "started_at": started_at, "ended_at": now(),
        "duration_seconds": round(time.monotonic() - started, 6),
        "evaluation_scope": "synthetic engineering checks; real deterministic workflow and trusted builtin execution",
        "is_model_quality_evaluation": False, "is_paper_reproduction": False,
        "model_baselines_compared": [], "natural_case_count": 0,
        "fixture_sha256": manifest["files"][split + "/cases.json"]["sha256"],
        "fixture_manifest_sha256": _sha(Path(evals_root) / "manifest.json"),
        "source_sha256": {name: _sha(Path(__file__).parent / name) for name in source_files},
        "case_count": len(cases), "origins": dict(Counter(case["origin"] for case in cases)),
        "fault_types": dict(Counter(case["fault_type"] for case in cases if case.get("fault_type"))),
        "metrics": aggregate(results),
        "metrics_by_origin": {origin: aggregate([r for r in results if r["origin"] == origin])
                              for origin in sorted({r["origin"] for r in results})},
        "cases": results,
        "limitations": [
            "Synthetic fixed fixtures exercise explicit key:value extraction, not paraphrase or research-method understanding.",
            "Unknown/conflict labels are excluded from binary difference and normal-false-positive denominators; coverage is reported.",
            "Location consistency checks literal source lines and hashes, not whether evidence is relevant to a scientific claim.",
            "Citation integrity only checks reference resolution; semantic evidence support remains unmeasured.",
            "Builtin baseline/candidate are lexical top-k execution arms, not baseline RAG or ordinary Agent systems.",
            "No model APIs, embeddings, model-quality evaluation, optimization gain, natural faults, or automatic repairs measured.",
            "A needs_attention task can be correct expected behavior for an injected invalid data path.",
        ],
    }
    _write(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchCheck 固定合成工程评测（非模型效果）")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(args.split, args.output)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print("Benchmark: " + str(exc), file=sys.stderr)
        return 1
    print(json.dumps({"output": str(args.output.resolve()), "split": args.split,
                      "case_count": result["case_count"], "metrics": result["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
