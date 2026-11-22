"""Bounded offline checks and an optional Docker runner.

The built-in runner executes this module, never the inspected repository.  Its
lexical retrieval comparison is an engineering smoke evaluation, not an LLM or
paper reproduction result.  External code has no host execution fallback.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List


MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_LOG_BYTES = 1024 * 1024
MAX_CORPUS = 5000
MAX_SAMPLES = 256
MAX_SNAPSHOT_BYTES = 32 * 1024 * 1024
EVALUATOR_VERSION = "lexical-recall-v1"


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _ids(value: Any, name: str, nonempty: bool = False) -> List[str]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(name + " must be a list" + (" with at least one ID" if nonempty else ""))
    if any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(name + " must contain nonempty string IDs")
    if len(set(value)) != len(value):
        raise ValueError(name + " contains duplicate IDs")
    return value


def recompute_metrics(predictions: List[dict]) -> dict:
    """Compute metrics from sample outputs; ignore any supplied aggregate score.

    Each row has a unique nonempty string ``id``. Exact-match rows contain
    ``prediction`` and ``target`` strings. Retrieval rows contain ordered unique
    ``retrieved_ids`` and nonempty ``relevant_ids`` lists. A batch cannot mix
    schemas. Recall is macro-averaged over the examples actually evaluated.
    """
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("predictions must be a nonempty list")
    if len(predictions) > MAX_SAMPLES:
        raise ValueError("prediction sample limit exceeded")
    seen = set()
    schema = None
    scores = []
    ks = []
    for row in predictions:
        if not isinstance(row, dict):
            raise ValueError("each prediction must be an object")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise ValueError("prediction IDs must be unique nonempty strings")
        seen.add(item_id)
        retrieval = "retrieved_ids" in row or "relevant_ids" in row
        current = "recall_at_k" if retrieval else "exact_match"
        if schema is not None and schema != current:
            raise ValueError("mixed metric schemas")
        schema = current
        if retrieval:
            found = _ids(row.get("retrieved_ids"), "retrieved_ids")
            relevant = _ids(row.get("relevant_ids"), "relevant_ids", nonempty=True)
            scores.append(len(set(found) & set(relevant)) / len(relevant))
            ks.append(len(found))
        else:
            if any(not isinstance(row.get(key), str) for key in ("prediction", "target")):
                raise ValueError("prediction and target must be strings")
            if not _normalize(row["target"]):
                raise ValueError("target must not be blank")
            scores.append(float(_normalize(row["prediction"]) == _normalize(row["target"])))
    score = sum(scores) / len(scores)
    result = {"metric": schema, "sample_count": len(scores), "evaluator_version": EVALUATOR_VERSION}
    if schema == "exact_match":
        result["accuracy"] = score
        result["exact_match"] = score
    else:
        result["recall_at_k"] = score
        result["observed_k_min"] = min(ks)
        result["observed_k_max"] = max(ks)
    return result


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError("%s must be an integer in [%s, %s]" % (name, minimum, maximum))
    return value


def _safe_file(root: Path, relative: str) -> Path:
    root = Path(root).resolve(strict=True)
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("input path must be a nonempty relative POSIX path")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("input path escapes repository")
    candidate = root
    for part in rel.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError("symlink input rejected")
    if not candidate.is_file() or candidate.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("input is missing, not a regular file, or exceeds 4 MiB")
    if root not in candidate.resolve().parents:
        raise ValueError("input path escapes repository")
    return candidate


def _json_bytes(path: Path, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("JSON input size exceeded")
    return raw


def _load_json(path: Path, max_bytes: int = MAX_FILE_BYTES) -> Any:
    return json.loads(_json_bytes(path, max_bytes).decode("utf-8"))


def _write_json(path: Path, value: Any) -> None:
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_bytes(raw)
    os.replace(str(temporary), str(path))


def _output_root(path: Path) -> Path:
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path,) + tuple(path.parents)):
        raise ValueError("output directory may not traverse symlinks")
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise ValueError("output path must be a directory")
    return path.resolve()


def _artifact(path: Path) -> dict:
    return {"path": str(path), "sha256": _sha(path.read_bytes()), "bytes": path.stat().st_size}


def _base_record(kind: str, config: dict, timeout_seconds: int) -> dict:
    return {
        "id": uuid.uuid4().hex,
        "kind": kind,
        "started_at": _utc(),
        "ended_at": None,
        "status": "failed",
        "command": [],
        "exit_code": None,
        "command_succeeded": False,
        "evaluation_completed": False,
        "paper_reproduced": False,
        "config": config,
        "budget": {"timeout_seconds": timeout_seconds},
        "environment": {"python": platform.python_version(), "platform": platform.system()},
        "artifacts": [],
        "metrics": None,
        "usage": {"api_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
        "failure": None,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_sha256": _sha(Path(__file__).read_bytes()),
    }


def _safe_env(home: Path) -> Dict[str, str]:
    # No inherited API keys, proxy settings, PYTHONPATH, HOME, or credentials.
    return {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(home), "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}


def _terminate(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def _bounded_process(command: List[str], cwd: Path, env: dict, log: Path, timeout: float) -> dict:
    """Bound wall time and captured stdout, without shell expansion."""
    start = time.monotonic()
    process = subprocess.Popen(command, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    reason = None
    total = 0
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        with log.open("wb") as handle:
            while selector.get_map():
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    reason = "wall-time budget exceeded"
                    _terminate(process)
                    break
                for key, _ in selector.select(min(remaining, 0.1)):
                    data = os.read(key.fileobj.fileno(), 65536)
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    available = MAX_LOG_BYTES - total
                    handle.write(data[:max(0, available)])
                    total += len(data)
                    if total > MAX_LOG_BYTES:
                        reason = "log-size budget exceeded"
                        _terminate(process)
                        break
                if reason:
                    break
            if process.poll() is None:
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    reason = "wall-time budget exceeded"
                    _terminate(process)
                else:
                    try:
                        process.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        reason = "wall-time budget exceeded"
                        _terminate(process)
    finally:
        selector.close()
        process.stdout.close()
        if process.poll() is None:
            _terminate(process)
    return {"exit_code": process.returncode, "failure": reason}


def _validate_retrieval(corpus: Any, dataset: Any, config: dict) -> tuple:
    if not isinstance(corpus, list) or not corpus or len(corpus) > MAX_CORPUS:
        raise ValueError("corpus must contain 1..5000 objects")
    corpus_ids = []
    for doc in corpus:
        if not isinstance(doc, dict) or not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise ValueError("corpus items require nonempty text")
        corpus_ids.append(doc.get("id"))
    _ids(corpus_ids, "corpus ids", nonempty=True)
    if not isinstance(dataset, list) or not dataset or len(dataset) > MAX_SAMPLES:
        raise ValueError("dataset must contain 1..256 examples")
    query_ids = []
    for row in dataset:
        if not isinstance(row, dict) or not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError("dataset rows require nonempty query")
        query_ids.append(row.get("id"))
        relevant = _ids(row.get("relevant_ids"), "relevant_ids", nonempty=True)
        if not set(relevant) <= set(corpus_ids):
            raise ValueError("relevant_ids refer to unknown corpus documents")
    _ids(query_ids, "dataset ids", nonempty=True)
    top_k = _integer(config.get("top_k", 3), "top_k", 1, 100)
    maximum = _integer(config.get("max_samples", len(dataset)), "max_samples", 1, MAX_SAMPLES)
    return corpus, dataset[:maximum], top_k


def _tokens(text: str) -> set:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return set(re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]", normalized))


def _worker(input_path: Path, output_dir: Path) -> None:
    inputs = _load_json(input_path, 2 * MAX_FILE_BYTES + 1024)
    corpus, dataset, top_k = _validate_retrieval(inputs["corpus"], inputs["dataset"], inputs["config"])
    tokenized = [(doc["id"], _tokens(doc["text"])) for doc in corpus]
    predictions = {"baseline": [], "candidate": []}
    for row in dataset:
        query = _tokens(row["query"])
        # Ties are resolved by document ID; the result is repeatable across runs.
        ranking = sorted(tokenized, key=lambda item: (-len(query & item[1]), item[0]))
        for arm, k in (("baseline", 1), ("candidate", top_k)):
            predictions[arm].append({"id": row["id"], "query": row["query"],
                                     "retrieved_ids": [item[0] for item in ranking[:k]],
                                     "relevant_ids": row["relevant_ids"]})
    _write_json(output_dir / "predictions.json", predictions)
    # Metrics are recomputed again in the parent, not trusted from this file.
    _write_json(output_dir / "metrics.json", {arm: recompute_metrics(rows) for arm, rows in predictions.items()})
    print("Completed trusted lexical retrieval: %s examples; candidate top_k=%s." % (len(dataset), top_k))


def run_builtin(repo: Path, config: dict, output_dir: Path, timeout_seconds: int = 20) -> dict:
    """Run the trusted lexical evaluator in a bounded, isolated Python process.

    ``config``: corpus and dataset are relative JSON paths; top_k defaults to 3.
    Optional max_samples selects a recorded prefix, never an unrecorded subset.
    An existing output directory is allowed, but each run uses a unique child
    directory so stale outputs cannot turn a failed run into a successful one.
    """
    record = _base_record("builtin_lexical_retrieval", config, timeout_seconds)
    start = time.monotonic()
    run_dir = None
    try:
        _integer(timeout_seconds, "timeout_seconds", 1, 3600)
        if not isinstance(config, dict):
            raise ValueError("config must be an object")
        corpus_path = _safe_file(repo, config.get("corpus"))
        dataset_path = _safe_file(repo, config.get("dataset"))
        corpus_raw, dataset_raw = _json_bytes(corpus_path), _json_bytes(dataset_path)
        corpus, dataset, top_k = _validate_retrieval(json.loads(corpus_raw.decode("utf-8")),
                                                  json.loads(dataset_raw.decode("utf-8")), config)
        record["inputs"] = {
            "corpus": {"path": str(corpus_path), "sha256": _sha(corpus_raw), "bytes": len(corpus_raw)},
            "dataset": {"path": str(dataset_path), "sha256": _sha(dataset_raw), "bytes": len(dataset_raw)},
        }
        record["sample_count"] = len(dataset)
        record["subset_policy"] = "first max_samples examples in file order"
        record["interpretation_scope"] = "Trusted lexical retrieval only; inspected repository code and model APIs were not executed."
        root = _output_root(output_dir)
        run_dir = root / ("run-" + record["id"])
        run_dir.mkdir()
        home = run_dir / "home"
        home.mkdir()
        worker_input = run_dir / "inputs.json"
        _write_json(worker_input, {"corpus": corpus, "dataset": dataset, "config": {"top_k": top_k}})
        command = [sys.executable, "-I", str(Path(__file__).resolve()), "--builtin-worker", str(worker_input), str(run_dir)]
        record["command"] = command
        record["working_directory"] = str(run_dir)
        remaining = timeout_seconds - (time.monotonic() - start)
        if remaining <= 0:
            raise TimeoutError("wall-time budget exceeded during input validation")
        result = _bounded_process(command, run_dir, _safe_env(home), run_dir / "run.log", remaining)
        record.update(result)
        record["command_succeeded"] = result["exit_code"] == 0 and not result["failure"]
        if not record["command_succeeded"]:
            raise RuntimeError(result["failure"] or "worker returned a nonzero exit code")
        predictions = _load_json(_safe_file(run_dir, "predictions.json"))
        if not isinstance(predictions, dict) or set(predictions) != {"baseline", "candidate"}:
            raise ValueError("missing baseline or candidate predictions")
        expected = {row["id"]: row["relevant_ids"] for row in dataset}
        for arm in ("baseline", "candidate"):
            rows = predictions[arm]
            if (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
                    or {row.get("id") for row in rows} != set(expected)):
                raise ValueError("prediction IDs do not match the selected dataset")
            for row in rows:
                if row.get("relevant_ids") != expected[row["id"]]:
                    raise ValueError("prediction ground truth differs from input dataset")
        metrics = {arm: recompute_metrics(predictions[arm]) for arm in ("baseline", "candidate")}
        metrics["delta_recall_at_k"] = metrics["candidate"]["recall_at_k"] - metrics["baseline"]["recall_at_k"]
        _write_json(run_dir / "metrics.json", metrics)
        record["metrics"] = metrics
        record["evaluation_completed"] = True
        record["status"] = "succeeded"
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, TimeoutError) as exc:
        record["failure"] = str(exc)
    record["ended_at"] = _utc()
    record["duration_seconds"] = round(time.monotonic() - start, 6)
    if run_dir is not None:
        for name in ("inputs.json", "predictions.json", "metrics.json", "run.log"):
            path = run_dir / name
            if path.is_file() and not path.is_symlink():
                record["artifacts"].append(_artifact(path))
        _write_json(run_dir / "run_record.json", record)
    return record


def _docker_command(name: str, snapshot: Path, outputs: Path, image: str,
                    command: List[str], timeout_seconds: int, memory_mb: int, cpus: float) -> List[str]:
    _integer(timeout_seconds, "timeout_seconds", 1, 3600)
    _integer(memory_mb, "memory_mb", 64, 4096)
    if isinstance(cpus, bool) or not isinstance(cpus, (int, float)) or not math.isfinite(cpus) or not 0.1 <= cpus <= 4:
        raise ValueError("cpus must be between 0.1 and 4")
    if not isinstance(image, str) or not re.fullmatch(r"[a-z0-9][a-z0-9./:_@-]{0,254}", image):
        raise ValueError("invalid container image reference")
    if not isinstance(command, list) or not command or any(not isinstance(x, str) or "\x00" in x for x in command):
        raise ValueError("command must be a nonempty list of strings")
    if not command[0] or len(command) > 128 or sum(map(len, command)) > 16384:
        raise ValueError("invalid or oversized command")
    for path in (snapshot, outputs):
        if "," in str(path) or "\n" in str(path):
            raise ValueError("container mount path contains unsupported characters")
    return ["docker", "run", "--rm", "--pull=never", "--name", name,
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "64",
            "--memory", "%sm" % memory_mb, "--memory-swap", "%sm" % memory_mb,
            "--cpus", str(cpus), "--user", "65534:65534", "--workdir", "/workspace",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--mount", "type=bind,src=%s,dst=/workspace,readonly" % snapshot,
            "--mount", "type=bind,src=%s,dst=/outputs" % outputs,
            "--env", "HOME=/tmp", image] + command


def _snapshot(repo: Path, target: Path) -> None:
    repo = Path(repo).resolve(strict=True)
    if not repo.is_dir():
        raise ValueError("repository must be a directory")
    total = 0
    count = 0
    for root, directories, filenames in os.walk(str(repo), followlinks=False):
        directories[:] = sorted(name for name in directories if not name.startswith(".")
                                and name not in {"node_modules", "__pycache__", "venv", "dist", "build"})
        for name in directories:
            if (Path(root) / name).is_symlink():
                raise ValueError("symlink directories are not permitted in execution snapshot")
        for name in sorted(filenames):
            lower = name.lower()
            if name.startswith(".") or any(part in lower for part in ("credential", "secret", "token", "id_rsa", "id_ed25519")):
                continue
            source = Path(root) / name
            if source.is_symlink():
                raise ValueError("symlink files are not permitted in execution snapshot")
            if not source.is_file():
                raise ValueError("non-regular file in execution snapshot")
            total += source.stat().st_size
            count += 1
            if total > MAX_SNAPSHOT_BYTES or count > 2000 or source.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("execution snapshot exceeds file or size budget")
            destination = target / source.relative_to(repo)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(destination))
            destination.chmod(0o444)


def run_docker(repo: Path, command: List[str], image: str, output_dir: Path,
               timeout_seconds: int = 20, memory_mb: int = 512, cpus: float = 1) -> dict:
    """Record an external execution request and fail closed in this release.

    The container command builder is available for future implementation review,
    but no container is launched even if Docker is installed. Host-bind output
    writes do not yet have a validated hard disk quota. No environment switch
    enables this runner and there is never a host execution fallback.
    """
    record = _base_record("docker", {"image": image, "command": command}, timeout_seconds)
    start = time.monotonic()
    run_dir = None
    try:
        root = _output_root(output_dir)
        run_dir = root / ("run-" + record["id"])
        run_dir.mkdir()
        proposed = _docker_command("researchcheck-" + record["id"], run_dir / "snapshot",
                                   run_dir / "outputs", image, command, timeout_seconds, memory_mb, cpus)
        record["proposed_command"] = proposed
        record["budget"].update({"memory_mb": memory_mb, "cpus": cpus, "max_log_bytes": MAX_LOG_BYTES})
        record["status"] = "blocked"
        record["failure"] = ("Docker execution is disabled in this release: the execution environment and hard "
                             "output-disk quota have not been validated. External repository code was not executed.")
    except (ValueError, TypeError, OSError) as exc:
        record["failure"] = str(exc)
    record["ended_at"] = _utc()
    record["duration_seconds"] = round(time.monotonic() - start, 6)
    record["usage"] = {"api_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                       "note": "Execution was blocked before launching a process."}
    if run_dir is not None:
        _write_json(run_dir / "run_record.json", record)
    return record


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--builtin-worker":
        _worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("This module exposes trusted evaluator functions; use the ResearchCheck CLI.")
