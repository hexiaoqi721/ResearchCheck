"""JSON-serializable domain objects and validated task configuration."""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


@dataclass
class Evidence:
    id: str
    source_type: str
    path: str
    version: str
    locator: Dict[str, Any]
    text: str
    check_keys: List[str] = field(default_factory=list)


@dataclass
class CheckItem:
    key: str
    paper_values: List[str]
    code_values: List[str]
    paper_evidence: List[str]
    code_evidence: List[str]
    status: str
    explanation: str
    activation: str = "unverified"


@dataclass
class Finding:
    conclusion: str
    evidence_ids: List[str]
    scope: str
    uncertain: bool = True


@dataclass
class ResearchTask:
    id: str
    spec: Dict[str, Any]
    status: str = "created"
    created_at: str = field(default_factory=now)


DEFAULT_CHECKS = [
    {"key": "top_k", "aliases": ["top_k", "top-k", "retrieval_k"]},
    {"key": "model", "aliases": ["model", "model_name"]},
    {"key": "dataset", "aliases": ["dataset", "dataset_name"]},
    {"key": "split", "aliases": ["split"]},
    {"key": "metric", "aliases": ["metric", "evaluation_metric"]},
    {"key": "seed", "aliases": ["seed", "random_seed"]},
    {"key": "temperature", "aliases": ["temperature"]},
]
DEFAULT_BUDGET = {"max_search_rounds": 2, "top_k": 3, "max_context_chars": 24000,
                  "timeout_seconds": 20, "max_api_calls": 1, "max_api_cost_usd": 0,
                  "max_retries": 2}


def load_spec(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("question"), str) or not spec["question"].strip():
        raise ValueError("任务必须包含非空 question")
    if len(spec["question"]) > 4000:
        raise ValueError("question 超过 4000 字符")
    spec.setdefault("mode", "audit")
    if spec["mode"] not in ("paper", "audit", "full"):
        raise ValueError("mode 必须是 paper/audit/full")
    for key in (("paper",) if spec["mode"] == "paper" else ("paper", "repo")):
        if not isinstance(spec.get(key), str):
            raise ValueError("缺少输入路径: " + key)
        spec[key] = str((path.parent / spec[key]).resolve())
    if not Path(spec["paper"]).is_file() or (spec["mode"] != "paper" and not Path(spec["repo"]).is_dir()):
        raise ValueError("paper 必须是文件，repo 必须是本地目录")
    if spec["mode"] == "paper":
        spec["repo"] = None
    spec.setdefault("checks", DEFAULT_CHECKS)
    if not isinstance(spec["checks"], list) or not 1 <= len(spec["checks"]) <= 30:
        raise ValueError("checks 数量必须为 1..30")
    keys = set()
    for check in spec["checks"]:
        if not isinstance(check, dict):
            raise ValueError("checks 元素必须是对象")
        key = check.get("key", "")
        if not isinstance(key, str) or not key or key in keys or len(key) > 80:
            raise ValueError("检查项 key 为空、过长或重复")
        keys.add(key)
        aliases = check.setdefault("aliases", [key])
        if not isinstance(aliases, list) or not 1 <= len(aliases) <= 12 or any(
                not isinstance(a, str) or not a.strip() or len(a) > 100 for a in aliases):
            raise ValueError("aliases 必须是有限的非空字符串列表")
    if not isinstance(spec.get("budget", {}), dict):
        raise ValueError("budget 必须是对象")
    spec["budget"] = {**DEFAULT_BUDGET, **spec.get("budget", {})}
    bounds = {"max_search_rounds": (1, 4), "top_k": (1, 10), "max_context_chars": (256, 100000),
              "timeout_seconds": (1, 300), "max_api_calls": (0, 4), "max_retries": (0, 3)}
    for key, (low, high) in bounds.items():
        value = spec["budget"][key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError("budget.%s 必须为 %s..%s 的整数" % (key, low, high))
    cost = spec["budget"]["max_api_cost_usd"]
    if type(cost) not in (int, float) or not 0 <= cost <= 10:
        raise ValueError("max_api_cost_usd 必须为 0..10")
    spec.setdefault("provider", "offline")
    prefs = spec.get('preferences', {})
    if (not isinstance(prefs, dict) or set(prefs) - {'language', 'reading_depth'}
            or prefs.get('language', 'zh') not in ('zh', 'en')
            or prefs.get('reading_depth', 'standard') not in ('brief', 'standard', 'deep')):
        raise ValueError('preferences 仅支持回答语言 zh/en 与阅读深度 brief/standard/deep')
    if spec["provider"] not in ("offline", "api"):
        raise ValueError("provider 必须为 offline/api")
    if not isinstance(spec.get("api", {}), dict) or not isinstance(spec.get("verification", {}), dict):
        raise ValueError("api 和 verification 必须是对象")
    if any(k.lower() in ("key", "api_key", "token", "authorization", "secret") for k in spec.get("api", {})):
        raise ValueError("API 凭证只允许通过环境变量配置")
    verification = spec.get("verification", {})
    if spec["mode"] == "full" and verification.get("backend") not in ("builtin", "docker"):
        raise ValueError("full 模式需配置 builtin/docker 验证器")
    return spec


def jsonable(value):
    return asdict(value)
