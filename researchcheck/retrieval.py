"""Bounded multilingual lexical / optional API-vector evidence retrieval.

No local model, synthetic embeddings, or silent model-service fallback. Topic
hits are lexical routing signals, never proof a scientific condition is known.
"""
import hashlib
import json
import math
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .evidence import search
from .models import digest, now
from .provider import NoRedirect

RETRIEVER_VERSION = "hybrid-rrf-v3-jieba"
DEFAULTS = {"mode": "lexical", "provider": "qwen", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "text-embedding-v4", "dimensions": 1024, "max_calls": 20, "max_input_chars": 60000,
            "timeout_seconds": 30, "batch_size": 10, "max_rounds": 2, "top_k": 6, "expand_neighbors": True}
TOPICS = {
    "dataset": (("数据集", "语料", "dataset", "benchmark", "corpus"), "dataset benchmark corpus"),
    "model": (("模型", "骨干", "model", "backbone", "llm"), "model backbone llm"),
    "metric": (("指标", "准确率", "召回率", "metric", "accuracy", "recall", "precision", "f1"), "metric accuracy recall precision f1"),
    "budget": (("预算", "成本", "开销", "budget", "cost", "tokens"), "budget cost token limit"),
    "retrieval": (("检索", "向量", "retrieval", "retriever", "vector", "top_k"), "retrieval retriever vector top_k"),
    "memory": (("记忆", "memory", "consolidation"), "memory consolidation update storage"),
    "prompt": (("提示词", "prompt", "template"), "prompt template instruction"),
    "split": (("划分", "训练集", "测试集", "验证集", "split"), "split training validation test"),
    "comparison": (("对照", "比较", "消融", "baseline", "ablation", "compare"), "baseline ablation comparison"),
    "method": (("方法", "机制", "原理", "算法", "method", "approach", "algorithm"), "method approach algorithm mechanism"),
    "experiment": (("实验", "评测", "结果", "experiment", "evaluation", "results"), "experiment evaluation results"),
    "implementation": (("实现", "代码", "开源", "implementation", "github"), "implementation code github repository"),
}


def validate_config(config):
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        raise ValueError("检索配置含未知字段；密钥仅允许环境变量或内存输入")
    c = {**DEFAULTS, **config}
    if c["mode"] not in ("lexical", "hybrid") or c["provider"] not in ("qwen", "custom"):
        raise ValueError("检索mode/provider不支持")
    if not isinstance(c["base_url"], str) or not isinstance(c["model"], str) or not c["model"].strip() or len(c["model"]) > 160:
        raise ValueError("Embedding模型或地址无效")
    url = urllib.parse.urlsplit(c["base_url"])
    if (url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment
            or url.port not in (None, 443) or "{" in url.netloc or url.path.endswith("/embeddings")):
        raise ValueError("Embedding需要HTTPS base URL，不含凭证、查询参数或/embeddings后缀")
    c["base_url"] = c["base_url"].rstrip("/")
    bounds = {"dimensions": (1, 4096), "max_calls": (1, 100), "max_input_chars": (1000, 200000),
              "timeout_seconds": (1, 90), "batch_size": (1, 10), "max_rounds": (1, 3), "top_k": (1, 20)}
    for name, (low, high) in bounds.items():
        if type(c[name]) is not int or not low <= c[name] <= high:
            raise ValueError("%s必须为%s..%s整数" % (name, low, high))
    if type(c["expand_neighbors"]) is not bool:
        raise ValueError("expand_neighbors必须为布尔值")
    return c


def _atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("拒绝覆盖符号链接缓存/配置")
    fd, temporary = tempfile.mkstemp(prefix=".retrieval-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class RetrievalSession:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "retrieval-settings.json"
        self.config = dict(DEFAULTS)
        self.calls = 0
        self._key = None
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("检索配置版本不支持")
            self.config = validate_config(data["config"])

    def configure(self, config, key=None):
        c = validate_config(config)
        if key is not None and (not isinstance(key, str) or not key or any(ord(x) < 33 or ord(x) > 126 for x in key)):
            raise ValueError("Embedding密钥格式无效")
        if (c["provider"], c["base_url"]) != (self.config["provider"], self.config["base_url"]):
            self._key = None
        self.config = c
        if key is not None:
            self._key = key
        self.save()

    def save(self):
        _atomic(self.path, {"version": 1, "config": validate_config(self.config)})

    def key(self):
        name = "DASHSCOPE_API_KEY" if self.config["provider"] == "qwen" else "RESEARCHCHECK_EMBEDDING_API_KEY"
        return self._key or os.environ.get(name)

    def vectors(self, texts, trace):
        c = self.config
        if not self.key():
            raise ValueError("未配置Embedding密钥")
        result, missing = {}, []
        identity = {k: c[k] for k in ("provider", "base_url", "model", "dimensions")}
        for text in dict.fromkeys(texts):
            cache_key = digest({"version": RETRIEVER_VERSION, "identity": identity, "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
            path = self.root / "cache" / "embeddings" / (cache_key + ".json")
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["cache_key"] != cache_key:
                    raise ValueError("缓存身份不匹配")
                result[text] = _vector(cached["vector"], c["dimensions"])
                trace["cache_hits"] += 1
                trace["cache_models"].append({"returned_model": cached.get("returned_model"), "called_at": cached.get("called_at")})
            except (OSError, ValueError, TypeError, KeyError):
                missing.append((text, path, cache_key))
        used, deadline = 0, time.monotonic() + c["timeout_seconds"]
        for offset in range(0, len(missing), c["batch_size"]):
            batch = missing[offset:offset + c["batch_size"]]
            chars = sum(len(item[0]) for item in batch)
            remaining = deadline - time.monotonic()
            if self.calls >= c["max_calls"] or used + chars > c["max_input_chars"] or remaining <= 0:
                raise ValueError("Embedding调用次数或输入字符预算不足")
            self.calls += 1
            trace["calls"] += 1
            used += chars
            trace["input_chars"] += chars
            record = {"requested_model": c["model"], "endpoint": c["base_url"], "started_at": now(),
                      "input_count": len(batch), "input_chars": chars, "actual_cost": None, "status": "dispatched"}
            trace["call_records"].append(record)
            body = {"model": c["model"], "input": [item[0] for item in batch], "dimensions": c["dimensions"], "encoding_format": "float"}
            request = urllib.request.Request(c["base_url"] + "/embeddings", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key()}, method="POST")
            try:
                with urllib.request.build_opener(NoRedirect()).open(request, timeout=remaining) as response:
                    raw = response.read(8_000_001)
                if len(raw) > 8_000_000:
                    raise ValueError("Embedding响应过大")
                payload = json.loads(raw)
                items = payload["data"]
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError("Embedding批量结果不完整")
                indexed = {}
                for item in items:
                    i = item.get("index")
                    if type(i) is not int or not 0 <= i < len(batch) or i in indexed:
                        raise ValueError("Embedding索引无效")
                    indexed[i] = _vector(item.get("embedding"), c["dimensions"])
                usage = payload.get("usage")
                usage = {k: v for k, v in usage.items() if k in ("prompt_tokens", "total_tokens")
                         and type(v) is int and v >= 0} if isinstance(usage, dict) else None
                record.update(status="succeeded", ended_at=now(), returned_model=payload.get("model"), usage=usage)
                trace["usage"].append(usage)
                for i, (text, path, cache_key) in enumerate(batch):
                    result[text] = indexed[i]
                    _atomic(path, {"cache_key": cache_key, "vector": indexed[i], "called_at": record["started_at"],
                                   "returned_model": payload.get("model"), "usage": usage})
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                record.update(status="failed", ended_at=now())
                raise ValueError("Embedding请求或向量校验失败，未自动重试；该调用仍计数，费用未知") from None
        return result


def _vector(value, dimensions):
    if (not isinstance(value, list) or len(value) != dimensions or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in value) or not any(value)):
        raise ValueError("向量维度、有限性或范数无效")
    norm = math.sqrt(sum(v * v for v in value))
    if not math.isfinite(norm) or not norm:
        raise ValueError("向量范数无效")
    return [v / norm for v in value]


def _contains(text, token):
    return token in text if re.search(r"[\u3400-\u9fff]", token) else bool(re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", text))


def retrieve(units, question, max_chars, session=None, filters=None):
    start = time.monotonic()
    if not isinstance(question, str) or not question.strip() or len(question) > 4000 or type(max_chars) is not int or max_chars < 1:
        raise ValueError("检索问题或上下文预算无效")
    c = session.config if session is not None else dict(DEFAULTS)
    filters = filters or {}
    if not isinstance(filters, dict) or set(filters) - {"source_type", "path", "version", "section"}:
        raise ValueError("不支持的证据过滤条件")
    pool = [u for u in units if all((u.get(k) if k != "section" else u["locator"].get("section")) == v for k, v in filters.items())]
    lower = question.casefold()
    topics = {name: query for name, (tokens, query) in TOPICS.items() if any(_contains(lower, t) for t in tokens)}
    query = question + " " + " ".join(topics.values())
    trace = {"version": RETRIEVER_VERSION, "mode": "lexical", "queries": [], "rounds": 0, "warnings": [],
             "calls": 0, "usage": [], "actual_cost": None, "cache_hits": 0, "cache_models": [], "call_records": [],
             "input_chars": 0, "pool_count": len(pool), "requested_topics": list(topics)}
    ranks, lexical = [], []
    for round_no in range(c["max_rounds"]):
        hits = search(pool, query, limit=min(100, c["top_k"] * 3))
        trace["queries"].append(query)
        trace["rounds"] += 1
        ranks.append(hits)
        lexical.extend(u for u in hits if u["id"] not in {e["id"] for e in lexical})
        joined = "\n".join(u["text"].casefold() for u in lexical[:c["top_k"]])
        missing = {name: q for name, q in topics.items() if not any(_contains(joined, t) for t in q.split())}
        trace["missing_lexical_topics"] = list(missing)
        if not missing:
            break
        query = " ".join(missing.values())
    if c["mode"] == "hybrid":
        try:
            if session is None:
                raise ValueError("未建立Embedding会话")
            bounded_v4 = c['provider'] == 'qwen' and c['model'] in ('text-embedding-v4', 'text-embedding-v3')
            if bounded_v4 and len(question.encode('utf-8')) > 8000:
                raise ValueError('查询超过该Embedding模型的保守单输入Token预算')
            # Bounded scope: prioritize lexical hits then remaining chunks; never
            # truncate a unit and pretend the vector represents its full text.
            candidates, chars = [], len(question)
            seen = set()
            for u in lexical + pool:
                if u["id"] in seen:
                    continue
                seen.add(u["id"])
                if (len(u["text"]) > 16000 or chars + len(u["text"]) > c["max_input_chars"] or
                        (bounded_v4 and len(u['text'].encode('utf-8')) > 8000)):
                    continue
                candidates.append(u)
                chars += len(u["text"])
                if len(candidates) >= 200:
                    break
            trace["vector_scope_count"] = len(candidates)
            if len(candidates) < len(pool):
                trace["warnings"].append("向量索引受字符/片段预算限制，只覆盖%s/%s个候选片段" % (len(candidates), len(pool)))
            vectors = session.vectors([question] + [u["text"] for u in candidates], trace)
            ranked = sorted(candidates, key=lambda u: (-sum(a * b for a, b in zip(vectors[question], vectors[u["text"]])), u["id"]))
            ranks.append(ranked[:c["top_k"] * 3])
            trace["mode"] = "hybrid"
        except (ValueError, OSError) as error:
            trace["mode"] = "lexical_fallback"
            trace["warnings"].append(str(error))
    scores, by_id = {}, {u["id"]: u for u in pool}
    for ranked in ranks:
        for index, u in enumerate(ranked, 1):
            scores[u["id"]] = scores.get(u["id"], 0) + 1 / (60 + index)
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    selected, seed_ids, neighbor_ids, used = [], [], [], 0
    def add(u, target):
        nonlocal used
        if u["id"] in {x["id"] for x in selected} or used + len(u["text"]) > max_chars:
            return False
        selected.append(dict(u))
        target.append(u["id"])
        used += len(u["text"])
        return True
    for i in ordered:
        add(by_id[i], seed_ids)
        if len(seed_ids) >= c["top_k"]:
            break
    if c["expand_neighbors"]:
        for seed in list(selected):
            group = sorted([u for u in pool if all(u.get(k) == seed.get(k) for k in ("path", "version", "source_type"))
                            and all(u["locator"].get(k) == seed["locator"].get(k) for k in ("section", "page", "coordinate_system"))],
                           key=lambda u: u["locator"]["line_start"])
            index = next(i for i, u in enumerate(group) if u["id"] == seed["id"])
            for adjacent in group[max(0, index - 1):index + 2]:
                if adjacent["locator"]["line_start"] <= seed["locator"]["line_end"] + 1 and adjacent["locator"]["line_end"] >= seed["locator"]["line_start"] - 1:
                    add(adjacent, neighbor_ids)
    if not selected:
        trace["warnings"].append("预算内未找到正召回证据；未返回无关全篇锚点，不代表论文缺少实现")
    trace.update(seed_ids=seed_ids, neighbor_ids=neighbor_ids, selected_ids=[u["id"] for u in selected],
                 context_chars=used, elapsed_seconds=time.monotonic() - start)
    return {"evidence": selected, "trace": trace}
