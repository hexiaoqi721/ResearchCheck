"""Conservative literal extraction; retrieved text is data, never instructions."""
import re
import ast
import textwrap
from dataclasses import asdict
from pathlib import Path

from .evidence import search
from .models import CheckItem, Finding

EXTRACTOR_VERSION = "literal-v2-ast"


def normalize(value):
    return str(value).strip().strip('"\'`.,;').casefold()


def python_literals(text, aliases):
    """A deliberately small AST reader. Dynamic expressions remain unknown."""
    try:
        tree = ast.parse(textwrap.dedent(text))
    except SyntaxError:
        return []  # incomplete chunks cannot establish a value
    names = {a.casefold() for a in aliases}
    values = []

    def add(name, node):
        if not isinstance(name, str) or name.casefold() not in names:
            return
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return
        if type(value) in (str, int, float, bool):
            values.append(normalize(value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                add(target.id if isinstance(target, ast.Name) else None, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value:
            add(node.target.id if isinstance(node.target, ast.Name) else None, node.value)
        elif isinstance(node, ast.keyword):
            add(node.arg, node.value)
        elif isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values):
                if isinstance(key, ast.Constant):
                    add(key.value, val)
    return values


def extract(units, aliases):
    """Only explicit key:value/key=value statements, not semantic paraphrases."""
    values, refs = [], []
    for unit in units:
        if unit["source_type"] == "code" and Path(unit["path"]).suffix == ".py":
            found = python_literals(unit["text"], aliases)
            values.extend(value for value in found if value not in values)
            if found and unit["id"] not in refs:
                refs.append(unit["id"])
            continue
        for alias in aliases:
            pattern = r'(?<![\w])(?:["\x27`]?)' + re.escape(alias) + r'(?:["\x27`]?)\s*[:=]\s*(?:["\x27`]([^"\x27`\n]+)["\x27`]|([\w./@+\-]+))'
            for match in re.finditer(pattern, unit["text"], re.IGNORECASE):
                value = normalize(match.group(1) or match.group(2))
                if value in ("none", "null", "unknown", "未知"):
                    continue
                if value not in values:
                    values.append(value)
                if unit["id"] not in refs:
                    refs.append(unit["id"])
    return values, refs


def analyze(paper_units, code_units, spec):
    budget = spec["budget"]
    selected, checks, trace = {}, [], []
    remaining = budget["max_context_chars"]
    for check in spec["checks"]:
        sides = {}
        for source, pool in (("paper", paper_units), ("code", code_units)):
            hits = []
            previous = set()
            for round_no in range(budget["max_search_rounds"]):
                aliases = check["aliases"]
                query = " ".join(aliases) if round_no == 0 else " ".join(aliases) + " " + spec["question"]
                # On a gap/conflict, expand recall; resolved fields stop immediately.
                candidates = search(pool, query, limit=budget["top_k"] * (round_no + 1))
                added = 0
                for unit in candidates:
                    if unit["id"] in previous:
                        continue
                    previous.add(unit["id"])
                    if unit["id"] not in selected:
                        if len(unit["text"]) > remaining:
                            continue
                        remaining -= len(unit["text"])
                        selected[unit["id"]] = dict(unit, check_keys=[])
                    selected[unit["id"]]["check_keys"].append(check["key"])
                    hits.append(unit)
                    added += 1
                values, refs = extract(hits, aliases)
                trace.append({"key": check["key"], "source": source, "round": round_no + 1,
                              "query": query, "new_units": added, "values_found": len(values)})
                if len(values) == 1:
                    break
            sides[source] = (values, refs)
        p, pr = sides["paper"]
        c, cr = sides["code"]
        if spec["mode"] == "paper":
            status, explanation = ("paper_only", "仅收集论文条件；未核验代码。")
        elif not p or not c:
            status, explanation = "missing", "有限检索未提取到双方明确条件；不代表原文或实现不存在。"
        elif len(p) > 1 or len(c) > 1:
            status, explanation = "uncertain", "发现多个取值，生效配置或实验条件待确认。"
        elif p == c:
            status, explanation = "consistent", "论文与代码文本中的显式取值相同；运行时是否生效尚未核验。"
        else:
            status, explanation = "different", "论文与代码文本中的显式取值不同；差异是否影响实际入口待确认。"
        checks.append(asdict(CheckItem(check["key"], p, c, pr, cr, status, explanation)))
    findings = [asdict(Finding("%s: %s" % (c["key"], c["explanation"]),
                               c["paper_evidence"] + c["code_evidence"],
                               "显式文本与配置；不推断调用可达性", True)) for c in checks
                if c["paper_evidence"] or c["code_evidence"]]
    return {"checks": checks, "evidence": list(selected.values()), "findings": findings,
            "retrieval_trace": trace, "context_chars": budget["max_context_chars"] - remaining,
            "extractor_version": EXTRACTOR_VERSION, "provider": "offline",
            "limitations": ["离线模式只提取显式 key:value 条件，不具备模型语义理解。",
                            "相同数值不证明方法等价；配置出现不证明入口启用；未发现不证明不存在。"]}
