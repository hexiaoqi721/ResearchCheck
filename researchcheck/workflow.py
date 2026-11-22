"""LangGraph workflow over deterministic research tools and durable artifacts."""
import hashlib
import json
from pathlib import Path

from .analysis import EXTRACTOR_VERSION, analyze
from .evidence import PARSER_VERSION, parse_document, repo_units
from .execution import EVALUATOR_VERSION, run_builtin, run_docker
import os
from .models import digest, now
from .provider import PROMPT_VERSION, extract_candidates
from .report import render, write_json
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .graph_runtime import invoke_persisted, mark_node

WORKFLOW_VERSION = "langgraph-workflow-v1"


def safe_file(root, relative, max_bytes=1024 * 1024):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("需要仓库内相对文件路径")
    root = Path(root).resolve()
    target = root / relative
    if ".." in Path(relative).parts or any(p.is_symlink() for p in [target, *target.parents] if p != root.parent):
        raise ValueError("路径穿越或符号链接被拒绝")
    resolved = target.resolve()
    if root not in resolved.parents or not resolved.is_file() or resolved.stat().st_size > max_bytes:
        raise ValueError("文件不存在、越界或超过大小限制")
    return resolved


def fingerprint(ingest):
    return digest({"paper": ingest["paper"]["version"], "repo": ingest["repo"]["tree_hash"],
                   "commit": ingest["repo"].get("version"), "dirty": ingest["repo"].get("dirty"),
                   "warnings": ingest["paper"]["warnings"] + ingest["repo"]["warnings"],
                   "parser": ingest["paper"].get("parser_version", PARSER_VERSION),
                   "index": ingest["repo"].get("index_version"), "extractor": EXTRACTOR_VERSION,
                   "prompt": PROMPT_VERSION, "workflow": WORKFLOW_VERSION,
                   "evaluator": EVALUATOR_VERSION,
                   "evaluator_sha": hashlib.sha256(Path(__file__).with_name("execution.py").read_bytes()).hexdigest(),
                   'recorded_dependencies': ingest.get('dependencies'),
                   "provider_identity": ingest.get("provider_identity")})


def verification_versions(spec):
    v = spec.get("verification", {})
    versions = {}
    if spec["mode"] != "full" or v.get("backend") != "builtin":
        return versions
    try:
        config_path = safe_file(spec["repo"], v["config"])
        raw = config_path.read_bytes()
        versions["config"] = hashlib.sha256(raw).hexdigest()
        config = json.loads(raw)
        for key in ("corpus", "dataset"):
            path = safe_file(spec["repo"], config[key], max_bytes=4 * 1024 * 1024)
            versions[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    except (ValueError, TypeError, KeyError, OSError) as error:
        versions["unavailable"] = str(error)
    return versions


def validate_artifacts(run):
    for artifact in run.get("artifacts", []):
        path = Path(artifact["path"])
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError("已有验证产物缺失或哈希不符；不能复用，请显式 --retry 或建立新任务。")


def execute_verification(spec, out):
    v = spec["verification"]
    if v["backend"] == "builtin":
        try:
            path = safe_file(spec["repo"], v["config"])
            raw = path.read_bytes()
            config = json.loads(raw)
        except (ValueError, OSError, KeyError) as error:
            return {"kind": "builtin_lexical_retrieval", "status": "not_started", "command": [],
                    "started_at": now(), "ended_at": now(), "exit_code": None,
                    "command_succeeded": False, "evaluation_completed": False, "paper_reproduced": False,
                    "failure": str(error), "artifacts": [], "metrics": None,
                    "usage": {"api_calls": 0, "cost_usd": 0}}
        run = run_builtin(Path(spec["repo"]), config, out, spec["budget"]["timeout_seconds"])
        run["config_source"] = {"path": v["config"], "sha256": hashlib.sha256(raw).hexdigest(), "config": config}
        run["execution_scope"] = "trusted lexical evaluator; analyzed repository code was not executed"
        return run
    return run_docker(Path(spec["repo"]), v["command"], v["image"], out,
                      timeout_seconds=spec["budget"]["timeout_seconds"],
                      memory_mb=v.get("memory_mb", 512), cpus=v.get("cpus", 1))


def run_task(store, task_id, retry=False):
    with store.lock(task_id):
        return _run_task(store, task_id, retry)


def _run_task(store, task_id, retry=False):
    task = store.get(task_id)
    spec = task["spec"]
    out = store.task_dir(task_id)
    if retry:
        attempts = sum(e["kind"] == "retry" for e in store.events(task_id))
        if attempts >= spec["budget"]["max_retries"]:
            raise ValueError("已达到任务显式重试上限")
        run = store.stage(task_id, "verify")
        if run:
            store.invalidate(task_id, ["verify", "report"])
        store.event(task_id, "retry", {"attempt": attempts + 1})
    step = 'input_guard'
    try:
        if spec["mode"] != "paper":
            repo_root = Path(spec["repo"]).resolve()
            if store.root == repo_root or (repo_root in store.root.parents and
                                           ".researchcheck" not in store.root.relative_to(repo_root).parts):
                raise ValueError("仓库内状态目录必须位于 .researchcheck 下，或将 --state-dir 放在仓库外，避免自己的产物改变输入版本。")
        # Rehash sources on resume. A checkpoint cannot make stale inputs current.
        current = {"paper": parse_document(Path(spec["paper"]), store.root / "cache"),
                   "repo": repo_units(Path(spec["repo"])) if spec["mode"] != "paper" else
                   {"version": None, "tree_hash": digest([]), "dirty": False, "units": [],
                    "warnings": [], "index_version": "not_requested"}}
        current["verification_inputs"] = verification_versions(spec)
        current['dependencies'] = {'extractor': EXTRACTOR_VERSION, 'prompt': PROMPT_VERSION,
                                   'evaluator': EVALUATOR_VERSION,
                                   'evaluator_sha': hashlib.sha256(Path(__file__).with_name('execution.py').read_bytes()).hexdigest()}
        if spec["provider"] == "api":
            current["provider_identity"] = {"model": spec.get("api", {}).get("model") or os.environ.get("RESEARCHCHECK_MODEL"),
                                           "base": os.environ.get("RESEARCHCHECK_BASE_URL", "https://api.openai.com/v1").rstrip("/")}
        current["fingerprint"] = fingerprint(current)
        previous = store.stage(task_id, "ingest")
        legacy = previous is not None and 'dependencies' not in previous
        old_audit = store.stage(task_id, 'audit')
        if legacy and old_audit and spec['provider'] == 'api':
            recorded_prompt = old_audit.get('semantic_candidates', {}).get('call', {}).get('prompt_version')
            if recorded_prompt != PROMPT_VERSION:
                raise ValueError('旧模型提取的提示词身份缺失或已变化，不能迁移为当前事实；请建立新任务。')
        compared = {**previous, 'dependencies': current['dependencies']} if legacy else previous
        # Recompute both with the current schema to import legacy checkpoints
        # without pretending an old graph checkpoint existed.
        if compared and fingerprint(compared) != current["fingerprint"]:
            raise ValueError("输入或解析器版本已变化，旧检查点不可复用；请为新版本建立新任务。")
        audit = store.stage(task_id, 'audit')
        if audit and audit.get('extractor_version') != EXTRACTOR_VERSION:
            raise ValueError('提取器版本变化，旧检查点不可复用；请建立新任务。')
        run = store.stage(task_id, "verify")
        if run:
            if run.get("input_versions") != current["verification_inputs"]:
                raise ValueError("验证输入版本已变化，旧检查点不可复用；请显式 --retry 或建立新任务。")
            if (run.get('evaluator_sha256') and run['evaluator_sha256'] !=
                    hashlib.sha256(Path(__file__).with_name('execution.py').read_bytes()).hexdigest()):
                raise ValueError('验证器实现版本变化，旧检查点不可复用；请建立新任务。')
            validate_artifacts(run)
        # Guards always run, including when LangGraph resumes after ingestion.
        from .paper_assets import ASSET_VERSION
        generation = digest({'version': WORKFLOW_VERSION, 'spec': spec, 'inputs': current['fingerprint'],
                             'assets_version': ASSET_VERSION,
                             'report_template_sha': hashlib.sha256(Path(__file__).with_name('report.py').read_bytes()).hexdigest(),
                             'verification_inputs': current['verification_inputs'],
                             'revisions': sum(e['kind'] == 'revision' for e in store.events(task_id)),
                             'retries': sum(e['kind'] == 'retry' for e in store.events(task_id)),
                             'qa': store.stage(task_id, 'qa'),
                             'evidence_search': store.stage(task_id, 'evidence_search')})
        step = 'langgraph'
        state = invoke_persisted(store, task_id, 'workflow', generation,
                                 build_workflow_graph(store, task_id, current), {'task_id': task_id})
        report = store.stage(task_id, 'report')
        if (not report or not Path(report['path']).is_file() or
                hashlib.sha256(Path(report['path']).read_bytes()).hexdigest() != report['sha256']):
            raise ValueError('报告缺失或被修改；请显式 --retry 重建报告。')
        status = state['status']
        qa_graph = store.stage(task_id, 'graph_qa')
        qa = store.stage(task_id, 'qa')
        if (qa_graph and qa_graph.get('next')) or (qa is not None and not qa.get('claims')):
            status = 'needs_attention'
        store.status(task_id, status)
        return {'task_id': task_id, 'status': status, 'report': report['path'],
                'links': store.stage(task_id, 'paper_links'), 'engine': 'langgraph'}
    except Exception as error:
        store.status(task_id, "failed")
        store.event(task_id, "failure", {"stage": step, "type": type(error).__name__, "message": str(error)[:500]})
        raise


class ResearchState(TypedDict, total=False):
    task_id: str
    last_node: str
    verify_required: bool
    status: str


def build_workflow_graph(store, task_id, current):
    """Each node calls real tools; graph state contains references, not papers."""
    task = store.get(task_id)
    spec = task['spec']
    out = store.task_dir(task_id)
    graph = StateGraph(ResearchState)

    def recorded(name, action):
        def node(state):
            mark_node(store, task_id, 'workflow', name, 'started')
            try:
                update = action(state) or {}
            except Exception:
                mark_node(store, task_id, 'workflow', name, 'failed')
                raise
            mark_node(store, task_id, 'workflow', name, 'completed')
            return {'last_node': name, **update}
        return node

    def ingest(state):
        if store.stage(task_id, 'ingest') is None or 'dependencies' not in store.stage(task_id, 'ingest'):
            store.save(task_id, 'ingest', current)
        return {'verify_required': spec['mode'] == 'full'}

    def links(state):
        from .paper_assets import inspect_links
        inspect_links(store, task_id)

    def audit(state):
        store.status(task_id, 'analyzing')
        result = store.stage(task_id, 'audit')
        if result is None:
            result = analyze(current['paper']['units'], [] if spec['mode'] == 'paper' else current['repo']['units'], spec)
            if spec['provider'] == 'api':
                if any(e['kind'] == 'api_dispatch' for e in store.events(task_id)):
                    raise ValueError('前次提取请求没有完整产物；费用可能已发生，不自动重发，请新建任务。')
                result['semantic_candidates'] = extract_candidates(spec, result['evidence'], store, task_id)
                result['provider'] = 'api_candidates+literal_audit'
            store.save(task_id, 'audit', result)
        write_json(out / 'evidence.json', result['evidence'])
        write_json(out / 'checks.json', result['checks'])
        write_json(out / 'retrieval.json', result['retrieval_trace'])

    def verify(state):
        run = store.stage(task_id, 'verify')
        if run is None:
            events = store.events(task_id)
            last_retry = max((e['seq'] for e in events if e['kind'] in ('retry', 'revision')), default=0)
            if any(e['kind'] == 'verification_started' and e['seq'] > last_retry for e in events):
                raise ValueError('前次验证可能已经执行但未完整保存；不自动重跑，请显式 --retry。')
            store.status(task_id, 'verifying')
            store.event(task_id, 'verification_started', {'backend': spec['verification']['backend']})
            attempt = sum(e['kind'] == 'verification_started' for e in store.events(task_id))
            run = execute_verification(spec, out / ('run-%02d' % attempt))
            run['input_versions'] = current['verification_inputs']
            store.save(task_id, 'verify', run)
        write_json(out / 'run.json', run)

    def report(state):
        path = out / 'report.md'
        path.write_text(render(task, current, store.stage(task_id, 'audit'), store.stage(task_id, 'verify'),
                               store.events(task_id), answer=store.stage(task_id, 'qa'),
                               paper_links=store.stage(task_id, 'paper_links'),
                               retrieval_result=store.stage(task_id, 'evidence_search')), encoding='utf-8')
        store.save(task_id, 'report', {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})

    def finish(state):
        run = store.stage(task_id, 'verify')
        return {'status': 'completed' if run is None or run.get('evaluation_completed') else 'needs_attention'}

    for name, action in [('ingest', ingest), ('paper_links', links), ('audit', audit),
                         ('verify', verify), ('report', report), ('finish', finish)]:
        graph.add_node(name, recorded(name, action))
    graph.add_edge(START, 'ingest')
    graph.add_edge('ingest', 'paper_links')
    graph.add_edge('paper_links', 'audit')
    graph.add_conditional_edges('audit', lambda state: 'verify' if state['verify_required'] else 'report',
                                {'verify': 'verify', 'report': 'report'})
    graph.add_edge('verify', 'report')
    graph.add_edge('report', 'finish')
    graph.add_edge('finish', END)
    return graph


def resume_task(store, task_id, retry=False, model_session=None):
    """CLI recovery includes a pending QA graph using saved public settings."""
    result = run_task(store, task_id, retry=retry)
    qa_graph = store.stage(task_id, 'graph_qa')
    if qa_graph and qa_graph.get('next'):
        from .model_config import ModelSession
        from .retrieval import RetrievalSession
        from .llm import answer_paper
        saved = store.stage(task_id, 'qa_config')
        if not saved:
            raise ValueError('QA恢复缺少公开模型配置；请建立新的问题任务。')
        session = ModelSession(store.root)
        profile = saved['profile']
        session.profiles[profile['provider']] = profile
        session.active = profile['provider']
        session.retrieval = RetrievalSession(store.root)
        # Do not save over the user's current model choice while recovering.
        session.retrieval.config = saved['retrieval_config']
        if model_session is not None:
            # Reuse a live credential only for the exact provider/endpoint it
            # was entered for. Share the live session's budget ledger as well.
            original = model_session.profiles.get(profile['provider'], {})
            if original.get('base_url') == profile['base_url']:
                key = model_session.keys.get(profile['provider'])
                if key:
                    session.keys[profile['provider']] = key
            session.calls = model_session.calls
            session.reservations = model_session.reservations
            session.usage = model_session.usage
            live_retrieval = getattr(model_session, 'retrieval', None)
            if live_retrieval is not None:
                session.retrieval.calls = live_retrieval.calls
                if all(live_retrieval.config[k] == session.retrieval.config[k] for k in ('provider', 'base_url')):
                    session.retrieval._key = live_retrieval.key()
        try:
            answer = answer_paper(store, task_id, session)
        except Exception:
            store.status(task_id, 'needs_attention')
            raise
        finally:
            if model_session is not None:
                model_session.calls = session.calls
                if getattr(model_session, 'retrieval', None) is not None:
                    model_session.retrieval.calls = session.retrieval.calls
        result = run_task(store, task_id)
        result.update(answer=answer, answer_status='answered' if answer['claims'] else 'insufficient_evidence')
    return result
