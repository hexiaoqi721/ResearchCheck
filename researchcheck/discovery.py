"""Title discovery and bounded acquisition of public arXiv full text.

Metadata/abstracts are never substituted for full text. No model or key needed.
"""
import difflib
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .evidence import parse_document
from .models import now
from .report import write_json

HOSTS = {"export.arxiv.org", "arxiv.org", "www.arxiv.org", "ar5iv.labs.arxiv.org"}
MAX_BYTES = 24 * 1024 * 1024
ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")


def validate_url(url):
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or p.hostname not in HOSTS or p.username or p.password or p.port not in (None, 443):
        raise ValueError("仅允许 HTTPS arXiv/Ar5iv 公共来源")
    return url


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, limit=MAX_BYTES):
    validate_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "ResearchCheck/0.1 (academic fulltext reader)",
                                                   "Accept-Encoding": "identity"})
    with urllib.request.build_opener(Redirects()).open(request, timeout=25) as response:
        final = validate_url(response.geturl())
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("下载超过大小限制")
        return data, final


def normalized(title):
    return " ".join(re.findall(r"\w+", title.casefold()))


def parse_feed(raw, title):
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("不接受含外部实体的元数据")
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    results = []
    for e in root.findall("a:entry", ns):
        identifier = (e.findtext("a:id", "", ns).split("/abs/")[-1])
        if not ID.fullmatch(identifier):
            continue
        name = " ".join(e.findtext("a:title", "", ns).split())
        results.append({"id": identifier, "title": name,
                        "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
                        "published": e.findtext("a:published", "", ns),
                        "updated": e.findtext("a:updated", "", ns),
                        "abstract": e.findtext("a:summary", "", ns).strip(),
                        "landing_url": "https://arxiv.org/abs/" + identifier,
                        "title_similarity": difflib.SequenceMatcher(None, normalized(title), normalized(name)).ratio()})
    return sorted(results, key=lambda c: (-c["title_similarity"], c["id"]))


def discover(title):
    if not isinstance(title, str) or not title.strip() or len(title) > 500:
        raise ValueError("请输入 1..500 字符的论文标题或 arXiv ID")
    if ID.fullmatch(title):
        params = {"id_list": title}
    else:
        # Strip API query operators supplied as part of an untrusted title.
        words = re.findall(r"\w+", title)
        if not words:
            raise ValueError("标题必须含文字")
        params = {"search_query": 'ti:"' + " ".join(words) + '"', "max_results": "5"}
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    raw, final = fetch(url, 2 * 1024 * 1024)
    return {"query": title, "searched_at": now(), "metadata_url": final,
            "candidates": parse_feed(raw, title)}


def choose(search, selected=None):
    candidates = search["candidates"]
    if selected:
        for c in candidates:
            if c["id"] == selected:
                return c
        raise ValueError("--select 必须是本次候选中的完整 arXiv ID（含版本）")
    exact = [c for c in candidates if normalized(c["title"]) == normalized(search["query"])]
    if ID.fullmatch(search["query"]) and len(candidates) == 1:
        expected, actual = search['query'], candidates[0]['id']
        same_identity = (actual == expected if re.search(r'v\d+$', expected) else
                         re.sub(r'v\d+$', '', actual) == expected)
        if not same_identity:
            raise ValueError('来源返回的论文ID或版本与请求不匹配，已停止；未获取全文或调用问答模型。')
        return candidates[0]
    if len(exact) == 1:
        return exact[0]
    return None  # title ambiguity must not silently choose an unrelated work


def acquire(candidate, root):
    identifier = candidate["id"]
    if not ID.fullmatch(identifier):
        raise ValueError("无效 arXiv ID")
    folder = Path(root) / hashlib.sha256(identifier.encode()).hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    urls = [("html", "https://arxiv.org/html/" + identifier),
            ("html", "https://ar5iv.labs.arxiv.org/html/" + identifier),
            ("pdf", "https://arxiv.org/pdf/" + identifier)]
    for kind, url in urls:
        try:
            raw, final = fetch(url)
            if kind == "html":
                text = raw.decode("utf-8")
                if not re.search(r'class=["\x27][^"\x27]*\bltx_document\b', text):
                    raise ValueError("不是可确认的论文全文 HTML（可能为摘要/错误页）")
            elif not raw.startswith(b"%PDF-"):
                raise ValueError("返回内容不是 PDF")
            sha = hashlib.sha256(raw).hexdigest()
            path = folder / (sha + "." + kind)
            path.write_bytes(raw)
            parsed = parse_document(path)
            if not parsed["units"] or sum(len(u["text"]) for u in parsed["units"]) < 1000:
                raise ValueError("全文未提取到足够可读文字")
            source = {**candidate, "retrieved_at": now(), "requested_url": url, "fulltext_url": final,
                      "sha256": sha, "coverage": "fulltext_acquired_not_all_claims_verified",
                      "format": kind, "warnings": parsed["warnings"], "failed_attempts": errors}
            write_json(folder / "source.json", source)
            return path.resolve(), source
        except (OSError, ValueError, ImportError) as error:
            errors.append({"url": url, "error": str(error)[:300]})
    write_json(folder / "unavailable.json", {**candidate, "coverage": "metadata_only", "attempts": errors})
    raise ValueError("未获得可解析全文，不能声称已阅读。详情：" + str(folder / "unavailable.json") +
                     "；PDF 解析需要安装可选 pypdf 依赖。")


def read_title(title, store, question, selected=None, search_only=False, select_candidate=None, model_session=None, progress=None, preferences=None, before_read=None):
    from .models import load_spec
    from .workflow import run_task
    search = discover(title)
    search_id = hashlib.sha256(json.dumps(search, sort_keys=True).encode()).hexdigest()[:20]
    folder = store.root / "discovery" / search_id
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "search.json", search)
    candidate = choose(search, selected)
    if not search_only and candidate is None and search["candidates"] and select_candidate is not None:
        candidate = select_candidate(search["candidates"])
        if candidate is not None:
            candidate = choose(search, candidate["id"])
    if search_only or candidate is None:
        return {"status": "candidates", **search, "next": "使用完整标题或 --select 候选ID；未获取全文"}
    if before_read is not None:
        before_read(candidate)
    if progress:
        progress('已定位：%s；正在获取并解析全文…' % candidate['title'])
    path, source = acquire(candidate, folder)
    spec = {"question": question, "paper": str(path), "mode": "paper", "provider": "offline",
            "source": source}
    if preferences is not None:
        spec['preferences'] = {k: preferences[k] for k in ('language', 'reading_depth') if k in preferences}
    if model_session is not None and model_session.profile is not None:
        spec['qa_model'] = dict(model_session.profile)
    write_json(folder / "task.json", spec)
    task = store.create(load_spec(folder / "task.json"))
    result = run_task(store, task["id"])
    if model_session is not None and model_session.profile is not None:
        from .llm import answer_paper
        if progress:
            progress('正在调用 %s 生成带原文引用的回答…' % model_session.profile['model'])
        try:
            result['answer'] = answer_paper(store, task['id'], model_session)
            result['answer_status'] = 'answered' if result['answer']['claims'] else 'insufficient_evidence'
            if not result['answer']['claims']:
                store.status(task['id'], 'needs_attention')
                result['status'] = 'needs_attention'
        except (ValueError, OSError) as error:
            result['model_error'] = str(error)
            result['answer_status'] = 'failed'
            store.status(task['id'], 'needs_attention')
            result['status'] = 'needs_attention'
        # Refresh the main report after QA so usage and linked evidence agree.
        from .report import render
        report = Path(result['report'])
        report.write_text(render(store.get(task['id']), store.stage(task['id'], 'ingest'),
                                 store.stage(task['id'], 'audit'), None, store.events(task['id']),
                                 answer=result.get('answer'), paper_links=store.stage(task['id'], 'paper_links')), encoding='utf-8')
        store.save(task['id'], 'report', {'path': str(report), 'sha256': hashlib.sha256(report.read_bytes()).hexdigest()})
    return {**result, "source": source, "paper": str(path),
            "reading_scope": "全文已获取并索引；离线规则提取，尚非模型语义解读"}
