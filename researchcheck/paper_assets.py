"""Locate repository links in paper sources and export versioned full text.

Finding a GitHub link is not proof of an official implementation or a license.
Not finding one is not proof that the authors have not released their code.
"""
import hashlib
import html
import json
import os
import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from . import discovery
from .evidence import MAX_DOCUMENT_BYTES, _read_bounded
from .models import now
from .provider import NoRedirect

ASSET_VERSION = "paper-assets-v2-document-scope"
MAX_CANDIDATES = 100
MAX_EVIDENCE_PER_REPO = 5
_BREAK = r"[ \t]{0,8}(?:\r?\n[ \t]{0,8})?"
_GITHUB = re.compile(
    r"(?<![A-Za-z0-9_.:/@-])(?:https?://)?(?:www\.)?github\.com/" + _BREAK +
    r"([A-Za-z0-9-]{1,39})/" + _BREAK + r"([A-Za-z0-9_.-]{1,100})(?![A-Za-z0-9_.-])", re.IGNORECASE)
_RESERVED = {"about", "apps", "collections", "contact", "enterprise", "features",
             "issues", "join", "login", "marketplace", "new", "notifications",
             "orgs", "pricing", "pulls", "search", "security", "sessions",
             "settings", "site", "sponsors", "topics", "users"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _matches(text):
    for match in _GITHUB.finditer(text):
        owner, repo = match.group(1), match.group(2).rstrip(".,;:!?")
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        if (owner.lower() in _RESERVED or not owner[0].isalnum() or owner.endswith("-")
                or not repo or repo in (".", "..")):
            continue
        yield match, "https://github.com/" + owner + "/" + repo


def _context(text, start, end):
    # A bounded local context avoids treating every link in a minified document
    # as the authors' implementation merely because the document says "our code".
    return text[max(0, start - 180):end]


def _relation(context, raw_url):
    # Href values disappear if HTML is stripped first. Split at the actual raw
    # URL before stripping tags so a following paragraph cannot claim this link.
    prefix = context.rsplit(raw_url, 1)[0]
    boundaries = list(re.finditer(r"</?(?:p|li|section|tr)\b[^>]*>|\n[ \t]*\n", prefix, re.I))
    if boundaries:
        prefix = prefix[boundaries[-1].end():]
    prefix = re.sub(r"<[^>]*$", " ", prefix)
    visible = html.unescape(re.sub(r"<[^>]*>", " ", prefix))
    lower = visible.lower()
    # Do not attribute a local author claim across an intervening repository URL.
    before = re.split(r"github\.com/[^\s<>]+", lower)[-1]
    if re.search(r"\b(baseline|third.party|prior work|previous work|we adopt|we use)\b", before):
        return "mentioned"
    if (re.search(r"\b(?:our|we release (?:our )?)\s+(?:source\s+)?(?:code|implementation|repository)\b", before)
            or re.search(r"(?:我们的|本文的|本工作的)(?:代码|实现|仓库)", before)):
        return "author_claimed"
    return "uncertain"


def _evidence(path, version, text, start, end, raw_url, coordinate, line_offset=0, page=None):
    first = text.count("\n", 0, start) + 1
    last = text.count("\n", 0, end) + 1
    lines = text.splitlines()
    # Include one surrounding line, preserving an exact contiguous source slice.
    left, right = max(1, first - 1), min(len(lines), last + 1)
    locator = {"line_start": line_offset + left, "line_end": line_offset + right,
               "coordinate_system": coordinate}
    if page is not None:
        locator["page"] = page
    excerpt = "\n".join(lines[left - 1:right])
    if len(excerpt) > 4096:
        # Minified HTML commonly puts an entire paper on one line. An excerpt
        # must advertise exact character offsets instead of pretending it is a
        # complete source-line slice.
        char_start, char_end = max(0, start - 320), min(len(text), end + 320)
        excerpt = text[char_start:char_end]
        locator.update(line_start=line_offset + text.count("\n", 0, char_start) + 1,
                       line_end=line_offset + text.count("\n", 0, char_end) + 1,
                       coordinate_system="html_source_offsets" if coordinate == "html_source_lines" else "text_unit_offsets",
                       char_start=char_start, char_end=char_end, offset_unit="unicode_codepoints")
        if coordinate != "html_source_lines":
            locator["unit_line_start"] = line_offset + 1
    result = {"source_type": "paper", "path": str(path), "version": version,
              "locator": locator, "text": excerpt, "raw_url": raw_url}
    result["id"] = "link_" + _sha(json.dumps(result, sort_keys=True, ensure_ascii=False).encode())[:24]
    return result


class _DocumentProbe(HTMLParser):
    """Identify an actual structured paper container, not text in a comment."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.found = False

    def handle_starttag(self, tag, attrs):
        if tag in {"article", "main", "div", "section"}:
            classes = (dict(attrs).get("class") or "").split()
            self.found = self.found or "ltx_document" in classes


class _HTMLLinks(HTMLParser):
    HIDDEN = {"head", "script", "style", "template", "noscript"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr"}
    CHROME_CLASSES = {"arxiv-html-footer", "ltx_page_footer", "ltx_page_logo"}

    def __init__(self, text, emit, document_only=False):
        super().__init__(convert_charrefs=False)
        self.text = text
        self.emit = emit
        self.document_only = document_only
        self.frames = []
        self.offsets = [0]
        for match in re.finditer("\n", text):
            self.offsets.append(match.end())

    def _offset(self):
        line, column = self.getpos()
        return self.offsets[line - 1] + column

    def _start(self, tag, attrs, self_closing=False):
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        parent = self.frames[-1] if self.frames else {"inside": False, "hidden": False, "chrome": False}
        frame = {"tag": tag, "inside": parent["inside"] or "ltx_document" in classes,
                 "hidden": parent["hidden"] or tag in self.HIDDEN,
                 "chrome": parent["chrome"] or tag in {"nav", "footer"}
                 or attributes.get("role") in {"navigation", "contentinfo"}
                 or bool(classes & self.CHROME_CLASSES)}
        if tag not in self.VOID and not self_closing:
            self.frames.append(frame)
        if frame["hidden"] or (self.document_only and (not frame["inside"] or frame["chrome"])):
            return
        if tag != "a":
            return
        raw_tag = self.get_starttag_text()
        # Match the original attribute spelling to keep raw source coordinates.
        href = re.search(r"\bhref\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))", raw_tag, re.I)
        if href:
            group = next(i for i in (1, 2, 3) if href.group(i) is not None)
            value = href.group(group)
            if not re.match(r"(?:(?:https?:)?//)?(?:www\.)?github\.com/", value, re.I):
                return
            for match, url in _matches(value):
                start = self._offset() + href.start(group) + match.start()
                end = self._offset() + href.start(group) + match.end()
                self.emit(url, self.text[start:end], start, end)

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, self_closing=True)

    def handle_endtag(self, tag):
        for index in range(len(self.frames) - 1, -1, -1):
            if self.frames[index]["tag"] == tag:
                del self.frames[index:]
                break

    def handle_data(self, data):
        frame = self.frames[-1] if self.frames else {"inside": False, "hidden": False, "chrome": False}
        if frame["hidden"] or (self.document_only and (not frame["inside"] or frame["chrome"])):
            return
        offset = self._offset()
        for match, url in _matches(data):
            self.emit(url, match.group(0), offset + match.start(), offset + match.end())


def _source(store, task_id):
    task = store.get(task_id)
    ingest = store.stage(task_id, "ingest")
    if task["spec"].get("mode") not in ("paper", "audit", "full") or not ingest:
        raise ValueError("请选择已有论文快照的任务")
    path = Path(task["spec"]["paper"]).expanduser().absolute()
    if any(parent.is_symlink() for parent in (path,) + tuple(path.parents)):
        raise ValueError("论文路径不可经过符号链接")
    raw = _read_bounded(path, MAX_DOCUMENT_BYTES)
    if _sha(raw) != ingest["paper"]["version"]:
        raise ValueError("论文已变化，不能将旧版本的来源信息用于当前文件")
    return task, ingest, path, raw


def inspect_links(store, task_id):
    """Extract GitHub repository candidates without fetching or executing them."""
    task, ingest, path, raw = _source(store, task_id)
    version = _sha(raw)
    candidates, truncated = {}, False
    scope_warning = None
    scope = "extracted_paper_text"

    def collect(url, evidence, context):
        nonlocal truncated
        identity = url.lower()
        if identity not in candidates:
            if len(candidates) >= MAX_CANDIDATES:
                truncated = True
                return
            candidates[identity] = {"url": url, "relation": "uncertain", "evidence": [],
                                    "verification": "not_checked", "license_status": "unknown"}
        candidate = candidates[identity]
        relation = _relation(context, evidence["raw_url"])
        priority = {"uncertain": 0, "mentioned": 1, "author_claimed": 2}
        if priority[relation] > priority[candidate["relation"]]:
            candidate["relation"] = relation
        retained = candidate["evidence"]
        duplicate = next((e for e in retained if e["id"] == evidence["id"]), None)
        if duplicate is not None:
            if priority[relation] > priority[duplicate["relation"]]:
                duplicate["relation"] = relation
        elif len(retained) < MAX_EVIDENCE_PER_REPO:
            retained.append(dict(evidence, relation=relation))
        else:
            # If a later occurrence contains the authors' claim, retain its
            # supporting quote even when earlier mentions exhausted the cap.
            weakest = min(range(len(retained)), key=lambda i: priority[retained[i]["relation"]])
            if priority[relation] > priority[retained[weakest]["relation"]]:
                retained[weakest] = dict(evidence, relation=relation)

    if path.suffix.lower() in (".html", ".htm"):
        text = raw.decode("utf-8")
        probe = _DocumentProbe()
        probe.feed(text)
        probe.close()
        scope = "ltx_document" if probe.found else "html_visible_content"
        if not probe.found:
            scope_warning = "HTML没有可确认的ltx_document论文主体结构；已扫描可见内容，候选可能包含网页服务链接。"

        def emit(url, raw_url, start, end):
            collect(url, _evidence(path, version, text, start, end, raw_url, "html_source_lines"),
                    _context(text, start, end))
        parser = _HTMLLinks(text, emit, document_only=probe.found)
        parser.feed(text)
        parser.close()
    else:
        for unit in ingest["paper"]["units"]:
            text = unit["text"]
            for match, url in _matches(text):
                locator = unit["locator"]
                evidence = _evidence(path, version, text, match.start(), match.end(), match.group(0),
                                     locator.get("coordinate_system", "source_lines"),
                                     locator["line_start"] - 1, locator.get("page"))
                collect(url, evidence, _context(text, match.start(), match.end()))
    warnings = ["未找到链接不等于未开源；候选可能是引用或基线项目。",
                "author_claimed 仅代表原文附近有作者代码声明，不等于已核实官方实现或开源许可证。"]
    if scope_warning:
        warnings.append(scope_warning)
    if truncated:
        warnings.append("候选超过100个，已截断；未检索到的结果仍为未知。")
    result = {"status": "candidates_found" if candidates else "not_found", "source_sha": version,
              "source_id": task["spec"].get("source", {}).get("id"), "scanner_version": ASSET_VERSION,
              "scope": scope,
              "checked_at": now(), "candidates": sorted(candidates.values(), key=lambda c: c["url"].lower()),
              "warnings": warnings}
    artifact = store.task_dir(task_id) / "github-links.json"
    # Artifacts are internal task outputs; their identity is also persisted in SQLite.
    artifact.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["artifact"] = str(artifact)
    store.save(task_id, "paper_links", result)
    return result


def verify_repo(url):
    """Optionally inspect a public GitHub API record, without tokens or cloning.

    Unavailable/404/rate-limited endpoints remain unknown, including license.
    """
    matches = list(_matches(url)) if isinstance(url, str) else []
    if len(matches) != 1 or matches[0][0].group(0) != url or matches[0][1] != url:
        raise ValueError("需要标准的 https://github.com/owner/repo 候选地址")
    owner_repo = url[len("https://github.com/"):]
    result = {"url": url, "checked_at": now(), "status": "unknown", "license_status": "unknown",
              "license_spdx": None, "official_implementation": "unverified"}
    request = urllib.request.Request("https://api.github.com/repos/" + owner_repo,
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": "ResearchCheck/0.1"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=10) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("GitHub返回过大")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("private") is not False:
            raise ValueError("无法确认公共仓库身份")
        if str(data.get("full_name", "")).lower() != owner_repo.lower():
            raise ValueError("GitHub返回身份不一致")
        result["status"] = "public_repository"
        license_info = data.get("license")
        if isinstance(license_info, dict) and license_info.get("spdx_id") not in (None, "NOASSERTION"):
            result["license_spdx"] = license_info["spdx_id"]
            result["license_status"] = "declared_license"
        result["archived"] = data.get("archived")
        result["note"] = "只核查公共仓库及API声明的许可证；未证明是论文官方实现或可以复现。"
    except (OSError, ValueError, TypeError, KeyError):
        result["note"] = "本次无法确认：可能因网络、限流、权限、重命名或地址不可用；不能据此断言未开源。"
    return result


def _export_directory(destination):
    path = Path(destination).expanduser().absolute()
    if any(parent.is_symlink() for parent in (path,) + tuple(path.parents)):
        raise ValueError("保存目录不可经过符号链接")
    if path.exists() and not path.is_dir():
        raise ValueError("保存位置必须为目录")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_exclusive(path, raw):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        # O_EXCL proves this function created the path; do not leave a partial
        # file if write/fsync fails before the caller can register it for cleanup.
        path.unlink(missing_ok=True)
        raise


def export_paper(store, task_id, destination, format="original"):
    """Export into a user-chosen directory; never overwrite an existing file.

    Original HTML remains HTML. PDF export downloads the exact locked arXiv
    version only when the local snapshot is not already a PDF.
    """
    task, ingest, source_path, raw = _source(store, task_id)
    if format not in ("original", "pdf"):
        raise ValueError("导出格式必须是 original 或 pdf")
    source = task["spec"].get("source", {})
    source_id = source.get("id")
    suffix = source_path.suffix.lower()
    source_url = source.get("fulltext_url")
    downloaded = False
    if suffix not in (".html", ".htm", ".md", ".markdown", ".txt", ".pdf"):
        raise ValueError("不支持导出该文件类型")
    if format == "pdf" and suffix != ".pdf":
        if not isinstance(source_id, str) or not discovery.ID.fullmatch(source_id) or not re.search(r"v\d+$", source_id):
            raise ValueError("没有锁定版本的 arXiv ID，不能自动下载对应 PDF；可选择导出原始文件")
        raw, source_url = discovery.fetch("https://arxiv.org/pdf/" + source_id)
        suffix, downloaded = ".pdf", True
    if len(raw) > MAX_DOCUMENT_BYTES or (suffix == ".pdf" and not raw.startswith(b"%PDF-")):
        raise ValueError("下载内容不是 PDF 或文件超过大小限制，未保存")
    digest = _sha(raw)
    # Never interpolate paper titles into a filename. Slashes in old arXiv IDs
    # are normalized to hyphens after validation; unknown IDs use content hash.
    stem = source_id.replace("/", "-") if isinstance(source_id, str) and discovery.ID.fullmatch(source_id) else "local"
    name = "paper-" + stem + "-" + digest[:12] + suffix
    directory = _export_directory(destination)
    target = directory / name
    metadata_path = directory / (name + ".source.json")
    if target.exists() or target.is_symlink() or metadata_path.exists() or metadata_path.is_symlink():
        raise ValueError("目标文件或来源记录已存在，未覆盖；请选择其他目录")
    metadata = {"task_id": task_id, "format": suffix.lstrip("."), "source_url": source_url,
                "source_id": source_id, "sha256": digest, "original_snapshot_sha256": ingest["paper"]["version"],
                "downloaded_pdf": downloaded, "exported_at": now(), "bytes": len(raw),
                "note": "导出全文文件；不意味着解析或论文结论已经验证。"}
    created = []
    try:
        _write_exclusive(target, raw)
        created.append(target)
        if _sha(_read_bounded(target, MAX_DOCUMENT_BYTES)) != digest:
            raise ValueError("导出文件哈希不匹配")
        _write_exclusive(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
        created.append(metadata_path)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    result = {**metadata, "path": str(target), "metadata_path": str(metadata_path)}
    store.event(task_id, "paper_exported", result)
    return result
