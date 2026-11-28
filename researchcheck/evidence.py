"""Bounded local text ingestion and lexical evidence retrieval.

This module never imports or executes analyzed source code. Line locations are
one-based and inclusive; HTML lines refer to extracted visible text, PDF lines
to extracted text on the stated page. PDF extraction is not visual parsing.
"""

import hashlib
import json
import logging
import math
import os
import re
import stat
import subprocess
import tempfile
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, List, Optional

import jieba


PARSER_VERSION = "text-v1.0"
MAX_DOCUMENT_BYTES = 32 * 1024 * 1024
MAX_REPO_FILE_BYTES = 1024 * 1024
MAX_REPO_FILES = 2000
MAX_REPO_BYTES = 32 * 1024 * 1024
MAX_REPO_ENTRIES = 10000
MAX_PDF_PAGES = 500
CHUNK_LINES = 32
CHUNK_OVERLAP = 6
TEXT_SUFFIXES = {
    ".py", ".md", ".markdown", ".txt", ".rst", ".toml", ".json", ".jsonl",
    ".yaml", ".yml", ".ini", ".cfg", ".sh", ".bash", ".zsh", ".r",
    ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".c", ".cpp",
    ".h", ".rs", ".go", ".java", ".sql", ".xml", ".dockerfile",
}
EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", ".cache", ".mypy_cache", ".pytest_cache", "dist",
    "build", ".aws", ".ssh", ".gnupg", ".codex", ".agents", ".researchcheck",
}
SENSITIVE_NAMES = {
    "credentials", "credentials.json", "credential.json", "secrets.json",
    "secrets.yaml", "secrets.yml", "id_rsa", "id_ed25519", ".netrc",
    ".npmrc", ".pypirc", "authorized_keys", "known_hosts",
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _unit(source_type: str, path: str, version: str, text: str,
          line_start: int, line_end: int, section: str = "",
          page: Optional[int] = None, coordinate_system: str = "source_lines") -> dict:
    locator = {"line_start": line_start, "line_end": line_end,
               "section": section, "coordinate_system": coordinate_system}
    if page is not None:
        locator["page"] = page
    unit = {"source_type": source_type, "path": path, "version": version,
            "locator": locator, "text": text}
    unit["id"] = "ev_" + _digest(_json_bytes(unit))[:24]
    return unit


def _chunks(text: str, source_type: str, path: str, version: str,
            page: Optional[int] = None, coordinate_system: str = "source_lines") -> List[dict]:
    lines = text.splitlines()
    if not lines or not text.strip():
        return []
    # Do not let overlap cross Markdown section boundaries. This makes section
    # filters useful while preserving exact, contiguous line slices.
    sections = []
    start, section = 0, ""
    for i, line in enumerate(lines):
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading:
            if i > start:
                sections.append((start, i, section))
            start, section = i, heading.group(1)
    sections.append((start, len(lines), section))
    result = []
    for section_start, section_end, section in sections:
        start = section_start
        while start < section_end:
            end = min(start + CHUNK_LINES, section_end)
            excerpt = "\n".join(lines[start:end])
            if excerpt.strip():
                result.append(_unit(source_type, path, version, excerpt,
                                    start + 1, end, section, page, coordinate_system))
            if end == section_end:
                break
            start = end - CHUNK_OVERLAP
    return result


class _VisibleHTML(HTMLParser):
    BLOCKS = {"p", "div", "article", "section", "main", "header", "footer",
              "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
              "br", "tr", "pre", "blockquote", "table", "hr"}
    HIDDEN = {"script", "style", "template", "noscript", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = []
        self.has_table = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.has_table = True
        if self.hidden or tag in self.HIDDEN:
            # Track only nested non-void elements while hidden.
            if tag not in {"br", "hr", "img", "input", "meta", "link", "source", "wbr"}:
                self.hidden.append(tag)
            return
        if tag in self.BLOCKS:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_startendtag(self, tag, attrs):
        if not self.hidden and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag in self.hidden:
                index = len(self.hidden) - 1 - self.hidden[::-1].index(tag)
                del self.hidden[index:]
            return
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def visible_text(self):
        return "\n".join(line.strip() for line in "".join(self.parts).splitlines()
                         if line.strip())


def _read_bounded(path: Path, max_bytes: int) -> bytes:
    # Reject the actual file being a link. Repository traversal also rejects
    # linked directories, so it cannot escape through an ancestor there.
    if path.is_symlink():
        raise ValueError("Symlink inputs are not accepted: {}".format(path))
    if not path.is_file():
        raise ValueError("Expected a regular file: {}".format(path))
    # O_NOFOLLOW closes the check/open race for the leaf file. O_NONBLOCK
    # prevents a substituted FIFO from hanging the reader; fstat then rejects
    # everything except a regular file before any read.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Expected a regular file: {}".format(path))
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("File exceeds byte limit ({}): {}".format(max_bytes, path))
    return raw


def _parser_key(suffix: str) -> str:
    if suffix != ".pdf":
        return PARSER_VERSION
    try:
        import pypdf
    except ImportError as exc:
        raise RuntimeError("Text PDF support requires the optional pypdf package; "
                           "install researchcheck[pdf] or provide Markdown/HTML.") from exc
    return PARSER_VERSION + "/pypdf=" + str(getattr(pypdf, "__version__", "unknown"))


def _write_cache(path: Path, data: dict):
    if path.parent.is_symlink():
        raise ValueError("Cache directory cannot be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix=".parse-", delete=False) as stream:
            name = stream.name
            json.dump(data, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


def parse_document(path: Path, cache_dir: Optional[Path] = None) -> dict:
    """Parse local Markdown/text/HTML or a text PDF, retaining source locations.

    Cache identity includes parser version, file bytes, input path and format.
    Parsing failures never become invented evidence. Empty/unsupported PDF pages
    are warnings; no OCR, formula reconstruction or table inference is performed.
    """
    path = Path(path).expanduser().absolute()
    suffix = path.suffix.lower()
    if suffix not in {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}:
        raise ValueError("Unsupported paper format: {}".format(suffix))
    raw = _read_bounded(path, MAX_DOCUMENT_BYTES)
    version = _digest(raw)
    parser = _parser_key(suffix)
    identity = {"parser": parser, "version": version, "path": str(path), "suffix": suffix}
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir).expanduser().absolute()
        if cache_dir.is_symlink():
            raise ValueError("Cache directory cannot be a symlink")
        cache_path = cache_dir / (_digest(_json_bytes(identity)) + ".json")
        if cache_path.is_file() and not cache_path.is_symlink():
            try:
                cached = json.loads(_read_bounded(cache_path, 128 * 1024 * 1024).decode("utf-8"))
                if (cached.get("identity") == identity
                        and isinstance(cached.get("result", {}).get("units"), list)
                        and isinstance(cached.get("result", {}).get("warnings"), list)):
                    result = cached["result"]
                    result["cache_hit"] = True
                    return result
            except (ValueError, OSError, UnicodeError, AttributeError):
                pass  # Interrupted/corrupt cache is a miss; source remains authoritative.
    warnings, units = [], []
    if suffix == ".pdf":
        import io
        from pypdf import PdfReader
        try:
            reader = PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                raise ValueError("Encrypted PDF is unsupported")
            page_count = len(reader.pages)
            if page_count > MAX_PDF_PAGES:
                raise ValueError("PDF exceeds page limit ({})".format(MAX_PDF_PAGES))
        except Exception as exc:
            raise ValueError("Cannot parse PDF: {}".format(exc)) from exc
        warnings.append("PDF: text extraction only; equations, tables, reading order and "
                        "scanned regions are not reliably verified. Check the original page.")
        for page_no, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                warnings.append("PDF page {} extraction failed ({}); no evidence generated."
                                .format(page_no, type(exc).__name__))
                continue
            if not text.strip():
                warnings.append("PDF page {} has no extractable text; possible scanned/blank "
                                "page, unsupported for content claims.".format(page_no))
                continue
            units.extend(_chunks(text, "paper", str(path), version, page_no, "page_text_lines"))
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Input must be UTF-8; no lossy text replacement is performed") from exc
        if "\x00" in text:
            raise ValueError("Binary/NUL content is not accepted as text")
        coordinate_system = "source_lines"
        if suffix in {".html", ".htm"}:
            parser_html = _VisibleHTML()
            parser_html.feed(text)
            parser_html.close()
            text = parser_html.visible_text()
            coordinate_system = "extracted_html_lines"
            warnings.append("HTML line numbers refer to extracted visible text, not HTML source; "
                            "script/style/template content was excluded.")
            if parser_html.has_table:
                warnings.append("HTML contains a table: flattened cell text is available, but "
                                "table structure and row/column semantics are not verified.")
        elif re.search(r"(?m)^\s*\|?.*\|.*\n\s*\|?\s*:?-{3,}", text):
            warnings.append("Markdown contains table syntax: raw text is preserved, but table "
                            "structure and row/column semantics are not verified.")
        if re.search(r"\$[^$\n]+\$|\\\(|\\\[|\\begin\{(?:equation|align|math)", text):
            warnings.append("Possible mathematical markup: raw text is preserved; formula "
                            "meaning and extraction completeness are not verified.")
        units = _chunks(text, "paper", str(path), version, coordinate_system=coordinate_system)
    if not units:
        warnings.append("No usable text evidence found; do not infer missing content.")
    result = {"version": version, "units": units, "warnings": warnings,
              "cache_hit": False, "parser_version": parser}
    if cache_path is not None:
        _write_cache(cache_path, {"identity": identity, "result": result})
    return result


def _sensitive(path: Path) -> bool:
    name = path.name.lower()
    return (name in SENSITIVE_NAMES or name.startswith(".env")
            or name.endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
            or any(word in name for word in ("credentials", "private_key", "api_key", "secret")))


def _git_metadata(repo: Path):
    env = {"PATH": os.defpath, "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_OPTIONAL_LOCKS": "0"}
    base = ["git", "--no-pager", "-c", "core.fsmonitor=false", "-c",
            "core.hooksPath=" + os.devnull, "-C", str(repo)]
    try:
        commit = subprocess.run(base + ["rev-parse", "--verify", "HEAD"],
                                env=env, capture_output=True, text=True, timeout=5,
                                check=True).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            return None, True
        status = subprocess.run(base + ["status", "--porcelain", "--untracked-files=normal"],
                                env=env, capture_output=True, text=True, timeout=5,
                                check=True)
        return commit, bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, True


def repo_units(repo: Path) -> dict:
    """Index bounded text/code files, never following links or executing code.

    tree_hash identifies indexed paths and bytes, including uncommitted changes.
    It is not a complete filesystem or Git tree hash: secrets, ignored generated
    folders, binary/oversize files and links are intentionally outside its scope.
    """
    repo = Path(repo).expanduser().absolute()
    if repo.is_symlink() or not repo.is_dir():
        raise ValueError("Repository must be a real directory, not a symlink")
    version, dirty = _git_metadata(repo)
    warnings = ["Repository index excludes secret-named files, symlinks, binaries, "
                "generated directories and files over {} bytes; tree_hash covers indexed "
                "paths and contents only.".format(MAX_REPO_FILE_BYTES)]
    if version is None:
        warnings.append("No readable Git HEAD: repository version is unknown; indexed tree hash is retained.")
    units, content_hashes, walk_errors = [], [], []
    total_bytes, file_count, scanned_entries, truncated = 0, 0, 0, False
    for directory, dirs, filenames in os.walk(str(repo), followlinks=False, onerror=walk_errors.append):
        current = Path(directory)
        scanned_entries += len(dirs) + len(filenames)
        if scanned_entries > MAX_REPO_ENTRIES:
            truncated = True
            break
        kept = []
        for name in sorted(dirs):
            child = current / name
            if child.is_symlink():
                warnings.append("Skipped symlink directory: {}".format(child.relative_to(repo)))
            elif name not in EXCLUDED_DIRS and not _sensitive(child):
                kept.append(name)
        dirs[:] = kept
        for name in sorted(filenames):
            path = current / name
            relative = path.relative_to(repo).as_posix()
            if path.is_symlink():
                warnings.append("Skipped symlink file: {}".format(relative))
                continue
            if _sensitive(path):
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES and name.lower() not in {
                "readme", "license", "makefile", "dockerfile", "requirements.txt"
            }:
                continue
            if file_count >= MAX_REPO_FILES:
                truncated = True
                break
            try:
                raw = _read_bounded(path, MAX_REPO_FILE_BYTES)
            except (ValueError, OSError):
                warnings.append("Skipped unreadable/non-regular/oversize file: {}".format(relative))
                continue
            if total_bytes + len(raw) > MAX_REPO_BYTES:
                truncated = True
                break
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                warnings.append("Skipped non-UTF-8 file: {}".format(relative))
                continue
            if "\x00" in text:
                warnings.append("Skipped binary/NUL file: {}".format(relative))
                continue
            file_hash = _digest(raw)
            content_hashes.append({"path": relative, "sha256": file_hash})
            total_bytes += len(raw)
            file_count += 1
            # Use content identity in each unit; repo commit is an additional
            # snapshot identity, not a substitute for dirty-file provenance.
            file_units = _chunks(text, "code", relative, file_hash)
            for unit in file_units:
                unit["repo_commit"] = version
            units.extend(file_units)
        if truncated:
            break
    if walk_errors:
        truncated = True
        warnings.append("Repository traversal could not read {} directories; index is incomplete."
                        .format(len(walk_errors)))
    if truncated:
        warnings.append("Repository index was truncated by limits ({} files, {} bytes, {} "
                        "directory entries); absence of a hit is not evidence of absence."
                        .format(MAX_REPO_FILES, MAX_REPO_BYTES, MAX_REPO_ENTRIES))
    tree_hash = _digest(_json_bytes(sorted(content_hashes, key=lambda item: item["path"])))
    return {"version": version, "tree_hash": tree_hash, "dirty": dirty, "units": units,
            "warnings": warnings, "indexed_files": file_count, "indexed_bytes": total_bytes,
            "truncated": truncated, "index_version": PARSER_VERSION}


CHINESE_RETRIEVAL_TERMS = (
    "智能体", "长期记忆", "检索增强生成", "向量检索", "重排", "提示词", "消融实验",
)


@lru_cache(maxsize=1)
def _chinese_tokenizer():
    # A private tokenizer prevents other libraries' user dictionaries changing
    # retrieval. Its dictionary is bundled with the pinned dependency.
    jieba.setLogLevel(logging.WARNING)
    tokenizer = jieba.Tokenizer()
    for word in CHINESE_RETRIEVAL_TERMS:
        tokenizer.add_word(word, freq=100000)
    return tokenizer


def _terms(text: str) -> List[str]:
    """Identifiers + identifier parts and local Jieba Chinese search tokens."""
    result = []
    for word in re.findall(r"[a-zA-Z0-9_]+|[\u3400-\u9fff]+", text.lower()):
        if re.search(r"[\u3400-\u9fff]", word):
            result.extend(_chinese_tokenizer().cut_for_search(word, HMM=False))
        else:
            result.append(word)
            if "_" in word:
                result.extend(part for part in word.split("_") if part)
    return result


QUERY_STOPWORDS = frozenset({
    "please", "the", "an", "is", "are", "was", "were", "do", "does", "did",
    "how", "what", "which",
    "你", "您", "我", "啊", "呀", "呢", "吗", "吧", "的", "了", "嗯", "呃",
})
# Split before Chinese segmentation; never join across removed phrases.
QUERY_STOP_PHRASES = ("可不可以", "请帮我", "能不能", "麻烦你", "请问", "请你", "帮我", "怎么", "如何")
_QUERY_STOP_PHRASE_RE = re.compile("|".join(map(re.escape, QUERY_STOP_PHRASES)))


def _query_terms(text: str) -> List[str]:
    """Query-only filtering, preserving negation, numbers and code identifiers.

    Source text and BM25 lengths remain intact. This is not semantic extraction.
    """
    result = []
    for word in re.findall(r"[a-zA-Z0-9_]+|[\u3400-\u9fff]+", text.lower()):
        if "_" in word:
            result.extend(_terms(word))
        elif re.search(r"[\u3400-\u9fff]", word):
            for part in _QUERY_STOP_PHRASE_RE.split(word):
                result.extend(term for term in _terms(part) if term not in QUERY_STOPWORDS)
        elif word not in QUERY_STOPWORDS:
            result.append(word)
    return result


def search(units: Iterable[dict], query: str, limit: int = 4,
           source_type: Optional[str] = None, section: Optional[str] = None,
           version: Optional[str] = None, path: Optional[str] = None) -> List[dict]:
    """Deterministic BM25-style keyword retrieval, with exact metadata filters.

    Returns only positive lexical matches and never claims semantic relevance.
    The returned dictionaries are copies of source units plus a numeric score.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or not 0 <= limit <= 100:
        raise ValueError("limit must be an integer in [0, 100]")
    if limit == 0:
        return []
    query_terms = set(_query_terms(query))
    if not query_terms:
        return []
    candidates = [unit for unit in units
                  if (source_type is None or unit.get("source_type") == source_type)
                  and (section is None or unit.get("locator", {}).get("section") == section)
                  and (version is None or unit.get("version") == version)
                  and (path is None or unit.get("path") == path)]
    if not candidates:
        return []
    counts = [Counter(_terms(unit["text"])) for unit in candidates]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) or 1
    df = {term: sum(term in count for count in counts) for term in query_terms}
    results = []
    for unit, count, length in zip(candidates, counts, lengths):
        score = 0.0
        for term in query_terms:
            frequency = count[term]
            if not frequency:
                continue
            idf = math.log(1 + (len(candidates) - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average))
        if score > 0:
            result = dict(unit)
            result["score"] = round(score, 8)
            results.append(result)
    results.sort(key=lambda item: (-item["score"], item["path"],
                                   item["locator"].get("page", 0),
                                   item["locator"]["line_start"], item["id"]))
    return results[:limit]


def expand_context(units: Iterable[dict], hit: dict, before: int = 1, after: int = 1) -> dict:
    """Merge contiguous neighboring chunks from the same source/page/version.

    Overlap is removed using source line coordinates. A discontinuity stops the
    expansion; the function never manufactures text across missing page regions.
    """
    if (not isinstance(before, int) or isinstance(before, bool)
            or not isinstance(after, int) or isinstance(after, bool)
            or not 0 <= before <= 5 or not 0 <= after <= 5):
        raise ValueError("Context expansion is bounded to five chunks per side")
    neighbors = sorted(
        [unit for unit in units
         if all(unit.get(key) == hit.get(key) for key in ("source_type", "path", "version"))
         and unit["locator"].get("page") == hit["locator"].get("page")
         and unit["locator"].get("section") == hit["locator"].get("section")
         and unit["locator"].get("coordinate_system") == hit["locator"].get("coordinate_system")],
        key=lambda unit: unit["locator"]["line_start"])
    match = next((i for i, unit in enumerate(neighbors) if unit["id"] == hit["id"]), None)
    if match is None:
        raise ValueError("Hit does not belong to these evidence units")
    selected = neighbors[max(0, match - before): match + after + 1]
    lines = {}
    for unit in selected:
        for offset, line in enumerate(unit["text"].splitlines()):
            line_no = unit["locator"]["line_start"] + offset
            if line_no in lines and lines[line_no] != line:
                raise ValueError("Conflicting text for the same source line")
            lines[line_no] = line
    start, end = min(lines), max(lines)
    if len(lines) != end - start + 1:
        raise ValueError("Cannot expand across unavailable source lines")
    merged = _unit(hit["source_type"], hit["path"], hit["version"],
                   "\n".join(lines[i] for i in range(start, end + 1)), start, end,
                   hit["locator"].get("section", ""), hit["locator"].get("page"),
                   hit["locator"].get("coordinate_system", "source_lines"))
    merged["parent_ids"] = [unit["id"] for unit in selected]
    if "repo_commit" in hit:
        merged["repo_commit"] = hit["repo_commit"]
    return merged
