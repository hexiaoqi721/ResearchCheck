"""Readable report copies with explicit replacement and per-file provenance.

Task artifacts remain immutable history in Store. This module publishes a small,
allowlisted set of review files; it never copies credentials, databases or code.
"""
import hashlib
import json
import os
import re
import stat
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path

from .models import now

MANIFEST = 'report-manifest.json'
GROUPS = {
    'report': ('report.md', 'checks.json', 'evidence.json', 'retrieval.json', 'run.json',
               'github-links.json', 'evidence_search.json'),
    'answer': ('answer.md', 'answer.json', 'qa_retrieval.json'),
}
ALLOWED = {name: group for group, names in GROUPS.items() for name in names}
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_DIRECTORIES = 1000


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _normalized_title(title):
    return ' '.join(unicodedata.normalize('NFKC', title).casefold().split())


def _folder_name(title):
    title = unicodedata.normalize('NFC', title)
    title = ''.join('_' if c in '/\\:*?"<>|' or unicodedata.category(c)[0] == 'C' else c
                    for c in title)
    title = ' '.join(title.split()).strip(' .')
    # Keep room for a version suffix inside a typical 255-byte filesystem limit.
    while len(title.encode('utf-8')) > 150:
        title = title[:-1]
    if not title or title in ('.', '..'):
        title = '未命名论文'
    if title.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL',
                                     *('COM%d' % i for i in range(1, 10)),
                                     *('LPT%d' % i for i in range(1, 10))}:
        title = '_' + title
    return title


def _safe_path(path):
    path = Path(os.path.abspath(Path(path).expanduser()))
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('报告路径不能包含符号链接')
    return path


def _root(store, report_root):
    # Store canonicalizes its state root. Do the same for light test/adaptor
    # stores; explicit user-selected output paths still reject symlink spelling.
    root = _safe_path(report_root if report_root is not None else Path(store.root).resolve() / 'reports')
    if root.exists() and not root.is_dir():
        raise ValueError('报告保存位置不是目录')
    return root


def _read(path, limit=MAX_FILE_BYTES):
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('报告文件不是普通文件或超过大小限制：' + path.name)
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('报告文件超过大小限制：' + path.name)
    return raw


def _manifest(directory):
    path = directory / MANIFEST
    if not path.exists() and not path.is_symlink():
        return None
    data = json.loads(_read(path, 512 * 1024))
    if (not isinstance(data, dict) or data.get('version') != 1
            or not isinstance(data.get('identity'), str)
            or not isinstance(data.get('title'), str)
            or not isinstance(data.get('files'), dict)
            or set(data['files']) - set(ALLOWED)):
        raise ValueError('报告来源清单格式无效')
    for name, entry in data['files'].items():
        if (not isinstance(entry, dict) or not re.fullmatch(r'[0-9a-f]{12}', entry.get('task_id', ''))
                or not re.fullmatch(r'[0-9a-f]{64}', entry.get('sha256', ''))):
            raise ValueError('报告来源清单条目无效：' + name)
    return data


def _paper(store, task_id):
    task = store.get(task_id)
    if not re.fullmatch(r'[0-9a-f]{12}', task_id):
        raise ValueError('报告任务ID无效')
    spec = task['spec']
    if spec.get('mode') not in ('paper', 'audit', 'full'):
        raise ValueError('目前只支持论文阅读或核验报告')
    source = spec.get('source') or {}
    title = source.get('title') or Path(spec['paper']).stem
    if not isinstance(title, str) or not title.strip():
        raise ValueError('论文标题无效')
    ingest = store.stage(task_id, 'ingest') or {}
    version = ingest.get('paper', {}).get('version') or source.get('sha256')
    if not version:
        raise ValueError('任务尚未解析论文，不能发布报告')
    # Pin both publisher ID and content version. Distinct versions never silently
    # replace each other, even if their human titles happen to be identical.
    identity = _sha(json.dumps({'id': source.get('id'), 'version': version},
                               sort_keys=True).encode('utf-8'))
    return task, title.strip(), identity


def _destination(root, title, identity):
    base = _folder_name(title)
    # Titles can change spelling/case between metadata responses. A stable
    # publisher/content identity reuses the original readable folder.
    if root.exists():
        with os.scandir(root) as entries:
            for count, entry in enumerate(entries):
                if count >= MAX_DIRECTORIES:
                    break
                if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    continue
                candidate = Path(entry.path)
                try:
                    previous = _manifest(candidate)
                except (ValueError, OSError):
                    continue
                if previous is not None and previous['identity'] == identity:
                    return candidate
    for name in (base, base + ' [' + identity[:12] + ']', base + ' [' + identity + ']'):
        directory = root / name
        if directory.is_symlink():
            raise ValueError('报告目录不能是符号链接')
        if not directory.exists():
            return directory
        if not directory.is_dir():
            continue
        old = _manifest(directory)
        if old is not None and old['identity'] == identity:
            return directory
    raise ValueError('报告目录存在身份冲突，请选择其他保存位置')


def _listing(directory, manifest):
    if not directory.exists():
        return []
    items = []
    # Do not traverse arbitrary user files or copy their contents.
    with os.scandir(directory) as entries:
        for entry in entries:
            if len(items) >= 100:
                items.append({'name': '……其余文件未展开', 'size': None, 'managed': False})
                break
            info = entry.stat(follow_symlinks=False)
            items.append({'name': entry.name, 'size': info.st_size,
                          'managed': bool(manifest and entry.name in manifest['files']),
                          'kind': 'symlink' if entry.is_symlink() else 'directory' if entry.is_dir(follow_symlinks=False) else 'file'})
    return sorted(items, key=lambda x: x['name'])


def _snapshot(directory):
    """Detect edits made after a conflict preview, without reading user files."""
    values = []
    for name in (*ALLOWED, MANIFEST):
        path = directory / name
        if path.exists() or path.is_symlink():
            info = path.lstat()
            values.append((name, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino))
    return _sha(json.dumps(values).encode('utf-8'))


def plan_reports(store, task_id, report_root=None):
    """Read-only publication preview. No destination directories are created."""
    task, title, identity = _paper(store, task_id)
    root = _root(store, report_root)
    directory = _destination(root, title, identity)
    old = _manifest(directory)
    source_dir = _safe_path(Path(store.root).resolve() / 'tasks' / task_id)
    files = []
    for name, group in ALLOWED.items():
        source = source_dir / name
        if source.is_symlink():
            raise ValueError('源报告不能是符号链接：' + name)
        if not source.exists():
            continue
        raw = _read(source)
        target = directory / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError('目标报告不是普通文件：' + name)
        files.append({'name': name, 'source': str(source), 'group': group,
                      'exists': target.exists(), 'size': len(raw), 'sha256': _sha(raw)})
    return {'task_id': task_id, 'title': title, 'identity': identity, 'root': str(root),
            'directory': str(directory), 'files': files, 'existing': _listing(directory, old),
            'existing_fingerprint': _snapshot(directory)}


def locate_reports(store, title, report_root=None):
    """Find prior readable reports by title before issuing a paid model request."""
    root = _root(store, report_root)
    if not root.exists():
        return []
    title = _normalized_title(title)
    found = []
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries):
            if count >= MAX_DIRECTORIES:
                break
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            directory = Path(entry.path)
            try:
                old = _manifest(directory)
            except (ValueError, OSError):
                continue
            if old is not None and _normalized_title(old['title']) == title:
                found.append({'title': old['title'], 'identity': old['identity'],
                              'root': str(root), 'directory': str(directory),
                              'existing': _listing(directory, old), 'manifest': old,
                              'existing_fingerprint': _snapshot(directory)})
                if len(found) >= 100:
                    break
    return sorted(found, key=lambda x: x['directory'])


def expand_selection(plan, names):
    """Keep a selected Markdown report and its structured sidecars together."""
    if isinstance(names, str):
        raise ValueError('请选择报告文件名列表')
    names = set(names)
    if names - set(ALLOWED):
        raise ValueError('选择包含未知报告文件')
    groups = {ALLOWED[name] for name in names if name in ('report.md', 'answer.md')}
    return [f['name'] for f in plan['files'] if f['name'] in names or f['group'] in groups]


def _atomic(path, raw):
    fd, temporary = tempfile.mkstemp(prefix='.report-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _publication_lock(root):
    import fcntl
    root = _safe_path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / '.report-library.lock'
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'r+b') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError('报告写入锁不是普通文件')
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('报告目录正在被另一个会话更新，请稍后重试') from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def publish_reports(store, task_id, plan, selected=None):
    """Publish selected report groups. None copies absent files, never overwrites.

    Explicit selection authorizes replacement of only those allowlisted groups.
    A per-file manifest records mixed provenance after a selective replacement.
    """
    with _publication_lock(plan['root']):
        return _publish_reports(store, task_id, plan, selected)


def _publish_reports(store, task_id, plan, selected):
    fresh = plan_reports(store, task_id, plan['root'])
    for key in ('task_id', 'identity', 'directory', 'existing_fingerprint', 'files'):
        if fresh[key] != plan.get(key):
            raise ValueError('报告或目标文件已变化，请重新查看后确认保存')
    files = fresh['files']
    chosen = [f['name'] for f in files if not f['exists']] if selected is None else expand_selection(fresh, selected)
    directory = Path(fresh['directory'])
    old = _manifest(directory)
    if not chosen:
        return {'directory': str(directory), 'files': [], 'kept': [f['name'] for f in files],
                'manifest': str(directory / MANIFEST) if old else None}
    content = {f['name']: _read(Path(f['source'])) for f in files if f['name'] in chosen}
    for f in files:
        if f['name'] in content and _sha(content[f['name']]) != f['sha256']:
            raise ValueError('源报告已变化，请重新确认保存')
    versions = dict(old['files']) if old else {}
    for name, raw in content.items():
        versions[name] = {'task_id': task_id, 'sha256': _sha(raw), 'published_at': now(),
                          'question': store.get(task_id)['spec'].get('question', '')}
    manifest = {'version': 1, 'title': fresh['title'], 'identity': fresh['identity'],
                'updated_at': now(), 'files': versions}
    # Stage all bytes before replacing anything. Roll back earlier replacements
    # if a later filesystem operation fails; internal task artifacts are untouched.
    payloads = {**content, MANIFEST: (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf-8')}
    directory.mkdir(parents=True, exist_ok=True)
    if _safe_path(directory) != directory or _snapshot(directory) != fresh['existing_fingerprint']:
        raise ValueError('报告目录已变化，请重新确认保存')
    before = {name: _read(directory / name) if (directory / name).exists() else None for name in payloads}
    completed = []
    try:
        for name, raw in payloads.items():
            _atomic(directory / name, raw)
            completed.append(name)
    except BaseException:
        for name in reversed(completed):
            if before[name] is None:
                (directory / name).unlink()
            else:
                _atomic(directory / name, before[name])
        raise
    return {'directory': str(directory), 'files': [str(directory / name) for name in chosen],
            'kept': [f['name'] for f in files if f['name'] not in chosen],
            'manifest': str(directory / MANIFEST)}
