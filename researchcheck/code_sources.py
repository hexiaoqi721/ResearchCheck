"""Read-only, bounded source snapshots. Never clone hooks or install a package."""
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import time
import zipfile
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .models import digest
from .provider import NoRedirect

MAX_FILE = 1024 * 1024
MAX_TOTAL = 16 * 1024 * 1024
MAX_FILES = 400
SUFFIXES = {'.py', '.md', '.rst', '.txt', '.json', '.jsonl', '.csv', '.tsv',
            '.toml', '.yaml', '.yml', '.cfg', '.ini', '.sh', '.j2', '.jinja', '.jinja2', '.prompt'}
EXCLUDED = {'.git', '.venv', 'venv', 'node_modules', '__pycache__', 'build', 'dist'}


def relative_name(name):
    if (not isinstance(name, str) or not name or '\\' in name or '\x00' in name
            or any(ord(c) < 32 for c in name)):
        raise ValueError('源码路径无效')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or str(path) != name:
        raise ValueError('源码路径越界或不规范')
    return path


def selected(name):
    path = relative_name(name)
    lower = path.name.lower()
    return (not any(p.startswith('.') or p in EXCLUDED for p in path.parts)
            and lower not in {'credentials.json', 'secrets.json', 'model-settings.json', 'workspace-session.json'}
            and not lower.endswith(('.pem', '.key'))
            and (path.suffix.lower() in SUFFIXES or lower in {'license', 'licence', 'copying', 'dockerfile'}))


def github_identity(source):
    url = urllib.parse.urlsplit(source)
    if (url.scheme != 'https' or url.netloc != 'github.com' or url.query or url.fragment
            or url.username or url.password):
        raise ValueError('只支持 HTTPS GitHub 仓库首页地址，不能含凭证或查询参数')
    parts = url.path.strip('/').split('/')
    if len(parts) != 2 or not re.fullmatch(r'[A-Za-z0-9-]{1,39}', parts[0]):
        raise ValueError('请填写 https://github.com/作者/仓库，而非某个文件页面')
    repo = parts[1].removesuffix('.git')
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', repo) or repo in ('.', '..'):
        raise ValueError('GitHub 仓库名称无效')
    return parts[0] + '/' + repo


def _fetch(url, maximum, timeout):
    request = urllib.request.Request(url, headers={'User-Agent': 'ResearchCheck/0.1 code-check'})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(maximum + 1)
    except urllib.error.HTTPError as error:
        raise ValueError('公开源码获取失败（HTTP %s）：%s；未使用宿主凭证。' % (error.code, url)) from None
    except OSError:
        # Public immutable GET only, not a billable model/execution retry.
        try:
            with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
                raw = response.read(maximum + 1)
        except OSError:
            raise ValueError('公开源码获取失败（网络/超时）：%s；未使用宿主凭证。' % url) from None
    if len(raw) > maximum:
        raise ValueError('源码响应超过大小限制')
    return raw


def snapshot(source, destination, ref=None, progress=None):
    """Copy only bounded text inputs; record exactly which files were omitted."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    omitted, files = [], {}
    total = 0

    def write(name, raw):
        nonlocal total
        relative_name(name)
        raw.decode('utf-8-sig')  # no binary files disguised as text inputs
        if len(raw) > MAX_FILE or total + len(raw) > MAX_TOTAL or len(files) >= MAX_FILES:
            raise ValueError('源码快照超出文件/总量预算')
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(0o444)
        files[name] = hashlib.sha256(raw).hexdigest()
        total += len(raw)

    if source.startswith(('http:', 'https:')):
        name = github_identity(source)
        base = 'https://api.github.com/repos/' + name
        metadata = json.loads(_fetch(base, MAX_FILE, 20))
        if not isinstance(metadata, dict) or not isinstance(metadata.get('default_branch'), str):
            raise ValueError('仓库元数据缺少默认分支')
        if ref is not None and not re.fullmatch(r'[a-f0-9]{40}', ref):
            raise ValueError('--ref 仅接受完整的40位 commit SHA')
        commit = json.loads(_fetch(base + '/commits/' + urllib.parse.quote(ref or metadata['default_branch'], safe=''), MAX_FILE, 20))['sha']
        if not isinstance(commit, str) or not re.fullmatch(r'[a-f0-9]{40}', commit):
            raise ValueError('仓库 commit 无效')
        tree = json.loads(_fetch(base + '/git/trees/' + commit + '?recursive=1', 8 * MAX_FILE, 20))
        if not isinstance(tree, dict) or not isinstance(tree.get('tree'), list) or tree.get('truncated'):
            raise ValueError('GitHub 文件树不完整，不能建立可靠快照')
        entries = []
        for item in tree['tree']:
            path = item['path']
            relative_name(path)
            if item['type'] == 'tree':
                continue
            if not selected(path):
                omitted.append({'path': path, 'reason': '不在文本源码/小型数据快照范围'})
            elif item.get('mode') not in ('100644', '100755'):
                omitted.append({'path': path, 'reason': '链接、子模块或非普通文件未下载'})
            elif type(item.get('size')) is not int or item['size'] > MAX_FILE:
                omitted.append({'path': path, 'reason': '单文件超过1MiB或大小未知'})
            else:
                entries.append(item)
        if len(entries) > MAX_FILES or sum(e['size'] for e in entries) > MAX_TOTAL:
            raise ValueError('候选源码超过400文件/16MiB预算；请选择较小的本地子目录')
        deadline = time.monotonic() + 180

        def checked(entry, raw):
            # Match the Git blob identity, not just an unchecked HTTP body.
            identity = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            if entry.get('sha') and identity != entry['sha']:
                raise ValueError('源码内容与固定commit的blob身份不一致：' + entry['path'])
            return entry['path'], raw

        archive_files = None
        # Small projects use one bounded archive request, avoiding dozens of
        # fragile connections. Large research datasets use the filtered tree.
        if type(metadata.get('size')) is int and metadata['size'] <= 12000:
            try:
                raw = _fetch('https://codeload.github.com/' + name + '/zip/' + commit, 12 * MAX_FILE, 30)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    members = archive.infolist()
                    if len(members) > 20000:
                        raise ValueError('压缩包文件数量过多')
                    lookup = {m.filename.split('/', 1)[1]: m for m in members if '/' in m.filename and not m.is_dir()}
                    archive_files = []
                    for entry in entries:
                        member = lookup[entry['path']]
                        if member.file_size > MAX_FILE:
                            raise ValueError('压缩包单文件过大')
                        with archive.open(member) as stream:
                            content = stream.read(MAX_FILE + 1)
                        archive_files.append(checked(entry, content))
            except (ValueError, KeyError, OSError, zipfile.BadZipFile):
                archive_files = None

        def download(entry):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError('获取源码超过180秒预算')
            url = 'https://raw.githubusercontent.com/' + name + '/' + commit + '/' + urllib.parse.quote(entry['path'], safe='/')
            return checked(entry, _fetch(url, MAX_FILE, min(10, remaining)))

        if archive_files is not None:
            for path, raw in archive_files:
                write(path, raw)
            if progress:
                progress('源码获取：%s 个文件（固定commit的有界压缩包，已核验blob身份）' % len(entries))
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for index, (path, raw) in enumerate(pool.map(download, entries), 1):
                    write(path, raw)
                    if progress and (index % 20 == 0 or index == len(entries)):
                        progress('源码获取：%s/%s 个文件' % (index, len(entries)))
        origin = {'kind': 'github', 'repository': 'https://github.com/' + name, 'commit': commit,
                  'archive_policy': 'bounded-text-tree', 'license_declared': (metadata.get('license') or {}).get('spdx_id')}
    else:
        if ref is not None:
            raise ValueError('本地仓库不使用 --ref；请先自行切换到目标版本')
        repo = Path(source).expanduser().resolve(strict=True)
        if not repo.is_dir() or repo == destination or repo in destination.parents:
            raise ValueError('请选择独立的本地仓库，不能将输出目录放进被检查目录')
        for folder, directories, names in os.walk(repo, followlinks=False):
            directories[:] = sorted(d for d in directories if not d.startswith('.') and d not in EXCLUDED)
            for d in directories:
                if (Path(folder) / d).is_symlink():
                    raise ValueError('源码包含目录符号链接，拒绝建立执行快照')
            for name in sorted(names):
                path = Path(folder) / name
                relative = path.relative_to(repo).as_posix()
                if not selected(relative):
                    omitted.append({'path': relative, 'reason': '非源码或私人配置未复制'})
                    continue
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError('源码包含链接或非普通文件：' + relative)
                if info.st_size > MAX_FILE:
                    omitted.append({'path': relative, 'reason': '单文件超过1MiB'})
                    continue
                fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
                with os.fdopen(fd, 'rb') as f:
                    write(relative, f.read(MAX_FILE + 1))
        commit = None
        # rev-parse does not check out files, run setup.py or execute repo hooks.
        try:
            command = ['git', '-C', str(repo), '-c', 'core.fsmonitor=false', 'rev-parse']
            env = {'PATH': '/usr/bin:/bin', 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull}
            top = subprocess.run(command + ['--show-toplevel'], capture_output=True,
                                 timeout=5, check=True, env=env).stdout.decode().strip()
            if Path(top).resolve() == repo:
                result = subprocess.run(command + ['HEAD'], capture_output=True, timeout=5, check=True, env=env)
                value = result.stdout.decode().strip()
                commit = value if re.fullmatch(r'[a-f0-9]{40}', value) else None
        except (OSError, subprocess.SubprocessError):
            pass
        origin = {'kind': 'local', 'path': str(repo), 'commit': commit}
    if not files:
        raise ValueError('未获得可分析的文本源码')
    return {**origin, 'snapshot_hash': digest(files), 'files': files, 'bytes': total,
            'omitted': omitted, 'scope': '仅记录实际复制文件；不是完整仓库备份，未执行原仓库代码'}


def verify_snapshot(path, manifest):
    if Path(path).is_symlink() or not Path(path).is_dir():
        raise ValueError('源码快照目录缺失或变成符号链接')
    actual = {}
    for item in Path(path).rglob('*'):
        if item.is_symlink():
            raise ValueError('源码快照出现符号链接')
        if item.is_file():
            if item.stat().st_size > MAX_FILE:
                raise ValueError('源码快照文件超出预算')
            actual[item.relative_to(path).as_posix()] = hashlib.sha256(item.read_bytes()).hexdigest()
    if actual != manifest['files'] or digest(actual) != manifest['snapshot_hash']:
        raise ValueError('源码快照已变化，请重新建立代码检查')
