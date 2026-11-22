"""Conservative public-source check. Prints locations, never matched secrets.

Without Git, use a temporary index to apply this project's ignore rules. Once
initialized, include tracked files even when a new ignore rule would hide them.
--staged reads the index bytes that the next commit would actually publish.
This checks common patterns, not arbitrary secrets or Git history.
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path


PATTERNS = {
    'possible API token': re.compile(r'(?<![\w-])(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{35,}|AKIA[0-9A-Z]{16})'),
    'private key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential literal': re.compile(r'''(?im)(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)["']?\s*[=:]\s*["']([A-Za-z0-9_./+\-]{16,})["']'''),
    'environment credential': re.compile(r'''(?im)^[A-Z_][A-Z0-9_]*(?:KEY|TOKEN|PASSWORD)\s*=\s*["']?[A-Za-z0-9_./+\-]{12,}["']?\s*(?:\#.*)?$'''),
    'personal home path': re.compile(r'/(?:Users|home)/[A-Za-z0-9_.-]+/'),
    'email address': re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),
    'possible phone number': re.compile(r'(?<![\d.])1[3-9]\d{9}(?![\d.])'),
}
EXAMPLE_EMAIL = re.compile(r'@(?:[^@]+\.(?:test|invalid)|example\.(?:com|org|net))$')


def private_path(name):
    parts = Path(name).parts
    return any(part.startswith('.researchcheck') or part in ('.env', '.aws', '.codex', '.agents')
               or (part.startswith('.env.') and part != '.env.example') for part in parts) or (
        Path(name).suffix in ('.sqlite', '.sqlite3', '.pem', '.key')
        or Path(name).name in ('model-settings.json', 'retrieval-settings.json', 'workspace-session.json'))


def scan_text(name, text):
    findings = []
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            if kind == 'email address' and EXAMPLE_EMAIL.search(match.group()):
                continue
            findings.append((name, text.count('\n', 0, match.start()) + 1, kind))
    return findings


def _git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def audit(root, staged=False):
    root = Path(root).resolve()
    try:
        actual = Path(_git(root, 'rev-parse', '--show-toplevel').decode().strip()).resolve()
        if actual != root:
            raise ValueError('项目位于另一个 Git 仓库内，请单独审查该仓库的发布范围。')
    except subprocess.CalledProcessError:
        actual = None
    if staged and actual is None:
        raise ValueError('尚未初始化 Git；请先不带 --staged 检查待发布文件。')
    findings = []
    with tempfile.TemporaryDirectory(prefix='researchcheck-publication-') as temp:
        if actual is None:
            _git(temp, 'init', '-q')
            prefix = ['git', '--git-dir=' + str(Path(temp) / '.git'), '--work-tree=' + str(root)]
            names = subprocess.run(prefix + ['ls-files', '--others', '--exclude-standard', '-z'],
                                   check=True, capture_output=True).stdout
        else:
            names = _git(root, 'ls-files', '-z', *([] if staged else ['--cached', '--others', '--exclude-standard']))
        files = sorted(set(filter(None, names.decode().split('\0'))))
        for name in files:
            path = root / name
            if private_path(name):
                findings.append((name, 0, 'private runtime/credential file included'))
                continue
            if staged:
                # A staged symlink publishes a link, not its target. Require review.
                mode = _git(root, 'ls-files', '--stage', '--', name).decode().split()[0]
                if mode != '100644' and mode != '100755':
                    findings.append((name, 0, 'non-regular index entry requires review'))
                    continue
                size = int(_git(root, 'cat-file', '-s', ':' + name))
                raw = _git(root, 'show', ':' + name) if size <= 2_000_000 else None
            else:
                if path.is_symlink() or not path.is_file():
                    findings.append((name, 0, 'missing/non-regular file requires review'))
                    continue
                raw = path.read_bytes() if path.stat().st_size <= 2_000_000 else None
            if raw is None:
                findings.append((name, 0, 'large file requires manual review'))
                continue
            try:
                findings.extend(scan_text(name, raw.decode('utf-8')))
            except UnicodeError:
                findings.append((name, 0, 'binary file requires manual review'))
    return files, findings


def main(argv=None):
    parser = argparse.ArgumentParser(description='检查待公开文件，只显示位置和风险类型，不打印秘密内容')
    parser.add_argument('--staged', action='store_true', help='检查暂存区实际内容；不检查历史提交')
    args = parser.parse_args(argv)
    try:
        files, findings = audit(Path(__file__).resolve().parents[1], args.staged)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print('检查未完成：请确认 Git 可用、项目目录独立且文件可读。')
        return 2
    print('已检查 %s 个%s文件。' % (len(files), '暂存' if args.staged else '待发布'))
    for name, line, kind in findings:
        print('%s:%s: %s' % (name, line, kind))
    print('需人工处理 %s 项。此检查不覆盖任意格式秘密或 Git 历史。' % len(findings))
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
