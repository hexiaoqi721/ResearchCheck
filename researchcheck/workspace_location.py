"""Remember an explicit daily workspace independently of the launch directory."""
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def config_path():
    override = os.environ.get('RESEARCHCHECK_WORKSPACE_CONFIG')
    if override:
        return Path(override).expanduser().absolute()
    if (PROJECT_ROOT / 'pyproject.toml').is_file():
        return PROJECT_ROOT / '.researchcheck-workspace.json'
    return Path.home() / '.config' / 'researchcheck' / 'workspace.json'


def load_workspace():
    path = config_path()
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError('日常工作现场配置不可安全读取，请用 --set-workspace 明确设置')
    try:
        data = json.loads(path.read_text())
        target = data['state_dir']
        if data.get('version') != 1 or not isinstance(target, str) or not Path(target).is_absolute():
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise ValueError('日常工作现场配置无效，请检查配置文件或用 --set-workspace 重新设置') from None
    if not Path(target).is_dir():
        raise ValueError('日常工作现场目录不存在，请用 --set-workspace 选择现有位置')
    return Path(target)


def save_workspace(directory):
    target = Path(directory).expanduser().resolve()
    if target.exists() and not target.is_dir():
        raise ValueError('工作现场必须是目录')
    path = config_path()
    if path.is_symlink():
        raise ValueError('拒绝写入符号链接工作现场配置')
    target.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.workspace-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump({'version': 1, 'state_dir': str(target)}, handle, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def candidates():
    result = []
    for path in sorted(PROJECT_ROOT.glob('.researchcheck*'), key=lambda p: (p.name != '.researchcheck-manual-test', p.name)):
        db = path / 'researchcheck.sqlite'
        if path.is_symlink() or not path.is_dir() or not db.is_file() or db.is_symlink():
            continue
        counts = {}
        try:
            with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
                for name, table in [('任务', 'tasks'), ('订阅', 'topic_subscriptions'), ('推荐', 'paper_inbox')]:
                    exists = connection.execute('SELECT 1 FROM sqlite_master WHERE type=? AND name=?', ('table', table)).fetchone()
                    counts[name] = connection.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0] if exists else 0
        except sqlite3.Error:
            continue
        result.append({'path': path.resolve(), 'counts': counts})
    return result[:30]


def choose_workspace():
    from .interactive import ask, terminal_input
    from .model_ui import Console
    console = Console()
    rows = candidates()
    console.panel('首次启动：选择日常工作现场', [
        '保存后，从其他目录启动也会使用同一份资料。已有目录不会自动合并。',
        *['%s  %s · %s' % (i, r['path'].name, ' / '.join('%s %s' % (k, v) for k, v in r['counts'].items()))
          for i, r in enumerate(rows, 1)],
        'n  新建工作现场；q 退出。'])
    while True:
        value = ask('选择编号，或 n 新建 > ', terminal_input)
        if value.isdecimal() and 1 <= int(value) <= len(rows):
            return save_workspace(rows[int(value) - 1]['path'])
        if value.lower() == 'n':
            target = ask('工作现场目录（回车使用项目 .researchcheck） > ', terminal_input)
            return save_workspace(target or PROJECT_ROOT / '.researchcheck')
        console.say('请输入列表编号或 n；q 退出。')
