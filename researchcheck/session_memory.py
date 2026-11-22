"""Bounded work-session memory, separate from model context and credentials.

Only the current task reference, last research question and explicit preferences
are remembered. Restoring a selection validates the original paper snapshot;
previous model answers never become evidence by virtue of being remembered.
"""
import json
import os
import re
import stat
import tempfile
import unicodedata
import uuid
from pathlib import Path

from .models import now

VERSION = 1
MAX_BYTES = 64 * 1024
TASK_ID = re.compile(r'[0-9a-f]{12}\Z')
DEFAULT_PREFERENCES = {'download_dir': None, 'report_dir': None,
                       'language': 'zh', 'reading_depth': 'standard'}
DIRECTORY_LABELS = {'download_dir': '论文保存目录', 'report_dir': '报告保存目录'}
FIELDS = {'version', 'current_task', 'last_question', 'preferences', 'updated_at'}


def _question(value):
    if not isinstance(value, str) or len(value) > 4000:
        raise ValueError('最近问题必须是最多4000字符的文字')
    if any(unicodedata.category(c)[0] == 'C' and c not in '\n\t' for c in value):
        raise ValueError('最近问题包含无效控制字符')
    return value.strip()


def _task_id(value):
    if value is None:
        return None
    if not isinstance(value, str) or not TASK_ID.fullmatch(value):
        raise ValueError('工作现场只能保存12位小写十六进制任务ID')
    return value


def _preferences(value):
    if not isinstance(value, dict) or set(value) - set(DEFAULT_PREFERENCES):
        raise ValueError('偏好包含未知字段；不能在工作现场中保存密钥或聊天记录')
    prefs = {**DEFAULT_PREFERENCES, **value}
    if prefs['language'] not in ('zh', 'en'):
        raise ValueError('回答语言只能选择 zh 或 en')
    if prefs['reading_depth'] not in ('brief', 'standard', 'deep'):
        raise ValueError('阅读深度只能选择 brief / standard / deep')
    for field, label in DIRECTORY_LABELS.items():
        directory = prefs[field]
        if directory is None:
            continue
        if (not isinstance(directory, str) or not directory.strip() or len(directory) > 4096
                or any(unicodedata.category(c)[0] == 'C' for c in directory)):
            raise ValueError(label + '必须为有效路径文字，或留空')
        # Expanding ~ does not create, inspect or write the chosen directory.
        try:
            prefs[field] = str(Path(directory.strip()).expanduser())
        except RuntimeError:
            raise ValueError('无法展开保存目录中的用户路径，请输入有效目录') from None
    return prefs


def _read(path):
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError('工作现场文件过大或不是普通文件')
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError('工作现场文件过大')
    return raw


class SessionMemory:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / 'workspace-session.json'
        self.current_task = None
        self.last_question = ''
        self.preferences = dict(DEFAULT_PREFERENCES)
        self.warnings = []
        self._invalid_bytes = None
        self._unreadable = False
        if not self.path.exists() and not self.path.is_symlink():
            return
        try:
            if self.path.is_symlink():
                raise ValueError('工作现场文件不能是符号链接')
            raw = _read(self.path)
            try:
                data = json.loads(raw)
                if (not isinstance(data, dict) or set(data) - FIELDS
                        or type(data.get('version')) is not int or data['version'] != VERSION):
                    raise ValueError('工作现场格式或版本不支持')
                if 'updated_at' in data and (not isinstance(data['updated_at'], str) or len(data['updated_at']) > 100):
                    raise ValueError('工作现场更新时间无效')
                current = _task_id(data.get('current_task'))
                question = _question(data.get('last_question', ''))
                prefs = _preferences(data.get('preferences', {}))
                for field, label in DIRECTORY_LABELS.items():
                    if prefs[field] and not Path(prefs[field]).is_absolute():
                        # We cannot recover the cwd in which an older relative
                        # preference was chosen. Never silently point it elsewhere.
                        prefs[field] = None
                        self.warnings.append('旧' + label + '使用相对路径，无法确认原位置；请重新选择目录，原文件尚未改动。')
            except (ValueError, TypeError):
                self._invalid_bytes = raw
                raise
            self.current_task, self.last_question, self.preferences = current, question, prefs
        except (OSError, ValueError, TypeError):
            if self._invalid_bytes is None:
                self._unreadable = True
            self.warnings.append('上次工作现场无法读取，已使用默认状态；原文件尚未改动。')

    def _data(self):
        prefs = _preferences(self.preferences)
        for field, label in DIRECTORY_LABELS.items():
            if prefs[field] and not Path(prefs[field]).is_absolute():
                raise ValueError(label + '必须通过偏好设置明确选择，不能保存未定位的相对路径')
        return {'version': VERSION, 'current_task': _task_id(self.current_task),
                'last_question': _question(self.last_question),
                'preferences': prefs, 'updated_at': now()}

    def save(self):
        """Persist an explicit user operation, never a model's arbitrary fields."""
        data = self._data()
        if self.path.is_symlink() or self._unreadable:
            raise ValueError('工作现场文件不可安全写入，请检查文件权限或符号链接')
        self.root.mkdir(parents=True, exist_ok=True)
        if self._invalid_bytes is not None and self.path.exists():
            if _read(self.path) != self._invalid_bytes:
                raise ValueError('工作现场文件已被其他进程修改，请重新加载')
            backup = self.root / ('workspace-session.invalid-' + uuid.uuid4().hex[:12] + '.json')
            fd = os.open(str(backup), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as handle:
                handle.write(self._invalid_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            self.warnings.append('原工作现场格式异常，已保留备份：' + str(backup))
        fd, temporary = tempfile.mkstemp(prefix='.workspace-session-', dir=str(self.root))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            self._invalid_bytes = None
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def set_current(self, task_id, question=''):
        """Remember a task selected by the UI. validate_current checks existence."""
        current, last = _task_id(task_id), _question(question)
        before = self.current_task, self.last_question
        self.current_task, self.last_question = current, last
        try:
            self.save()
        except Exception:
            self.current_task, self.last_question = before
            raise

    def set_preferences(self, **kwargs):
        prefs = _preferences({**self.preferences, **kwargs})
        for field in DIRECTORY_LABELS:
            if field in kwargs and prefs[field] is not None:
                # Resolve only relative spelling at the explicit selection moment;
                # abspath does not create a directory or follow symlinks.
                prefs[field] = os.path.abspath(prefs[field])
        before = self.preferences
        self.preferences = prefs
        try:
            self.save()
        except Exception:
            self.preferences = before
            raise

    def clear_current(self):
        self.set_current(None, '')

    def validate_current(self, store):
        """Return the verified task or clear an invalid selection in memory.

        Validation is read-only: a broken snapshot does not silently overwrite
        persisted work. The next explicit selection/preference change saves it.
        """
        if self.current_task is None:
            return None
        try:
            task_id = _task_id(self.current_task)
            # Store.get is keyed by the validated ID, never by a user file path.
            task = store.get(task_id)
            if task['spec'].get('mode') not in ('paper', 'audit', 'full'):
                raise ValueError('该任务不是论文阅读任务')
            from .workspace import validate_snapshot
            return validate_snapshot(store, task_id)
        except (ValueError, OSError, TypeError, KeyError):
            self.current_task, self.last_question = None, ''
            self.warnings.append('上次论文已删除、版本变化或任务不可用，未恢复；请从文献库重新选择或导入。')
            return None
