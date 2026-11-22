import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.evidence import parse_document
from researchcheck.session_memory import DEFAULT_PREFERENCES, SessionMemory
from researchcheck.store import Store


class SessionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        self.paper = self.root / 'paper.md'
        self.paper.write_text('# Original\nmethod: retrieval\n', encoding='utf-8')
        self.task = self.store.create({'mode': 'paper', 'paper': str(self.paper), 'question': '最初问题'})
        self.store.save(self.task['id'], 'ingest', {'paper': parse_document(self.paper)})
        self.memory = SessionMemory(self.store.root)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_remembers_task_question_and_preferences_across_instances(self):
        self.memory.set_current(self.task['id'], '它为什么使用向量检索？')
        self.memory.set_preferences(language='zh', reading_depth='deep', download_dir=str(self.root / 'papers'))
        restored = SessionMemory(self.store.root)
        self.assertEqual(restored.current_task, self.task['id'])
        self.assertEqual(restored.last_question, '它为什么使用向量检索？')
        self.assertEqual(restored.preferences['reading_depth'], 'deep')
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            self.assertEqual(restored.validate_current(self.store)['id'], self.task['id'])
        self.assertEqual(restored.path.stat().st_mode & 0o777, 0o600)

    def test_no_file_or_directory_is_created_by_initialization(self):
        directory = self.root / 'not-created'
        memory = SessionMemory(directory)
        self.assertEqual(memory.preferences, DEFAULT_PREFERENCES)
        self.assertFalse(directory.exists())

    def test_download_preference_does_not_create_target_directory(self):
        target = self.root / 'future papers'
        self.memory.set_preferences(download_dir=str(target))
        self.assertFalse(target.exists())
        with patch.dict(os.environ, {'HOME': str(self.root)}):
            self.memory.set_preferences(download_dir='~/中文论文')
        self.assertEqual(self.memory.preferences['download_dir'], str(self.root / '中文论文'))
        self.assertFalse((self.root / '中文论文').exists())

    def test_report_preference_is_persistent_and_independent_of_downloads(self):
        target = self.root / 'future reports'
        self.memory.set_preferences(report_dir=str(target), download_dir=str(self.root / 'papers'))
        restored = SessionMemory(self.store.root)
        self.assertEqual(restored.preferences['report_dir'], str(target))
        self.assertEqual(restored.preferences['download_dir'], str(self.root / 'papers'))
        self.assertFalse(target.exists())
        restored.set_preferences(report_dir=None)
        self.assertIsNone(SessionMemory(self.store.root).preferences['report_dir'])
        self.assertEqual(restored.preferences['download_dir'], str(self.root / 'papers'))

    def test_old_preferences_without_report_directory_load_unchanged(self):
        payload = {'version': 1, 'current_task': self.task['id'], 'last_question': 'old question',
                   'preferences': {'download_dir': str(self.root / 'papers'),
                                   'language': 'en', 'reading_depth': 'deep'}}
        self.memory.path.write_text(json.dumps(payload), encoding='utf-8')
        raw = self.memory.path.read_bytes()
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.preferences['report_dir'])
        self.assertEqual(restored.preferences['language'], 'en')
        self.assertEqual(restored.preferences['reading_depth'], 'deep')
        self.assertEqual(restored.current_task, self.task['id'])
        self.assertFalse(restored.warnings)
        self.assertEqual(restored.path.read_bytes(), raw)

    def test_nonexistent_task_clears_only_in_memory_and_warns(self):
        self.memory.set_current('abcdef012345', '旧问题')
        before = self.memory.path.read_bytes()
        self.assertIsNone(self.memory.validate_current(self.store))
        self.assertIsNone(self.memory.current_task)
        self.assertEqual(self.memory.last_question, '')
        self.assertTrue(self.memory.warnings)
        self.assertEqual(self.memory.path.read_bytes(), before)

    def test_source_change_does_not_restore_old_paper_or_answers(self):
        self.memory.set_current(self.task['id'], '之前的问题')
        self.paper.write_text('# Changed\n', encoding='utf-8')
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.validate_current(self.store))
        self.assertIsNone(restored.current_task)
        self.assertIn('版本变化', restored.warnings[-1])

    def test_comparison_task_is_not_restored_as_current_paper(self):
        compare = self.store.create({'mode': 'comparison', 'question': '比较两个方法'})
        self.memory.set_current(compare['id'])
        self.assertIsNone(self.memory.validate_current(self.store))

    def test_bad_json_is_preserved_until_explicit_operation_then_backed_up(self):
        raw = b'{broken-json'
        self.memory.path.write_bytes(raw)
        restored = SessionMemory(self.store.root)
        self.assertTrue(restored.warnings)
        self.assertEqual(restored.path.read_bytes(), raw)
        self.assertEqual(list(self.store.root.glob('workspace-session.invalid-*.json')), [])
        restored.set_current(self.task['id'], '新问题')
        backups = list(self.store.root.glob('workspace-session.invalid-*.json'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), raw)
        self.assertEqual(SessionMemory(self.store.root).current_task, self.task['id'])

    def test_unknown_fields_and_credentials_are_not_loaded_or_written(self):
        for mutation in ({'api_key': 'never-accept'}, {'history': ['entire-document']}):
            payload = {'version': 1, 'current_task': self.task['id'], **mutation}
            self.memory.path.write_text(json.dumps(payload), encoding='utf-8')
            restored = SessionMemory(self.store.root)
            self.assertIsNone(restored.current_task)
            self.assertTrue(restored.warnings)
        self.memory.path.unlink()
        self.memory.set_current(self.task['id'], 'bounded question')
        written = json.loads(self.memory.path.read_text())
        self.assertEqual(set(written), {'version', 'current_task', 'last_question', 'preferences', 'updated_at'})
        with self.assertRaises(ValueError):
            self.memory.set_preferences(api_key='never-accept')
        self.assertNotIn('never-accept', self.memory.path.read_text())

    def test_validation_limits_are_atomic(self):
        self.memory.set_current(self.task['id'], 'valid')
        before = self.memory.path.read_bytes()
        for action in (lambda: self.memory.set_current('../../etc/passwd'),
                       lambda: self.memory.set_current(self.task['id'], 'x' * 4001),
                       lambda: self.memory.set_current(self.task['id'], 'bad\x1b[31m'),
                       lambda: self.memory.set_preferences(download_dir='/tmp/a\x00b'),
                       lambda: self.memory.set_preferences(report_dir='/tmp/a\x00b'),
                       lambda: self.memory.set_preferences(reading_depth='unbounded'),
                       lambda: self.memory.set_preferences(language='arbitrary')):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(self.memory.path.read_bytes(), before)
            self.assertEqual(self.memory.current_task, self.task['id'])

    def test_clear_current_keeps_preferences(self):
        self.memory.set_current(self.task['id'], 'question')
        self.memory.set_preferences(reading_depth='brief')
        self.memory.clear_current()
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.current_task)
        self.assertEqual(restored.last_question, '')
        self.assertEqual(restored.preferences['reading_depth'], 'brief')

    def test_symlink_file_cannot_be_loaded_or_overwritten(self):
        target = self.root / 'outside.json'
        target.write_text('unchanged', encoding='utf-8')
        self.memory.path.symlink_to(target)
        restored = SessionMemory(self.store.root)
        self.assertTrue(restored.warnings)
        with self.assertRaises(ValueError):
            restored.set_current(self.task['id'])
        self.assertEqual(target.read_text(), 'unchanged')

    def test_newer_external_file_is_not_replaced_after_bad_load(self):
        self.memory.path.write_text('broken', encoding='utf-8')
        restored = SessionMemory(self.store.root)
        replacement = json.dumps({'version': 1, 'current_task': None})
        self.memory.path.write_text(replacement, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '其他进程'):
            restored.set_current(self.task['id'])
        self.assertEqual(self.memory.path.read_text(), replacement)

    def test_boolean_schema_version_is_not_accepted_as_one(self):
        self.memory.path.write_text(json.dumps({'version': True, 'current_task': self.task['id']}))
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.current_task)
        self.assertTrue(restored.warnings)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFO check requires POSIX')
    def test_fifo_config_does_not_block_startup(self):
        os.mkfifo(self.memory.path)
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.current_task)
        self.assertTrue(restored.warnings)

    def test_relative_directory_stays_at_selected_location_after_cwd_changes(self):
        first, second = self.root / 'first', self.root / 'second'
        first.mkdir()
        second.mkdir()
        previous_cwd = os.getcwd()
        try:
            os.chdir(first)
            self.memory.set_preferences(download_dir='papers')
            os.chdir(second)
            restored = SessionMemory(self.store.root)
            self.assertEqual(restored.preferences['download_dir'], str(first / 'papers'))
            self.assertFalse((first / 'papers').exists())
            self.assertFalse((second / 'papers').exists())
        finally:
            os.chdir(previous_cwd)

    def test_legacy_relative_directory_is_not_reinterpreted_or_overwritten(self):
        raw = json.dumps({'version': 1, 'current_task': self.task['id'],
                          'preferences': {'download_dir': 'old-relative-folder'}}).encode()
        self.memory.path.write_bytes(raw)
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.preferences['download_dir'])
        self.assertEqual(restored.current_task, self.task['id'])
        self.assertTrue(any('相对路径' in warning for warning in restored.warnings))
        self.assertEqual(self.memory.path.read_bytes(), raw)

    def test_relative_report_directory_stays_at_selected_location_after_cwd_changes(self):
        first, second = self.root / 'reports-first', self.root / 'reports-second'
        first.mkdir()
        second.mkdir()
        previous_cwd = os.getcwd()
        try:
            os.chdir(first)
            self.memory.set_preferences(report_dir='reports')
            os.chdir(second)
            restored = SessionMemory(self.store.root)
            self.assertEqual(restored.preferences['report_dir'], str(first / 'reports'))
            self.assertFalse((first / 'reports').exists())
            self.assertFalse((second / 'reports').exists())
        finally:
            os.chdir(previous_cwd)

    def test_legacy_relative_report_directory_is_not_reinterpreted(self):
        raw = json.dumps({'version': 1, 'current_task': self.task['id'],
                          'preferences': {'report_dir': 'old-relative-reports'}}).encode()
        self.memory.path.write_bytes(raw)
        restored = SessionMemory(self.store.root)
        self.assertIsNone(restored.preferences['report_dir'])
        self.assertEqual(restored.current_task, self.task['id'])
        self.assertTrue(any('报告保存目录使用相对路径' in warning for warning in restored.warnings))
        self.assertEqual(self.memory.path.read_bytes(), raw)
