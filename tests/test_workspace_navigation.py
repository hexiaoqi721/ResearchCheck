import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from researchcheck.__main__ import main
from researchcheck.interactive import run_session
from researchcheck.store import Store
from researchcheck.subscriptions import create_subscription, update_subscriptions
from researchcheck.workspace_location import load_workspace, save_workspace, candidates, choose_workspace


class WorkspaceNavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.config = self.root / 'settings.json'
        self.env = patch.dict(os.environ, {'RESEARCHCHECK_WORKSPACE_CONFIG': str(self.config)})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_saved_location_survives_different_cwd_and_real_process(self):
        target = save_workspace(self.root / 'daily')
        process = subprocess.run([sys.executable, '-m', 'researchcheck'], cwd=self.root,
                                 input='q\n', text=True, capture_output=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        compact = ''.join(process.stdout.replace('│', '').split())
        self.assertIn(''.join(str(target).split()), compact)
        self.assertIn('首页', process.stdout)
        self.assertEqual(load_workspace(), target)
        self.assertEqual(self.config.stat().st_mode & 0o777, 0o600)

    def test_explicit_state_dir_never_replaces_saved_workspace(self):
        daily = save_workspace(self.root / 'daily')
        with patch('builtins.input', return_value='q'), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--state-dir', str(self.root / 'temporary')]), 0)
        self.assertEqual(load_workspace(), daily)

    def test_set_workspace_command_does_not_merge_or_copy_old_data(self):
        daily = save_workspace(self.root / 'daily')
        (daily / 'notes.txt').write_text('old material')
        other = self.root / 'other'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--set-workspace', str(other)]), 0)
        self.assertEqual(load_workspace(), other)
        self.assertFalse((other / 'notes.txt').exists())
        self.assertEqual((daily / 'notes.txt').read_text(), 'old material')

    def test_first_choice_lists_counts_and_saves_existing_location(self):
        location = self.root / '.researchcheck-manual-test'
        store = Store(location)
        create_subscription(store, 'RAG', ['RAG'])
        store.close()
        with patch('researchcheck.workspace_location.PROJECT_ROOT', self.root):
            rows = candidates()
            self.assertEqual(rows[0]['counts']['订阅'], 1)
            with patch('researchcheck.interactive.terminal_input', return_value='1'), contextlib.redirect_stdout(io.StringIO()):
                selected = choose_workspace()
        self.assertEqual(selected, location)

    def test_bad_config_is_not_silently_overwritten(self):
        self.config.write_text('{invalid')
        with self.assertRaises(ValueError):
            load_workspace()
        self.assertEqual(self.config.read_text(), '{invalid')

    def test_symlink_config_cannot_be_replaced(self):
        real = self.root / 'real.json'
        real.write_text('untouched')
        self.config.symlink_to(real)
        with self.assertRaises(ValueError):
            save_workspace(self.root / 'daily')
        self.assertEqual(real.read_text(), 'untouched')

    def test_home_numbers_are_not_paper_titles_and_no_network_on_start(self):
        store = Store(self.root / 'state')
        output = []
        try:
            with patch('researchcheck.interactive.read_title', side_effect=AssertionError('no title search')), patch(
                    'urllib.request.OpenerDirector.open', side_effect=AssertionError('no startup network')):
                run_session(store, Mock(side_effect=['99', '1', '2', '返回', 'q']), output.append)
            text = '\n'.join(output)
            self.assertIn('当前页面显示的编号', text)
            self.assertIn('暂无上次阅读', text)
            self.assertIn('本地推荐列表', text)
        finally:
            store.close()

    def test_inbox_number_selects_preview_instead_of_reading_shortcut(self):
        store = Store(self.root / 'state')
        create_subscription(store, 'RAG', ['RAG'])
        item = {'id': '2611.12345v1', 'title': 'Synthetic RAG navigation fixture',
                'abstract': 'RAG navigation fixture.', 'authors': [],
                'published': '2026-11-19T00:00:00Z', 'updated': '2026-11-19T00:00:00Z'}
        update_subscriptions(store, fetcher=lambda *a, **k: {'papers': [item], 'truncated': False})
        output = []
        try:
            with patch('researchcheck.interactive.read_title', side_effect=AssertionError('abstract only')):
                run_session(store, Mock(side_effect=['2', '1', '摘要', '返回', 'q']), output.append)
            text = '\n'.join(output)
            self.assertIn('已选论文', text)
            self.assertIn('论文摘要', text)
            self.assertIn('当前位置：论文收件箱', text)
            self.assertNotIn('关于这篇论文，你想问什么', text)
        finally:
            store.close()
