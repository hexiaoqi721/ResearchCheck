"""Report conflicts use real local artifacts and stop before paid operations."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.interactive import run_session
from researchcheck.models import load_spec
from researchcheck.report_library import plan_reports, publish_reports
from researchcheck.session_memory import SessionMemory
from researchcheck.store import Store
from researchcheck.workflow import run_task


class ReportInteractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        paper = self.root / 'paper.md'
        paper.write_text('# Test\n\ndataset: TinyMemory\ntop_k: 2\n')
        spec = self.root / 'task.json'
        spec.write_text(json.dumps({'paper': str(paper), 'mode': 'paper', 'question': 'initial',
                                   'source': {'title': 'Attention Is All You Need',
                                              'id': '1706.03762v7', 'fulltext_url': 'https://arxiv.org/html/1706.03762v7',
                                              'retrieved_at': '2026-11-20'}}))
        self.task = self.store.create(load_spec(spec))['id']
        run_task(self.store, self.task)
        self.memory = SessionMemory(self.store.root)
        self.memory.set_current(self.task, 'initial')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def chat(self, values):
        output = []
        code = run_session(self.store, Mock(side_effect=values), output.append)
        self.assertEqual(code, 0)
        return '\n'.join(output)

    def publish(self):
        plan = plan_reports(self.store, self.task)
        publish_reports(self.store, self.task, plan)
        return Path(plan['directory'])

    def test_first_followup_exports_to_title_folder_and_originals_remain(self):
        text = self.chat(['1', '它使用什么数据集？', 'q'])
        memory = SessionMemory(self.store.root)
        target = self.store.root / 'reports' / 'Attention Is All You Need' / 'report.md'
        self.assertTrue(target.is_file())
        self.assertIn(str(target), text)
        self.assertTrue((self.store.task_dir(memory.current_task) / 'report.md').is_file())
        self.assertIn('它使用什么数据集', target.read_text())

    def test_keep_default_stops_before_followup_or_network_and_preserves_files(self):
        folder = self.publish()
        before = (folder / 'report.md').read_bytes()
        count = len(self.store.list())
        with patch('researchcheck.workspace.followup', side_effect=AssertionError('must not generate')), patch(
                'urllib.request.OpenerDirector.open', side_effect=AssertionError('must not call')):
            text = self.chat(['1', '它使用什么数据集？', '', 'q'])
        self.assertIn('未开始本次生成', text)
        self.assertEqual(len(self.store.list()), count)
        self.assertEqual((folder / 'report.md').read_bytes(), before)

    def test_repeat_title_bootstraps_old_reports_then_can_cancel_before_discovery(self):
        with patch('researchcheck.interactive.read_title', side_effect=AssertionError('no discovery')):
            text = self.chat(['1', '我读一下 Attention Is All You Need，重点讲实验设置', '2', 'q'])
        folder = self.store.root / 'reports' / 'Attention Is All You Need'
        self.assertTrue((folder / 'report.md').is_file())
        self.assertIn('这篇论文已有报告', text)
        self.assertIn('report.md', text)
        self.assertEqual(len(self.store.list()), 1)

    def test_update_all_keeps_same_readable_folder_and_preserves_old_task(self):
        folder = self.publish()
        original = (self.store.task_dir(self.task) / 'report.md').read_bytes()
        text = self.chat(['1', '它使用什么数据集？', '1', 'q'])
        self.assertIn('它使用什么数据集', (folder / 'report.md').read_text())
        self.assertEqual((self.store.task_dir(self.task) / 'report.md').read_bytes(), original)
        self.assertEqual(len(self.store.list()), 2)
        self.assertIn('完整核验报告', text)

    def test_change_directory_and_export_old_task_without_model(self):
        target = self.root / 'my reports'
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            text = self.chat(['1', '设置报告目录', str(target), '查看报告', 'q'])
        self.assertTrue((target / 'Attention Is All You Need' / 'report.md').is_file())
        self.assertEqual(SessionMemory(self.store.root).preferences['report_dir'], str(target))
        self.assertIn('未调用模型', text)

    def test_select_missing_answer_does_not_overwrite_existing_full_report(self):
        folder = self.publish()
        before = (folder / 'report.md').read_bytes()
        text = self.chat(['1', '它使用什么数据集？', '3', '2', 'q'])
        self.assertEqual((folder / 'report.md').read_bytes(), before)
        self.assertIn('未生成所选报告', text)

    def test_user_edit_during_generation_requires_new_confirmation(self):
        from researchcheck.workspace import followup
        folder = self.publish()
        edited = 'user edited this report during generation'
        def change_during_run(*args, **kwargs):
            result = followup(*args, **kwargs)
            (folder / 'report.md').write_text(edited)
            return result
        with patch('researchcheck.workspace.followup', side_effect=change_during_run):
            text = self.chat(['1', '它使用什么数据集？', '1', '2', 'q'])
        self.assertEqual((folder / 'report.md').read_text(), edited)
        self.assertIn('已有报告发生变化', text)
        self.assertEqual(len(self.store.list()), 2)

    def test_resolved_paper_title_checks_before_acquisition(self):
        from researchcheck.discovery import read_title
        candidate = {'id': '1706.03762v7', 'title': 'Attention Is All You Need'}
        hook = Mock(side_effect=ValueError('user kept reports'))
        with patch('researchcheck.discovery.discover', return_value={'candidates': [candidate]}), patch(
                'researchcheck.discovery.choose', return_value=candidate), patch('researchcheck.discovery.acquire') as acquire:
            with self.assertRaisesRegex(ValueError, 'user kept'):
                read_title('1706.03762', self.store, 'question', before_read=hook)
        acquire.assert_not_called()
        hook.assert_called_once_with(candidate)
