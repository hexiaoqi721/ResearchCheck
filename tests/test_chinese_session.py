"""Chinese interactions use real local tools; remote intent responses are mocks."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck import interactive
from researchcheck.llm import _messages
from researchcheck.model_config import ModelSession, PRESETS
from researchcheck.models import load_spec
from researchcheck.session_memory import SessionMemory
from researchcheck.store import Store
from researchcheck.workflow import run_task


class ChineseSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        for name, k in [('Alpha', 2), ('Beta', 3)]:
            paper = self.root / (name + '.md')
            paper.write_text('# %s\n\n## Experiments\ndataset: TinyMemory\ntop_k: %d\n'
                             'Our code: https://github.com/example/%s\n' % (name, k, name))
            spec = self.root / 'task.json'
            spec.write_text(json.dumps({'paper': str(paper), 'mode': 'paper', 'question': 'initial question'}))
            self.initial = self.store.create(load_spec(spec))['id']
            run_task(self.store, self.initial)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def chat(self, values, **kwargs):
        output = []
        result = interactive.run_session(self.store, Mock(side_effect=values), output.append, **kwargs)
        self.assertEqual(result, 0)
        return '\n'.join(output)

    def test_natural_followup_and_restart_preserve_paper_and_question(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            self.chat(['/use', '1', '它使用了哪些数据集？', 'q'])
            saved = SessionMemory(self.store.root)
            first = saved.current_task
            self.assertEqual(saved.last_question, '它使用了哪些数据集？')
            text = self.chat(['', '它使用了什么检索参数？', '1', 'q'])
        later = SessionMemory(self.store.root)
        self.assertNotEqual(later.current_task, first)
        self.assertEqual(self.store.get(later.current_task)['spec']['parent_task'], first)
        self.assertIn('继续上次阅读', text)

    def test_startup_restore_and_new_do_not_automatically_call_or_delete(self):
        memory = SessionMemory(self.store.root)
        memory.set_current(self.initial, 'last question')
        memory.set_preferences(reading_depth='deep')
        count = len(self.store.list())
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            text = self.chat(['1', 'q'])
            self.assertEqual(SessionMemory(self.store.root).current_task, self.initial)
            self.chat(['换一篇', 'q'])
        self.assertIn('last question', text)
        self.assertIsNone(SessionMemory(self.store.root).current_task)
        self.assertEqual(SessionMemory(self.store.root).preferences['reading_depth'], 'deep')
        self.assertEqual(len(self.store.list()), count)

    def test_cancel_startup_or_settings_keeps_current_context(self):
        memory = SessionMemory(self.store.root)
        memory.set_current(self.initial)
        text = self.chat(['取消', 'q'])
        self.assertIn('保留原阅读现场', text)
        self.assertEqual(SessionMemory(self.store.root).current_task, self.initial)
        # Opening settings from the startup menu must not force paper selection.
        self.chat(['5', '取消', '它使用了什么数据集？', 'q'])
        child = self.store.get(SessionMemory(self.store.root).current_task)
        self.assertEqual(child['spec']['parent_task'], self.initial)

    def test_title_and_request_on_one_line_needs_no_extra_question_prompt(self):
        with patch('researchcheck.interactive.read_title', return_value={'status': 'candidates', 'candidates': []}) as read:
            self.chat(['帮我读一下 Attention Is All You Need，重点讲实验设置', 'q'])
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args[0], 'Attention Is All You Need')
        self.assertEqual(read.call_args.args[2], '重点讲实验设置')

    def test_ambiguous_chinese_input_cancel_never_downloads(self):
        with patch('researchcheck.interactive.read_title', side_effect=AssertionError('no read')):
            text = self.chat(['记忆检索', '', 'q'])
        self.assertIn('这句话想用于什么', text)

    def test_combined_links_and_export_use_explicit_path_and_remember_it(self):
        target = self.root / 'chosen folder'
        text = self.chat(['/use', '1', '找一下代码，论文保存到“%s”' % target, 'q'])
        self.assertIn('github.com/example', text)
        self.assertIn('论文已保存', text)
        self.assertEqual(len(list(target.glob('*.md'))), 1)
        self.assertEqual(SessionMemory(self.store.root).preferences['download_dir'], str(target))

    def test_download_uses_saved_directory_without_reasking(self):
        target = self.root / 'default-papers'
        memory = SessionMemory(self.store.root)
        memory.set_current(self.initial)
        memory.set_preferences(download_dir=str(target))
        text = self.chat(['1', '保存论文', 'q'])
        self.assertIn('使用常用目录', text)
        self.assertEqual(len(list(target.glob('*.md'))), 1)

    def test_export_success_still_reported_if_remembering_directory_fails(self):
        from researchcheck.assets_ui import download_menu
        from researchcheck.model_ui import Console
        memory = SessionMemory(self.store.root)
        output = []
        target = self.root / 'exported'
        with patch.object(memory, 'set_preferences', side_effect=OSError('permission denied')):
            result = download_menu(self.store, self.initial, Mock(), Console(output.append, color=False),
                                   memory, directory=str(target), format='original')
        self.assertTrue(Path(result['path']).is_file())
        self.assertIn('论文已保存', '\n'.join(output))
        self.assertIn('常用目录未能记住', '\n'.join(output))

    def test_question_then_download_does_both_in_order(self):
        target = self.root / 'after-question'
        self.chat(['/use', '1', '它使用了什么数据集？顺便保存论文到 %s' % target, 'q'])
        memory = SessionMemory(self.store.root)
        task = self.store.get(memory.current_task)
        self.assertIn('数据集', task['spec']['question'])
        self.assertEqual(task['spec']['parent_task'], self.initial)
        self.assertTrue(list(target.glob('*.md')))

    def test_comparison_uses_current_reading_preferences(self):
        memory = SessionMemory(self.store.root)
        memory.set_preferences(language='en', reading_depth='deep')
        self.chat(['比较论文', '1 2', 'compare the datasets', 'q'])
        comparison = next(self.store.get(r['id']) for r in self.store.list()
                          if self.store.get(r['id'])['spec'].get('mode') == 'comparison')
        papers = self.store.stage(comparison['id'], 'comparison')['papers']
        for p in papers:
            self.assertEqual(self.store.get(p['question_task'])['spec']['preferences'],
                             {'language': 'en', 'reading_depth': 'deep'})

    def test_current_paper_shortcuts_and_cancel_keep_selection(self):
        text = self.chat(['/use', '1', '3', '阅读偏好', '取消', 'q'])
        self.assertIn('github.com/example', text)
        self.assertIn('已返回', text)
        self.assertIsNotNone(SessionMemory(self.store.root).current_task)

    def test_preference_propagates_to_new_task_prompt_and_cache_identity(self):
        memory = SessionMemory(self.store.root)
        memory.set_current(self.initial)
        memory.set_preferences(language='en', reading_depth='brief')
        self.chat(['1', '它使用了哪些数据集？', 'q'])
        task = self.store.get(SessionMemory(self.store.root).current_task)
        self.assertEqual(task['spec']['preferences'], {'language': 'en', 'reading_depth': 'brief'})
        prompt = _messages(task, [])[0]['content']
        self.assertIn('Answer in English', prompt)
        self.assertIn('3到5', prompt)
        self.assertNotIn('用中文回答研究问题', prompt)
        self.assertNotIn('download_dir', prompt)

    def test_optional_model_router_is_bounded_and_hallucinated_title_requires_choice(self):
        session = ModelSession(self.store.root)
        preset = PRESETS['deepseek']
        session.activate({'provider': 'deepseek', 'base_url': preset['base_url'], 'model': preset['model']}, 'fake')
        with patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'fake'}), patch('researchcheck.llm.complete',
                return_value=({'action': 'read', 'title': 'invented paper'}, {})) as classify, patch(
                    'researchcheck.interactive.read_title', side_effect=AssertionError('no invented read')):
            text = self.chat(['记忆检索', '', 'q'])
        self.assertEqual(classify.call_count, 1)
        self.assertIn('这句话想用于什么', text)

    def test_pasted_credential_is_not_sent_to_intent_model(self):
        for value in ['sk-' + 'this-is-a-placeholder-secret-12345',
                      '我的密钥是' + 'sk-' + 'this-is-a-placeholder-secret-12345']:
            with self.subTest(value=value), patch('researchcheck.llm.complete',
                    side_effect=AssertionError('no secret forwarding')):
                text = self.chat([value, 'q'])
            self.assertIn('隐藏输入', text)
            self.assertNotIn('placeholder-secret', str(SessionMemory(self.store.root).last_question))

    def test_nested_question_prompt_also_rejects_accidental_key_paste(self):
        count = len(self.store.list())
        for value in ['sk-' + 'this-is-a-placeholder-secret-12345',
                      '它为什么需要' + 'sk-' + 'this-is-a-placeholder-secret-12345？']:
            with self.subTest(value=value), patch('researchcheck.interactive.read_title',
                    side_effect=AssertionError('no read')):
                text = self.chat(['Paper A', value, 'q'])
            self.assertEqual(len(self.store.list()), count)
            self.assertIn('隐藏输入', text)
            self.assertNotIn('placeholder-secret', SessionMemory(self.store.root).last_question)

    def test_changed_source_prevents_startup_restore(self):
        memory = SessionMemory(self.store.root)
        memory.set_current(self.initial)
        Path(self.store.get(self.initial)['spec']['paper']).write_text('changed')
        text = self.chat(['q'])
        self.assertIn('未恢复', text)
        self.assertNotIn('继续上次阅读？', text)
