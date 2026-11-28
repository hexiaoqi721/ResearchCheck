import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from researchcheck.__main__ import main
from researchcheck.code_ui import route_code
from researchcheck.interactive import run_session
from researchcheck.store import Store


class CodeInteractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / 'paper code'
        self.repo.mkdir()
        (self.repo / 'demo.py').write_text('if __name__ == "__main__":\n    print("usage: demo")\n')
        self.store = Store(self.root / 'state')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def chat(self, inputs):
        output = []
        with patch('researchcheck.code_runtime.docker_binary', return_value=None):
            run_session(self.store, Mock(side_effect=inputs), output.append)
        return '\n'.join(output)

    def test_chinese_routes_do_not_swallow_research_questions(self):
        self.assertEqual(route_code('检查这篇论文的代码是否可以在本地运行')['action'], 'code_check')
        self.assertEqual(route_code('检查仓库能否运行 https://github.com/example/project')['source'],
                         'https://github.com/example/project')
        self.assertIsNone(route_code('论文中的代码是否与方法一致？'))
        self.assertEqual(route_code('准备代码运行环境')['action'], 'code_env')
        self.assertIsNone(route_code('/code-check')['source'])

    def test_direct_local_path_and_default_report_only_never_execute(self):
        with patch('researchcheck.code_runtime._bounded_process', side_effect=AssertionError('not authorized')):
            text = self.chat(['检查代码能不能跑 "' + str(self.repo) + '"', '', 'q'])
        self.assertIn('只保留检查报告', text)
        self.assertIn('尚未执行仓库代码', text)
        rows = self.store.db.execute('SELECT payload FROM code_checks').fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0][0])['runs'], [])

    def test_no_docker_is_reported_as_blocked_without_host_fallback(self):
        text = self.chat(['检查代码', str(self.repo), '1', 'q'])
        self.assertIn('尚未执行：运行条件不足', text)
        self.assertIn('未安装Docker', text)
        self.assertIn('论文复现：尚未验证', text)

    def test_history_reopens_saved_plan_without_reacquiring_sources(self):
        self.chat(['检查代码', str(self.repo), '2', 'q'])
        with patch('researchcheck.code_ui.check_repository', side_effect=AssertionError('no download')):
            text = self.chat(['代码检查记录', '1', '2', 'q'])
        self.assertIn('最近代码检查', text)
        self.assertIn('当前计划', text)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM code_checks').fetchone()[0], 1)

    def test_image_preparation_only_occurs_after_explicit_menu_choice(self):
        status = {'available': False, 'docker_ready': True, 'reason': '镜像未准备'}
        run = {'status': 'passed', 'command_succeeded': True, 'output_validated': True,
               'record_path': '/example/run.json', 'failure': None}
        with patch('researchcheck.code_ui.runtime_status', return_value=status), patch(
                'researchcheck.code_ui.environment_menu') as prepare, patch(
                'researchcheck.code_ui.run_check', return_value=run) as execute:
            self.chat(['检查代码', str(self.repo), '2', 'q'])
            prepare.assert_not_called()
            execute.assert_not_called()
            self.chat(['检查代码', str(self.repo), '1', 'q'])
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(execute.call_count, 1)

    def test_paper_link_selection_is_explicit(self):
        with patch('researchcheck.paper_assets.inspect_links', return_value={'candidates': [
                {'url': 'https://github.com/example/project', 'relation': 'uncertain', 'evidence': []}]}), patch(
                'researchcheck.code_ui.check_repository', side_effect=AssertionError('no read before selection')):
            from researchcheck.code_ui import check_menu
            from researchcheck.model_ui import Console
            output = []
            check_menu(self.store, Mock(side_effect=['', '']), Console(output.append, color=False), paper_task_id='dummy')
        self.assertIn('关联不明', '\n'.join(output))

    def test_cli_static_check_and_report_share_persistent_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['--state-dir', str(self.root / 'cli'), 'code-check', str(self.repo)])
        self.assertEqual(code, 0)
        check = json.loads(output.getvalue())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(['--state-dir', str(self.root / 'cli'), 'code-report', check['id']])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())['id'], check['id'])

    def test_cli_environment_and_execution_return_blocked_exit_code(self):
        with patch('researchcheck.code_runtime.docker_binary', return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--state-dir', str(self.root / 'cli'), 'code-env']), 2)

