import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.interactive import run_session
from researchcheck.discovery import read_title


class SessionTests(unittest.TestCase):
    def run_inputs(self, inputs, reader):
        output = []
        with tempfile.TemporaryDirectory() as temp, patch('researchcheck.interactive.read_title', reader):
            code = run_session(Mock(root=Path(temp)), input_fn=Mock(side_effect=inputs), output=output.append)
        self.assertEqual(code, 0)
        return '\n'.join(output)

    def test_two_papers_in_one_session_and_exit_from_question(self):
        reader = Mock(return_value={'status': 'candidates', 'candidates': []})
        output = self.run_inputs(['Paper A', 'Question A', 'Paper B', '', 'Paper C', '退出'], reader)
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(reader.call_args_list[0].args[0], 'Paper A')
        self.assertEqual(reader.call_args_list[0].args[2], 'Question A')
        self.assertEqual(reader.call_args_list[1].args[0], 'Paper B')
        self.assertIn('已退出', output)

    def test_failure_does_not_end_session(self):
        reader = Mock(side_effect=[OSError('network unavailable'), {'status': 'candidates'}])
        output = self.run_inputs(['Paper A', '', 'Paper B', 'question', 'q'], reader)
        self.assertEqual(reader.call_count, 2)
        self.assertIn('network unavailable', output)

    def test_empty_title_and_exit_aliases(self):
        for command in ('q', 'Q', '退出', 'exit', '\x1b'):
            reader = Mock()
            self.run_inputs(['', command], reader)
            reader.assert_not_called()

    def test_interrupt_and_eof_exit_cleanly(self):
        for error in (EOFError(), KeyboardInterrupt()):
            output = self.run_inputs([error], Mock())
            self.assertIn('已退出', output)

    def test_candidate_selection_reprompts_without_new_search(self):
        selected = []
        candidates = [{'id': 'a', 'title': 'Paper A'}, {'id': 'b', 'title': 'Paper B'}]

        def reader(*args, **kwargs):
            selected.append(kwargs['select_candidate'](candidates))
            return {'status': 'candidates', 'candidates': candidates}

        self.run_inputs(['Title', 'Question', '9', '2', 'q'], reader)
        self.assertEqual(selected, [candidates[1]])

    def test_result_shown_in_terminal(self):
        store = Mock()
        store.stage.return_value = {'checks': [{'key': 'top_k', 'paper_values': ['2']}]}
        output = []
        result = {'status': 'completed', 'source': {'title': 'Paper A'},
                  'report': '/tmp/report.md', 'task_id': 'example'}
        with tempfile.TemporaryDirectory() as temp, patch('researchcheck.interactive.read_title', return_value=result):
            store.root = Path(temp)
            run_session(store, Mock(side_effect=['Paper A', 'question', 'q']), output.append)
        text = '\n'.join(output)
        self.assertIn('top_k：2', text)
        self.assertIn('/tmp/report.md', text)

    def test_skipping_candidates_does_not_download_or_repeat_search(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Mock(root=Path(temp))
            search = {'query': 'title', 'candidates': [{'id': '1706.03762v7', 'title': 'Other'}]}
            with patch('researchcheck.discovery.discover', return_value=search) as discover, patch(
                    'researchcheck.discovery.acquire') as acquire:
                result = read_title('title', store, 'question', select_candidate=lambda c: None)
            self.assertEqual(result['status'], 'candidates')
            discover.assert_called_once()
            acquire.assert_not_called()

    def test_default_cli_starts_session_and_exits_successfully(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, '-m', 'researchcheck', '--state-dir', temp],
                                    input='q\n', text=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('论文标题', result.stdout)
        self.assertIn('已退出', result.stdout)


@unittest.skipUnless(os.name == 'posix', 'POSIX terminal checks')
class TerminalTests(unittest.TestCase):
    def test_real_pty_escape_and_unicode_editing_restore_terminal(self):
        import pty
        import termios
        for raw, expected in [(b'\x1b', b'EXIT'),
                              ('论文ab'.encode() + b'\x1b[D\x7f\r', '论文b'.encode())]:
            master, slave = pty.openpty()
            before = termios.tcgetattr(slave)
            code = ('from researchcheck.interactive import terminal_input,ExitSession\n'
                    'try: print(terminal_input("READY>"))\n'
                    'except ExitSession: print("EXIT")\n')
            process = subprocess.Popen([sys.executable, '-c', code], stdin=slave, stdout=slave, stderr=slave)
            try:
                output = b''
                deadline = time.monotonic() + 5
                while b'READY>' not in output and time.monotonic() < deadline:
                    if select.select([master], [], [], .1)[0]:
                        output += os.read(master, 65536)
                self.assertIn(b'READY>', output)
                os.write(master, raw)
                deadline = time.monotonic() + 5
                while process.poll() is None and time.monotonic() < deadline:
                    if select.select([master], [], [], .05)[0]:
                        output += os.read(master, 65536)
                self.assertIsNotNone(process.poll(), repr((raw, output)))
                while select.select([master], [], [], .1)[0]:
                    output += os.read(master, 65536)
                self.assertEqual(process.returncode, 0, output)
                self.assertIn(expected, output)
                after = termios.tcgetattr(slave)
                # macOS can set the transient PENDIN bit when re-enabling echo;
                # compare configured terminal flags, not pending-input state.
                before[3] &= ~getattr(termios, 'PENDIN', 0)
                after[3] &= ~getattr(termios, 'PENDIN', 0)
                self.assertEqual(after, before)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                os.close(master)
                os.close(slave)
