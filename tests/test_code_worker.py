import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from researchcheck.code_worker import artifact, execute, verify_environment


class CodeWorkerTests(unittest.TestCase):
    """Only original trusted test scripts execute here, never downloaded code."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def script(self, text):
        path = self.root / 'trusted_probe.py'
        path.write_text(text)
        return ['python', '-B', str(path)]

    def test_original_child_script_gets_no_host_credentials(self):
        argv = self.script('import os,json\nprint(json.dumps({"key":os.getenv("RESEARCHCHECK_API_KEY"),"plugin":os.getenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD")}))')
        with patch.dict(os.environ, {'RESEARCHCHECK_API_KEY': 'hidden'}):
            result = execute(argv, self.root, {'timeout_seconds': 5, 'log_bytes': 1024})
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual(json.loads(result['log']), {'key': None, 'plugin': '1'})

    def test_original_infinite_child_times_out(self):
        result = execute(self.script('import time\ntime.sleep(30)'), self.root,
                         {'timeout_seconds': 0.2, 'log_bytes': 1024})
        self.assertEqual(result['failure'], 'timeout')

    def test_original_log_flood_is_bounded(self):
        result = execute(self.script('print("x" * 100000)'), self.root,
                         {'timeout_seconds': 5, 'log_bytes': 1024})
        self.assertEqual(result['failure'], 'log_limit')
        self.assertLessEqual(len(result['log']), 1024)

    def test_artifact_refuses_missing_symlink_large_and_traversal_outputs(self):
        good = self.root / 'good.json'
        good.write_bytes(b'{}')
        self.assertEqual(base64.b64decode(artifact(self.root, 'good.json', 10)), b'{}')
        (self.root / 'linked.json').symlink_to(good)
        for name, limit in [('linked.json', 10), ('good.json', 1), ('../outside.json', 10)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                artifact(self.root, name, limit)

    def test_fifo_is_rejected_without_blocking(self):
        os.mkfifo(self.root / 'pipe')
        with self.assertRaises(ValueError):
            artifact(self.root, 'pipe', 10)

    def test_sandbox_preflight_requires_enforced_resources_not_just_flags(self):
        limits = {'scratch_mb': 128, 'memory_mb': 2048, 'cpus': 1}
        contents = {'/proc/self/status': 'CapEff:\t00000000\nNoNewPrivs:\t1\n',
                    '/proc/mounts': 'overlay / overlay ro 0 0\nx /input bind ro 0 0\nx /runner bind ro 0 0\n',
                    '/sys/fs/cgroup/memory.max': str(2048 * 1024 * 1024),
                    '/sys/fs/cgroup/memory.swap.max': '0', '/sys/fs/cgroup/pids.max': '64',
                    '/sys/fs/cgroup/cpu.max': '100000 100000'}
        def read(path, *args, **kwargs):
            return contents[str(path)]
        with patch('researchcheck.code_worker.os.getuid', return_value=65534), patch(
                'researchcheck.code_worker.os.listdir', return_value=['lo']), patch.object(
                Path, 'read_text', read), patch('researchcheck.code_worker.os.statvfs',
                return_value=Mock(f_blocks=1024, f_frsize=1024)):
            verify_environment(limits)
            contents['/sys/fs/cgroup/memory.max'] = 'max'
            with self.assertRaises(ValueError):
                verify_environment(limits)
            contents['/sys/fs/cgroup/memory.max'] = str(2048 * 1024 * 1024)
            contents['/proc/self/status'] = 'CapEff:\t00000001\nNoNewPrivs:\t1\n'
            with self.assertRaises(ValueError):
                verify_environment(limits)
