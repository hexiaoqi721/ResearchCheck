import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from researchcheck.code_check import check_repository, directory, get_check, save_check
from researchcheck.code_runtime import (check_output, docker_command, run_check,
                                      runtime_status, validate_limits, _env)
from researchcheck.models import digest
from researchcheck.store import Store


class CodeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        (self.repo / 'demo.py').write_text('if __name__ == "__main__":\n    print("usage: demo")\n')
        self.store = Store(self.root / 'state')
        self.check = check_repository(self.store, str(self.repo))
        self.runtime = {'available': True, 'docker': '/usr/local/bin/docker',
                        'image_id': 'sha256:' + 'a' * 64}
        self.payload = {'worker_version': 1, 'exit_code': 0, 'failure': None,
                        'sandbox_verified': True,
                        'log': 'usage: demo\n', 'artifacts': {}, 'environment': {'python': '3.11'}}

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def transport(self, command, cwd, env, log, timeout):
        self.assertEqual(command[0], self.runtime['docker'])
        self.assertNotIn('RESEARCHCHECK_API_KEY', env)
        self.assertIn('--network', command)
        Path(log).write_text(json.dumps(self.payload))
        return {'exit_code': 0, 'failure': None}

    def run_mock(self, **kwargs):
        with patch('researchcheck.code_runtime.runtime_status', return_value=self.runtime), patch(
                'researchcheck.code_runtime._bounded_process', side_effect=self.transport) as process, patch(
                'researchcheck.code_runtime._control') as control:
            result = run_check(self.store, self.check['id'], **kwargs)
        return result, process, control

    def test_absent_docker_is_blocked_and_never_falls_back_to_host(self):
        with patch('researchcheck.code_runtime.runtime_status', return_value={'available': False, 'reason': '没有Docker'}), patch(
                'researchcheck.code_runtime._bounded_process', side_effect=AssertionError('no host fallback')):
            result = run_check(self.store, self.check['id'])
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(result['command_succeeded'])
        self.assertIsNone(result['paper_reproduced'])
        self.assertTrue(Path(result['record_path']).is_file())
        self.assertIn('没有Docker', Path(self.check['report']).read_text())

    def test_fixed_container_has_no_network_credentials_or_writable_host_mount(self):
        argv = docker_command(self.runtime, 'probe', self.repo, self.root / 'runner', 128, 2048, 1)
        self.assertIn('none', argv)
        self.assertIn('--read-only', argv)
        self.assertIn('ALL', argv)
        self.assertIn('no-new-privileges', argv)
        self.assertIn('65534:65534', argv)
        mounts = [argv[i + 1] for i, v in enumerate(argv) if v == '--mount']
        self.assertEqual(len(mounts), 2)
        self.assertTrue(all(value.endswith(',readonly') for value in mounts))
        self.assertNotIn('--privileged', argv)
        self.assertNotIn('--env', argv)
        self.assertTrue(any('size=128m' in v for v in argv))
        self.assertTrue(any('size=32m' in v for v in argv))
        self.assertEqual(argv[-5], self.runtime['image_id'])

    def test_host_env_never_passes_model_or_cloud_secrets_to_docker_cli(self):
        with patch.dict(os.environ, {'RESEARCHCHECK_API_KEY': 'private', 'AWS_SECRET_ACCESS_KEY': 'private'}):
            env = _env()
        self.assertNotIn('RESEARCHCHECK_API_KEY', env)
        self.assertNotIn('AWS_SECRET_ACCESS_KEY', env)

    def test_docker_desktop_credential_helper_can_be_found_without_host_secret_env(self):
        with patch('researchcheck.code_runtime.docker_binary', return_value='/Applications/Docker.app/Contents/Resources/bin/docker'):
            env = _env()
        self.assertIn('/Applications/Docker.app/Contents/Resources/bin', env['PATH'].split(os.pathsep))

    def test_success_records_scoped_checks_and_cleans_container(self):
        result, process, control = self.run_mock()
        self.assertEqual(result['status'], 'passed')
        self.assertTrue(result['output_validated'])
        self.assertEqual(result['paper_reproduction_status'], 'not_verified')
        self.assertEqual(process.call_count, 1)
        self.assertEqual(control.call_args.args[1][:2], ['rm', '-f'])
        self.assertTrue(Path(result['record_path']).is_file())

    def test_successful_run_is_cached_without_reexecution(self):
        first, _, _ = self.run_mock()
        second, process, control = self.run_mock()
        self.assertTrue(second['cached'])
        self.assertEqual(first['id'], second['id'])
        process.assert_not_called()
        control.assert_not_called()

    def test_modified_output_prevents_cached_success(self):
        result, _, _ = self.run_mock()
        Path(result['artifacts'][0]['path']).write_text('changed')
        with self.assertRaisesRegex(ValueError, '产物'):
            self.run_mock()

    def test_failed_run_requires_explicit_retry_and_keeps_history(self):
        self.payload.update(exit_code=1, log='ModuleNotFoundError: missing')
        first, _, _ = self.run_mock()
        self.assertEqual(first['status'], 'failed')
        with self.assertRaisesRegex(ValueError, '--retry'):
            self.run_mock()
        self.payload.update(exit_code=0, log='usage: demo')
        second, _, _ = self.run_mock(retry=True)
        self.assertEqual(second['status'], 'passed')
        self.assertEqual(len(get_check(self.store, self.check['id'])['runs']), 2)
        self.assertNotEqual(first['id'], second['id'])

    def test_incomplete_worker_protocol_does_not_pass(self):
        self.payload.pop('worker_version')
        result, _, control = self.run_mock()
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['output_validated'])
        self.assertEqual(control.call_count, 1)

    def test_missing_sandbox_enforcement_blocks_before_repo_execution(self):
        self.payload.update(sandbox_verified=False, child_started=False, exit_code=126)
        result, _, _ = self.run_mock()
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(result['command_succeeded'])
        self.assertEqual(result['failure_kind'], 'sandbox_preflight')

    def test_exit_zero_without_expected_help_output_fails_output_check(self):
        self.payload['log'] = ''
        result, _, _ = self.run_mock()
        self.assertTrue(result['command_succeeded'])
        self.assertFalse(result['output_validated'])
        self.assertEqual(result['status'], 'failed')

    def test_timeout_or_log_overflow_cleans_container_and_keeps_record(self):
        with patch('researchcheck.code_runtime.runtime_status', return_value=self.runtime), patch(
                'researchcheck.code_runtime._bounded_process', return_value={'exit_code': -9, 'failure': 'wall-time budget exceeded'}), patch(
                'researchcheck.code_runtime._control') as cleanup:
            result = run_check(self.store, self.check['id'])
        self.assertEqual(result['status'], 'failed')
        self.assertIn('wall-time', result['failure'])
        self.assertEqual(cleanup.call_args.args[1][:2], ['rm', '-f'])

    def test_plan_hash_and_command_shape_both_checked(self):
        self.check['plans'][0]['argv'] = ['sh', '-c', 'echo unsafe']
        save_check(self.store, self.check)
        with self.assertRaisesRegex(ValueError, '身份'):
            run_check(self.store, self.check['id'])
        self.check['plan_hash'] = digest(self.check['plans'])
        save_check(self.store, self.check)
        with self.assertRaises(ValueError):
            run_check(self.store, self.check['id'])

    def test_changed_source_rejected_before_container(self):
        path = directory(self.store, self.check['id']) / 'source/demo.py'
        path.chmod(0o644)
        path.write_text('print("changed")')
        with self.assertRaisesRegex(ValueError, '快照已变化'), patch(
                'researchcheck.code_runtime.runtime_status', side_effect=AssertionError('no dispatch')):
            run_check(self.store, self.check['id'])

    def test_result_cannot_export_unplanned_host_files(self):
        self.payload['artifacts'] = {'../outside': base64.b64encode(b'bad').decode()}
        result, _, _ = self.run_mock()
        self.assertEqual(result['status'], 'failed')
        self.assertFalse((self.root / 'outside').exists())

    def test_limits_are_enforced_including_combined_writable_memory(self):
        for changes in ({'timeout_seconds': 0}, {'cpus': True}, {'cpus': float('nan')},
                        {'scratch_mb': 256, 'memory_mb': 256}, {'network': 'host'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_limits(changes)

    def test_pytest_requires_actual_nonzero_test_count(self):
        plan = {'contract': {'type': 'pytest'}}
        for code, log, expected in [(0, '7 passed in 0.1s', True), (0, 'no tests ran', False),
                                     (1, '7 passed, 1 failed', False)]:
            valid, _ = check_output(plan, {'exit_code': code, 'log': log}, {})
            self.assertEqual(valid, expected)

    def test_retrieval_contract_requires_valid_shape_ids_and_finite_scores(self):
        plan = {'contract': {'type': 'retrieval_json'}}
        value = {'adapter': 'bm25s_mini', 'corpus_size': 3, 'query_count': 1,
                 'retrieved_ids': [[0, 1]], 'scores': [[1.0, 0.0]]}
        self.assertTrue(check_output(plan, {'exit_code': 0}, {'result.json': json.dumps(value)})[0])
        value['scores'] = [[float('nan'), 0]]
        self.assertFalse(check_output(plan, {'exit_code': 0}, {'result.json': json.dumps(value)})[0])
        self.assertFalse(check_output(plan, {'exit_code': 0}, {})[0])

    def test_missing_docker_status_has_actionable_message(self):
        with patch('researchcheck.code_runtime.docker_binary', return_value=None):
            status = runtime_status()
        self.assertFalse(status['available'])
        self.assertIn('Docker', status['reason'])
        self.assertIn('https://', status['next'])


@unittest.skipUnless(os.environ.get('RESEARCHCHECK_TEST_DOCKER') == '1',
                     '真实容器测试需显式 RESEARCHCHECK_TEST_DOCKER=1 及已准备的镜像')
class RealDockerCodeTests(unittest.TestCase):
    def test_container_runs_a_small_original_script_with_output_checks(self):
        self.assertTrue(runtime_status()['available'], '请先 code-env --prepare')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / 'repo'
            repo.mkdir()
            (repo / 'probe.py').write_text('if __name__ == "__main__":\n    print("usage: probe")\n')
            store = Store(root / 'state')
            try:
                check = check_repository(store, str(repo))
                run = run_check(store, check['id'])
                self.assertEqual(run['status'], 'passed', run)
                self.assertTrue(run['sandbox_verified'])
            finally:
                store.close()

    def test_real_container_applies_storage_network_memory_and_credential_boundaries(self):
        self.assertTrue(runtime_status()['available'], '请先 code-env --prepare')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / 'repo'
            repo.mkdir()
            (repo / 'probe.py').write_text('''import os
from pathlib import Path
if __name__ == "__main__":
    assert os.getenv("RESEARCHCHECK_API_KEY") is None
    assert all(not (int((p / "flags").read_text().strip(), 16) & 1)
               for p in Path("/sys/class/net").iterdir() if p.name != "lo" and p.is_dir())
    memory = Path("/sys/fs/cgroup/memory.max")
    if memory.exists():
        assert int(memory.read_text()) <= 2048 * 1024 * 1024
    storage = os.statvfs("/scratch")
    assert storage.f_blocks * storage.f_frsize <= 128 * 1024 * 1024
    try:
        Path("/rootfs-must-be-readonly").write_text("bad")
    except OSError:
        pass
    else:
        raise AssertionError("writable root")
    print("usage: conformance probe passed")
''')
            store = Store(root / 'state')
            try:
                check = check_repository(store, str(repo))
                run = run_check(store, check['id'])
                self.assertEqual(run['status'], 'passed', run)
            finally:
                store.close()
