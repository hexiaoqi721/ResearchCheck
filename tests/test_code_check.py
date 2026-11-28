import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from researchcheck.code_check import check_repository, get_check
from researchcheck.code_sources import github_identity, relative_name, selected, snapshot, verify_snapshot
from researchcheck.store import Store


class CodeCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        (self.repo / 'README.md').write_text('# Example\nRun python demo.py --help\nRun pytest tests/\n')
        (self.repo / 'demo.py').write_text('if __name__ == "__main__":\n    print("help")\n')
        (self.repo / 'tests').mkdir()
        (self.repo / 'tests/test_probe.py').write_text('def test_probe():\n    assert True\n')
        self.store = Store(self.root / 'state')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def check(self):
        return check_repository(self.store, str(self.repo))

    def test_real_graph_inspection_persists_without_importing_repository(self):
        (self.repo / 'setup.py').write_text('raise RuntimeError("must never execute")\n')
        result = self.check()
        self.assertEqual(result['status'], 'ready')
        self.assertEqual([p['kind'] for p in result['plans']], ['pytest', 'help'])
        self.assertEqual(get_check(self.store, result['id']), result)
        self.assertIn('尚未执行仓库代码', Path(result['report']).read_text())
        self.assertEqual(result['runs'], [])

    def test_source_hash_changes_when_source_changes(self):
        first = self.check()
        (self.repo / 'demo.py').write_text('print("changed")\n')
        second = self.check()
        self.assertNotEqual(first['snapshot']['snapshot_hash'], second['snapshot']['snapshot_hash'])
        self.assertNotEqual(first['id'], second['id'])

    def test_local_subdirectory_does_not_claim_an_unrelated_parent_commit(self):
        with patch('researchcheck.code_sources.subprocess.run', return_value=Mock(
                stdout=str(self.root).encode())) as git:
            result = self.check()
        self.assertIsNone(result['snapshot']['commit'])
        self.assertEqual(git.call_count, 1)

    def test_private_configuration_and_binary_data_are_excluded(self):
        (self.repo / '.env').write_text('PRIVATE=hidden')
        (self.repo / 'model-settings.json').write_text('{}')
        (self.repo / 'picture.png').write_bytes(b'\x00\xff')
        result = self.check()
        files = result['snapshot']['files']
        self.assertNotIn('.env', files)
        self.assertNotIn('model-settings.json', files)
        self.assertNotIn('picture.png', files)
        self.assertTrue(selected('tokenization.py'))

    def test_symlink_is_not_copied_or_followed(self):
        (self.repo / 'secret.py').symlink_to(self.root / 'missing')
        result = self.check()
        self.assertEqual(result['status'], 'failed')
        self.assertIn('链接', result['error'])

    def test_no_entry_results_in_analysis_only(self):
        (self.repo / 'demo.py').unlink()
        (self.repo / 'tests/test_probe.py').unlink()
        result = self.check()
        self.assertEqual(result['status'], 'analysis_only')
        self.assertEqual(result['plans'], [])

    def test_small_prompt_templates_required_by_paper_tests_are_preserved(self):
        (self.repo / 'question.prompt').write_text('Question: {question}\nAnswer:')
        result = self.check()
        self.assertIn('question.prompt', result['snapshot']['files'])

    def test_syntax_errors_are_observations_not_executions(self):
        (self.repo / 'broken.py').write_text('def nope(:\n')
        result = self.check()
        self.assertEqual(result['analysis']['syntax']['errors'][0]['path'], 'broken.py')
        self.assertEqual(result['status'], 'ready')

    def test_literal_dependencies_and_python_version_have_sources(self):
        (self.repo / 'setup.py').write_text('setup(install_requires=["numpy>=1.20"], python_requires=">=3.9")')
        (self.repo / 'pyproject.toml').write_text('[project]\nrequires-python=">=3.10"\ndependencies=["pytest>=8"]\n')
        result = self.check()
        self.assertIn('numpy>=1.20', result['analysis']['dependencies'])
        self.assertIn('pytest>=8', result['analysis']['dependencies'])
        self.assertTrue(any(o['kind'] == 'Python版本声明' and o['path'] == 'pyproject.toml'
                            for o in result['analysis']['observations']))

    def test_tampered_snapshot_and_root_symlink_rejected(self):
        result = self.check()
        root = Path(result['report']).parent / 'source'
        path = root / 'demo.py'
        path.chmod(0o644)
        path.write_text('print("tampered")')
        with self.assertRaisesRegex(ValueError, '变化'):
            verify_snapshot(root, result['snapshot'])

    def test_input_paths_and_repository_urls_are_bounded(self):
        for name in ('../bad.py', '/bad.py', 'a/../bad.py', 'a\\bad.py', 'a\nb.py'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                relative_name(name)
        for url in ('http://github.com/a/b', 'https://github.com.evil/a/b',
                    'https://github.com/a/b?key=x', 'https://github.com/a/b/tree/main'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                github_identity(url)
        self.assertEqual(github_identity('https://github.com/example/project.git'), 'example/project')

    def test_remote_tree_locks_commit_skips_large_data_and_records_omissions(self):
        sha = 'a' * 40
        responses = {'https://api.github.com/repos/example/project': {'default_branch': 'main', 'license': {'spdx_id': 'MIT'}},
            'https://api.github.com/repos/example/project/commits/main': {'sha': sha},
            'https://api.github.com/repos/example/project/git/trees/' + sha + '?recursive=1': {
                'truncated': False, 'tree': [
                    {'path': 'demo.py', 'type': 'blob', 'mode': '100644', 'size': 10},
                    {'path': 'data.json', 'type': 'blob', 'mode': '100644', 'size': 2000000}]}}
        def fetch(url, maximum, timeout):
            if url.startswith('https://raw.githubusercontent.com/'):
                self.assertIn(sha, url)
                return b'print(1)\n'
            return json.dumps(responses[url]).encode()
        with patch('researchcheck.code_sources._fetch', side_effect=fetch):
            result = snapshot('https://github.com/example/project', self.root / 'remote')
        self.assertEqual(result['commit'], sha)
        self.assertEqual(list(result['files']), ['demo.py'])
        self.assertEqual(result['omitted'][0]['path'], 'data.json')

    def test_remote_truncated_tree_is_not_a_complete_snapshot(self):
        responses = [{'default_branch': 'main'}, {'sha': 'b' * 40}, {'truncated': True, 'tree': []}]
        with patch('researchcheck.code_sources._fetch', side_effect=[json.dumps(r).encode() for r in responses]):
            result = check_repository(self.store, 'https://github.com/example/project')
        self.assertEqual(result['status'], 'failed')
        self.assertIn('不完整', result['error'])
