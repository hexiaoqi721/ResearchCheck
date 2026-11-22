"""Publication boundaries must match Git ignore and index semantics."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.check_publication import audit, scan_text


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1]
        (self.root / '.gitignore').write_text((source / '.gitignore').read_text())
        (self.root / 'README.md').write_text('# Public example\n')

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.root), *args], check=True,
                              capture_output=True)

    def test_fresh_directory_excludes_workspaces_credentials_and_exports(self):
        for name in ('.researchcheck', '.researchcheck-manual-test', '.researchcheck-other',
                     'papers', 'research-reports', '.aws'):
            path = self.root / name
            path.mkdir()
            (path / 'private.txt').write_text('Private session')
        (self.root / '.env').write_text('private')
        (self.root / '.env.example').write_text('EXAMPLE_KEY=\n')
        files, findings = audit(self.root)
        self.assertEqual(set(files), {'.gitignore', '.env.example', 'README.md'})
        self.assertEqual(findings, [])
        self.assertFalse((self.root / '.git').exists())

    def test_tracked_private_file_is_flagged_despite_ignore_rule(self):
        self.git('init', '-q')
        private = self.root / '.researchcheck-private'
        private.mkdir()
        (private / 'record.json').write_text('{}')
        self.git('add', '-f', '.researchcheck-private/record.json')
        _, findings = audit(self.root)
        self.assertTrue(any('private runtime' in item[2] for item in findings))

    def test_staged_scan_reads_actual_index_not_clean_working_copy(self):
        self.git('init', '-q')
        token = 'sk-' + 'a' * 32
        file = self.root / 'README.md'
        file.write_text(token)
        self.git('add', 'README.md')
        file.write_text('# Safe working copy\n')
        self.assertEqual(audit(self.root)[1], [])
        files, findings = audit(self.root, staged=True)
        self.assertEqual(files, ['README.md'])
        self.assertEqual(findings[0][2], 'possible API token')
        self.assertNotIn(token, repr(findings))

    def test_personal_locations_are_redacted_and_example_email_is_allowed(self):
        home_path = str(Path('/Users') / 'example-user' / 'private')
        findings = scan_text('notes.md', home_path + '\nreader@example.test')
        self.assertEqual(findings, [('notes.md', 1, 'personal home path')])
        self.assertNotIn('example-user', repr(findings))

    def test_symlink_target_is_never_read(self):
        (self.root / 'external.txt').symlink_to('/path/to/nonexistent-private-file')
        _, findings = audit(self.root)
        self.assertIn(('external.txt', 0, 'missing/non-regular file requires review'), findings)

    def test_unquoted_environment_secret_in_example_file_is_detected(self):
        key = 'test-' + 'x' * 24
        findings = scan_text('.env.example', 'CUSTOM_API_KEY=' + key)
        self.assertEqual(findings, [('.env.example', 1, 'environment credential')])
        self.assertNotIn(key, repr(findings))
        self.assertEqual(scan_text('.env.example', 'CUSTOM_API_KEY=\n'), [])
