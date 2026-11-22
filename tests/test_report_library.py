"""Readable report publication uses real files and does not touch task history."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.report_library import (
    MANIFEST, expand_selection, locate_reports, plan_reports, publish_reports,
)
from researchcheck.store import Store


class ReportLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def task(self, title='Attention Is All You Need', text='first answer', version='v1', paper_id='1706.03762v7'):
        source = self.root / 'paper.md'
        source.write_text(version)
        spec = {'mode': 'paper', 'paper': str(source), 'question': 'Explain ' + text,
                'source': {'title': title, 'id': paper_id}}
        tid = self.store.create(spec)['id']
        self.store.save(tid, 'ingest', {'paper': {'version': hashlib.sha256(version.encode()).hexdigest()}})
        out = self.store.task_dir(tid)
        for name in ('report.md', 'answer.md', 'answer.json', 'evidence.json', 'checks.json', 'qa_retrieval.json'):
            (out / name).write_text(text + ' ' + name)
        return tid

    def test_plan_has_readable_title_and_is_read_only(self):
        tid = self.task()
        plan = plan_reports(self.store, tid)
        self.assertEqual(Path(plan['directory']).name, 'Attention Is All You Need')
        self.assertFalse(Path(plan['root']).exists())
        self.assertEqual(plan['existing'], [])
        self.assertEqual({f['group'] for f in plan['files']}, {'report', 'answer'})

    def test_initial_publish_copies_allowlist_and_records_exact_hashes(self):
        tid = self.task()
        out = self.store.task_dir(tid)
        (out / 'secret.env').write_text('should stay private')
        (out / 'researchcheck.sqlite').write_text('private database')
        result = publish_reports(self.store, tid, plan_reports(self.store, tid))
        directory = Path(result['directory'])
        self.assertEqual(len(result['files']), 6)
        self.assertFalse((directory / 'secret.env').exists())
        self.assertFalse((directory / 'researchcheck.sqlite').exists())
        manifest = json.loads((directory / MANIFEST).read_text())
        for name, entry in manifest['files'].items():
            self.assertEqual(entry['task_id'], tid)
            self.assertEqual(entry['sha256'], hashlib.sha256((directory / name).read_bytes()).hexdigest())
            self.assertEqual((directory / name).read_bytes(), (out / name).read_bytes())

    def test_repeat_same_paper_defaults_to_keep_old_and_does_not_touch_history(self):
        first = self.task(text='old')
        a = publish_reports(self.store, first, plan_reports(self.store, first))
        later = self.task(text='new')
        plan = plan_reports(self.store, later)
        self.assertEqual(plan['directory'], a['directory'])
        self.assertTrue(all(f['exists'] for f in plan['files']))
        result = publish_reports(self.store, later, plan)
        self.assertEqual(result['files'], [])
        self.assertEqual((Path(a['directory']) / 'answer.md').read_text(), 'old answer.md')
        self.assertEqual((self.store.task_dir(later) / 'answer.md').read_text(), 'new answer.md')

    def test_selective_answer_replacement_keeps_json_and_provenance_together(self):
        first = self.task(text='old')
        initial = publish_reports(self.store, first, plan_reports(self.store, first))
        directory = Path(initial['directory'])
        (directory / 'my-notes.txt').write_text('manual notes')
        later = self.task(text='new')
        plan = plan_reports(self.store, later)
        self.assertEqual(set(expand_selection(plan, ['answer.md'])), {'answer.md', 'answer.json', 'qa_retrieval.json'})
        result = publish_reports(self.store, later, plan, ['answer.md'])
        self.assertEqual(len(result['files']), 3)
        self.assertEqual((directory / 'answer.md').read_text(), 'new answer.md')
        self.assertEqual((directory / 'answer.json').read_text(), 'new answer.json')
        self.assertEqual((directory / 'report.md').read_text(), 'old report.md')
        self.assertEqual((directory / 'my-notes.txt').read_text(), 'manual notes')
        manifest = json.loads((directory / MANIFEST).read_text())
        self.assertEqual(manifest['files']['report.md']['task_id'], first)
        self.assertEqual(manifest['files']['answer.md']['task_id'], later)
        self.assertTrue(any(e['name'] == 'my-notes.txt' and not e['managed'] for e in plan['existing']))

    def test_report_group_and_both_groups_expand_only_available_artifacts(self):
        tid = self.task()
        plan = plan_reports(self.store, tid)
        self.assertEqual(set(expand_selection(plan, ['report.md'])), {'report.md', 'checks.json', 'evidence.json'})
        self.assertEqual(set(expand_selection(plan, ['report.md', 'answer.md'])),
                         {f['name'] for f in plan['files']})
        with self.assertRaises(ValueError):
            expand_selection(plan, ['../secret.env'])

    def test_distinct_versions_and_papers_with_same_title_do_not_collide(self):
        first = self.task()
        a = publish_reports(self.store, first, plan_reports(self.store, first))
        version = self.task(version='v2')
        b = publish_reports(self.store, version, plan_reports(self.store, version))
        different_paper = self.task(paper_id='other-id')
        c = plan_reports(self.store, different_paper)
        self.assertNotEqual(a['directory'], b['directory'])
        self.assertNotIn(c['directory'], (a['directory'], b['directory']))
        matches = locate_reports(self.store, ' attention   is all you need ')
        self.assertEqual(len(matches), 2)

    def test_title_spelling_changes_keep_existing_identity_folder(self):
        first = self.task(title='Attention Is All You Need')
        initial = publish_reports(self.store, first, plan_reports(self.store, first))
        later = self.task(title='ATTENTION  IS ALL YOU NEED', text='new')
        plan = plan_reports(self.store, later)
        self.assertEqual(plan['directory'], initial['directory'])

    def test_local_source_identity_reuses_content_without_online_metadata(self):
        first = self.task(paper_id=None)
        self.store.db.execute('UPDATE tasks SET spec=? WHERE id=?', (json.dumps({
            'mode': 'paper', 'paper': str(self.root / 'paper.md'), 'question': 'local'}), first))
        self.store.db.commit()
        plan = plan_reports(self.store, first)
        self.assertEqual(Path(plan['directory']).name, 'paper')

    def test_unsafe_title_is_sanitized_but_preserves_chinese_and_spaces(self):
        tid = self.task(title='../../论文 Memory: A / B?')
        plan = plan_reports(self.store, tid)
        directory = Path(plan['directory'])
        self.assertEqual(directory.parent, self.store.root / 'reports')
        self.assertIn('论文 Memory', directory.name)
        self.assertNotIn('/', directory.name)
        self.assertNotIn(':', directory.name)
        publish_reports(self.store, tid, plan)

    def test_unmanaged_existing_folder_is_not_claimed_or_overwritten(self):
        tid = self.task()
        base = self.store.root / 'reports' / 'Attention Is All You Need'
        base.mkdir(parents=True)
        (base / 'report.md').write_text('my own file')
        plan = plan_reports(self.store, tid)
        self.assertNotEqual(Path(plan['directory']), base)
        publish_reports(self.store, tid, plan)
        self.assertEqual((base / 'report.md').read_text(), 'my own file')

    def test_custom_root_and_symlink_paths(self):
        tid = self.task()
        target = self.root / 'chosen folder'
        plan = plan_reports(self.store, tid, target)
        self.assertEqual(Path(plan['directory']).parent, target)
        publish_reports(self.store, tid, plan)
        self.assertEqual(len(locate_reports(self.store, plan['title'], target)), 1)
        link = self.root / 'alias'
        link.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            plan_reports(self.store, tid, link)

    def test_symlink_source_and_destination_are_rejected(self):
        tid = self.task()
        source = self.store.task_dir(tid) / 'answer.md'
        source.unlink()
        source.symlink_to(self.root / 'paper.md')
        with self.assertRaisesRegex(ValueError, '符号链接'):
            plan_reports(self.store, tid)
        source.unlink()
        source.write_text('restored')
        plan = plan_reports(self.store, tid)
        publish_reports(self.store, tid, plan)
        target = Path(plan['directory']) / 'answer.md'
        target.unlink()
        target.symlink_to(self.root / 'paper.md')
        with self.assertRaises(ValueError):
            plan_reports(self.store, tid)

    def test_changed_destination_or_source_invalidates_confirmation(self):
        first = self.task()
        publish_reports(self.store, first, plan_reports(self.store, first))
        later = self.task(text='new')
        plan = plan_reports(self.store, later)
        target = Path(plan['directory']) / 'report.md'
        target.write_text('edited after preview')
        with self.assertRaisesRegex(ValueError, '已变化'):
            publish_reports(self.store, later, plan, ['report.md'])
        plan = plan_reports(self.store, later)
        (self.store.task_dir(later) / 'answer.md').write_text('source edited')
        with self.assertRaisesRegex(ValueError, '已变化'):
            publish_reports(self.store, later, plan, ['answer.md'])

    def test_tampered_plan_and_cross_task_are_rejected(self):
        first = self.task()
        other = self.task()
        plan = plan_reports(self.store, first)
        with self.assertRaisesRegex(ValueError, '已变化'):
            publish_reports(self.store, other, plan)
        plan['directory'] = str(self.root / 'outside')
        with self.assertRaisesRegex(ValueError, '已变化'):
            publish_reports(self.store, first, plan)
        self.assertFalse((self.root / 'outside').exists())

    def test_partial_write_failure_rolls_back_all_completed_replacements(self):
        from researchcheck import report_library
        first = self.task(text='old')
        initial = publish_reports(self.store, first, plan_reports(self.store, first))
        directory = Path(initial['directory'])
        before = {p.name: p.read_bytes() for p in directory.iterdir()}
        later = self.task(text='new')
        plan = plan_reports(self.store, later)
        original = report_library._atomic
        calls = []
        def fail_second(path, raw):
            calls.append(path.name)
            if len(calls) == 2:
                raise OSError('simulated full disk')
            return original(path, raw)
        with patch.object(report_library, '_atomic', side_effect=fail_second):
            with self.assertRaisesRegex(OSError, 'full disk'):
                publish_reports(self.store, later, plan, ['report.md', 'answer.md'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in directory.iterdir()})

    def test_empty_selection_preserves_everything(self):
        tid = self.task()
        plan = plan_reports(self.store, tid)
        result = publish_reports(self.store, tid, plan, [])
        self.assertEqual(result['files'], [])
        self.assertFalse(Path(plan['directory']).exists())


if __name__ == '__main__':
    unittest.main()
