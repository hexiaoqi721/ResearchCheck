import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.models import load_spec
from researchcheck.store import Store
from researchcheck.workflow import run_task
from researchcheck.workspace import library, followup, compare


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        self.ids = []
        for i in (1, 2):
            paper = self.root / ('p%d.md' % i)
            paper.write_text('# Paper %d\n\ntop_k: %d\nmodel: model-%d\n' % (i, i, i))
            spec = self.root / 'task.json'
            spec.write_text(json.dumps({'mode': 'paper', 'paper': str(paper), 'question': 'initial'}))
            tid = self.store.create(load_spec(spec))['id']
            run_task(self.store, tid)
            self.ids.append(tid)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_followup_reuses_snapshot_without_network_and_preserves_parent(self):
        before = self.store.stage(self.ids[0], 'report')
        with patch('researchcheck.discovery.fetch', side_effect=AssertionError('no download')):
            result = followup(self.store, self.ids[0], 'new explicit question')
        self.assertNotEqual(result['task_id'], self.ids[0])
        self.assertEqual(self.store.stage(self.ids[0], 'report'), before)
        child = self.store.get(result['task_id'])
        self.assertEqual(child['spec']['parent_task'], self.ids[0])
        self.assertEqual(child['spec']['question'], 'new explicit question')
        self.assertEqual(len(library(self.store)), 2)

    def test_modified_source_rejected_before_creating_question(self):
        Path(self.store.get(self.ids[0])['spec']['paper']).write_text('changed')
        count = len(self.store.list())
        with self.assertRaisesRegex(ValueError, '已变化'):
            followup(self.store, self.ids[0], 'question')
        self.assertEqual(len(self.store.list()), count)

    def test_comparison_matrix_has_both_sources_unknowns_and_provenance(self):
        result = compare(self.store, self.ids, 'Compare retrieval settings')
        text = Path(result['report']).read_text()
        self.assertEqual(result['status'], 'completed')
        self.assertIn('model-1', text)
        self.assertIn('model-2', text)
        self.assertIn('未知', text)
        self.assertIn('不依据不同数据集', text)
        self.assertEqual(len(library(self.store)), 2)
        self.assertTrue(all(self.store.stage(r['question_task'], 'ingest') for r in result['papers']))

    def test_repeated_paper_and_empty_question_rejected(self):
        for ids in ([self.ids[0]], [self.ids[0], self.ids[0]]):
            with self.assertRaises(ValueError):
                compare(self.store, ids, 'question')
        with self.assertRaises(ValueError):
            compare(self.store, self.ids, '')

    def test_one_failed_paper_does_not_become_successful_comparison(self):
        from researchcheck.workspace import followup as real
        def fail_second(store, tid, question, session):
            if tid == self.ids[1]:
                raise ValueError('injected model failure')
            return real(store, tid, question, session)
        with patch('researchcheck.workspace.followup', side_effect=fail_second):
            result = compare(self.store, self.ids, 'question')
        self.assertEqual(result['status'], 'needs_attention')
        self.assertIn('injected model failure', Path(result['report']).read_text())
