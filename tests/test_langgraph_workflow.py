import copy
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.models import load_spec
from researchcheck.store import Store
from researchcheck.workflow import run_task


class LangGraphWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        source = Path(__file__).resolve().parents[1] / 'examples/toy_memory'
        shutil.copytree(source, self.root / 'example')
        self.spec = load_spec(self.root / 'example/task.json')
        self.store = Store(self.root / 'state')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def completed_nodes(self, tid):
        return [e['payload']['node'] for e in self.store.events(tid)
                if e['kind'] == 'graph_node' and e['payload']['status'] == 'completed']

    def test_real_stategraph_edges_sqlite_checkpoints_and_minimal_state(self):
        for mode in ('paper', 'full'):
            tid = self.store.create(dict(self.spec, mode=mode))['id']
            result = run_task(self.store, tid)
            self.assertEqual(result['engine'], 'langgraph')
            nodes = self.completed_nodes(tid)
            self.assertEqual('verify' in nodes, mode == 'full')
            self.assertEqual(nodes[0], 'ingest')
            self.assertEqual(nodes[-1], 'finish')
            registry = self.store.stage(tid, 'graph_workflow')
            self.assertEqual(registry['next'], [])
            self.assertTrue(set(registry['state_keys']) <= {'task_id', 'last_node', 'verify_required', 'status'})
        connection = sqlite3.connect(self.store.root / 'langgraph.sqlite')
        try:
            self.assertGreater(connection.execute('SELECT COUNT(*) FROM checkpoints').fetchone()[0], 5)
        finally:
            connection.close()
        diagram = (self.store.root / 'graphs/workflow.mmd').read_text()
        self.assertIn('verify', diagram)
        self.assertIn('audit', diagram)

    def test_failed_report_resumes_pending_node_after_store_reopen(self):
        tid = self.store.create(self.spec)['id']
        with patch('researchcheck.workflow.render', side_effect=RuntimeError('injected report error')):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                run_task(self.store, tid)
        registry = self.store.stage(tid, 'graph_workflow')
        self.assertEqual(registry['next'], ['report'])
        run_id = self.store.stage(tid, 'verify')['id']
        self.store.close()
        self.store = Store(self.root / 'state')
        with patch('researchcheck.workflow.execute_verification', side_effect=AssertionError('must not rerun')), patch(
                'researchcheck.workflow.analyze', side_effect=AssertionError('must not rerun audit')):
            result = run_task(self.store, tid)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.store.stage(tid, 'verify')['id'], run_id)
        self.assertEqual(self.completed_nodes(tid).count('ingest'), 1)
        self.assertEqual(self.completed_nodes(tid).count('verify'), 1)
        actions = [e['payload']['action'] for e in self.store.events(tid) if e['kind'] == 'graph_run']
        self.assertEqual(actions, ['start', 'resume'])

    def test_completed_graph_refreshes_report_after_new_evidence(self):
        tid = self.store.create(self.spec)['id']
        run_task(self.store, tid)
        before = self.store.stage(tid, 'graph_workflow')['thread_id']
        unit = self.store.stage(tid, 'ingest')['paper']['units'][0]
        self.store.save(tid, 'evidence_search', {'evidence': [unit], 'trace': {'calls': 2}})
        self.store.event(tid, 'retrieval', {'calls': 2})
        with patch('researchcheck.workflow.execute_verification', side_effect=AssertionError('must not rerun')):
            result = run_task(self.store, tid)
        self.assertNotEqual(before, self.store.stage(tid, 'graph_workflow')['thread_id'])
        self.assertIn('Embedding 实际发起次数：2', Path(result['report']).read_text())

    def test_question_revision_invalidates_all_qa_derivatives(self):
        tid = self.store.create(self.spec)['id']
        run_task(self.store, tid)
        names = ['qa', 'qa_retrieval', 'qa_graph_input', 'qa_model_response', 'qa_raw', 'qa_validated',
                 'evidence_search', 'paper_links', 'graph_qa']
        for name in names:
            self.store.save(tid, name, {'old': True})
        revised = copy.deepcopy(self.spec)
        revised['question'] = 'A different question'
        self.store.revise(tid, revised, 'changed research question')
        for name in names:
            self.assertIsNone(self.store.stage(tid, name), name)

    def test_ambiguous_verification_is_not_automatically_dispatched_again(self):
        tid = self.store.create(self.spec)['id']
        with patch('researchcheck.workflow.execute_verification', side_effect=RuntimeError('lost result')) as execute:
            with self.assertRaises(RuntimeError):
                run_task(self.store, tid)
            with self.assertRaisesRegex(ValueError, '不自动重跑'):
                run_task(self.store, tid)
            self.assertEqual(execute.call_count, 1)
        self.assertEqual(run_task(self.store, tid, retry=True)['status'], 'completed')

    def test_source_guard_runs_before_resuming_pending_report(self):
        tid = self.store.create(self.spec)['id']
        with patch('researchcheck.workflow.render', side_effect=RuntimeError('pause')):
            with self.assertRaises(RuntimeError):
                run_task(self.store, tid)
        paper = Path(self.spec['paper'])
        paper.write_text(paper.read_text() + '\nchanged\n')
        with self.assertRaisesRegex(ValueError, '旧检查点不可复用'):
            run_task(self.store, tid)

    def test_prompt_dependency_change_cannot_relabel_cached_model_facts(self):
        spec = dict(self.spec, mode='paper', provider='api')
        tid = self.store.create(spec)['id']
        with patch('researchcheck.workflow.PROMPT_VERSION', 'prompt-v1'), patch(
                'researchcheck.workflow.extract_candidates', return_value={'call': {'prompt_version': 'prompt-v1'}}):
            run_task(self.store, tid)
        with patch('researchcheck.workflow.PROMPT_VERSION', 'prompt-v2'), patch(
                'researchcheck.workflow.extract_candidates', side_effect=AssertionError('do not repay')):
            with self.assertRaisesRegex(ValueError, '旧检查点不可复用'):
                run_task(self.store, tid)

    def test_link_scanner_upgrade_refreshes_graph_without_repeating_experiment(self):
        tid = self.store.create(self.spec)['id']
        run_task(self.store, tid)
        thread = self.store.stage(tid, 'graph_workflow')['thread_id']
        with patch('researchcheck.paper_assets.ASSET_VERSION', 'scanner-new'), patch(
                'researchcheck.workflow.execute_verification', side_effect=AssertionError('no rerun')):
            run_task(self.store, tid)
        self.assertNotEqual(thread, self.store.stage(tid, 'graph_workflow')['thread_id'])
        self.assertEqual(self.store.stage(tid, 'paper_links')['scanner_version'], 'scanner-new')
