"""Actual LangGraph/SQLite recovery tests; model transport is simulated only."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from researchcheck import llm
from researchcheck.model_config import ModelSession, PRESETS, validate_profile
from researchcheck.models import load_spec
from researchcheck.store import Store
from researchcheck.workflow import run_task
from researchcheck.retrieval import RetrievalSession


def response(payload=None, content=None):
    result = {'model': 'simulated-response-model', 'usage': {'prompt_tokens': 30, 'completion_tokens': 20},
              'choices': [{'finish_reason': 'stop', 'message': {
                  'content': json.dumps(payload) if content is None else content}}]}
    value = Mock()
    value.__enter__ = Mock(return_value=value)
    value.__exit__ = Mock(return_value=False)
    value.read.return_value = json.dumps(result).encode()
    return value


class QAGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        paper = self.root / 'paper.md'
        paper.write_text('# Method\nThe method retrieves facts from a memory index.\n', encoding='utf-8')
        spec = self.root / 'task.json'
        spec.write_text(json.dumps({'mode': 'paper', 'paper': str(paper),
                                    'question': 'Explain the method'}), encoding='utf-8')
        self.tid = self.store.create(load_spec(spec))['id']
        run_task(self.store, self.tid)
        self.session = ModelSession(self.root / 'settings')
        self.profile = validate_profile({'provider': 'deepseek', 'model': PRESETS['deepseek']['model'],
                                         'base_url': PRESETS['deepseek']['base_url']})
        self.session.activate(self.profile, 'never-checkpoint-this-secret')
        unit = self.store.stage(self.tid, 'ingest')['paper']['units'][0]
        self.payload = {'claims': [{'text': 'The method uses a memory index.',
                                    'evidence_id': unit['id'], 'quote': 'retrieves facts from a memory index'}],
                        'limitations': ['Simulated transport; no scientific quality conclusion.']}

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def restart(self):
        self.store.close()
        self.store = Store(self.root / 'state')
        self.session = ModelSession(self.root / 'settings')
        self.assertIsNone(self.session.key())

    def node_attempts(self, node):
        return sum(e['kind'] == 'graph_node' and e['payload'].get('flow') == 'qa'
                   and e['payload'].get('node') == node and e['payload'].get('status') == 'started'
                   for e in self.store.events(self.tid))

    def test_four_real_nodes_persist_only_json_references(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)):
            answer = llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(answer['engine'], 'langgraph')
        registry = self.store.stage(self.tid, 'graph_qa')
        self.assertTrue(registry['checkpoint'])
        self.assertEqual(registry['next'], [])
        conn = sqlite3.connect(self.root / 'state/langgraph.sqlite')
        try:
            saver = SqliteSaver(conn, serde=JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=[]))
            checkpoint = saver.get_tuple({'configurable': {'thread_id': registry['thread_id']}}).checkpoint
        finally:
            conn.close()
        values = checkpoint['channel_values']
        self.assertEqual(set(values), {'task_id', 'revision', 'phase'})
        self.assertEqual(values['phase'], 'write_answer')
        self.assertNotIn('never-checkpoint-this-secret', json.dumps(checkpoint))
        self.assertNotIn('retrieves facts', json.dumps(checkpoint))
        public = self.store.stage(self.tid, 'qa_config')
        self.assertNotIn('never-checkpoint-this-secret', json.dumps(public))
        self.assertEqual(public['profile']['provider'], 'deepseek')
        mermaid = (self.root / 'state/graphs/qa.mmd').read_text()
        for node in ('retrieve_evidence', 'call_model', 'validate_citations', 'write_answer'):
            self.assertIn(node, mermaid)
            self.assertEqual(self.node_attempts(node), 1)

    def test_write_failure_resumes_only_output_node_after_process_restart(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            with patch('researchcheck.llm._persist_answer', side_effect=OSError('injected write failure')):
                with self.assertRaisesRegex(OSError, 'injected'):
                    llm.answer_paper(self.store, self.tid, self.session)
            self.assertEqual(self.store.stage(self.tid, 'graph_qa')['next'], ['write_answer'])
            self.restart()
            answer = llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(len(answer['claims']), 1)
        self.assertEqual(self.node_attempts('call_model'), 1)
        self.assertEqual(self.node_attempts('retrieve_evidence'), 1)
        self.assertEqual(self.node_attempts('write_answer'), 2)

    def test_validation_failure_preserves_paid_model_response(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            with patch('researchcheck.llm.validate_answer', side_effect=ValueError('injected validator failure')):
                with self.assertRaisesRegex(ValueError, 'injected'):
                    llm.answer_paper(self.store, self.tid, self.session)
            self.assertEqual(self.store.stage(self.tid, 'graph_qa')['next'], ['validate_citations'])
            self.restart()
            llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(self.node_attempts('call_model'), 1)
        self.assertEqual(self.node_attempts('validate_citations'), 2)

    def test_crash_after_transport_before_node_checkpoint_reuses_confirmed_response(self):
        real_save = self.store.save
        failed = False
        def save(task_id, name, value):
            nonlocal failed
            if name == 'qa_raw' and not failed:
                failed = True
                raise OSError('crash before call node commit')
            return real_save(task_id, name, value)
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            with patch.object(self.store, 'save', side_effect=save):
                with self.assertRaisesRegex(OSError, 'crash before'):
                    llm.answer_paper(self.store, self.tid, self.session)
            self.assertIsNotNone(self.store.stage(self.tid, 'qa_model_response'))
            self.restart()
            answer = llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)
        self.assertTrue(Path(answer['report']).is_file())
        self.assertEqual(self.node_attempts('call_model'), 2)
        self.assertEqual(sum(e['kind'] == 'qa_dispatch' for e in self.store.events(self.tid)), 1)

    def test_timeout_without_confirmed_response_never_reissues_on_resume(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('simulated timeout')) as transport:
            with self.assertRaisesRegex(ValueError, '未自动重试'):
                llm.answer_paper(self.store, self.tid, self.session)
            self.restart()
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(self.session.calls, 0)

    def test_malformed_confirmed_content_is_not_regenerated(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(content='not JSON')) as transport:
            with self.assertRaises(ValueError):
                llm.answer_paper(self.store, self.tid, self.session)
            self.restart()
            with self.assertRaises(ValueError):
                llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)

    def test_source_mutation_blocks_pending_graph_before_model_replay(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            with patch('researchcheck.llm._persist_answer', side_effect=OSError('output failed')):
                with self.assertRaises(OSError):
                    llm.answer_paper(self.store, self.tid, self.session)
            Path(self.store.get(self.tid)['spec']['paper']).write_text('different source')
            with self.assertRaisesRegex(ValueError, '版本已变化'):
                llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(transport.call_count, 1)

    def test_resume_task_restores_pending_qa_from_public_configuration(self):
        from researchcheck.workflow import resume_task
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            with patch('researchcheck.llm._persist_answer', side_effect=OSError('injected output failure')):
                with self.assertRaises(OSError):
                    llm.answer_paper(self.store, self.tid, self.session)
            self.restart()
            result = resume_task(self.store, self.tid)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(result['status'], 'completed')
        self.assertIn('The method uses a memory index.', Path(result['report']).read_text())
        self.assertEqual(self.store.stage(self.tid, 'graph_qa')['next'], [])

    def test_live_session_resume_preserves_matching_key_and_budget(self):
        from researchcheck.workflow import resume_task
        self.session.calls = 1  # a previous /test in the same live session
        with patch('researchcheck.llm.complete', side_effect=RuntimeError('before dispatch')):
            with self.assertRaisesRegex(RuntimeError, 'before dispatch'):
                llm.answer_paper(self.store, self.tid, self.session)
        with patch('urllib.request.OpenerDirector.open', return_value=response(self.payload)) as transport:
            result = resume_task(self.store, self.tid, model_session=self.session)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.session.calls, 2)
        self.assertEqual(transport.call_args.args[0].get_header('Authorization'),
                         'Bearer never-checkpoint-this-secret')
        self.assertNotIn('never-checkpoint-this-secret', str(self.store.stage(self.tid, 'qa_config')))

    def test_ambiguous_embedding_node_does_not_reissue_after_restart(self):
        self.session.retrieval = RetrievalSession(self.root / 'embedding')
        self.session.retrieval.configure({'mode': 'hybrid'}, 'fake-embedding-key')
        with patch('researchcheck.llm.retrieve', side_effect=RuntimeError('simulated crash after dispatch')) as retriever:
            with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                llm.answer_paper(self.store, self.tid, self.session)
            self.restart()
            self.session.retrieval = RetrievalSession(self.root / 'embedding')
            with self.assertRaisesRegex(ValueError, 'Embedding.*ambiguous'):
                llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(retriever.call_count, 1)

    def test_confirmed_retrieval_not_double_counted_if_input_commit_fails(self):
        located = llm.retrieve(self.store.stage(self.tid, 'ingest')['paper']['units'], 'Explain the method', 16000)
        located['trace']['calls'] = 2  # transport-independent ledger fixture
        real_save, failed = self.store.save, False
        def save(task_id, name, value):
            nonlocal failed
            if name == 'qa_graph_input' and not failed:
                failed = True
                raise OSError('input commit failed')
            return real_save(task_id, name, value)
        with patch('researchcheck.llm.retrieve', return_value=located) as retriever, patch(
                'urllib.request.OpenerDirector.open', return_value=response(self.payload)):
            with patch.object(self.store, 'save', side_effect=save):
                with self.assertRaisesRegex(OSError, 'input commit failed'):
                    llm.answer_paper(self.store, self.tid, self.session)
            self.restart()
            self.session.keys['deepseek'] = 'new-session-test-key'
            llm.answer_paper(self.store, self.tid, self.session)
        self.assertEqual(retriever.call_count, 1)
        retrievals = [e for e in self.store.events(self.tid) if e['kind'] == 'retrieval']
        self.assertEqual(sum(e['payload'].get('calls', 0) for e in retrievals), 2)
