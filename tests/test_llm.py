import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.llm import answer_paper, complete, validate_answer
from researchcheck.model_config import ModelSession, PRESETS, validate_profile
from researchcheck.model_ui import Console, settings
from researchcheck.interactive import run_session
from researchcheck.models import load_spec
from researchcheck.store import Store
from researchcheck.workflow import run_task
from researchcheck.discovery import read_title
from researchcheck.evidence import parse_document


def profile(name='deepseek', **kwargs):
    return validate_profile({'provider': name, 'base_url': PRESETS[name]['base_url'],
                             'model': PRESETS[name]['model'], **kwargs})


def response(payload, **kwargs):
    result = {'model': 'returned-model-version', 'usage': {'prompt_tokens': 100, 'completion_tokens': 50},
              'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(payload)}}]}
    result.update(kwargs)
    mock = Mock()
    mock.__enter__ = Mock(return_value=mock)
    mock.__exit__ = Mock(return_value=False)
    mock.read.return_value = json.dumps(result).encode()
    return mock


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.session = ModelSession(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_settings_roundtrip_never_stores_credentials(self):
        self.session.activate(profile(), 'secret-never-write')
        raw = self.session.path.read_text()
        self.assertNotIn('secret-never-write', raw)
        restored = ModelSession(self.root)
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(restored.key())
        self.assertEqual(restored.profile['model'], self.session.profile['model'])
        self.assertEqual(self.session.path.stat().st_mode & 0o777, 0o600)

    def test_profiles_reject_secret_fields_unsafe_urls_and_invalid_prices(self):
        for changes in [{'api_key': 'oops'}, {'base_url': 'http://example.com/v1'},
                        {'base_url': 'https://x.com/v1?key=secret'}, {'max_calls': True},
                        {'input_price': float('nan')}, {'max_cost': 1}]:
            with self.assertRaises(ValueError):
                profile(**changes)

    def test_provider_environment_keys_do_not_cross_services(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'q-key', 'DEEPSEEK_API_KEY': 'd-key'}, clear=True):
            self.session.activate(profile('qwen'))
            self.assertEqual(self.session.key(), 'q-key')
            self.session.activate(profile('deepseek'))
            self.assertEqual(self.session.key(), 'd-key')
            self.session.activate(profile('kimi'))
            self.assertIsNone(self.session.key())

    def test_three_provider_payloads_and_returned_usage(self):
        for name in ('qwen', 'deepseek', 'kimi'):
            self.session.activate(profile(name), 'fake-key')
            with patch('urllib.request.OpenerDirector.open', return_value=response({'ok': True})) as transport:
                payload, call = complete(self.session, [{'role': 'user', 'content': 'Return JSON'}])
            request = transport.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(body['model'], PRESETS[name]['model'])
            self.assertEqual(body['max_tokens'], 2048)
            self.assertNotIn('max_completion_tokens', body)
            self.assertFalse(body['stream'])
            self.assertTrue(payload['ok'])
            self.assertEqual(call['returned_model'], 'returned-model-version')
            self.assertIsNone(call['estimated_cost'])
            self.assertIsNone(call['actual_billed_cost'])
        self.assertEqual(self.session.calls, 3)

    def test_timeout_counts_toward_limit_without_retry_or_secret_echo(self):
        self.session.activate(profile(max_calls=1), 'secret-value')
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('secret-value')) as transport:
            with self.assertRaisesRegex(ValueError, '未自动重试') as caught:
                complete(self.session, [])
            self.assertNotIn('secret-value', str(caught.exception))
            with self.assertRaisesRegex(ValueError, '次数上限'):
                complete(self.session, [])
            self.assertEqual(transport.call_count, 1)

    def test_cost_preflight_blocks_network_and_no_currency_conversion(self):
        self.session.activate(profile(input_price=100, output_price=100, max_cost=.001), 'fake')
        with patch('urllib.request.OpenerDirector.open') as transport:
            with self.assertRaisesRegex(ValueError, '预算'):
                complete(self.session, [])
            transport.assert_not_called()
        self.assertEqual(self.session.calls, 0)

    def test_http_error_uses_actionable_message_without_response_body(self):
        self.session.activate(profile(), 'fake')
        with patch('urllib.request.OpenerDirector.open', side_effect=urllib.error.HTTPError(
                'https://api.deepseek.com', 401, 'sensitive upstream message', {}, None)):
            with self.assertRaisesRegex(ValueError, '密钥无效') as caught:
                complete(self.session, [])
        self.assertNotIn('sensitive', str(caught.exception))

    def test_answer_validation_rejects_fabricated_and_wrong_source_quotes(self):
        valid = {'text': 'A finding', 'evidence_id': 'p1', 'quote': 'the evidence'}
        result = validate_answer({'claims': [valid, dict(valid, quote='made up'),
                                dict(valid, evidence_id=[]), dict(valid, evidence_id='unknown')]},
                                 [{'id': 'p1', 'text': 'This is the evidence.'}])
        self.assertEqual(result['claims'], [valid])
        self.assertEqual(result['rejected_count'], 3)

    def test_menu_masked_key_persistence_and_status_panels(self):
        inputs = Mock(side_effect=['2', 'n'])
        output = []
        with patch.dict(os.environ, {}, clear=True):
            settings(self.session, inputs, Console(output.append, color=False), lambda p: 'hidden-secret')
        self.assertEqual(self.session.active, 'deepseek')
        self.assertNotIn('hidden-secret', '\n'.join(output) + self.session.path.read_text())
        self.assertIn('╭', '\n'.join(output))

    def test_commands_switch_online_then_offline_without_network(self):
        output = []
        with patch.dict(os.environ, {}, clear=True), patch('urllib.request.OpenerDirector.open') as transport:
            run_session(Mock(root=self.root), Mock(side_effect=[
                '/model', '1', 'n', '/status', '/offline', '/help', 'q']),
                        output.append, secret_fn=lambda p: 'secret')
            transport.assert_not_called()
        self.assertNotIn('secret', '\n'.join(output))
        self.assertEqual(ModelSession(self.root).active, 'offline')

    def test_complete_grounded_answer_artifacts_and_cache(self):
        store = Store(self.root / 'state')
        spec = load_spec(Path(__file__).resolve().parents[1] / 'examples/toy_memory/task.json')
        spec['mode'] = 'paper'
        spec['repo'] = None
        tid = store.create(spec)['id']
        try:
            run_task(store, tid)
            unit = store.stage(tid, 'ingest')['paper']['units'][0]
            self.session.activate(profile(input_price=1, output_price=2), 'secret-not-saved')
            payload = {'claims': [{'text': 'A model explanation', 'evidence_id': unit['id'],
                                    'quote': unit['text'][:20]}], 'limitations': ['synthetic test only']}
            with patch('urllib.request.OpenerDirector.open', return_value=response(payload)) as transport:
                answer = answer_paper(store, tid, self.session)
                again = answer_paper(store, tid, self.session)
            self.assertEqual(transport.call_count, 1)
            self.assertEqual(answer['claims'], again['claims'])
            self.assertEqual(answer['call'], again['call'])
            self.assertTrue(again['answer_cache_hit'])
            self.assertEqual(again['current_retrieval']['cache_hits'], 0)
            self.assertEqual(again['current_retrieval']['evidence_cache_hits'], len(answer['evidence']))
            self.assertEqual(again['current_retrieval']['calls'], 0)
            self.assertEqual(len(answer['claims']), 1)
            self.assertEqual(answer['call']['estimated_cost'], .0002)
            self.assertTrue(Path(answer['report']).is_file())
            self.assertNotIn('secret-not-saved', str(store.events(tid)) + Path(answer['report']).read_text())
            Path(answer['report']).write_text('tampered')
            with self.assertRaisesRegex(ValueError, '拒绝复用'):
                answer_paper(store, tid, self.session)
        finally:
            store.close()

    def test_terminal_control_characters_cannot_be_injected(self):
        output = []
        Console(output.append, color=False).panel('model', ['\x1b[31mtext\x07\x1b[0m'])
        self.assertNotIn('\x1b', ''.join(output))
        self.assertNotIn('\x07', ''.join(output))

    def test_online_paper_to_model_answer_and_unified_report(self):
        paper = Path(__file__).resolve().parents[1] / 'examples/toy_memory/paper.md'
        unit = parse_document(paper)['units'][0]
        candidate = {'id': '1706.03762v7', 'title': 'Synthetic title',
                     'fulltext_url': 'https://arxiv.org/html/1706.03762v7', 'retrieved_at': 'fixture'}
        store = Store(self.root / 'state')
        self.session.activate(profile(), 'fake-only')
        payload = {'claims': [{'text': 'A cited interpretation', 'evidence_id': unit['id'], 'quote': unit['text'][:20]}]}
        try:
            with patch('researchcheck.discovery.discover', return_value={'query': 'Synthetic title', 'candidates': [candidate]}), patch(
                    'researchcheck.discovery.acquire', return_value=(paper, candidate)), patch(
                    'urllib.request.OpenerDirector.open', return_value=response(payload)):
                result = read_title('Synthetic title', store, 'What are the retrieval conditions?', model_session=self.session)
            self.assertEqual(result['answer_status'], 'answered')
            text = Path(result['report']).read_text()
            self.assertIn('A cited interpretation', text)
            self.assertIn('API 实际发起次数：1', text)
            self.assertIn('e-' + unit['id'], text)
            self.assertNotIn('fake-only', str(store.get(result['task_id'])) + text)
        finally:
            store.close()

    def test_connection_test_is_explicit_and_counted(self):
        self.session.activate(profile())
        output = []
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'fake-env-key'}), patch(
                'urllib.request.OpenerDirector.open', return_value=response({'ok': True})) as transport:
            run_session(Mock(root=self.root), Mock(side_effect=['/test', '/status', 'q']), output.append)
        self.assertEqual(transport.call_count, 1)
        self.assertIn('连接成功', '\n'.join(output))
        self.assertIn('本会话调用 1 / 20', '\n'.join(output))
