import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.evidence import parse_document
from researchcheck.retrieval import RetrievalSession, retrieve, validate_config


def response(texts, dimensions=2, invalid=False):
    items = []
    for i, text in enumerate(texts):
        # Deliberate fake vectors test ranking/schema only, not semantic quality.
        vector = [1., 0.] if ('meaning' in text or '意义' in text) else [0., 1.]
        items.append({'index': i, 'embedding': vector[:dimensions]})
    payload = {'data': list(reversed(items)), 'model': 'fake-test-version', 'usage': {'total_tokens': 25}}
    if invalid:
        payload['data'][0]['embedding'] = [float('nan'), 1]
    result = Mock()
    result.read.return_value = json.dumps(payload).encode()
    result.__enter__ = Mock(return_value=result)
    result.__exit__ = Mock(return_value=False)
    return result


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.paper = self.root / 'paper.md'
        self.paper.write_text('# Intro\nAn introductory note.\n\n# Data\nThe dataset consists of archived questions.\n'
                              '\n# Method\nThe proposed method captures meaning in passages.\n'
                              '\n# Evaluation\nWe report accuracy and recall metrics.\n')
        self.units = parse_document(self.paper)['units']
        self.session = RetrievalSession(self.root / 'state')

    def tearDown(self):
        self.temp.cleanup()

    def test_offline_chinese_topic_expansion_finds_english_evidence(self):
        before = copy.deepcopy(self.units)
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('offline must not call')):
            result = retrieve(self.units, '使用了什么数据集？', 2000)
        self.assertEqual(result['trace']['mode'], 'lexical')
        self.assertTrue(any('dataset' in u['text'] for u in result['evidence']))
        self.assertIn('dataset benchmark corpus', result['trace']['queries'][0])
        self.assertEqual(result['trace']['calls'], 0)
        self.assertEqual(self.units, before)

    def test_irrelevant_question_abstains_instead_of_using_anchors(self):
        result = retrieve(self.units, 'zyxwvnotfound', 2000)
        self.assertEqual(result['evidence'], [])
        self.assertTrue(result['trace']['warnings'])

    def test_filters_budget_and_exact_source_locations(self):
        result = retrieve(self.units, '数据集和准确率', 150, filters={'section': 'Evaluation'})
        self.assertTrue(result['evidence'])
        self.assertLessEqual(result['trace']['context_chars'], 150)
        lines = self.paper.read_text().splitlines()
        for unit in result['evidence']:
            loc = unit['locator']
            self.assertEqual(loc['section'], 'Evaluation')
            self.assertEqual(unit['text'], '\n'.join(lines[loc['line_start']-1:loc['line_end']]))
        self.assertEqual(retrieve(self.units, 'dataset', 1)['evidence'], [])

    def test_neighbors_do_not_cross_sections_or_source_versions(self):
        self.paper.write_text('# Long\n' + '\n'.join('line %d' % i for i in range(85)) + '\n# Other\nmarker\n')
        units = parse_document(self.paper)['units']
        units[1]['text'] += '\nneedle'
        units[1]['id'] = 'needle-unit'
        self.session.configure({'top_k': 1})
        result = retrieve(units, 'needle', 10000, self.session)
        self.assertTrue(result['trace']['neighbor_ids'])
        self.assertTrue(all(u['locator']['section'] == 'Long' for u in result['evidence']))
        self.assertTrue(all(u['version'] == units[1]['version'] for u in result['evidence']))

    def test_gap_query_rounds_are_bounded_and_identified_as_lexical_only(self):
        self.session.configure({'max_rounds': 3, 'top_k': 1, 'expand_neighbors': False})
        result = retrieve(self.units, '数据集和提示词', 2000, self.session)
        self.assertLessEqual(result['trace']['rounds'], 3)
        self.assertIn('prompt', result['trace']['missing_lexical_topics'])
        self.assertEqual(result['trace']['queries'][1], 'prompt template instruction')

    def test_config_credentials_not_written_and_environment_is_independent(self):
        self.session.configure({'mode': 'hybrid', 'provider': 'custom', 'base_url': 'https://embedding.example/v1'}, key='secret-value')
        self.assertNotIn('secret-value', self.session.path.read_text())
        self.assertEqual(self.session.path.stat().st_mode & 0o777, 0o600)
        restored = RetrievalSession(self.root / 'state')
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'unrelated-key'}, clear=True):
            self.assertIsNone(restored.key())
        with patch.dict(os.environ, {'RESEARCHCHECK_EMBEDDING_API_KEY': 'embed-key'}, clear=True):
            self.assertEqual(restored.key(), 'embed-key')
        with self.assertRaises(ValueError):
            self.session.configure({'api_key': 'not allowed'})

    def test_missing_embedding_key_is_explicit_lexical_fallback(self):
        self.session.configure({'mode': 'hybrid'})
        with patch.dict(os.environ, {}, clear=True), patch('urllib.request.OpenerDirector.open') as request:
            result = retrieve(self.units, '数据集', 2000, self.session)
        request.assert_not_called()
        self.assertEqual(result['trace']['mode'], 'lexical_fallback')
        self.assertTrue(any('密钥' in w for w in result['trace']['warnings']))
        self.assertTrue(result['evidence'])

    def test_hybrid_batch_order_cache_and_model_identity_invalidation(self):
        self.session.configure({'mode': 'hybrid', 'provider': 'custom', 'dimensions': 2,
                                'top_k': 1, 'expand_neighbors': False}, key='fake-only')
        def transport(request, timeout):
            body = json.loads(request.data)
            self.assertLessEqual(len(body['input']), 10)
            self.assertEqual(request.full_url, self.session.config['base_url'] + '/embeddings')
            return response(body['input'])
        with patch('urllib.request.OpenerDirector.open', side_effect=transport) as request:
            first = retrieve(self.units, '意义', 2000, self.session)
            second = retrieve(self.units, '意义', 2000, self.session)
            first_count = request.call_count
            self.assertEqual(second['trace']['calls'], 0)
            self.assertGreater(second['trace']['cache_hits'], 0)
            self.assertEqual(first['trace']['mode'], 'hybrid')
            self.assertIn('meaning', first['evidence'][0]['text'])
            self.session.configure({**self.session.config, 'model': 'another-version'})
            third = retrieve(self.units, '意义', 2000, self.session)
            self.assertGreater(request.call_count, first_count)
            self.assertGreater(third['trace']['calls'], 0)
        for cache in (self.session.root / 'cache/embeddings').glob('*.json'):
            value = json.loads(cache.read_text())
            self.assertEqual(value['returned_model'], 'fake-test-version')
            self.assertNotIn('fake-only', cache.read_text())

    def test_timeout_counts_once_and_budget_prevents_another_request(self):
        self.session.configure({'mode': 'hybrid', 'max_calls': 1}, key='private-test-key')
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('private-test-key')) as request:
            first = retrieve(self.units, '数据集', 2000, self.session)
            second = retrieve(self.units, '数据集', 2000, self.session)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.session.calls, 1)
        self.assertEqual(first['trace']['calls'], 1)
        self.assertEqual(second['trace']['calls'], 0)
        self.assertNotIn('private-test-key', str(first))
        self.assertEqual(first['trace']['mode'], 'lexical_fallback')

    def test_invalid_vectors_cannot_be_used_as_semantic_results(self):
        self.session.configure({'mode': 'hybrid', 'provider': 'custom', 'dimensions': 2}, key='fake-only')
        with patch('urllib.request.OpenerDirector.open', side_effect=lambda req, timeout: response(json.loads(req.data)['input'], invalid=True)):
            result = retrieve(self.units, '数据集', 2000, self.session)
        self.assertEqual(result['trace']['mode'], 'lexical_fallback')
        self.assertEqual(result['trace']['call_records'][0]['status'], 'failed')
        self.assertFalse(list((self.session.root / 'cache/embeddings').glob('*.json')))

    def test_input_scope_is_bounded_and_disclosed(self):
        self.session.configure({'mode': 'hybrid', 'provider': 'custom', 'dimensions': 2, 'max_input_chars': 1000}, key='fake')
        units = [dict(u) for u in self.units]
        units[0]['text'] = 'oversized ' * 1000
        with patch('urllib.request.OpenerDirector.open', side_effect=lambda req, timeout: response(json.loads(req.data)['input'])):
            result = retrieve(units, '数据集', 2000, self.session)
        self.assertLessEqual(result['trace']['input_chars'], 1000)
        self.assertLess(result['trace']['vector_scope_count'], len(units))
        self.assertTrue(any('覆盖' in w for w in result['trace']['warnings']))

    def test_bad_config_and_filters_fail_before_network(self):
        for config in ({'batch_size': 11}, {'max_calls': True}, {'base_url': 'http://example.com'}, {'base_url': 'https://u:p@example.com/v1'}):
            with self.assertRaises(ValueError):
                validate_config(config)
        with self.assertRaises(ValueError):
            retrieve(self.units, 'question', 1000, filters={'unknown': 'x'})
