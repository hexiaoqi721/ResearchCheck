"""Semantic ranking interface tests use simulated HTTP, never quality claims."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.model_config import ModelSession, PRESETS
from researchcheck.paper_ranker import rank_papers, validate_assessments


def interest(**changes):
    return {'version': 1, 'topic': 'RAG', 'priorities': ['方法改进'], 'secondary_interests': ['应用案例'],
            'deprioritized_interests': ['视觉'], 'strict_exclusions': [], 'focus': 'methods',
            'concepts': [{'name': 'RAG', 'aliases': ['RAG', 'retrieval augmented generation']}],
            'related_directions': ['重排'], **changes}


def paper(number=1, **changes):
    return {'id': '2611.%05dv1' % number, 'title': 'RAG Method %s' % number,
            'abstract': 'We propose a new reranking method for RAG. Vision is only a future direction.', **changes}


def assessment(value, **changes):
    return {'id': value['id'], 'category': 'method', 'relevance': 3, 'priority': 'high',
            'reason': '提出新的重排方法，符合方法研究兴趣。',
            'evidence': [{'field': 'abstract', 'quote': 'We propose a new reranking method for RAG.'}],
            'exclusion': None, **changes}


def response(values=None, *, content=None, finish='stop'):
    result = {'model': 'returned-version', 'usage': {'prompt_tokens': 150, 'completion_tokens': 60},
              'choices': [{'finish_reason': finish, 'message': {
                  'content': content if content is not None else json.dumps({'assessments': values})}}]}
    mock = Mock()
    mock.__enter__ = Mock(return_value=mock)
    mock.__exit__ = Mock(return_value=False)
    mock.read.return_value = json.dumps(result).encode()
    return mock


class PaperRankerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.session = ModelSession(self.root)
        self.session.activate({'provider': 'deepseek', 'model': PRESETS['deepseek']['model'],
                               'base_url': PRESETS['deepseek']['base_url']}, 'ranker-private-key')
        self.artifacts = self.root / 'receipts'

    def tearDown(self):
        self.temp.cleanup()

    def rank(self, values=None, **kwargs):
        return rank_papers(values if values is not None else [paper()], interest(), self.session,
                           artifact_dir=self.artifacts, **kwargs)

    def test_success_uses_real_adapter_and_records_receipt_usage_without_secret(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])) as transport:
            result = self.rank()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['model_calls'], 1)
        self.assertEqual(result['calls'][0]['usage']['prompt_tokens'], 150)
        self.assertEqual(result['assessments'][0]['category'], 'method')
        request = json.loads(transport.call_args.args[0].data)
        data = json.loads(request['messages'][1]['content'])
        self.assertEqual(data['papers'][0]['abstract'], paper()['abstract'])
        self.assertIn('不是概率', request['messages'][0]['content'])
        receipts = list(self.artifacts.glob('*.json'))
        self.assertEqual(len(receipts), 1)
        self.assertNotIn('ranker-private-key', receipts[0].read_text())
        self.assertIsNotNone(json.loads(receipts[0].read_text())['confirmed'])
        self.assertEqual(receipts[0].stat().st_mode & 0o777, 0o600)

    def test_batches_keep_order_and_each_complete_paper(self):
        values = [paper(i) for i in range(1, 5)]
        with patch('urllib.request.OpenerDirector.open', side_effect=[
                response([assessment(v) for v in values[:3]]), response([assessment(values[3])])]) as transport:
            result = self.rank(values)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual([v['id'] for v in result['assessments']], [v['id'] for v in values])

    def test_cache_revalidates_without_calling_http_or_recounting_usage(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])):
            first = self.rank()
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no duplicate request')):
            later = self.rank()
        self.assertEqual(later['assessments'], first['assessments'])
        self.assertEqual(later['model_calls'], 0)
        self.assertEqual(later['calls'], [])
        self.assertEqual(later['cache_hits'], 1)

    def test_profile_or_source_changes_invalidate_receipt(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])):
            self.rank()
        changed = paper(abstract=paper()['abstract'] + ' New metadata.')
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(changed)])) as transport:
            result = self.rank([changed])
        self.assertEqual((transport.call_count, result['model_calls']), (1, 1))
        altered = interest(priorities=['评测'])
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])) as transport:
            rank_papers([paper()], altered, self.session, artifact_dir=self.artifacts)
        self.assertEqual(transport.call_count, 1)

    def test_model_or_endpoint_changes_invalidate_receipt(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])):
            self.rank()
        self.session.profile['base_url'] = 'https://other.example/v1'
        self.session.profile['model'] = 'other-version'
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])) as transport:
            self.rank()
        self.assertEqual(transport.call_count, 1)

    def test_bad_quote_is_failed_but_confirmed_receipt_prevents_paid_retry(self):
        bad = assessment(paper(), evidence=[{'field': 'abstract', 'quote': 'invented quote'}])
        with patch('urllib.request.OpenerDirector.open', return_value=response([bad])):
            result = self.rank()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['model_calls'], 1)
        self.assertEqual(len(result['calls']), 1)
        self.assertEqual(result['calls'][0]['status'], 'invalid_response')
        self.assertEqual(result['unevaluated_ids'], [paper()['id']])
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no automatic retry')):
            later = self.rank()
        self.assertEqual(later['status'], 'failed')
        self.assertEqual(later['model_calls'], 0)

    def test_malformed_json_preserves_confirmed_response_before_decode(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response(content='{broken json')):
            result = self.rank()
        raw = json.loads(next(self.artifacts.glob('*.json')).read_text())
        self.assertEqual(raw['confirmed']['content'], '{broken json')
        self.assertEqual(result['model_calls'], 1)
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no retry malformed')):
            self.assertEqual(self.rank()['status'], 'failed')

    def test_timeout_counts_once_and_unconfirmed_dispatch_blocks_resume(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('private upstream')) as transport:
            result = self.rank()
        self.assertEqual((transport.call_count, result['model_calls']), (1, 1))
        self.assertEqual(result['status'], 'failed')
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no uncertain retry')):
            later = self.rank()
        self.assertEqual(later['model_calls'], 0)
        self.assertEqual(later['status'], 'failed')
        self.assertTrue(any('禁止自动重发' in e for e in later['errors']))

    def test_regrouping_cannot_resend_papers_from_an_ambiguous_batch(self):
        original = [paper(1), paper(2), paper(3)]
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('timeout')):
            self.rank(original)
        new_paper = paper(4)
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(new_paper)])) as transport:
            later = self.rank([original[0], new_paper, original[1], original[2]])
        sent = json.loads(json.loads(transport.call_args.args[0].data)['messages'][1]['content'])['papers']
        self.assertEqual([p['id'] for p in sent], [new_paper['id']])
        self.assertEqual(set(later['blocked_ids']), {p['id'] for p in original})
        self.assertEqual(later['model_calls'], 1)

    def test_complete_response_recovers_after_local_validation_interruption(self):
        values = [paper(1), paper(2)]
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(p) for p in values])), patch(
                'researchcheck.paper_ranker.validate_assessments', side_effect=ValueError('local validator interrupted')):
            first = self.rank(values)
        self.assertEqual(first['status'], 'failed')
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('response already confirmed')):
            recovered = self.rank(list(reversed(values)))
        self.assertEqual(recovered['status'], 'completed')
        self.assertEqual(recovered['model_calls'], 0)
        self.assertEqual(recovered['cache_hits'], 2)

    def test_changing_batch_and_call_limits_does_not_bypass_unknown_dispatch(self):
        values = [paper(1), paper(2)]
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('timeout')):
            self.rank(values)
        self.session.profile['max_calls'] = 30
        self.session.profile['max_context_chars'] = 3000
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no bypass')):
            later = self.rank(list(reversed(values)))
        self.assertEqual(later['model_calls'], 0)
        self.assertEqual(set(later['unevaluated_ids']), {p['id'] for p in values})

    def test_budget_block_before_dispatch_does_not_mark_unattempted_paper(self):
        self.session.calls = self.session.profile['max_calls']
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('budget')):
            first = self.rank()
        self.assertEqual(first['model_calls'], 0)
        self.assertEqual(list(self.artifacts.glob('paper-attempts/*.json')), [])
        self.session.calls = 0
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])):
            later = self.rank()
        self.assertEqual(later['status'], 'completed')
        self.assertEqual(later['model_calls'], 1)

    def test_completed_batch_survives_later_failure(self):
        values = [paper(i) for i in range(1, 5)]
        with patch('urllib.request.OpenerDirector.open', side_effect=[
                response([assessment(v) for v in values[:3]]), TimeoutError('offline')]):
            result = self.rank(values)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(len(result['assessments']), 3)
        self.assertEqual(result['unevaluated_ids'], [values[3]['id']])
        self.assertEqual(result['model_calls'], 2)

    def test_call_budget_does_not_discard_successful_batch(self):
        self.session.profile['max_calls'] = 1
        values = [paper(i) for i in range(1, 5)]
        with patch('urllib.request.OpenerDirector.open', return_value=response(
                [assessment(v) for v in values[:3]])) as transport:
            result = self.rank(values)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(result['model_calls'], 1)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(len(result['unevaluated_ids']), 1)

    def test_oversized_abstract_is_not_truncated_or_marked_unrelated(self):
        self.session.profile['max_context_chars'] = 3000
        huge = paper(1, abstract='x' * 6000)
        small = paper(2)
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(small)])) as transport:
            result = self.rank([huge, small])
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['unevaluated_ids'], [huge['id']])
        body = json.loads(transport.call_args.args[0].data)
        sent = json.loads(body['messages'][1]['content'])['papers']
        self.assertEqual(sent, [small])

    def test_paper_limit_preserves_unassessed_ids(self):
        values = [paper(1), paper(2)]
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(values[0])])):
            result = self.rank(values, max_papers=1)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['unevaluated_ids'], [values[1]['id']])

    def test_missing_key_never_silently_returns_keyword_recommendations(self):
        self.session.keys.clear()
        with patch.dict(os.environ, {}, clear=True), patch('urllib.request.OpenerDirector.open') as transport:
            result = self.rank()
        transport.assert_not_called()
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['assessments'], [])
        self.assertEqual(result['unevaluated_ids'], [paper()['id']])

    def test_invalid_ids_missing_rows_and_unknown_fields_rejected(self):
        p = paper()
        examples = [{'assessments': []}, {'assessments': [assessment(p, id='invented')]},
                    {'assessments': [assessment(p)], 'command': 'shell'},
                    {'assessments': [dict(assessment(p), model='invented')]},
                    {'assessments': [assessment(p, relevance=True)]}]
        for value in examples:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_assessments(value, [p], interest())

    def test_uncertain_allows_empty_quotes_and_always_stays_pending(self):
        value = assessment(paper(), category='uncertain', evidence=[], priority='high')
        result = validate_assessments({'assessments': [value]}, [paper()], interest())
        self.assertEqual(result[0]['priority'], 'pending')
        self.assertLessEqual(result[0]['relevance'], 1)
        with self.assertRaises(ValueError):
            validate_assessments({'assessments': [assessment(paper(), evidence=[])]}, [paper()], interest())

    def test_soft_preference_or_nonpreferred_type_cannot_delete_paper(self):
        value = assessment(paper(), category='application', priority='reject')
        checked = validate_assessments({'assessments': [value]}, [paper()], interest())[0]
        self.assertEqual(checked['priority'], 'low')
        self.assertIsNone(checked['exclusion'])
        self.assertIn('严格排除', checked['reason'])

    def test_explicit_exclusion_needs_confirmed_condition_and_evidence(self):
        configured = interest(strict_exclusions=['只讨论视觉应用'])
        value = assessment(paper(), exclusion='只讨论视觉应用')
        checked = validate_assessments({'assessments': [value]}, [paper()], configured)[0]
        self.assertEqual(checked['priority'], 'reject')
        with self.assertRaises(ValueError):
            validate_assessments({'assessments': [value]}, [paper()], interest())
        value['evidence'] = []
        with self.assertRaises(ValueError):
            validate_assessments({'assessments': [value]}, [paper()], configured)

    def test_mention_cannot_be_high_and_unrelated_is_explicit(self):
        mention = assessment(paper(), category='mention', priority='high')
        checked = validate_assessments({'assessments': [mention]}, [paper()], interest())[0]
        self.assertEqual((checked['priority'], checked['relevance']), ('low', 1))
        unrelated = assessment(paper(), category='unrelated', priority='high')
        checked = validate_assessments({'assessments': [unrelated]}, [paper()], interest())[0]
        self.assertEqual((checked['priority'], checked['relevance']), ('reject', 0))

    def test_truncated_output_receipt_is_not_retried(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())], finish='length')):
            result = self.rank()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['model_calls'], 1)
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no truncated retry')):
            self.assertEqual(self.rank()['model_calls'], 0)

    def test_changed_receipt_is_not_replaced_or_reissued(self):
        with patch('urllib.request.OpenerDirector.open', return_value=response([assessment(paper())])):
            self.rank()
        path = next(self.artifacts.glob('*.json'))
        data = json.loads(path.read_text())
        data['confirmed']['content'] = 'changed'
        path.write_text(json.dumps(data))
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no corrupt retry')):
            result = self.rank()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['model_calls'], 0)
        self.assertTrue(any('收据哈希不匹配' in e for e in result['errors']))

    def test_symlink_artifact_directory_rejected_before_model(self):
        self.artifacts.mkdir()
        link = self.root / 'linked-receipts'
        link.symlink_to(self.artifacts, target_is_directory=True)
        with patch('urllib.request.OpenerDirector.open') as transport:
            with self.assertRaisesRegex(ValueError, '符号链接'):
                rank_papers([paper()], interest(), self.session, artifact_dir=link)
        transport.assert_not_called()

    def test_duplicate_candidate_identity_rejected_before_model(self):
        with patch('urllib.request.OpenerDirector.open') as transport:
            with self.assertRaisesRegex(ValueError, '重复论文'):
                self.rank([paper(), paper()])
        transport.assert_not_called()

