"""Integration of real SQLite/graphs/budgets with simulated model HTTP responses."""
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from researchcheck.interest_profile import prepare_profile
from researchcheck.model_config import ModelSession, PRESETS
from researchcheck.store import Store
from researchcheck.subscriptions import (create_subscription, list_inbox, list_subscriptions,
                                         revise_subscription, update_subscriptions)


def candidate(number, title, abstract):
    return {'id': '2611.%05dv1' % number, 'title': title, 'abstract': abstract,
            'authors': ['Synthetic Fixture'], 'published': '2026-11-19T00:00:00Z',
            'updated': '2026-11-19T00:00:00Z'}


def feed(papers):
    return {'papers': papers, 'queries': ['fixture metadata'], 'source': 'arxiv',
            'truncated': False, 'window_start': '2026-11-13T00:00:00Z', 'window_end': '2026-11-20T00:00:00Z'}


class InterestPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root)
        self.profile = prepare_profile('RAG方法改进，重点看重排和评测，不太关注视觉')['profile']
        self.session = ModelSession(self.root)
        self.session.activate({'provider': 'deepseek', 'model': PRESETS['deepseek']['model'],
                               'base_url': PRESETS['deepseek']['base_url']}, 'private-fixture-key')
        self.papers = [
            candidate(1, 'RAG method', 'We improve reranking for text RAG and compare vision baselines.'),
            candidate(2, 'RAG clinic', 'We apply RAG to clinical questions.'),
            candidate(3, 'Other method', 'RAG is mentioned as background only.'),
            candidate(4, 'RAG exploratory study', 'The abstract does not explain the contribution.'),
            candidate(5, 'RAG genes', 'We study RAG genes in biology.'),
        ]

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def subscribe(self, mode='model', top_n=1):
        return create_subscription(self.store, 'RAG', ['RAG', 'retrieval augmented generation'],
                                   profile=self.profile, ranking_mode=mode, top_n=top_n)

    def transport(self, request, **kwargs):
        messages = json.loads(request.data)['messages']
        batch = json.loads(messages[1]['content'])['papers']
        categories = ['method', 'application', 'mention', 'uncertain', 'unrelated']
        values = []
        for paper in batch:
            number = int(paper['id'].split('.')[1].split('v')[0])
            category = categories[(number - 1) % len(categories)]
            values.append({'id': paper['id'], 'category': category, 'relevance': 3,
                           'priority': 'high', 'reason': 'Synthetic judgment for interface validation.',
                           'evidence': [] if category == 'uncertain' else [{'field': 'abstract', 'quote': paper['abstract']}],
                           'exclusion': None})
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({'model': 'fixture-model',
            'usage': {'prompt_tokens': 100, 'completion_tokens': 80},
            'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({'assessments': values})}}]}).encode()
        return response

    def update(self, **kwargs):
        return update_subscriptions(self.store, fetcher=Mock(return_value=feed(self.papers)), **kwargs)

    def test_pipeline_preserves_soft_vision_preference_and_separates_pending(self):
        self.subscribe()
        with patch('urllib.request.OpenerDirector.open', side_effect=self.transport):
            result = self.update(model_session=self.session)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual((result['recommended_added'], result['pending_added']), (1, 1))
        rows = list_inbox(self.store)
        recommendation = next(r for r in rows if r['bucket'] == 'recommended')
        self.assertEqual(recommendation['paper']['id'], self.papers[0]['id'])
        self.assertEqual(recommendation['assessment']['category'], 'method')
        pending = next(r for r in rows if r['bucket'] == 'pending')
        self.assertEqual(pending['paper']['id'], self.papers[3]['id'])
        self.assertEqual(result['runs'][0]['assessed'], 5)
        self.assertEqual(result['model_calls'], 2)
        self.assertNotIn('private-fixture-key', ''.join(p.read_text() for p in self.root.rglob('*.json')))

    def test_same_input_uses_receipts_and_does_not_issue_paid_requests_again(self):
        self.subscribe(top_n=5)
        with patch('urllib.request.OpenerDirector.open', side_effect=self.transport):
            first = self.update(model_session=self.session)
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('must use confirmed receipts')):
            second = self.update(model_session=self.session)
        self.assertEqual(second['model_calls'], 0)
        self.assertGreater(second['runs'][0]['assessment_cache_hits'], 0)
        self.assertEqual(second['added'], 0)
        self.assertGreater(first['model_calls'], 0)

    def test_missing_key_produces_pending_without_silent_keyword_recommendation(self):
        self.subscribe()
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no key')):
            result = self.update()
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(result['recommended_added'], 0)
        self.assertEqual(result['model_calls'], 0)
        self.assertTrue(all(r['bucket'] == 'pending' for r in list_inbox(self.store)))
        self.assertEqual(result['runs'][0]['unevaluated'], 5)

    def test_changed_model_without_key_cannot_restore_prior_model_recommendations(self):
        self.subscribe(top_n=5)
        with patch('urllib.request.OpenerDirector.open', side_effect=self.transport):
            self.update(model_session=self.session)
        self.assertTrue(any(r['assessment'] for r in list_inbox(self.store)))
        self.session.profiles[self.session.active]['model'] = 'different-fixture-model'
        self.session.keys.clear()
        with patch.dict('os.environ', {}, clear=True), patch('urllib.request.OpenerDirector.open',
                side_effect=AssertionError('no key')):
            result = self.update(model_session=self.session)
        self.assertEqual(result['status'], 'needs_attention')
        self.assertTrue(all(r['bucket'] == 'pending' and r['assessment'] is None for r in list_inbox(self.store)))

    def test_ambiguous_dispatch_requires_explicit_new_generation_and_future_reuses_it(self):
        self.subscribe(top_n=5)
        with patch('urllib.request.OpenerDirector.open', side_effect=urllib.error.URLError('fixture timeout')) as first_calls:
            first = self.update(model_session=self.session)
        self.assertEqual(first['model_calls'], 1)
        failed_ids = {p['id'] for p in json.loads(json.loads(first_calls.call_args.args[0].data)['messages'][1]['content'])['papers']}
        def only_new_papers(request, **kwargs):
            batch = json.loads(json.loads(request.data)['messages'][1]['content'])['papers']
            self.assertFalse(failed_ids & {p['id'] for p in batch})
            return self.transport(request, **kwargs)
        with patch('urllib.request.OpenerDirector.open', side_effect=only_new_papers):
            second = self.update(model_session=self.session)
        self.assertEqual(second['model_calls'], 1)  # Only the two previously undispatched papers.
        self.assertNotEqual(second['status'], 'completed')
        with patch('urllib.request.OpenerDirector.open', side_effect=self.transport):
            retried = self.update(model_session=self.session, retry_ranking=True)
        self.assertEqual(retried['status'], 'completed')
        self.assertEqual(list_subscriptions(self.store)[0]['ranking_generation'], 1)
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('reuse explicit retry receipts')):
            latest = self.update(model_session=self.session)
        self.assertEqual(latest['model_calls'], 0)
        self.assertEqual(latest['status'], 'completed')

    def test_new_version_that_hits_explicit_hard_word_filter_is_not_recommended(self):
        create_subscription(self.store, 'legacy', ['RAG'], exclude_terms=['vision'])
        self.papers = [candidate(1, 'RAG method', 'RAG for text.')]
        self.update()
        self.assertEqual(len(list_inbox(self.store)), 1)
        self.papers[0].update(id='2611.00001v2', abstract='RAG for vision.', updated='2026-11-20T00:00:00Z')
        self.update()
        self.assertEqual(list_inbox(self.store), [])

    def test_aliases_of_one_concept_do_not_multiply_keyword_score(self):
        self.subscribe(mode='keyword', top_n=5)
        a = candidate(10, 'RAG retrieval-augmented generation', 'RAG and retrieval augmented generation.')
        b = candidate(11, 'RAG', 'RAG.')
        self.papers = [a, b]
        self.update()
        rows = list_inbox(self.store)
        self.assertEqual([r['keyword_score'] for r in rows], [3, 3])

    def test_next_update_prioritizes_unassessed_instead_of_repeating_first_thirty(self):
        self.subscribe(top_n=5)
        self.papers = [candidate(i, 'RAG fixture %s' % i, 'Synthetic RAG abstract.') for i in range(1, 32)]
        def bounded_feed(terms, **kwargs):
            count = kwargs['max_candidates']
            return feed(self.papers[:count] if terms[0] == 'RAG' else self.papers[-count:])
        with patch('urllib.request.OpenerDirector.open', side_effect=self.transport):
            first = update_subscriptions(self.store, fetcher=bounded_feed, model_session=self.session)
            second = update_subscriptions(self.store, fetcher=bounded_feed, model_session=self.session)
        self.assertEqual(first['runs'][0]['assessed'], 30)
        self.assertEqual(first['runs'][0]['unevaluated'], 1)
        self.assertEqual(first['status'], 'partial')
        self.assertEqual(second['runs'][0]['assessed'], 31)
        self.assertEqual(second['runs'][0]['newly_assessed'], 1)
        self.assertEqual(second['runs'][0]['unevaluated'], 0)
        self.assertEqual(second['runs'][0]['assessment_cache_hits'], 30)
        self.assertEqual(second['status'], 'completed')

    def test_revision_preserves_records_and_invalidates_previous_judgments(self):
        sub = self.subscribe(mode='keyword')
        self.update()
        old = list_inbox(self.store)[0]
        revised = revise_subscription(self.store, sub['id'], ranking_mode='model')
        self.assertTrue(revised['changed'])
        same = next(r for r in list_inbox(self.store) if r['id'] == old['id'])
        self.assertEqual(same['bucket'], 'pending')
        self.assertIsNone(same['assessment'])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM topic_subscription_revisions').fetchone()[0], 1)

    def test_partial_alias_fetch_retains_success_but_does_not_claim_complete(self):
        self.subscribe(mode='keyword')
        def sometimes(terms, **kwargs):
            if terms[0].lower() == 'rag':
                return feed(self.papers)
            raise ValueError('synthetic source failure')
        result = update_subscriptions(self.store, fetcher=sometimes)
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(result['runs'][0]['source_failures'])
        self.assertIsNone(list_subscriptions(self.store)[0]['last_success_at'])

    def test_semantic_strict_condition_is_not_pretended_by_keyword_mode(self):
        self.profile['strict_exclusions'] = ['仅做视觉任务的论文']
        self.subscribe(mode='keyword')
        result = self.update()
        self.assertEqual(result['recommended_added'], 0)
        self.assertGreater(result['pending_added'], 0)

    def test_schema_upgrade_keeps_legacy_subscription_keyword_only(self):
        self.store.db.execute('''CREATE TABLE topic_subscriptions(id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,name_key TEXT UNIQUE,description TEXT,terms TEXT,exclude_terms TEXT,
            top_n INTEGER,created_at TEXT,last_success_at TEXT,last_run_status TEXT)''')
        self.store.db.execute('INSERT INTO topic_subscriptions(name,name_key,description,terms,exclude_terms,top_n,created_at) VALUES(?,?,?,?,?,?,?)',
                             ('legacy', 'legacy', '', '["memory"]', '[]', 5, '2026-11-20'))
        self.store.db.commit()
        row = list_subscriptions(self.store)[0]
        self.assertEqual(row['ranking_mode'], 'keyword')
        self.assertIsNone(row['profile'])

