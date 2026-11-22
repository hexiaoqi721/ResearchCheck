"""Real SQLite/LangGraph inbox behavior; external metadata is a fixed fixture."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.store import Store
from researchcheck.subscriptions import (
    create_subscription, get_inbox, get_inbox_view, list_inbox, list_subscriptions,
    mark_opened, set_inbox_view, update_subscriptions,
)


def paper(number=1, title='Agent Memory', abstract='Memory retrieval and agent evaluation.', version=1):
    base = '2611.%05d' % number
    return {'id': base + 'v%d' % version, 'base_id': base, 'title': title, 'abstract': abstract,
            'authors': ['Example Author'], 'published': '2026-11-19T00:00:00Z',
            'updated': '2026-11-%02dT00:00:00Z' % (18 + version),
            'landing_url': 'https://arxiv.org/abs/' + base + 'v%d' % version}


def feed(*papers, truncated=False):
    return {'source': 'arxiv', 'papers': list(papers), 'queries': ['https://export.arxiv.org/api/query?fixture'],
            'window_start': '2026-11-13T00:00:00Z', 'window_end': '2026-11-20T00:00:00Z',
            'truncated': truncated, 'fetched_at': '2026-11-20T00:00:00Z'}


class SubscriptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def subscribe(self, **kwargs):
        return create_subscription(self.store, kwargs.pop('name', 'Agent记忆'),
                                   kwargs.pop('terms', ['agent memory', 'memory']), **kwargs)

    def update(self, payload, **kwargs):
        fetcher = Mock(return_value=payload)
        return update_subscriptions(self.store, fetcher=fetcher, **kwargs)

    def test_creation_idempotence_and_reopen_persist_subscription(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('creation is local')):
            first = self.subscribe(description='研究兴趣')
            second = self.subscribe(name='agent记忆', terms=['MEMORY', 'agent memory'])
        self.assertTrue(first['created'])
        self.assertFalse(second['created'])
        self.assertEqual(first['id'], second['id'])
        other = Store(self.root)
        try:
            rows = list_subscriptions(other)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['description'], '研究兴趣')
            self.assertIsNone(rows[0]['last_success_at'])
        finally:
            other.close()

    def test_invalid_config_and_conflicting_name_do_not_overwrite(self):
        self.subscribe()
        for kwargs in [{'top_n': 0}, {'terms': []}, {'exclude_terms': 'vision'},
                       {'terms': ['x'] * 9}, {'terms': ['x' * 101]}, {'name': '\x00secret'}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.subscribe(**kwargs)
        with self.assertRaisesRegex(ValueError, '同名订阅'):
            self.subscribe(terms=['different'])
        self.assertEqual(list_subscriptions(self.store)[0]['terms'], ['agent memory', 'memory'])

    def test_empty_subscriptions_are_not_an_error_or_network_call(self):
        fetcher = Mock(side_effect=AssertionError('must not call'))
        result = update_subscriptions(self.store, fetcher=fetcher)
        self.assertEqual(result['status'], 'no_subscriptions')
        self.assertEqual(result['runs'], [])

    def test_real_graph_selects_relevant_only_and_snapshots_all_candidates(self):
        self.subscribe(top_n=1)
        result = self.update(feed(paper(), paper(2, title='Fluid simulation', abstract='Navier Stokes solver.')))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['added'], 1)
        self.assertEqual(result['model_calls'], 0)
        run = result['runs'][0]
        self.assertEqual(run['engine'], 'langgraph')
        self.assertEqual(run['fetched'], 2)
        self.assertEqual(run['eligible'], 1)
        folder = Path(run['report']).parent
        ranking = json.loads((folder / 'ranking.json').read_text())
        self.assertEqual(len(ranking['candidates']), 2)
        self.assertEqual(ranking['ranking'], 'keyword')
        self.assertEqual(json.loads((folder / 'feed.json').read_text())['papers'][0]['id'], paper()['id'])
        row = list_inbox(self.store)[0]
        self.assertEqual(row['paper']['id'], paper()['id'])
        self.assertIn('元数据', row['reason'])
        self.assertIn('memory', row['matched_terms'])
        self.assertEqual(row['status'], 'unread')

    def test_duplicate_run_inserts_nothing_and_does_not_refill_same_item(self):
        self.subscribe()
        self.update(feed(paper(), paper(2)))
        result = self.update(feed(paper(), paper(2)))
        self.assertEqual(result['added'], 0)
        self.assertEqual(result['duplicates'], 2)
        self.assertEqual(result['total_inbox'], 2)

    def test_inbox_preserves_highest_rule_score_first_within_an_update(self):
        self.subscribe(top_n=2)
        self.update(feed(paper(1, title='Memory study', abstract='memory'), paper(2)))
        rows = list_inbox(self.store)
        self.assertGreater(rows[0]['keyword_score'], rows[1]['keyword_score'])
        self.assertEqual(rows[0]['paper']['id'], paper(2)['id'])

    def test_already_known_top_hit_does_not_block_new_eligible_candidate(self):
        self.subscribe(top_n=1)
        self.update(feed(paper()))
        result = self.update(feed(paper(), paper(2, title='Memory method', abstract='memory')))
        self.assertEqual(result['added'], 1)
        self.assertEqual({r['paper']['base_id'] for r in list_inbox(self.store)}, {paper()['base_id'], paper(2)['base_id']})

    def test_source_duplicates_merge_by_base_id_before_selection(self):
        self.subscribe()
        result = self.update(feed(paper(version=1), paper(version=2), paper(2)))
        self.assertEqual(result['added'], 2)
        self.assertEqual(next(r['paper']['id'] for r in list_inbox(self.store)
                              if r['paper']['base_id'] == paper()['base_id']), paper(version=2)['id'])

    def test_new_version_refreshes_existing_item_and_requires_new_read(self):
        self.subscribe()
        self.update(feed(paper()))
        item = list_inbox(self.store)[0]
        task = self.store.create({'mode': 'paper', 'source': {'id': paper()['id']}})['id']
        self.store.save(task, 'ingest', {'paper': {'version': 'fixture'}})
        mark_opened(self.store, item['id'], task)
        result = self.update(feed(paper(version=2)))
        row = get_inbox(self.store, item['id'])
        self.assertEqual(result['updated'], 1)
        self.assertEqual(result['added'], 0)
        self.assertEqual(row['status'], 'unread')
        self.assertIsNone(row['task_id'])
        self.assertEqual(row['paper']['id'], paper(version=2)['id'])
        self.assertEqual(self.store.get(task)['id'], task)
        with self.assertRaises(ValueError):
            mark_opened(self.store, item['id'], task)
        self.update(feed(paper(version=1)))
        self.assertEqual(get_inbox(self.store, item['id'])['paper']['id'], paper(version=2)['id'])

    def test_negative_terms_and_english_boundaries_are_respected(self):
        self.subscribe(terms=['rag'], exclude_terms=['vision'])
        result = self.update(feed(paper(1, 'RAG for agents', 'retrieval'),
                                  paper(2, 'Fragments', 'memory'), paper(3, 'RAG vision', 'retrieval')))
        self.assertEqual(result['added'], 1)
        self.assertEqual(list_inbox(self.store)[0]['paper']['id'], paper()['id'])

    def test_hyphenated_academic_phrases_match_space_variants_without_losing_boundaries(self):
        self.subscribe(terms=['retrieval augmented generation', 'long-term memory', 'rag'])
        result = self.update(feed(
            paper(1, title='Retrieval-augmented generation', abstract='A retrieval method.'),
            paper(2, title='Long term memory', abstract='A memory study.'),
            paper(3, title='Retrieval\u2011augmented generation', abstract='A retrieval method.'),
            paper(4, title='Fragments for longish terms', abstract='A fragment analysis.')))
        self.assertEqual(result['added'], 3)
        self.assertEqual({row['paper']['id'] for row in list_inbox(self.store)},
                         {paper(1)['id'], paper(2)['id'], paper(3)['id']})

    def test_successful_zero_and_failure_have_distinct_status_and_watermarks(self):
        self.subscribe()
        result = self.update(feed())
        self.assertEqual(result['status'], 'completed')
        success = list_subscriptions(self.store)[0]['last_success_at']
        failed = update_subscriptions(self.store, fetcher=Mock(side_effect=OSError('network unavailable')))
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('network unavailable', failed['runs'][0]['error'])
        row = list_subscriptions(self.store)[0]
        self.assertEqual(row['last_success_at'], success)
        self.assertEqual(row['last_run_status'], 'failed')

    def test_one_failed_subscription_does_not_erase_success_or_existing_inbox(self):
        self.subscribe()
        self.subscribe(name='RAG', terms=['rag'])
        fetcher = Mock(side_effect=[feed(paper()), ValueError('source rejected')])
        result = update_subscriptions(self.store, fetcher=fetcher)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['added'], 1)
        self.assertEqual(result['total_inbox'], 1)
        self.assertEqual([r['status'] for r in result['runs']], ['completed', 'failed'])

    def test_pinned_number_view_survives_new_items_and_store_reopen(self):
        self.subscribe()
        self.update(feed(paper()))
        old = list_inbox(self.store)[0]
        set_inbox_view(self.store, [old['id']])
        self.update(feed(paper(2)))
        other = Store(self.root)
        try:
            self.assertEqual(get_inbox_view(other)[0]['paper']['id'], paper()['id'])
            self.assertNotEqual(list_inbox(other)[0]['paper']['id'], paper()['id'])
        finally:
            other.close()
        with self.assertRaises(ValueError):
            set_inbox_view(self.store, [old['id'], old['id']])
        with self.assertRaises(ValueError):
            set_inbox_view(self.store, [[]])

    def test_wrong_or_unparsed_task_does_not_mark_opened(self):
        self.subscribe()
        self.update(feed(paper()))
        item = list_inbox(self.store)[0]
        task = self.store.create({'mode': 'paper', 'source': {'id': paper(2)['id']}})['id']
        with self.assertRaises(ValueError):
            mark_opened(self.store, item['id'], task)
        self.assertEqual(get_inbox(self.store, item['id'])['status'], 'unread')

    def test_unknown_ids_limits_and_malformed_feed_fail_clearly(self):
        self.subscribe()
        for action in [lambda: get_inbox(self.store, -1), lambda: list_inbox(self.store, limit=0),
                       lambda: update_subscriptions(self.store, days=0),
                       lambda: update_subscriptions(self.store, subscription_id=999, fetcher=Mock())]:
            with self.assertRaises(ValueError):
                action()
        bad = paper()
        bad['published'] = 'not a date'
        result = self.update(feed(bad))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['total_inbox'], 0)
        bad = paper()
        bad['updated'] = '2026-01-01T00:00:00Z'
        self.assertEqual(self.update(feed(bad))['status'], 'failed')

    def test_selected_subscription_filter_and_truncated_source_are_visible(self):
        first = self.subscribe()
        self.subscribe(name='other', terms=['rag'])
        fetcher = Mock(return_value=feed(paper(), truncated=True))
        result = update_subscriptions(self.store, subscription_id=first['id'], days=3, fetcher=fetcher)
        fetcher.assert_called_once_with(first['terms'], days=3, max_candidates=60)
        self.assertTrue(result['runs'][0]['truncated'])
        self.assertEqual(len(result['runs']), 1)
        self.assertEqual(len(list_inbox(self.store, subscription_id=first['id'])), 1)

    def test_symlink_run_directory_is_refused_before_fetch(self):
        self.subscribe()
        root = self.root / 'subscriptions'
        root.mkdir()
        target = self.root / 'elsewhere'
        target.mkdir()
        (root / 'runs').symlink_to(target, target_is_directory=True)
        fetcher = Mock()
        with self.assertRaisesRegex(ValueError, '符号链接'):
            update_subscriptions(self.store, fetcher=fetcher)
        fetcher.assert_not_called()
