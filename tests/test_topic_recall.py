"""Alias routes recall more spellings, with no claims about semantic relevance."""
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from researchcheck.topic_recall import fetch_profile

NOW = datetime(2026, 11, 20, 8, tzinfo=timezone.utc)


def profile(*concepts, **kwargs):
    return {'version': 1, 'topic': 'RAG', 'priorities': ['方法'], 'secondary_interests': [],
            'deprioritized_interests': [], 'strict_exclusions': [], 'focus': 'methods',
            'concepts': list(concepts) or [{'name': 'RAG', 'aliases': ['RAG', 'retrieval augmented generation',
                                                                      'retrieval-augmented generation']}],
            'related_directions': ['evaluation', 'retrieval'], **kwargs}


def paper(identifier='2611.00001v1', title='RAG only', updated=None):
    return {'id': identifier, 'base_id': identifier.split('v')[0], 'title': title,
            'abstract': 'A synthetic paper fixture. RAG is the only name used.', 'authors': ['A. Author'],
            'published': (NOW - timedelta(days=2)).isoformat(),
            'updated': (updated or NOW - timedelta(days=1)).isoformat(),
            'landing_url': 'https://arxiv.org/abs/' + identifier}


def feed(*papers, truncated=False):
    return {'source': 'arxiv', 'papers': list(papers), 'queries': ['https://export.arxiv.org/api/query?fixture'],
            'window_start': (NOW - timedelta(days=7)).isoformat(), 'window_end': NOW.isoformat(),
            'truncated': truncated, 'response_records': [{'sha256': 'a' * 64, 'entry_count': len(papers)}]}


class TopicRecallTests(unittest.TestCase):
    def test_acronym_only_paper_and_full_name_have_separate_routes(self):
        query = Mock(side_effect=[feed(paper()), feed(paper('2611.00002v1', 'Full name paper'))])
        result = fetch_profile(profile(), now=NOW, fetcher=query)
        self.assertEqual([c.args[0] for c in query.call_args_list], [['RAG'], ['retrieval augmented generation']])
        self.assertEqual([c.kwargs['max_candidates'] for c in query.call_args_list], [30, 30])
        self.assertEqual(len(result['papers']), 2)
        self.assertEqual(result['recall_status'], 'completed')
        self.assertTrue(result['metadata_only'])
        self.assertEqual(result['papers'][1]['recall_paths'], ['q1'])

    def test_equivalent_hyphen_case_spellings_do_not_add_queries_or_votes(self):
        query = Mock(return_value=feed(paper()))
        result = fetch_profile(profile({'name': 'RAG', 'aliases': [
            'RAG', 'rag', 'retrieval augmented generation', 'retrieval‑augmented generation']}), fetcher=query)
        self.assertEqual(query.call_count, 2)
        self.assertEqual(len(result['papers']), 1)
        self.assertEqual(result['papers'][0]['recall_paths'], ['q1', 'q2'])
        self.assertNotIn('keyword_score', result['papers'][0])

    def test_related_directions_are_not_added_as_broad_queries(self):
        query = Mock(return_value=feed())
        result = fetch_profile(profile(), fetcher=query)
        self.assertEqual(result['terms'], ['RAG', 'retrieval augmented generation'])
        self.assertNotIn(['evaluation'], [c.args[0] for c in query.call_args_list])

    def test_balanced_total_budget_and_concept_interleaving(self):
        query = Mock(return_value=feed())
        result = fetch_profile(profile({'name': 'first', 'aliases': ['a', 'b', 'c']},
                                      {'name': 'second', 'aliases': ['d', 'e']}), max_candidates=7, fetcher=query)
        self.assertEqual([c.args[0][0] for c in query.call_args_list], ['a', 'd', 'b', 'e', 'c'])
        self.assertEqual([c.kwargs['max_candidates'] for c in query.call_args_list], [2, 2, 1, 1, 1])
        self.assertEqual(sum(p['quota'] for p in result['query_paths']), 7)

    def test_shared_alias_across_concepts_is_one_query_with_both_labels(self):
        query = Mock(return_value=feed())
        result = fetch_profile(profile({'name': 'one', 'aliases': ['RAG']},
                                      {'name': 'two', 'aliases': ['rag', 'retrieval augmented generation']}), fetcher=query)
        self.assertEqual(query.call_count, 2)
        self.assertEqual(result['query_paths'][0]['concepts'], ['one', 'two'])

    def test_budget_skipped_alias_is_visible_and_not_a_zero_result_claim(self):
        query = Mock(return_value=feed(paper()))
        result = fetch_profile(profile(), max_candidates=1, fetcher=query)
        self.assertEqual(query.call_count, 1)
        self.assertEqual(result['query_paths'][1]['status'], 'not_queried')
        self.assertTrue(result['truncated'])
        self.assertEqual(result['recall_status'], 'partial')
        self.assertEqual(result['source_failures'], [])

    def test_newest_version_keeps_all_routes_and_exact_returned_id(self):
        query = Mock(side_effect=[feed(paper()), feed(paper('2611.00001v2'))])
        result = fetch_profile(profile(), fetcher=query)
        self.assertEqual(result['papers'][0]['id'], '2611.00001v2')
        self.assertEqual(result['papers'][0]['recall_paths'], ['q1', 'q2'])
        self.assertEqual(result['query_paths'][0]['paper_ids'], ['2611.00001v1'])
        self.assertEqual(result['query_paths'][1]['paper_ids'], ['2611.00001v2'])

    def test_partial_failure_preserves_success_and_redacts_upstream_message(self):
        query = Mock(side_effect=[feed(paper()), ValueError('sk-' + 'private-credential should not be saved')])
        result = fetch_profile(profile(), fetcher=query)
        self.assertEqual(len(result['papers']), 1)
        self.assertEqual(result['recall_status'], 'partial')
        self.assertTrue(result['truncated'])
        self.assertEqual(result['source_failures'][0]['query_id'], 'q2')
        self.assertNotIn('sk-private', str(result))

    def test_all_failed_is_not_an_empty_success(self):
        with self.assertRaisesRegex(ValueError, '不能判断'):
            fetch_profile(profile(), fetcher=Mock(side_effect=OSError('offline')))

    def test_empty_success_and_source_truncation_remain_distinct(self):
        result = fetch_profile(profile(), fetcher=Mock(return_value=feed()))
        self.assertEqual(result['papers'], [])
        self.assertEqual(result['recall_status'], 'completed')
        self.assertFalse(result['truncated'])
        result = fetch_profile(profile(), fetcher=Mock(return_value=feed(truncated=True)))
        self.assertTrue(result['truncated'])
        self.assertEqual(result['recall_status'], 'completed')

    def test_invalid_provider_branch_does_not_publish_its_partial_papers(self):
        bad = paper('2611.00002v1')
        bad['base_id'] = 'different'
        query = Mock(side_effect=[feed(paper(), bad), feed(paper('2611.00003v1'))])
        result = fetch_profile(profile(), fetcher=query)
        self.assertEqual([p['id'] for p in result['papers']], ['2611.00003v1'])
        self.assertEqual(result['recall_status'], 'partial')

    def test_excess_branch_result_is_failure_and_cannot_exceed_total_budget(self):
        query = Mock(side_effect=[feed(paper(), paper('2611.00002v1')), feed()])
        result = fetch_profile(profile(), max_candidates=2, fetcher=query)
        self.assertEqual(result['papers'], [])
        self.assertEqual(result['recall_status'], 'partial')

    def test_input_validation_runs_before_network(self):
        cases = [(profile(concepts=[]), {}), (profile({'name': 'bad', 'aliases': ['x'] * 9}), {}),
                 (profile({'name': 'bad', 'aliases': ['x\x00']}), {}), (profile(), {'days': 0}),
                 (profile(), {'max_candidates': True}), (profile(), {'max_candidates': 101}),
                 (profile(), {'now': datetime(2026, 11, 20)})]
        for value, kwargs in cases:
            with self.subTest(value=value, kwargs=kwargs):
                query = Mock()
                with self.assertRaises(ValueError):
                    fetch_profile(value, fetcher=query, **kwargs)
                query.assert_not_called()

    def test_same_requested_window_is_forwarded_to_all_explicit_clock_calls(self):
        query = Mock(return_value=feed())
        result = fetch_profile(profile(), now='2026-11-20T16:00:00+08:00', fetcher=query)
        self.assertTrue(all(c.kwargs['now'] == NOW for c in query.call_args_list))
        self.assertEqual(result['requested_window']['end'], NOW.isoformat())

    def test_injected_fetcher_without_now_remains_compatible(self):
        def query(terms, days, max_candidates):
            return feed()
        self.assertEqual(fetch_profile(profile(), fetcher=query)['recall_status'], 'completed')

    def test_default_fetcher_is_lazy_and_uses_one_clock_without_model_calls(self):
        with patch('researchcheck.paper_feed.fetch_recent', return_value=feed()) as query, patch(
                'researchcheck.llm.complete', side_effect=AssertionError('no models')):
            result = fetch_profile(profile())
        self.assertEqual(query.call_count, 2)
        self.assertEqual(query.call_args_list[0].kwargs['now'], query.call_args_list[1].kwargs['now'])
        self.assertEqual(len(result['response_records']), 2)


if __name__ == '__main__':
    unittest.main()
