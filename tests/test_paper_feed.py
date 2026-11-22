"""Real query/parser logic; network responses and clocks are controlled fixtures."""
import unittest
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch
from xml.sax.saxutils import escape

from researchcheck import paper_feed


NOW = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)


def entry(identifier='2611.00001v2', published=None, updated=None, title='Agent memory', abstract='Long-term memory for agents.'):
    published = published or NOW - timedelta(days=1)
    updated = updated or published
    stamp = lambda value: value.isoformat() if isinstance(value, datetime) else value
    return ('<entry><id>http://arxiv.org/abs/%s</id><title>%s</title><summary>%s</summary>'
            '<published>%s</published><updated>%s</updated><author><name>A. Author</name></author></entry>'
            % (escape(identifier), escape(title), escape(abstract), stamp(published), stamp(updated)))


def feed(entries='', total=None):
    count = '' if total is None else '<os:totalResults>%s</os:totalResults>' % total
    return ('<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:os="http://a9.com/-/spec/opensearch/1.1/">%s%s</feed>' % (count, entries)).encode()


class PaperFeedTests(unittest.TestCase):
    def setUp(self):
        self.old_last = paper_feed._LAST_REQUEST
        paper_feed._LAST_REQUEST = None
        self.sleep = patch('researchcheck.paper_feed.time.sleep').start()

    def tearDown(self):
        patch.stopall()
        paper_feed._LAST_REQUEST = self.old_last

    def fetch(self, raw, **kwargs):
        with patch('researchcheck.paper_feed.fetch', return_value=(raw, 'https://export.arxiv.org/api/query')) as transport:
            result = paper_feed.fetch_recent(['agent memory'], now=NOW, **kwargs)
        return result, transport

    def test_query_uses_title_abstract_date_and_explicit_bounds(self):
        result, transport = self.fetch(feed(entry(), total=1), categories=['cs.AI', 'cs.CL'])
        self.assertEqual(len(result['papers']), 1)
        params = parse_qs(urlsplit(transport.call_args.args[0]).query)
        self.assertIn('(ti:"agent memory" OR abs:"agent memory")', params['search_query'][0])
        self.assertIn('(cat:cs.AI OR cat:cs.CL)', params['search_query'][0])
        self.assertIn('submittedDate:[202611130800 TO 202611200800]', params['search_query'][0])
        self.assertEqual(params['sortBy'], ['submittedDate'])
        self.assertEqual(params['max_results'], ['20'])
        self.assertEqual(result['window_end'], NOW.isoformat())
        self.assertTrue(result['metadata_only'])
        self.assertFalse(result['truncated'])
        self.assertEqual(len(result['response_records'][0]['sha256']), 64)

    def test_metadata_keeps_identity_version_authors_and_no_fulltext_claim(self):
        result, _ = self.fetch(feed(entry(title='Agent\n   Memory'), total=1))
        paper = result['papers'][0]
        self.assertEqual(paper['id'], '2611.00001v2')
        self.assertEqual(paper['base_id'], '2611.00001')
        self.assertEqual(paper['version'], 2)
        self.assertEqual(paper['title'], 'Agent Memory')
        self.assertEqual(paper['authors'], ['A. Author'])
        self.assertEqual(paper['landing_url'], 'https://arxiv.org/abs/2611.00001v2')
        self.assertNotIn('fulltext_url', paper)

    def test_phrase_query_does_not_interpolate_user_operators(self):
        with patch('researchcheck.paper_feed.fetch', return_value=(feed(total=0), 'safe')) as transport:
            paper_feed.fetch_recent(['memory" OR cat:cs.CV (*', 'memory'], now=NOW)
        query = parse_qs(urlsplit(transport.call_args.args[0]).query)['search_query'][0]
        self.assertIn('ti:"memory OR cat cs CV"', query)
        self.assertNotIn('cat:cs.CV', query)
        self.assertNotIn('*', query)

    def test_invalid_input_is_rejected_before_network(self):
        cases = [dict(terms=[]), dict(terms=['x'] * 9), dict(terms=['x\x00']), dict(terms=['***']),
                 dict(days=True), dict(days=0), dict(days=31), dict(max_candidates=101),
                 dict(max_candidates=False), dict(categories=['cs.AI OR all:*']),
                 dict(now=datetime(2026, 11, 20)), dict(now='not a time')]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), patch('researchcheck.paper_feed.fetch') as transport:
                with self.assertRaises(ValueError):
                    paper_feed.fetch_recent(**{'terms': ['memory'], 'now': NOW, **kwargs})
                transport.assert_not_called()

    def test_exact_window_excludes_old_and_future_entries(self):
        raw = feed(entry('2611.00001v1', published=NOW - timedelta(days=7)) +
                   entry('2611.00002v1', published=NOW - timedelta(days=7, seconds=1)) +
                   entry('2611.00003v1', published=NOW + timedelta(seconds=1)) +
                   entry('2611.00004v1', published=NOW), total=4)
        result, _ = self.fetch(raw)
        self.assertEqual({p['base_id'] for p in result['papers']}, {'2611.00001', '2611.00004'})

    def test_versions_are_deduplicated_without_inventing_missing_version(self):
        raw = feed(entry('2611.00001v1') + entry('2611.00001v2') + entry('2611.00002'), total=3)
        result, _ = self.fetch(raw)
        self.assertEqual(len(result['papers']), 2)
        by_id = {p['base_id']: p for p in result['papers']}
        self.assertEqual(by_id['2611.00001']['version'], 2)
        self.assertIsNone(by_id['2611.00002']['version'])

    def test_legacy_arxiv_ids_remain_valid(self):
        result, _ = self.fetch(feed(entry('cs/9901001v3'), total=1))
        self.assertEqual(result['papers'][0]['base_id'], 'cs/9901001')

    def test_empty_success_is_distinct_from_network_failure(self):
        result, _ = self.fetch(feed(total=0))
        self.assertEqual(result['papers'], [])
        with patch('researchcheck.paper_feed.fetch', side_effect=OSError('temporary outage')):
            with self.assertRaisesRegex(ValueError, '不能判断是否有新论文'):
                paper_feed.fetch_recent(['memory'], now=NOW)

    def test_bad_xml_and_api_error_do_not_turn_into_no_papers(self):
        bad = [b'<html>error</html>', b'<feed>', b'<!DOCTYPE a><feed/>',
               '<!DOCTYPE a><feed/>'.encode('utf-16'),
               feed(entry().replace('http://arxiv.org/abs/2611.00001v2', 'http://arxiv.org/api/errors#bad')),
               feed(entry(published='not a timestamp')),
               feed(entry(title='')), feed(entry().replace('<updated>', '<updated>bad'))]
        for raw in bad:
            with self.subTest(raw=raw[:50]), self.assertRaises(ValueError):
                self.fetch(raw)

    def test_three_page_budget_and_request_spacing(self):
        pages = [feed(''.join(entry('2611.%05dv1' % n) for n in range(start, start + 20)), total=100)
                 for start in (1, 21, 41)]
        with patch('researchcheck.paper_feed.fetch', side_effect=[(p, 'safe') for p in pages]) as transport, patch(
                'researchcheck.paper_feed.time.monotonic', return_value=100.0):
            result = paper_feed.fetch_recent(['memory'], now=NOW)
        self.assertEqual(len(result['papers']), 60)
        self.assertEqual(transport.call_count, 3)
        self.assertTrue(result['truncated'])
        self.assertEqual([parse_qs(urlsplit(c.args[0]).query)['start'][0] for c in transport.call_args_list], ['0', '20', '40'])
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [3.0, 3.0])

    def test_rate_spacing_is_also_applied_between_distinct_updates(self):
        with patch('researchcheck.paper_feed.fetch', return_value=(feed(total=0), 'safe')), patch(
                'researchcheck.paper_feed.time.monotonic', return_value=100.0):
            paper_feed.fetch_recent(['memory'], now=NOW)
            paper_feed.fetch_recent(['retrieval'], now=NOW)
        self.sleep.assert_called_once_with(3.0)

    def test_bounded_last_page_and_known_total(self):
        pages = [feed(''.join(entry('2611.%05dv1' % n) for n in range(1, 21)), total=23),
                 feed(''.join(entry('2611.%05dv1' % n) for n in range(21, 24)), total=23)]
        with patch('researchcheck.paper_feed.fetch', side_effect=[(p, 'safe') for p in pages]) as transport:
            result = paper_feed.fetch_recent(['memory'], now=NOW, max_candidates=23)
        self.assertEqual(len(result['papers']), 23)
        self.assertFalse(result['truncated'])
        self.assertEqual(parse_qs(urlsplit(transport.call_args.args[0]).query)['max_results'], ['3'])

    def test_full_unknown_total_and_inconsistent_short_page_are_marked_truncated(self):
        for raw, bound in [(feed(entry()), 1), (feed(entry(), total=30), 60), (feed(total=30), 60)]:
            with self.subTest(bound=bound):
                result, _ = self.fetch(raw, max_candidates=bound)
                self.assertTrue(result['truncated'])

    def test_repeated_pagination_and_excess_page_size_are_rejected(self):
        page = feed(''.join(entry('2611.%05dv1' % n) for n in range(1, 21)), total=40)
        with patch('researchcheck.paper_feed.fetch', return_value=(page, 'safe')):
            with self.assertRaisesRegex(ValueError, '分页重复'):
                paper_feed.fetch_recent(['memory'], now=NOW)
        with self.assertRaisesRegex(ValueError, '分页预算'):
            self.fetch(feed(entry() + entry('2611.00002v1'), total=2), max_candidates=1)

    def test_later_page_failure_does_not_return_partial_success(self):
        first = feed(''.join(entry('2611.%05dv1' % n) for n in range(1, 21)), total=40)
        with patch('researchcheck.paper_feed.fetch', side_effect=[(first, 'safe'), OSError('offline')]):
            with self.assertRaisesRegex(ValueError, '获取失败'):
                paper_feed.fetch_recent(['memory'], now=NOW)

    def test_iso_now_with_timezone_offset_is_converted_to_utc(self):
        with patch('researchcheck.paper_feed.fetch', return_value=(feed(total=0), 'safe')):
            result = paper_feed.fetch_recent(['memory'], now='2026-11-20T16:00:00+08:00')
        self.assertEqual(result['window_end'], NOW.isoformat())
