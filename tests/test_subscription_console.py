"""Real local subscription/reading flows with explicitly simulated web metadata."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.__main__ import main
from researchcheck.interactive import run_session
from researchcheck.store import Store
from researchcheck.subscriptions import (create_subscription, get_inbox_view, list_inbox,
                                         list_subscriptions, set_inbox_view, update_subscriptions)


def paper(identifier='2611.12345v1', title='Synthetic RAG Fixture'):
    stamp = datetime.now(timezone.utc).isoformat()
    return {'id': identifier, 'base_id': identifier.split('v')[0], 'title': title,
            'abstract': 'Synthetic interface fixture for retrieval augmented generation, not a real paper.',
            'authors': ['Fixture Author'], 'published': stamp, 'updated': stamp,
            'landing_url': 'https://arxiv.org/abs/' + identifier}


def feed(papers):
    return {'papers': papers, 'source': 'arxiv', 'queries': ['mock metadata transport'],
            'truncated': False, 'window_start': datetime.now(timezone.utc).isoformat(),
            'window_end': datetime.now(timezone.utc).isoformat()}


class SubscriptionConsoleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def chat(self, values):
        output = []
        code = run_session(self.store, Mock(side_effect=values), output.append)
        self.assertEqual(code, 0)
        return '\n'.join(output)

    def populate(self, papers=None):
        create_subscription(self.store, 'RAG', ['retrieval augmented generation'])
        return update_subscriptions(self.store, fetcher=Mock(return_value=feed(papers or [paper()])))

    def test_chinese_create_update_and_abstract_never_call_model(self):
        with patch('researchcheck.paper_feed.fetch_recent', return_value=feed([paper()])), patch(
                'researchcheck.llm.complete', side_effect=AssertionError('no model calls')):
            text = self.chat(['订阅论文：RAG', '3', '', '', '', '2', '', '我的订阅', '更新订阅',
                              '查看第1篇摘要', 'q'])
        self.assertEqual(len(list_subscriptions(self.store)), 1)
        self.assertEqual(len(list_inbox(self.store)), 1)
        self.assertIn('订阅已保存', text)
        self.assertIn('本地推荐列表', text)
        self.assertIn('论文摘要', text)
        self.assertNotIn('可以这样说', text)
        self.assertEqual(list_inbox(self.store)[0]['status'], 'unread')

    def test_number_reads_pinned_version_through_existing_real_workflow(self):
        selected = paper()
        self.populate([selected])
        local = self.root / 'fixture.md'
        local.write_text('# Synthetic RAG Fixture\n\ndataset: TinyMemory\ntop_k: 2\n')
        source = {**selected, 'retrieved_at': datetime.now(timezone.utc).isoformat(),
                  'fulltext_url': 'https://arxiv.org/html/' + selected['id'],
                  'sha256': hashlib.sha256(local.read_bytes()).hexdigest(), 'format': 'markdown'}
        with patch('researchcheck.discovery.discover', return_value={'query': selected['id'],
                'candidates': [selected]}) as discover, patch('researchcheck.discovery.acquire',
                return_value=(local, source)), patch('researchcheck.llm.complete',
                side_effect=AssertionError('offline QA must not call model')):
            text = self.chat(['论文收件箱', '读第1篇，重点讲实验设置', 'q'])
        discover.assert_called_once_with(selected['id'])
        entry = list_inbox(self.store)[0]
        self.assertEqual(entry['status'], 'opened')
        task = self.store.get(entry['task_id'])
        self.assertEqual(task['spec']['question'], '重点讲实验设置')
        self.assertEqual(task['spec']['source']['id'], selected['id'])
        self.assertTrue((self.store.root / 'reports' / selected['title'] / 'report.md').is_file())
        self.assertIn('准备阅读', text)

    def test_failed_read_keeps_unread_and_current_paper_unchanged(self):
        self.populate()
        with patch('researchcheck.discovery.discover', side_effect=ValueError('synthetic network failure')):
            text = self.chat(['论文收件箱', '读第1篇', 'q'])
        self.assertEqual(list_inbox(self.store)[0]['status'], 'unread')
        self.assertIsNone(list_inbox(self.store)[0]['task_id'])
        self.assertIn('synthetic network failure', text)

    def test_wrong_paper_version_is_rejected_before_acquiring_or_model_call(self):
        self.populate()
        wrong = paper('2611.12345v2')
        with patch('researchcheck.discovery.discover', return_value={
                'query': '2611.12345v1', 'candidates': [wrong]}), patch(
                'researchcheck.discovery.acquire', side_effect=AssertionError('no wrong fulltext')), patch(
                'researchcheck.llm.complete', side_effect=AssertionError('no model')):
            text = self.chat(['论文收件箱', '读第1篇', 'q'])
        self.assertIn('论文ID或版本与请求不匹配', text)
        self.assertEqual(list_inbox(self.store)[0]['status'], 'unread')

    def test_view_persists_across_process_context_without_reordering(self):
        self.populate([paper(), paper('2611.12346v1', 'Second Synthetic RAG Fixture')])
        self.chat(['论文收件箱', 'q'])
        pinned = [row['id'] for row in get_inbox_view(self.store)]
        text = self.chat(['查看第1篇摘要', 'q'])
        self.assertIn(get_inbox_view(self.store)[0]['paper']['title'], text)
        self.assertEqual([r['id'] for r in get_inbox_view(self.store)], pinned)
        self.assertIn('未读推荐', text)

    def test_invalid_number_never_calls_reading_or_model(self):
        with patch('researchcheck.interactive.read_title', side_effect=AssertionError('no reading')), patch(
                'researchcheck.llm.complete', side_effect=AssertionError('no model')):
            text = self.chat(['读第99篇', 'q'])
        self.assertIn('没有对应的收件箱编号', text)

    def test_update_failure_is_not_reported_as_zero_new_papers(self):
        create_subscription(self.store, 'RAG', ['retrieval augmented generation'])
        with patch('researchcheck.paper_feed.fetch_recent', side_effect=ValueError('synthetic offline')):
            text = self.chat(['更新订阅', 'q'])
        self.assertIn('本次更新失败，不表示没有新论文', text)
        self.assertNotIn('本次范围内没有新增入选论文', text)

    def test_cli_create_list_update_and_inbox_persist(self):
        def invoke(*arguments):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(['--state-dir', str(self.store.root), *arguments])
            return code, json.loads(output.getvalue())
        code, sub = invoke('subscribe', 'RAG', '--term', 'retrieval augmented generation')
        self.assertEqual(code, 0)
        self.assertTrue(sub['created'])
        self.assertEqual(invoke('subscriptions')[1][0]['name'], 'RAG')
        with patch('researchcheck.paper_feed.fetch_recent', return_value=feed([paper()])):
            code, result = invoke('update', '--days', '7')
        self.assertEqual((code, result['added'], result['model_calls']), (0, 1, 0))
        code, inbox = invoke('inbox')
        self.assertEqual(inbox['papers'][0]['number'], 1)
        self.assertEqual(get_inbox_view(self.store)[0]['id'], inbox['papers'][0]['id'])
        with patch('researchcheck.paper_feed.fetch_recent', side_effect=ValueError('synthetic failure')):
            self.assertEqual(invoke('update')[0], 2)

    def test_cli_inbox_read_uses_exact_pinned_id(self):
        self.populate()
        row = list_inbox(self.store)[0]
        set_inbox_view(self.store, [row['id']])
        with patch('researchcheck.discovery.read_title', return_value={'status': 'candidates', 'candidates': []}) as read:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--state-dir', str(self.store.root), 'inbox-read', '1']), 0)
        read.assert_called_once_with(row['paper']['id'], unittest.mock.ANY, unittest.mock.ANY)
        self.assertEqual(list_inbox(self.store)[0]['status'], 'unread')
