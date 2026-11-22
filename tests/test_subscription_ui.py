"""Chinese subscription interactions use real local storage and fixture metadata."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.model_ui import Console
from researchcheck.model_config import ModelSession, PRESETS
from researchcheck.interest_profile import prepare_profile
from researchcheck.store import Store
from researchcheck.subscription_ui import ACTIONS, SubscriptionUI, route_subscription, suggest_terms
from researchcheck.subscriptions import (create_subscription, get_inbox_view, list_inbox,
                                        list_subscriptions, set_inbox_view, update_subscriptions)


class SubscriptionRouteTests(unittest.TestCase):
    def test_explicit_chinese_and_slash_commands(self):
        cases = [('订阅论文', 'subscribe'), ('订阅论文：Agent长期记忆', 'subscribe'),
                 ('我的订阅', 'subscriptions'), ('更新订阅', 'subscription_update'),
                 ('今日论文', 'subscription_update'), ('论文收件箱', 'inbox'),
                 ('/subscribe', 'subscribe'), ('/subscriptions', 'subscriptions'),
                 ('/update', 'subscription_update'), ('/inbox', 'inbox')]
        for text, action in cases:
            with self.subTest(text=text):
                self.assertEqual(route_subscription(text)['action'], action)
                self.assertIn(action, ACTIONS)

    def test_periods_and_numbered_reading_require_no_model_classification(self):
        self.assertEqual(route_subscription('最近3天论文'), {'action': 'subscription_update', 'days': 3})
        self.assertEqual(route_subscription('最近一周论文')['days'], 7)
        self.assertEqual(route_subscription('过去十四天论文推荐')['days'], 14)
        self.assertEqual(route_subscription('今日论文')['days'], 1)
        self.assertEqual(route_subscription('更新订阅 2')['subscription_id'], 2)
        self.assertEqual(route_subscription('重新筛选订阅 2'),
                         {'action': 'subscription_update', 'subscription_id': 2,
                          'days': 7, 'retry_ranking': True})
        self.assertEqual(route_subscription('读第1篇'), {'action': 'inbox_read', 'index': 1})
        self.assertEqual(route_subscription('阅读第二篇，重点讲实验设置'),
                         {'action': 'inbox_read', 'index': 2, 'question': '重点讲实验设置'})
        self.assertEqual(route_subscription('查看第十篇摘要'), {'action': 'inbox_abstract', 'index': 10})

    def test_ordinary_titles_and_questions_are_not_subscription_commands(self):
        for text in ['Attention Is All You Need', '这篇论文是否值得订阅？',
                     '请解释订阅机制', 'Agent Memory', '你能更新这篇论文的代码吗？',
                     '订阅是什么？', '读一篇论文']:
            with self.subTest(text=text):
                self.assertIsNone(route_subscription(text))

    def test_visible_mapping_does_not_claim_unknown_translation(self):
        self.assertIn('agent memory', suggest_terms('Agent长期记忆'))
        self.assertEqual(suggest_terms('一个完全未知的自定义中文研究方向'), [])
        self.assertEqual(suggest_terms('custom topic'), ['custom topic'])
        terms = suggest_terms('Agent长期记忆，记忆更新和评测')
        self.assertNotIn('evaluation', terms)
        self.assertNotIn('language agent', terms)
        self.assertLessEqual(len(terms), 8)
        self.assertIn('RAG', suggest_terms('RAG评测'))
        self.assertIn('retrieval augmented generation', suggest_terms('RAG评测'))
        self.assertNotIn('evaluation', suggest_terms('RAG评测'))


class SubscriptionUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        self.output = []
        self.console = Console(self.output.append, color=False)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def ui(self, answers=()):
        return SubscriptionUI(self.store, Mock(side_effect=answers), self.console)

    def populate(self):
        create_subscription(self.store, 'Agent Memory', ['agent memory'])
        def feed(*args, **kwargs):
            papers = []
            for i in range(2):
                papers.append({'id': '2611.1234%sv1' % i, 'base_id': '2611.1234%s' % i,
                               'title': 'Agent memory paper %s' % i, 'abstract': 'An agent memory method.',
                               'authors': ['A'], 'published': '2026-11-19T00:00:00Z',
                               'updated': '2026-11-19T00:00:00Z',
                               'landing_url': 'https://arxiv.org/abs/2611.1234%sv1' % i})
            return {'papers': papers, 'queries': [], 'window_start': '2026-11-13T00:00:00Z',
                    'window_end': '2026-11-20T00:00:00Z', 'truncated': False,
                    'source': 'arxiv', 'fetched_at': '2026-11-20T00:00:00Z'}
        return update_subscriptions(self.store, fetcher=feed)

    def test_create_with_inline_description_shows_exact_terms_and_needs_no_network(self):
        ui = self.ui(['', '', '', '2', ''])
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            saved = ui.handle(route_subscription('订阅论文：Agent长期记忆，重点关注记忆更新和评测，不关注视觉，每次最多3篇'), Mock())
        self.assertEqual(saved['name'], 'Agent Memory')
        self.assertEqual(saved['top_n'], 3)
        self.assertIn('agent memory', saved['terms'])
        self.assertNotIn('memory update', saved['terms'])
        self.assertEqual(saved['exclude_terms'], [])
        self.assertEqual(saved['profile']['deprioritized_interests'], ['视觉'])
        self.assertEqual(saved['profile']['strict_exclusions'], [])
        text = '\n'.join(self.output)
        self.assertIn('订阅已保存', text)
        self.assertIn('不会发送邮件', text)
        self.assertIn('未调用模型', text)

    def test_empty_description_wizard_custom_terms_and_explicit_cancellation(self):
        ui = self.ui(['个性化方向', '3', '', 'custom topic, custom benchmark', '2', '2', 'n'])
        self.assertIsNone(ui.handle({'action': 'subscribe'}, Mock()))
        self.assertEqual(list_subscriptions(self.store), [])
        ui = self.ui(['custom topic', '3', '', '', '', '2', ''])
        saved = ui.handle({'action': 'subscribe'}, Mock())
        self.assertEqual(saved['terms'], ['custom topic'])
        self.assertEqual(saved['exclude_terms'], [])

    def test_unknown_chinese_topic_requires_user_search_terms(self):
        with self.assertRaisesRegex(ValueError, '英文搜索词'):
            self.ui(['3', '', '']).handle({'action': 'subscribe', 'description': '完全未知研究主题'}, Mock())
        self.assertEqual(list_subscriptions(self.store), [])

    def test_limits_are_checked_before_save_or_update(self):
        with self.assertRaisesRegex(ValueError, '1～20'):
            self.ui(['3', '', '', '0']).handle({'action': 'subscribe', 'description': 'Agent Memory'}, Mock())
        with self.assertRaisesRegex(ValueError, '1～30'):
            self.ui().handle({'action': 'subscription_update', 'days': 31}, Mock())
        with self.assertRaisesRegex(ValueError, '1～8'):
            self.ui(['3', '', ','.join('word%s' % i for i in range(9))]).handle(
                {'action': 'subscribe', 'description': 'Agent Memory'}, Mock())

    def test_inbox_is_local_and_pins_numbering_within_window(self):
        self.populate()
        ui = self.ui()
        rows = ui.handle({'action': 'inbox'}, Mock())
        self.assertEqual([r['id'] for r in get_inbox_view(self.store)], [r['id'] for r in rows])
        # Another window modifies global view; this window must keep its visible order.
        set_inbox_view(self.store, [row['id'] for row in reversed(rows)])
        selected = []
        def read(item, question):
            selected.append((item, question))
            return {'status': 'candidates'}
        ui.handle(route_subscription('读第1篇，重点讲实验设置'), read)
        self.assertEqual(selected[0][0]['id'], rows[0]['id'])
        self.assertEqual(selected[0][1], '重点讲实验设置')
        text = '\n'.join(self.output)
        self.assertIn('不是真正的邮箱', text)
        self.assertIn('标题与摘要', text)

    def test_restarted_ui_uses_persisted_view_and_abstract_without_reading(self):
        self.populate()
        rows = self.ui().handle({'action': 'inbox'}, Mock())
        callback = Mock(side_effect=AssertionError('no fulltext for abstract'))
        restarted = self.ui()
        item = restarted.handle(route_subscription('查看第1篇摘要'), callback)
        self.assertEqual(item['id'], rows[0]['id'])
        self.assertIn('An agent memory method.', '\n'.join(self.output))
        with self.assertRaisesRegex(ValueError, '编号'):
            restarted.handle({'action': 'inbox_read', 'index': 99}, callback)

    def test_opened_only_after_a_real_task_has_paper_ingest(self):
        self.populate()
        ui = self.ui()
        rows = ui.handle({'action': 'inbox'}, Mock())
        tid = self.store.create({'mode': 'paper', 'source': {'id': rows[0]['paper']['id']}})['id']
        result = {'status': 'completed', 'task_id': tid}
        ui.handle({'action': 'inbox_read', 'index': 1}, lambda *args: result)
        self.assertEqual(list_inbox(self.store)[0]['status'], 'unread')
        self.store.save(tid, 'ingest', {'paper': {'version': 'fixture'}})
        ui.handle({'action': 'inbox_read', 'index': 1}, lambda *args: result)
        refreshed = {r['id']: r for r in list_inbox(self.store)}
        self.assertEqual(refreshed[rows[0]['id']]['status'], 'opened')
        self.assertEqual(refreshed[rows[0]['id']]['task_id'], tid)

    def test_read_failure_does_not_mark_metadata_as_opened(self):
        self.populate()
        ui = self.ui()
        ui.handle({'action': 'inbox'}, Mock())
        callback = Mock(side_effect=OSError('fulltext unavailable'))
        with self.assertRaises(OSError):
            ui.handle({'action': 'inbox_read', 'index': 1}, callback)
        self.assertTrue(all(row['status'] == 'unread' for row in list_inbox(self.store)))

    def test_open_state_race_does_not_misreport_saved_read_as_failed(self):
        self.populate()
        ui = self.ui()
        rows = ui.handle({'action': 'inbox'}, Mock())
        tid = self.store.create({'mode': 'paper', 'source': {'id': rows[0]['paper']['id']}})['id']
        self.store.save(tid, 'ingest', {'paper': {'version': 'fixture'}})
        result = {'status': 'completed', 'task_id': tid}
        with patch('researchcheck.subscription_ui.mark_opened', side_effect=ValueError('version changed')):
            self.assertEqual(ui.handle({'action': 'inbox_read', 'index': 1}, lambda *args: result), result)
        self.assertIn('阅读结果已保存，但收件箱打开状态未更新', '\n'.join(self.output))

    def test_failed_update_is_not_presented_as_no_new_papers(self):
        self.populate()
        result = {'status': 'failed', 'added': 0, 'duplicates': 0, 'updated': 0,
                  'runs': [{'subscription_name': 'Agent Memory', 'error': 'network failed'}]}
        with patch('researchcheck.subscription_ui.update_subscriptions', return_value=result):
            self.ui().handle({'action': 'subscription_update', 'days': 7}, Mock())
        text = '\n'.join(self.output)
        self.assertIn('本次更新失败，不表示没有新论文', text)
        self.assertIn('network failed', text)
        self.assertEqual(len(list_inbox(self.store)), 2)

    def test_no_subscriptions_does_not_show_fake_success(self):
        self.ui().handle({'action': 'subscription_update', 'days': 7}, Mock())
        text = '\n'.join(self.output)
        self.assertIn('当前没有订阅', text)
        self.assertNotIn('订阅更新完成', text)

    def test_bare_topic_fixed_focus_choices_are_saved(self):
        ui = self.ui(['1', '', '', '', '2', ''])
        saved = ui.handle({'action': 'subscribe', 'description': 'RAG'}, Mock())
        self.assertEqual(saved['profile']['focus'], 'methods')
        self.assertEqual(saved['profile']['priorities'], ['方法改进', '评测'])
        self.assertIn('RAG', saved['terms'])
        self.assertEqual(saved['ranking_mode'], 'keyword')
        self.assertIn('RAG方法与评测', '\n'.join(self.output))

    def test_explicit_strict_conditions_need_additional_confirmation(self):
        description = 'RAG方法，严格排除只做商业广告的文章'
        saved = self.ui(['', 'n', '', '', '2', '']).handle(
            {'action': 'subscribe', 'description': description}, Mock())
        self.assertEqual(saved['profile']['strict_exclusions'], [])
        self.assertIn('已清空严格排除', '\n'.join(self.output))
        saved = self.ui(['', 'y', '', '', '2', '']).handle(
            {'action': 'subscribe', 'subscription_id': saved['id'],
             'description': description + '，关注评测'}, Mock())
        self.assertEqual(saved['profile']['strict_exclusions'], ['只做商业广告的文章'])

    def test_edit_existing_subscription_keeps_identity_and_records_confirmation(self):
        first = create_subscription(self.store, 'RAG', ['retrieval augmented generation'],
                                    description='RAG方法', exclude_terms=['advertisement'])
        saved = self.ui(['RAG方法改进，不太关注视觉', '', '', '', '2', 'y', '']).handle(
            route_subscription('修改订阅 %s' % first['id']), Mock())
        self.assertEqual(saved['id'], first['id'])
        self.assertEqual(saved['exclude_terms'], ['advertisement'])
        self.assertEqual(saved['profile']['deprioritized_interests'], ['视觉'])
        self.assertEqual(len(list_subscriptions(self.store)), 1)
        row = self.store.db.execute('SELECT COUNT(*) FROM topic_profile_events').fetchone()
        self.assertGreater(row[0], 0)

    def test_explicit_upgrade_clears_legacy_hard_filter_by_default(self):
        first = create_subscription(self.store, 'RAG', ['retrieval augmented generation'],
                                    description='RAG方法，不关注视觉', exclude_terms=['vision'])
        # Merely listing the old subscription never modifies its existing rules.
        self.ui().handle({'action': 'subscriptions'}, Mock())
        self.assertEqual(list_subscriptions(self.store)[0]['exclude_terms'], ['vision'])
        saved = self.ui(['', '', '', '', '2', '', '']).handle(
            route_subscription('升级订阅 %s' % first['id']), Mock())
        self.assertEqual(saved['exclude_terms'], [])
        self.assertEqual(saved['profile']['deprioritized_interests'], ['视觉'])
        self.assertEqual(saved['profile']['strict_exclusions'], [])
        self.assertIn('本次保存将清空旧严格关键词', '\n'.join(self.output))

    def test_model_extraction_and_ranking_selection_share_live_session(self):
        session = ModelSession(self.store.root)
        preset = PRESETS['qwen']
        session.activate({'provider': 'qwen', 'model': preset['model'], 'base_url': preset['base_url']}, 'fixture-key')
        profile = prepare_profile('RAG方法，不太关注视觉')['profile']
        answers = Mock(side_effect=['', '', '', '1', ''])
        ui = SubscriptionUI(self.store, answers, self.console, session)
        with patch('researchcheck.llm.complete', return_value=(profile, {'model': 'fixture', 'usage': None})) as complete:
            saved = ui.handle({'action': 'subscribe', 'description': 'RAG方法，不太关注视觉'}, Mock())
        complete.assert_called_once()
        self.assertEqual(saved['ranking_mode'], 'model')
        self.assertIn('计入模型调用预算', '\n'.join(self.output))

    def test_requested_model_without_key_is_saved_and_explicitly_pending(self):
        saved = self.ui(['3', '', '', '', '1', '']).handle(
            {'action': 'subscribe', 'description': 'RAG'}, Mock())
        self.assertEqual(saved['ranking_mode'], 'model')
        self.assertIn('待评估', '\n'.join(self.output))
        self.assertIn('不会冒充模型推荐', '\n'.join(self.output))

    def test_user_can_correct_profile_before_saving(self):
        saved = self.ui(['2', 'RAG应用，不太关注视觉', '', '', '', '2', '']).handle(
            {'action': 'subscribe', 'description': 'RAG方法'}, Mock())
        self.assertEqual(saved['profile']['focus'], 'applications')
        self.assertEqual(saved['profile']['priorities'], ['应用案例'])
        self.assertEqual(saved['profile']['deprioritized_interests'], ['视觉'])

    def test_pending_semantic_update_is_not_presented_as_completed_no_new(self):
        result = {'status': 'needs_attention', 'added': 0, 'duplicates': 0, 'updated': 0,
                  'runs': [{'subscription_name': 'RAG', 'ranking': 'model', 'ranking_status': 'unavailable',
                            'assessed': 0, 'unevaluated': 5, 'pending': 5, 'model_calls': 0}]}
        with patch('researchcheck.subscription_ui.update_subscriptions', return_value=result):
            self.ui().handle({'action': 'subscription_update', 'days': 7}, Mock())
        text = '\n'.join(self.output)
        self.assertIn('模型筛选尚未完成', text)
        self.assertIn('未评估 5 篇', text)
        self.assertNotIn('订阅更新完成', text)
        self.assertNotIn('本次范围内没有新增入选论文', text)

    def test_retry_requires_explicit_billing_confirmation(self):
        intent = route_subscription('重新筛选订阅 1')
        with patch('researchcheck.subscription_ui.update_subscriptions') as update:
            self.assertIsNone(self.ui(['']).handle(intent, Mock()))
        update.assert_not_called()
        self.assertIn('上次可能已计费', '\n'.join(self.output))
        result = {'status': 'no_subscriptions', 'runs': []}
        with patch('researchcheck.subscription_ui.update_subscriptions', return_value=result) as update:
            self.ui(['y']).handle(intent, Mock())
        update.assert_called_once_with(self.store, subscription_id=1, days=7, retry_ranking=True)

    def test_keyword_stats_do_not_pretend_to_count_semantic_assessments(self):
        result = {'status': 'partial', 'added': 0, 'duplicates': 0, 'updated': 0,
                  'runs': [{'subscription_name': 'RAG', 'ranking': 'keyword', 'ranking_status': 'keyword_only',
                            'source_failures': [{'error': 'fixture source limit'}]}]}
        with patch('researchcheck.subscription_ui.update_subscriptions', return_value=result):
            self.ui().handle({'action': 'subscription_update', 'days': 7}, Mock())
        text = '\n'.join(self.output)
        self.assertIn('未评估不等于不相关', text)
        self.assertIn('关键词基线，未进行模型语义判断', text)
        self.assertIn('fixture source limit', text)
        self.assertNotIn('已评估 0', text)
