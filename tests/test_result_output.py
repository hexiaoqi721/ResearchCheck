"""User-facing explanations must preserve actual run and export semantics."""
import copy
import unittest
from unittest.mock import Mock

from researchcheck.interactive import show_result


class ResultOutputTests(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.stage.return_value = {'checks': []}
        self.result = {
            'status': 'completed', 'task_id': 'abcdef012345',
            'source': {'title': 'Paper A', 'fulltext_url': 'https://example.test/paper'},
            'report': '/internal/abcdef012345/report.md',
            'answer': {
                'claims': [{'text': 'An explanation.', 'quote': 'original text', 'evidence_id': 'e-1'}],
                'limitations': [], 'report': '/internal/abcdef012345/answer.md',
                'retrieval': {'mode': 'lexical', 'calls': 0, 'cache_hits': 0},
                'call': {'model': 'test-model', 'usage': {'prompt_tokens': 6717, 'completion_tokens': 928},
                         'estimated_cost': None, 'currency': 'CNY'},
            },
        }

    def render(self):
        output = []
        show_result(self.result, self.store, output.append)
        return '\n'.join(output)

    def test_lexical_statistics_are_explained_without_quality_claim(self):
        text = self.render()
        self.assertIn('原文查找：关键词检索 · 向量服务调用 0 次 · 复用向量缓存 0 项', text)
        self.assertIn('不是回答质量评分', text)
        self.assertNotIn('本次证据检索：lexical', text)
        self.assertIn('An explanation.', text)
        self.assertIn('下方仍会展示模型基于选中原文的解读', text)
        self.assertNotIn('离线规则未提取到明确条件', text)

    def test_hybrid_and_failed_vector_modes_have_distinct_labels(self):
        for mode, label in [('hybrid', '关键词＋向量混合检索'),
                            ('lexical_fallback', '关键词检索（向量检索未完成，已降级）')]:
            with self.subTest(mode=mode):
                self.result['answer']['retrieval'].update(mode=mode, calls=1, cache_hits=3)
                text = self.render()
                self.assertIn(label, text)
                self.assertIn('向量服务调用 1 次 · 复用向量缓存 3 项', text)

    def test_current_retrieval_counters_override_cached_answer_trace(self):
        self.result['answer']['retrieval'].update(mode='hybrid', calls=1, cache_hits=0)
        self.result['answer']['current_retrieval'] = {'mode': 'hybrid', 'calls': 0, 'cache_hits': 5}
        self.assertIn('向量服务调用 0 次 · 复用向量缓存 5 项', self.render())

    def test_usage_present_but_no_prices_is_not_reported_as_missing_usage(self):
        text = self.render()
        self.assertIn('输入 6717 · 输出 928 Token', text)
        self.assertIn('费用未估算（未配置单价）', text)
        self.assertIn('实际账单需在服务商控制台查看', text)

    def test_reused_answer_does_not_claim_vector_hits_or_new_model_usage(self):
        self.result['answer']['answer_cache_hit'] = True
        self.result['answer']['current_retrieval'] = {
            'mode': 'cached_evidence', 'calls': 0, 'cache_hits': 0, 'evidence_cache_hits': 3}
        text = self.render()
        self.assertIn('本次未重新检索', text)
        self.assertIn('复用向量缓存 0 项', text)
        self.assertIn('未调用回答模型', text)
        self.assertIn('原回答模型用量', text)
        self.assertNotIn('检索策略未知', text)

    def test_missing_usage_and_estimated_cost_remain_distinct(self):
        self.result['answer']['call']['usage'] = None
        text = self.render()
        self.assertIn('Token用量未知', text)
        self.assertIn('服务未返回有效Token用量', text)
        self.result['answer']['call'].update(estimated_cost=.0123)
        self.assertIn('0.012300 CNY（按配置单价估算）', self.render())

    def test_report_labels_and_explanation_distinguish_two_documents(self):
        text = self.render()
        self.assertIn('问答解读（answer.md）：/internal/abcdef012345/answer.md', text)
        self.assertIn('完整核验报告（report.md）：/internal/abcdef012345/report.md', text)
        self.assertIn('answer.md 是本次问题的模型解读', text)
        self.assertIn('report.md 还包含资料版本', text)

    def test_exported_paths_are_shown_without_mutating_original_artifacts(self):
        original = copy.deepcopy(self.result['answer'])
        self.result['report_export'] = {
            'directory': '/reports/Paper A', 'written': ['answer.md', 'report.md'], 'retained': [],
            'files': {'answer.md': '/reports/Paper A/answer.md', 'report.md': '/reports/Paper A/report.md'},
        }
        text = self.render()
        self.assertIn('问答解读（answer.md）：/reports/Paper A/answer.md', text)
        self.assertIn('完整核验报告（report.md）：/reports/Paper A/report.md', text)
        self.assertNotIn('/internal/', text)
        self.assertEqual(self.result['answer'], original)

    def test_selectively_retained_report_is_not_presented_as_current(self):
        self.result['report_export'] = {
            'directory': '/reports/Paper A', 'written': ['answer.md'], 'retained': ['report.md'],
            'files': {'answer.md': '/reports/Paper A/answer.md', 'report.md': '/reports/Paper A/report.md'},
        }
        text = self.render()
        self.assertIn('已有完整核验报告（report.md）（本次未更新）：/reports/Paper A/report.md', text)
        self.assertIn('问答解读（answer.md）：/reports/Paper A/answer.md', text)
        self.result['report_export']['files'].pop('report.md')
        self.assertIn('完整核验报告（report.md）：本次未导出；任务记录已保留。', self.render())

