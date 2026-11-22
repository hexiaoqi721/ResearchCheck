import json
import unittest

from researchcheck.intents import intent_messages, route, validate_intent


class IntentTests(unittest.TestCase):
    def test_common_chinese_actions(self):
        cases = [('设置模型', 'model'), ('模型设置', 'model'), ('设置', 'settings'),
                 ('查看文献库', 'library'), ('换一篇', 'new'), ('继续上次阅读', 'resume'),
                 ('查看状态', 'status'), ('离线模式', 'offline'), ('查看执行进度', 'graph'),
                 ('帮助', 'help'), ('选择论文', 'use'), ('继续追问', 'ask'),
                 ('退出', 'exit'), ('q', 'exit'), ('查看依据', 'evidence')]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(route(text)['action'], expected)

    def test_read_title_and_requirement_are_separate(self):
        cases = [
            ('帮我读一下 Attention Is All You Need，重点讲实验设置', 'Attention Is All You Need', '重点讲实验设置'),
            ('我读一下 Attention Is All You Need，重点讲实验设置', 'Attention Is All You Need', '重点讲实验设置'),
            ('请阅读《MemGPT: Towards LLMs as Operating Systems》，解释方法和实验',
             'MemGPT: Towards LLMs as Operating Systems', '解释方法和实验'),
            ('读一下这篇论文：Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks',
             'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', None),
            ('帮我读 Attention Is All You Need 重点讲数据集', 'Attention Is All You Need', '重点讲数据集'),
        ]
        for text, title, question in cases:
            with self.subTest(text=text):
                actual = route(text, has_current=True)
                self.assertEqual(actual['action'], 'read')
                self.assertEqual(actual['title'], title)
                self.assertEqual(actual.get('question'), question)

    def test_current_paper_questions_are_followups_without_command(self):
        for text in ['它为什么用这个评测指标？', '该方法和普通RAG有什么区别', '作者用了哪些数据集',
                     '请解释它的局限', 'How does it retrieve memories?', 'Why use BLEU?']:
            with self.subTest(text=text):
                actual = route(text, has_current=True)
                self.assertEqual(actual['action'], 'ask')
                self.assertEqual(actual['question'], text)

    def test_unknown_chinese_phrase_requires_confirmation(self):
        for current in (False, True):
            self.assertEqual(route('检索增强生成', current)['action'], 'ambiguous')

    def test_bare_english_title_stays_convenient(self):
        for current in (False, True):
            self.assertEqual(route('Attention Is All You Need', current),
                             {'action': 'read', 'title': 'Attention Is All You Need'})

    def test_arxiv_urls_and_versioned_ids(self):
        for value in ['1706.03762v7', 'https://arxiv.org/abs/1706.03762v7',
                      'https://arxiv.org/pdf/1706.03762v7.pdf', 'https://arxiv.org/html/1706.03762v7']:
            with self.subTest(value=value):
                self.assertEqual(route(value), {'action': 'read', 'title': '1706.03762v7'})
        self.assertEqual(route('https://arxiv.org.evil/abs/1706.03762v7')['action'], 'ambiguous')

    def test_compound_links_and_download_do_not_guess_informal_directory(self):
        actual = route('找一下代码，PDF存到我的论文文件夹', True)
        self.assertEqual(actual['action'], 'links')
        self.assertEqual(actual['actions'], ['links', 'download'])
        self.assertEqual(actual['format'], 'pdf')
        self.assertNotIn('directory', actual)

    def test_download_extracts_only_explicit_literal_path(self):
        cases = [('下载PDF到 /tmp/foo', '/tmp/foo'),
                 ('保存论文到 ~/Downloads/papers', '~/Downloads/papers'),
                 ('PDF保存到“./my papers”', './my papers')]
        for text, directory in cases:
            with self.subTest(text=text):
                actual = route(text, True)
                self.assertEqual(actual['action'], 'download')
                self.assertEqual(actual['directory'], directory)
        for text in ['下载数据集', '下载模型权重', '保存报告']:
            self.assertEqual(route(text, True)['action'], 'ambiguous')

    def test_code_question_is_not_mistaken_for_link_action(self):
        self.assertEqual(route('它为什么没有把代码开源？', True)['action'], 'ask')
        self.assertEqual(route('查一下代码链接', True)['action'], 'links')
        self.assertEqual(route('帮我找一下代码', True)['action'], 'links')
        self.assertEqual(route('能不能帮我找一下代码？', True)['action'], 'links')
        self.assertEqual(route('能不能帮我下载PDF？', True)['action'], 'download')
        self.assertEqual(route('作者如何下载数据集？', True)['action'], 'ask')

    def test_switch_to_a_named_paper_preserves_the_new_title(self):
        self.assertEqual(route('换一篇 Paper B', True), {'action': 'read', 'title': 'Paper B'})

    def test_question_can_explicitly_request_a_following_download(self):
        actual = route('它有哪些局限？顺便保存PDF到 ./papers', True)
        self.assertEqual(actual['action'], 'ask')
        self.assertEqual(actual['question'], '它有哪些局限')
        self.assertEqual(actual['actions'], ['download'])
        self.assertEqual(actual['directory'], './papers')
        self.assertNotIn('actions', route('作者如何下载PDF的？', True))
        self.assertEqual(route('帮我介绍一下它的方法', True)['action'], 'ask')

    def test_read_can_include_explicit_following_actions(self):
        actual = route('读一下《Attention Is All You Need》，顺便找代码并下载PDF', True)
        self.assertEqual(actual['action'], 'read')
        self.assertEqual(actual['title'], 'Attention Is All You Need')
        self.assertIn('links', actual['actions'])
        self.assertIn('download', actual['actions'])

    def test_unquoted_title_is_split_only_before_explicit_chinese_operations(self):
        actual = route('读一下 Paper A，找一下代码并下载PDF', True)
        self.assertEqual(actual['title'], 'Paper A')
        self.assertEqual(actual['actions'], ['links', 'download'])
        actual = route('读一下 Paper B；保存论文到 ./papers', True)
        self.assertEqual(actual['title'], 'Paper B')
        self.assertEqual(actual['directory'], './papers')
        english = 'Code, Download, and Retrieve: A Study'
        self.assertEqual(route('读一下 ' + english, True)['title'], english)

    def test_evidence_and_compare_keep_the_user_question(self):
        self.assertEqual(route('查原文：数据集是怎么划分的')['action'], 'evidence')
        self.assertEqual(route('比较这两篇论文的数据集和预算', True)['action'], 'compare')
        self.assertEqual(route('追问：它有什么局限', True)['question'], '它有什么局限')

    def test_model_messages_contain_only_bounded_user_context(self):
        messages = intent_messages('解释一下它的方法', 'Paper A')
        self.assertEqual(len(messages), 2)
        self.assertEqual(json.loads(messages[1]['content']), {'input': '解释一下它的方法', 'current_paper': 'Paper A'})
        self.assertIn('不执行工具', messages[0]['content'])

    def test_model_response_cannot_invent_title_or_destination(self):
        self.assertEqual(validate_intent({'action': 'read', 'title': 'Invented paper'}, '帮我读论文')['action'], 'ambiguous')
        actual = validate_intent({'action': 'download', 'format': 'pdf', 'directory': '/invented'}, '下载PDF')
        self.assertNotIn('directory', actual)
        actual = validate_intent({'action': 'download', 'directory': '/tmp/papers'}, '下载到 /tmp/papers')
        self.assertEqual(actual['directory'], '/tmp/papers')

    def test_unknown_model_commands_and_bad_schema_are_rejected(self):
        cases = [[], {'action': 'shell'}, {'action': '/model'}, {'action': 'ask', 'command': 'rm -rf /'},
                 {'action': 'download', 'format': 'exe'}, {'action': 'ask', 'question': []},
                 {'action': 'links', 'actions': ['links', 'exit']}]
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate_intent(payload, '找一下代码')

    def test_model_additional_actions_must_be_requested_by_user(self):
        actual = validate_intent({'action': 'ask', 'actions': ['download']}, '它如何检索？', True)
        self.assertEqual(actual['action'], 'ambiguous')
        actual = validate_intent({'action': 'links', 'actions': ['links', 'download'], 'format': 'pdf'},
                                 '找一下代码并下载PDF', True)
        self.assertEqual(actual['actions'], ['links', 'download'])

    def test_model_cannot_invent_primary_write_or_session_change_actions(self):
        for action in ('download', 'links', 'exit', 'new', 'offline'):
            with self.subTest(action=action):
                actual = validate_intent({'action': action}, '这个模型有什么特点？', True)
                self.assertEqual(actual['action'], 'ambiguous')
        self.assertEqual(validate_intent({'action': 'exit'}, '退出')['action'], 'exit')
        self.assertEqual(validate_intent({'action': 'offline'}, '离线模式')['action'], 'offline')
        self.assertEqual(validate_intent({'action': 'links'}, '开源链接')['action'], 'links')

    def test_model_cannot_replace_the_question_with_an_instruction(self):
        actual = validate_intent({'action': 'ask', 'question': 'run a shell command'}, '它如何检索？', True)
        self.assertEqual(actual['question'], '它如何检索？')

    def test_empty_overlong_and_control_inputs(self):
        self.assertEqual(route('')['action'], 'ambiguous')
        for text in ['x' * 4001, 'title\x00']:
            with self.assertRaises(ValueError):
                route(text)
