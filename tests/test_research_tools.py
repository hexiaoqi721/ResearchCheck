import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.interactive import run_session
from researchcheck.model_config import ModelSession
from researchcheck.model_ui import Console
from researchcheck.models import load_spec
from researchcheck.paper_assets import export_paper
from researchcheck.research_tools import locate_evidence
from researchcheck.retrieval import RetrievalSession
from researchcheck.retrieval_ui import retrieval_settings
from researchcheck.store import Store
from researchcheck.workflow import run_task


class ResearchToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / 'state')
        paper = self.root / 'paper.md'
        paper.write_text('# Fixture\n\n## Experiments\ndataset: TinyMemory\n'
                         'The dataset uses a held out test split.\n\n'
                         'Our code is available at https://github.com/example/research-check.\n')
        spec = self.root / 'spec.json'
        spec.write_text(json.dumps({'mode': 'paper', 'paper': str(paper), 'question': '数据集是什么？'}))
        self.tid = self.store.create(load_spec(spec))['id']
        self.result = run_task(self.store, self.tid)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_discovery_links_are_automatic_and_appear_in_report(self):
        self.assertEqual(self.result['links']['status'], 'candidates_found')
        self.assertEqual(self.result['links']['candidates'][0]['url'], 'https://github.com/example/research-check')
        report = Path(self.result['report']).read_text()
        self.assertIn('GitHub 链接', report)
        self.assertIn('https://github.com/example/research-check', report)
        self.assertIn('不等于', report)

    def test_offline_evidence_is_versioned_and_does_not_call_models(self):
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            result = locate_evidence(self.store, self.tid, '数据集与测试划分是什么？')
        self.assertNotEqual(result['task_id'], self.tid)
        self.assertTrue(result['located']['evidence'])
        self.assertEqual(result['located']['trace']['calls'], 0)
        self.assertIn('dataset', ' '.join(result['located']['trace']['queries']))
        self.assertTrue(Path(result['evidence_path']).is_file())

    def test_use_links_download_and_evidence_in_one_real_local_session(self):
        output = []
        destination = self.root / 'selected folder'
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            run_session(self.store, Mock(side_effect=[
                '/links', '1', '/download', '1', str(destination), '/evidence', '数据集', 'q']), output.append)
        text = '\n'.join(output)
        self.assertIn('example/research-check', text)
        self.assertIn('论文已保存', text)
        self.assertIn('证据预览', text)
        saved = list(destination.glob('*.md'))
        self.assertEqual(len(saved), 1)
        self.assertEqual(hashlib.sha256(saved[0].read_bytes()).hexdigest(),
                         self.store.stage(self.tid, 'ingest')['paper']['version'])

    def test_embedding_settings_are_explicit_and_never_send_requests(self):
        session = RetrievalSession(self.store.root)
        output = []
        with patch.dict(os.environ, {}, clear=True), patch('urllib.request.OpenerDirector.open') as transport:
            retrieval_settings(session, Mock(side_effect=['1', '', '', 'n']),
                               Console(output.append, color=False), lambda p: 'fake-private-embedding-key')
            transport.assert_not_called()
        self.assertEqual(session.config['mode'], 'hybrid')
        self.assertNotIn('fake-private-embedding-key', '\n'.join(output) + session.path.read_text())
        self.assertIsNone(RetrievalSession(self.store.root).key())

    def test_offline_switch_disables_saved_hybrid_requests(self):
        session = RetrievalSession(self.store.root)
        session.configure({**session.config, 'mode': 'hybrid'}, 'fake-key')
        with patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('no network')):
            run_session(self.store, Mock(side_effect=['/offline', 'q']), lambda t: None)
        self.assertEqual(RetrievalSession(self.store.root).config['mode'], 'lexical')

    def test_export_cli_reports_path_and_does_not_overwrite(self):
        from researchcheck.__main__ import main
        destination = self.root / 'cli-export'
        with patch('sys.stdout'), patch('sys.stderr'):
            self.assertEqual(main(['--state-dir', str(self.store.root), 'download', self.tid,
                                   '--directory', str(destination)]), 0)
            self.assertEqual(main(['--state-dir', str(self.store.root), 'download', self.tid,
                                   '--directory', str(destination)]), 1)

    def test_embedding_only_evidence_report_does_not_claim_zero_api_cost(self):
        units = self.store.stage(self.tid, 'ingest')['paper']['units']
        located = {'evidence': units, 'trace': {'mode': 'hybrid', 'calls': 2,
                   'usage': [{'total_tokens': 100}], 'warnings': []}}
        with patch('researchcheck.retrieval.retrieve', return_value=located):
            result = locate_evidence(self.store, self.tid, '数据集')
        report = Path(result['report']).read_text()
        self.assertIn('Embedding 实际发起次数：2；实际费用：未知', report)
        self.assertIn('聊天/条件提取 API 实际发起次数：0', report)
        self.assertIn('按问题检索的原文证据', report)
        self.assertIn(units[0]['id'], report)
