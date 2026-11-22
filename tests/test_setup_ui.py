import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.model_config import ModelSession, PRESETS, validate_profile
from researchcheck.model_ui import Console
from researchcheck.setup_ui import preferences_settings, quick_model_settings


def profile(name='deepseek', **kwargs):
    return validate_profile({'provider': name, 'model': PRESETS[name]['model'],
                             'base_url': PRESETS[name]['base_url'], **kwargs})


class QuickSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.session = ModelSession(self.root)
        self.output = []
        self.console = Console(self.output.append, color=False)

    def tearDown(self):
        self.temp.cleanup()

    def run_wizard(self, answers, secret='private-test-key'):
        reader = Mock(side_effect=answers)
        secret_reader = Mock(return_value=secret)
        with patch.dict(os.environ, {}, clear=True), patch('urllib.request.OpenerDirector.open') as transport:
            quick_model_settings(self.session, reader, self.console, secret_reader)
            transport.assert_not_called()
        return reader, secret_reader

    def test_common_provider_needs_no_endpoint_or_model_questions(self):
        reader, secret_reader = self.run_wizard(['2', 'n'])
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(secret_reader.call_count, 1)
        self.assertEqual(self.session.profile['model'], PRESETS['deepseek']['model'])
        self.assertEqual(self.session.profile['base_url'], PRESETS['deepseek']['base_url'])
        prompts = ' '.join(call.args[0] for call in reader.call_args_list)
        self.assertNotIn('模型名称', prompts)
        self.assertNotIn('服务地址', prompts)
        self.assertNotIn('private-test-key', self.session.path.read_text() + '\n'.join(self.output))

    def test_official_provider_reads_own_environment_key(self):
        secret = Mock(side_effect=AssertionError('do not ask for key'))
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'qwen-env-key'}, clear=True):
            quick_model_settings(self.session, Mock(side_effect=['1', 'n']), self.console, secret)
        self.assertEqual(self.session.keys['qwen'], 'qwen-env-key')
        self.assertNotIn('qwen-env-key', self.session.path.read_text() + '\n'.join(self.output))

    def test_same_endpoint_reuses_memory_key(self):
        self.session.activate(profile(), 'current-private')
        secret = Mock(side_effect=AssertionError('unnecessary key prompt'))
        with patch.dict(os.environ, {}, clear=True):
            quick_model_settings(self.session, Mock(side_effect=['2', 'n']), self.console, secret)
        self.assertEqual(self.session.keys['deepseek'], 'current-private')

    def test_cancel_does_not_change_existing_profile_or_key(self):
        self.session.activate(profile(), 'old-private')
        original = self.session.path.read_text()
        self.run_wizard(['1'], secret='')
        self.assertEqual(self.session.active, 'deepseek')
        self.assertEqual(self.session.path.read_text(), original)
        self.assertEqual(self.session.keys, {'deepseek': 'old-private'})

    def test_changing_service_does_not_reuse_another_services_key(self):
        self.session.activate(profile('deepseek'), 'deepseek-private')
        _, secret = self.run_wizard(['3', 'n'], secret='kimi-private')
        secret.assert_called_once()
        self.assertEqual(self.session.keys['kimi'], 'kimi-private')

    def test_advanced_endpoint_change_requires_key_confirmation(self):
        self.session.activate(profile(), 'old-private')
        # All optional budget values preserve existing defaults.
        answers = ['2', 'y', '', 'https://new.example/v1', '', '', '', '', '', '', 'n']
        reader, secret = self.run_wizard(answers, secret='new-private')
        secret.assert_called_once()
        self.assertEqual(self.session.keys['deepseek'], 'new-private')
        self.assertEqual(self.session.profile['base_url'], 'https://new.example/v1')
        self.assertTrue(any('允许将刚才的密钥' in c.args[0] for c in reader.call_args_list))

    def test_cancel_after_endpoint_change_preserves_original(self):
        self.session.activate(profile(), 'old-private')
        original = self.session.path.read_text()
        self.run_wizard(['2', 'y', '', 'https://new.example/v1', '', '', '', '', '', '', 'n'], secret='')
        self.assertEqual(self.session.path.read_text(), original)
        self.assertEqual(self.session.keys['deepseek'], 'old-private')

    def test_custom_environment_key_requires_explicit_endpoint_choice(self):
        secret = Mock(side_effect=AssertionError('accepted env key'))
        with patch.dict(os.environ, {'RESEARCHCHECK_API_KEY': 'custom-private'}, clear=True):
            quick_model_settings(self.session, Mock(side_effect=[
                '4', 'custom-model', 'https://custom.example/v1', 'y', 'n']), self.console, secret)
        self.assertEqual(self.session.profile['model'], 'custom-model')
        self.assertEqual(self.session.keys['custom'], 'custom-private')

    def test_offline_selection_keeps_profiles_and_budget_ledger(self):
        self.session.activate(profile(), 'private')
        self.session.calls = 3
        self.run_wizard(['0'])
        self.assertEqual(self.session.active, 'offline')
        self.assertEqual(self.session.calls, 3)
        self.assertIn('deepseek', self.session.profiles)

    def test_invalid_advanced_values_do_not_activate_or_save(self):
        with self.assertRaises(ValueError):
            self.run_wizard(['2', 'y', '', '', '0'])
        self.assertEqual(self.session.active, 'offline')
        self.assertFalse(self.session.path.exists())

    def test_save_failure_rolls_back_live_model_choice(self):
        self.session.activate(profile(), 'old-private')
        with patch.object(self.session, 'save', side_effect=OSError('injected failure')):
            with self.assertRaises(OSError):
                self.run_wizard(['3', 'n'], secret='kimi-private')
        self.assertEqual(self.session.active, 'deepseek')
        self.assertNotIn('kimi', self.session.profiles)
        self.assertNotIn('kimi', self.session.keys)


class PreferenceSetupTests(unittest.TestCase):
    def setUp(self):
        self.memory = Mock(preferences={'download_dir': None, 'report_dir': None,
                                       'language': 'zh', 'reading_depth': 'standard'})
        self.console = Console(lambda text: None, color=False)

    def test_preferences_delegate_single_choice_without_mkdir(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'not created'
            preferences_settings(self.memory, Mock(side_effect=['1', str(target)]), self.console)
            self.memory.set_preferences.assert_called_once_with(download_dir=str(target))
            self.assertFalse(target.exists())

    def test_language_depth_and_clear_directory(self):
        cases = [(['2', '2'], {'language': 'en'}), (['3', '3'], {'reading_depth': 'deep'}),
                 (['1', '-'], {'download_dir': None}), (['2', '中文'], {'language': 'zh'}),
                 (['3', '深入'], {'reading_depth': 'deep'})]
        for inputs, expected in cases:
            self.memory.set_preferences.reset_mock()
            preferences_settings(self.memory, Mock(side_effect=inputs), self.console)
            self.memory.set_preferences.assert_called_once_with(**expected)

    def test_report_directory_menu_sets_and_resets_without_creating_target(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'not created reports'
            preferences_settings(self.memory, Mock(side_effect=['4', str(target)]), self.console)
            self.memory.set_preferences.assert_called_once_with(report_dir=str(target))
            self.assertFalse(target.exists())
        self.memory.set_preferences.reset_mock()
        preferences_settings(self.memory, Mock(side_effect=['4', '-']), self.console)
        self.memory.set_preferences.assert_called_once_with(report_dir=None)

    def test_report_directory_empty_input_leaves_current_value(self):
        self.memory.preferences['report_dir'] = '/existing/reports'
        preferences_settings(self.memory, Mock(side_effect=['4', '']), self.console)
        self.memory.set_preferences.assert_not_called()

    def test_cancel_and_invalid_choice_preserve_preferences(self):
        preferences_settings(self.memory, Mock(side_effect=['']), self.console)
        self.memory.set_preferences.assert_not_called()
        with self.assertRaises(ValueError):
            preferences_settings(self.memory, Mock(side_effect=['2', '3']), self.console)
        self.memory.set_preferences.assert_not_called()
