"""Small terminal panels and model settings, without extra dependencies."""
import getpass
import os
import re
import shutil
import sys
import unicodedata
import warnings

from .model_config import PRESETS


def safe_text(text):
    # Source documents/model output cannot inject terminal control sequences.
    text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', str(text))
    return ''.join(c for c in text if c in '\n\t' or (unicodedata.category(c)[0] != 'C'))


def cols(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)


class Console:
    def __init__(self, output=print, color=None):
        self.output = output
        self.color = (sys.stdout.isatty() and 'NO_COLOR' not in os.environ) if color is None else color

    def say(self, text):
        self.output(safe_text(text))

    def panel(self, title, lines, tone='36'):
        width = max(30, min(86, shutil.get_terminal_size((86, 24)).columns - 2))
        def emit(line):
            self.output(('\x1b[%sm' % tone + line + '\x1b[0m') if self.color else line)
        emit('╭' + '─' * (width - 2) + '╮')
        for line in [title, ''] + list(lines):
            for part in safe_text(line).split('\n'):
                segment = ''
                for char in part.expandtabs(4):
                    if cols(segment + char) > width - 6:
                        emit('│  ' + segment + ' ' * (width - 6 - cols(segment)) + '  │')
                        segment = ''
                    segment += char
                emit('│  ' + segment + ' ' * (width - 6 - cols(segment)) + '  │')
        emit('╰' + '─' * (width - 2) + '╯')


def hidden_key(prompt):
    # Never let getpass fall back to echoed stdin if no terminal is available.
    with warnings.catch_warnings():
        warnings.simplefilter('error', getpass.GetPassWarning)
        try:
            return getpass.getpass(prompt).strip()
        except getpass.GetPassWarning:
            raise ValueError('当前终端不支持隐藏输入，请用对应环境变量设置密钥') from None


def status(session, console):
    p = session.profile
    if p is None:
        console.panel('ResearchCheck  /  模型状态', ['● 离线模式 · 不调用模型 API',
                      '/model 接入模型   /test 测试连接   /help 查看命令'])
        return
    price = '未配置价格，费用未知' if p['input_price'] is None else '%s / 百万Token：输入 %g · 输出 %g' % (
        p['currency'], p['input_price'], p['output_price'])
    totals = sum(c['usage']['prompt_tokens'] + c['usage']['completion_tokens'] for c in session.usage if c['usage'])
    console.panel('ResearchCheck  /  模型状态', [
        '● ' + PRESETS[p['provider']]['label'] + '  /  ' + p['model'],
        '密钥：' + ('已配置（隐藏）' if session.key() else '未配置 · 输入 /model'),
        '地址：' + p['base_url'],
        '本会话调用 %d / %d（含测试及失败） · 已返回Token %d' % (session.calls, p['max_calls'], totals),
        '每次最多输出 %d Token · %s' % (p['max_output_tokens'], price),
        '会话金额预留上限：' + (str(p['max_cost']) + ' ' + p['currency'] if p['max_cost'] is not None else '未设置'),
        '实际账单：未知；填写价格时只作估算。切换模型不重置会话调用。'])


def settings(session, ask, console, secret_fn=None):
    """Compatibility entry point; all callers use the same protected wizard."""
    from .setup_ui import quick_model_settings
    return quick_model_settings(session, ask, console, secret_fn)
