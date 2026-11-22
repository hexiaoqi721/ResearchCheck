"""Persistent terminal session; each paper is an independent persisted task."""
import codecs
import os
import sys
import unicodedata

from .discovery import read_title
from .assets_ui import show_links

DEFAULT_QUESTION = "提取论文的方法和实验条件，保留来源位置"
EXIT_WORDS = {"q", "/q", "quit", "exit", "退出", "结束", "\x1b"}


class ExitSession(Exception):
    pass


def terminal_input(prompt):
    """Standard-library POSIX editor with immediate Esc and terminal restoration.

    Redirected input and other platforms use normal input(); q/EOF still work.
    """
    if os.name != "posix" or not sys.stdin.isatty() or not sys.stdout.isatty():
        return input(prompt)
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    chars, cursor = [], 0
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def redraw():
        tail = "".join(chars[cursor:])
        width = sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in tail)
        sys.stdout.write("\r\x1b[2K" + prompt + "".join(chars))
        if width:
            sys.stdout.write("\x1b[%dD" % width)
        sys.stdout.flush()

    try:
        tty.setcbreak(fd)
        sys.stdout.write(prompt)
        sys.stdout.flush()
        while True:
            raw = os.read(fd, 1)
            if not raw:
                raise EOFError
            if raw in (b"\r", b"\n"):
                sys.stdout.write("\n")
                return "".join(chars)
            if raw == b"\x03":
                raise KeyboardInterrupt
            if raw == b"\x04":
                raise EOFError
            if raw == b"\x1b":
                # Distinguish a lone Esc from navigation key escape sequences.
                if not select.select([fd], [], [], 0.08)[0]:
                    raise ExitSession
                seq = os.read(fd, 1)
                if seq not in (b"[", b"O"):
                    raise ExitSession
                for _ in range(12):
                    if not select.select([fd], [], [], 0.08)[0]:
                        break
                    seq += os.read(fd, 1)
                    if seq[-1:] in b"ABCDEFGHIJKLMNOPQRSTUVWXYZ~":
                        break
                if seq in (b"[D", b"OD"):
                    cursor = max(0, cursor - 1)
                elif seq in (b"[C", b"OC"):
                    cursor = min(len(chars), cursor + 1)
                elif seq in (b"[H", b"OH", b"[1~"):
                    cursor = 0
                elif seq in (b"[F", b"OF", b"[4~"):
                    cursor = len(chars)
                elif seq == b"[3~" and cursor < len(chars):
                    del chars[cursor]
            elif raw in (b"\x7f", b"\x08"):
                if cursor:
                    cursor -= 1
                    del chars[cursor]
            elif raw == b"\x15":
                chars, cursor = [], 0
            elif raw == b"\x01":
                cursor = 0
            elif raw == b"\x05":
                cursor = len(chars)
            else:
                text = decoder.decode(raw)
                for char in text:
                    if char.isprintable():
                        chars.insert(cursor, char)
                        cursor += 1
            redraw()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def ask(prompt, input_fn):
    answer = input_fn(prompt).strip()
    if answer.casefold() in EXIT_WORDS:
        raise ExitSession
    return answer


def show_result(result, store, output, console=None):
    if result["status"] == "candidates":
        output("本次未选择论文。" if result.get("candidates") else
               "没有找到匹配论文，请尝试更完整的英文标题或 arXiv ID。")
        return
    source = result.get("source", {})

    def report_location(name, label, original):
        exported = result.get('report_export')
        if exported is None:
            output(label + '：' + original)
            return
        path = exported.get('files', {}).get(name)
        if name in exported.get('written', []) and path:
            output(label + '：' + path)
        elif path:
            output('已有' + label + '（本次未更新）：' + path)
        else:
            output(label + '：本次未导出；任务记录已保留。')

    output(("\n已获取论文，问答仍需处理：" if result.get('model_error') else "\n完成：") + source.get("title", "论文任务"))
    if source.get('fulltext_url'):
        output("原文：" + source['fulltext_url'])
    audit = store.stage(result["task_id"], "audit") or {}
    found = [c for c in audit.get("checks", []) if c.get("paper_values")]
    if found:
        output("已提取的显式条件：")
        for check in found:
            output("  %s：%s" % (check["key"], "、".join(check["paper_values"])))
    elif result.get('answer'):
        output('结构化条件表未匹配到明确参数；下方仍会展示模型基于选中原文的解读。')
    else:
        output("已获取并索引全文；离线规则未提取到明确条件，不能据此推断论文缺少这些信息。")
    if result.get('answer'):
        answer = result['answer']
        if answer.get('retrieval'):
            rt = answer.get('current_retrieval', answer['retrieval'])
            mode = {'lexical': '关键词检索', 'hybrid': '关键词＋向量混合检索',
                    'cached_evidence': '复用已保存的原文证据（本次未重新检索）',
                    'lexical_fallback': '关键词检索（向量检索未完成，已降级）'}.get(rt.get('mode'), '检索策略未知')
            output('原文查找：%s · 向量服务调用 %s 次 · 复用向量缓存 %s 项' % (
                mode, rt.get('calls', 0), rt.get('cache_hits', 0)))
            output('以上为检索运行统计，不是回答质量评分。')
            for warning in rt.get('warnings', []):
                output('检索提示：' + warning)
        paragraphs = []
        for c in answer['claims']:
            paragraphs.extend([c['text'], '  引用 ' + c['evidence_id'] + '：' + c['quote'][:350], ''])
        if not paragraphs:
            paragraphs = ['没有通过引用校验的回答；保留未知。']
        paragraphs.extend(answer['limitations'])
        paragraphs.append('引用原文已校验；模型解释的语义支持仍需核验，仅依据预算内选中片段。')
        if console:
            console.panel('论文回答  /  ' + (answer['call'].get('returned_model') or answer['call']['model']), paragraphs, '32')
        else:
            output('\n'.join(paragraphs))
        report_location('answer.md', '问答解读（answer.md）', answer['report'])
        call = answer['call']
        if answer.get('answer_cache_hit'):
            output('本次复用已有回答，未调用回答模型；下方用量和费用是原回答的历史记录。')
        usage = call['usage']
        tokens = '输入 %s · 输出 %s Token' % (usage['prompt_tokens'], usage['completion_tokens']) if usage else 'Token用量未知'
        if call['estimated_cost'] is not None:
            cost = '%.6f %s（按配置单价估算）' % (call['estimated_cost'], call['currency'])
        elif usage:
            cost = '费用未估算（未配置单价）'
        else:
            cost = '费用未估算（服务未返回有效Token用量）'
        usage_label = '原回答模型用量' if answer.get('answer_cache_hit') else '模型用量'
        output('%s：%s · %s；实际账单需在服务商控制台查看。' % (usage_label, tokens, cost))
    elif result.get('model_error'):
        output('模型问答失败：' + result['model_error'])
        output('全文与规则报告已保留；可以说“设置模型”或“测试连接”。')
    else:
        output("当前为离线证据提取；要获得模型解释，可以说“设置模型”。")
    report_location('report.md', '完整核验报告（report.md）', result['report'])
    if result.get('answer'):
        output('文件说明：answer.md 是本次问题的模型解读；report.md 还包含资料版本、条件对照、证据与运行记录。')
    output("任务 ID：" + result["task_id"])
    if isinstance(result.get('links'), dict) and console:
        show_links(result['links'], console)
    output('可以继续提问，或说“查看依据 / 找代码 / 保存论文”。')


def run_session(store, input_fn=None, output=print, secret_fn=None):
    """Start the Chinese-first controller; retain this public entry point."""
    from .console_session import run_console
    return run_console(store, input_fn=input_fn, output=output, secret_fn=secret_fn)
