"""Chinese-first session controller over the existing LangGraph research tools."""
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from .assets_ui import download_menu, show_links
from .intents import route, intent_messages, validate_intent
from .model_config import ModelSession
from .model_ui import Console, status
from .retrieval import RetrievalSession
from .retrieval_ui import retrieval_settings, retrieval_status, show_evidence
from .session_memory import SessionMemory
from .setup_ui import quick_model_settings, preferences_settings
from .report_ui import KeepReports, export_result, prepare_generation, show_files
from .subscription_ui import SubscriptionUI, route_subscription, ACTIONS as SUBSCRIPTION_ACTIONS

COMMANDS = {'/model': 'model', '/settings': 'settings', '/status': 'status', '/test': 'test',
            '/offline': 'offline', '/retrieval': 'retrieval', '/library': 'library', '/use': 'use',
            '/ask': 'ask', '/compare': 'compare', '/links': 'links', '/repo-check': 'repo_check',
            '/download': 'download', '/evidence': 'evidence', '/graph': 'graph', '/resume': 'resume',
            '/new': 'new', '/help': 'help', '/preferences': 'preferences',
            '/reports': 'reports', '/report-dir': 'report_directory'}
CHINESE_ACTIONS = {'阅读偏好': 'preferences', '常用偏好': 'preferences', '回答语言': 'preferences',
                   '阅读深度': 'preferences', '下载目录': 'preferences', '测试连接': 'test',
                   '查看代码': 'links', '继续': 'continue', '继续阅读': 'continue',
                   '继续上次阅读': 'continue', '继续上次': 'continue',
                   '常用设置': 'preferences', '查看报告': 'reports', '报告': 'reports',
                   '整理已有报告': 'reports', '导出报告': 'export_reports',
                   '报告目录': 'report_directory', '设置报告目录': 'report_directory',
                   '修改报告目录': 'report_directory'}


class CancelAction(Exception):
    pass


def run_console(store, input_fn=None, output=print, secret_fn=None):
    from . import interactive as terminal
    from .workspace import library, validate_snapshot, followup, compare
    input_fn = input_fn or terminal.terminal_input
    console = Console(output)
    say = console.say
    memory = SessionMemory(store.root)
    session = ModelSession(store.root)
    session.retrieval = RetrievalSession(store.root)
    current, label, shortcuts = None, '', False
    page, page_rows = 'home', []

    def reject_accidental_key(value):
        if re.search(r'sk-[A-Za-z0-9_-]{12,}', value):
            say('请在“设置模型”的隐藏输入处填写密钥，不要在研究问题中输入。')
            return True
        return False

    def ask(prompt):
        value = terminal.ask(prompt, input_fn)
        if reject_accidental_key(value):
            raise CancelAction
        if value in ('取消', '返回', '/back'):
            raise CancelAction
        return value

    subscription_ui = SubscriptionUI(store, ask, console, session=session)

    def choose_paper():
        rows = library(store)
        console.panel('我的文献', ['%d  %s [%s]' % (i, r['title'], r['version'])
                                  for i, r in enumerate(rows, 1)] or ['还没有论文。可以直接说“帮我读《论文标题》”。'])
        if not rows:
            return None
        value = ask('选择编号（回车返回） > ')
        if not value:
            return None
        if not value.isdecimal() or not 1 <= int(value) <= len(rows):
            raise ValueError('请输入列表中的论文编号')
        return rows[int(value) - 1]

    def remember(task_id, question='', title=''):
        nonlocal current, label, shortcuts, page
        current, label, shortcuts = task_id, title or label, True
        page = 'reading'
        # Real tasks are persisted; test transports may return placeholder IDs.
        if re.fullmatch(r'[0-9a-f]{12}', task_id):
            task = store.get(task_id)
            label = title or task['spec'].get('source', {}).get('title', Path(task['spec']['paper']).name)
            try:
                memory.set_current(task_id, question or task['spec'].get('question', ''))
            except (ValueError, OSError) as error:
                say('本次资料已保留，但工作现场未能保存：' + str(error))

    def require_paper():
        if current is None:
            row = choose_paper()
            if row is None:
                raise CancelAction
            validate_snapshot(store, row['task_id'])
            remember(row['task_id'], title=row['title'])
        validate_snapshot(store, current)
        return current

    def context():
        if current:
            console.panel('当前阅读', [label, '直接提问即可继续；说“换一篇”开始新阅读。'])
        else:
            say('请输入论文标题，或说“帮我读《论文标题》，重点讲……”')

    def next_actions():
        nonlocal shortcuts
        shortcuts = current is not None
        if current and page == 'reading':
            say('当前位置：阅读 · ' + label)
            console.panel('接下来你可以', ['1  继续追问    2  查看依据    3  查看代码',
                                           '4  保存论文    5  比较论文    6  换一篇',
                                           '检查代码能不能跑：先分析仓库，再选择受限试跑。',
                                           '也可以直接用中文说出需求；输入“帮助”查看全部操作。'])

    def select_candidate(candidates):
        console.panel('找到这些论文', ['%d  %s [%s]' % (i, c['title'], c['id'])
                                        for i, c in enumerate(candidates, 1)])
        while True:
            value = ask('论文编号（回车跳过） > ')
            if not value:
                return None
            if value.isdecimal() and 1 <= int(value) <= len(candidates):
                return candidates[int(value) - 1]
            say('请输入列表内的编号，或回车跳过。')

    def report_root():
        return memory.preferences.get('report_dir')

    def previous_read(title, paper_id=None):
        # Existing terminal adapters may not provide a library; real Store lists
        # are bounded by the user's own task history, not remote input.
        rows = store.list()
        if not isinstance(rows, list):
            return None
        normalize = lambda value: ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
        for row in rows:
            task = store.get(row['id'])
            spec = task['spec']
            name = spec.get('source', {}).get('title', Path(spec.get('paper') or '论文').stem)
            if (normalize(name) == normalize(title) and spec.get('mode') in ('paper', 'audit', 'full')
                    and (paper_id is None or spec.get('source', {}).get('id') == paper_id)
                    and (store.task_dir(row['id']) / 'report.md').is_file()):
                return row['id']
        return None

    def prepare(title, previous=None, bootstrap=True):
        return prepare_generation(store, title, ask, console, report_root(), previous, bootstrap)

    def show_result(result, question, approval=None):
        if result.get('task_id'):
            remember(result['task_id'], question, result.get('source', {}).get('title', ''))
            if re.fullmatch(r'[0-9a-f]{12}', result['task_id']):
                try:
                    result = {**result, 'report_export': export_result(
                        store, result['task_id'], ask, console, report_root(), approval)}
                except KeepReports:
                    say('已有展示报告未更新；本次运行已保存在任务记录中。')
                except (ValueError, OSError) as error:
                    say('本次运行已保存，但报告目录整理未完成：' + str(error))
        terminal.show_result(result, store, say, console)

    def resolve(text):
        from .code_ui import route_code
        code_intent = route_code(text)
        if code_intent is not None:
            return code_intent
        if text in ('首页', '主页', '/home'):
            return {'action': 'home'}
        if text in ('工作现场', '当前工作现场'):
            return {'action': 'workspace'}
        if text == '设为日常工作现场':
            return {'action': 'pin_workspace'}
        if text.isdecimal():
            if page == 'home' and text in ('1', '2', '3', '4', '5'):
                return {'action': {'1': 'continue', '2': 'inbox', '3': 'read', '4': 'subscriptions', '5': 'settings'}[text]}
            if page == 'inbox':
                return {'action': 'select_inbox', 'index': int(text)}
            if page != 'reading' or text not in ('1', '2', '3', '4', '5', '6'):
                raise ValueError('请输入当前页面显示的编号；输入“首页”查看入口。')
        subscription_intent = route_subscription(text)
        if subscription_intent is not None:
            return subscription_intent
        if text.startswith('/'):
            action = COMMANDS.get(text)
            return {'action': action or 'unknown'}
        if text in CHINESE_ACTIONS:
            return {'action': CHINESE_ACTIONS[text]}
        if shortcuts and text in ('1', '2', '3', '4', '5', '6'):
            return {'action': {'1': 'ask', '2': 'evidence', '3': 'links', '4': 'download', '5': 'compare', '6': 'new'}[text]}
        intent = route(text, has_current=current is not None)
        if intent['action'] != 'ambiguous':
            return intent
        if session.profile is not None and session.key():
            from .llm import complete
            say('正在理解你的需求…（计入当前模型调用预算）')
            try:
                payload, _ = complete(session, intent_messages(text, label))
                intent = validate_intent(payload, text, current is not None)
            except (ValueError, OSError):
                say('自动理解未完成，请直接选择用途。')
        if intent['action'] != 'ambiguous':
            return intent
        console.panel('这句话想用于什么？', ['1  作为新论文标题',
                                           '2  针对当前/已有论文提问', '回车取消，不执行检索或下载。'])
        value = ask('选择 [1/2] > ')
        if value == '1':
            return {'action': 'read', 'title': text}
        if value == '2':
            return {'action': 'ask', 'question': text}
        raise CancelAction

    def read_request(title, question, paper_id=None):
        if len(title) > 500 or len(question) > 4000:
            raise ValueError('标题最多500字符，问题最多4000字符')
        approval = prepare(title, previous_read(title, paper_id))
        def before_read(candidate):
            nonlocal approval
            previous = previous_read(candidate['title'], candidate.get('id'))
            if previous:
                from .report_library import plan_reports
                directory = plan_reports(store, previous, report_root())['directory']
                if approval is None or approval['directory'] != directory:
                    approval = prepare(candidate['title'], previous)
            elif approval is None:
                approval = prepare(candidate['title'])
        say('正在查找论文并获取全文…')
        options = {'select_candidate': select_candidate, 'preferences': memory.preferences,
                   'before_read': before_read}
        if session.profile is not None:
            options.update(model_session=session, progress=say)
        result = terminal.read_title(paper_id or title, store, question, **options)
        show_result(result, question, approval)
        return result

    def read_inbox_item(item, question):
        paper = item['paper']
        return read_request(paper['title'], question or terminal.DEFAULT_QUESTION, paper['id'])

    def execute(intent):
        nonlocal current, label, shortcuts, page, page_rows
        action = intent['action']
        if action in ('code_check', 'code_env', 'code_history'):
            from .code_ui import check_menu, environment_menu, history_menu
            if action == 'code_env':
                return environment_menu(store, console)
            if action == 'code_history':
                return history_menu(store, ask, console)
            return check_menu(store, ask, console, source=intent.get('source'), paper_task_id=current)
        if action == 'home':
            show_home()
            return
        if action in ('workspace', 'pin_workspace'):
            if action == 'pin_workspace':
                from .workspace_location import save_workspace
                save_workspace(store.root)
                say('已设为日常工作现场，下次无参数启动继续使用这里。')
            console.panel('当前工作现场', [str(store.root), '显式 --state-dir 为临时现场，不自动改变日常设置。',
                          '输入“设为日常工作现场”保存当前位置；不搬迁或合并资料。'])
            return
        if action == 'select_inbox':
            index = intent['index']
            if not 1 <= index <= len(page_rows):
                raise ValueError('请输入当前收件箱列表中的编号')
            selected = page_rows[index - 1]
            console.panel('已选论文', [selected['paper']['title'], '回车：阅读全文   摘要：查看摘要   返回：回到收件箱',
                                      '也可以直接输入本次阅读问题。'])
            try:
                value = ask('阅读操作 > ')
            except CancelAction:
                subscription_ui.handle({'action': 'inbox'}, read_inbox_item)
                page_rows = list(subscription_ui._view or [])
                return
            if value in ('摘要', '查看摘要'):
                return subscription_ui.handle({'action': 'inbox_abstract', 'index': index}, read_inbox_item)
            result = subscription_ui.handle({'action': 'inbox_read', 'index': index,
                                              **({'question': value} if value else {})}, read_inbox_item)
            if result and result.get('task_id'):
                page = 'reading'
            return result
        if action not in ('read', 'ask') and len(intent.get('actions', [])) > 1:
            for extra in intent['actions']:
                execute({**intent, 'action': extra, 'actions': []})
            return
        if action in SUBSCRIPTION_ACTIONS:
            result = subscription_ui.handle(intent, read_inbox_item)
            if action in ('inbox', 'subscription_update', 'inbox_abstract'):
                page, page_rows = 'inbox', list(subscription_ui._view or [])
                say('当前位置：论文收件箱 · 输入编号选择，或输入“首页”。')
            elif action == 'inbox_read' and result and result.get('task_id'):
                page = 'reading'
            else:
                page = 'none'
            return result
        elif action == 'exit':
            raise terminal.ExitSession
        page = 'reading' if current else 'none'
        if action == 'new':
            memory.clear_current()
            current, label, shortcuts = None, '', False
            say('已开始新阅读，原文献与报告仍保留。')
            context()
        elif action == 'read':
            title = intent.get('title') or ask('新论文标题 > ')
            if not title:
                raise CancelAction
            question = intent.get('question') or ask('想了解什么？（回车：方法与实验条件） > ') or terminal.DEFAULT_QUESTION
            result = read_request(title, question)
            if result.get('task_id'):
                for extra in intent.get('actions', []):
                    if extra in ('links', 'download'):
                        execute({**intent, 'action': extra, 'actions': []})
        elif action == 'ask':
            paper = require_paper()
            question = intent.get('question') or ask('关于这篇论文，你想问什么？ > ')
            if not question:
                raise CancelAction
            spec = store.get(paper)['spec']
            title = spec.get('source', {}).get('title') or Path(spec['paper']).stem
            approval = prepare(title, paper, bootstrap=False)
            say('正在根据当前论文查找依据…')
            result = followup(store, paper, question, session, preferences=memory.preferences)
            show_result(result, question, approval)
            for extra in intent.get('actions', []):
                if extra in ('links', 'download'):
                    execute({**intent, 'action': extra, 'actions': []})
        elif action == 'evidence':
            from .research_tools import locate_evidence
            paper = require_paper()
            question = intent.get('question') or ask('要查证什么？ > ')
            if not question:
                raise CancelAction
            say('正在查找原文依据…')
            result = locate_evidence(store, paper, question, session.retrieval)
            remember(result['task_id'], question)
            show_evidence(result['located'], console)
            say('完整依据：' + result['evidence_path'])
        elif action in ('links', 'repo_check'):
            from .paper_assets import inspect_links, verify_repo
            paper = require_paper()
            links = inspect_links(store, paper)
            show_links(links, console)
            if action == 'repo_check' and links.get('candidates'):
                value = ask('联网检查哪个仓库编号？（回车返回） > ')
                if not value:
                    return
                if not value.isdecimal() or not 1 <= int(value) <= len(links['candidates']):
                    raise ValueError('请输入列表内的仓库编号')
                verified = verify_repo(links['candidates'][int(value)-1]['url'])
                store.event(paper, 'repo_metadata_check', verified)
                console.panel('仓库检查', ['%s：%s' % (k, v) for k, v in verified.items()])
            if action == 'links' and 'download' in intent.get('actions', []):
                execute({**intent, 'action': 'download', 'actions': []})
        elif action == 'download':
            download_menu(store, require_paper(), ask, console, memory,
                          directory=intent.get('directory'), format=intent.get('format'))
        elif action in ('library', 'use'):
            row = choose_paper()
            if row:
                validate_snapshot(store, row['task_id'])
                remember(row['task_id'], title=row['title'])
                context()
        elif action == 'continue':
            if current is None:
                say('暂无上次阅读；输入论文标题，或去“文献库”选择。')
                show_home()
            else:
                require_paper()
                context()
        elif action == 'compare':
            rows = library(store)
            console.panel('选择比较的论文', ['%d  %s [%s]' % (i, r['title'], r['version'])
                                           for i, r in enumerate(rows, 1)] or ['请先读入至少两篇论文。'])
            if len(rows) < 2:
                return
            values = ask('比较哪几篇？（2～4个编号，空格分隔） > ').split()
            if not values:
                raise CancelAction
            if not all(v.isdecimal() and 1 <= int(v) <= len(rows) for v in values):
                raise ValueError('请输入列表内的编号')
            question = intent.get('question') or ask('希望比较什么？ > ')
            if not question:
                raise CancelAction
            result = compare(store, [rows[int(v)-1]['task_id'] for v in values], question, session,
                             preferences=memory.preferences)
            console.panel('比较结果', ['状态：' + result['status'], '报告：' + result['report']])
        elif action == 'model':
            quick_model_settings(session, ask, console, secret_fn)
            if session.active == 'offline':
                session.retrieval.configure({**session.retrieval.config, 'mode': 'lexical'})
        elif action == 'preferences':
            preferences_settings(memory, ask, console)
        elif action == 'report_directory':
            console.panel('报告保存目录', ['当前：' + str(report_root() or store.root / 'reports'),
                          '每篇论文自动建立同名文件夹。更改只影响后续导出，已有文件保留。'])
            directory = ask('新目录（回车保留，- 恢复默认） > ')
            if directory:
                memory.set_preferences(report_dir=None if directory == '-' else directory)
                say('报告目录已保存：' + str(report_root() or store.root / 'reports'))
        elif action in ('reports', 'export_reports'):
            from .report_library import plan_reports, publish_reports
            paper = require_paper()
            plan = plan_reports(store, paper, report_root())
            if action == 'export_reports':
                export_result(store, paper, ask, console, report_root())
            elif not plan['existing']:
                publish_reports(store, paper, plan)
                say('已整理已有任务报告，未调用模型。')
            refreshed = plan_reports(store, paper, report_root())
            show_files(refreshed['directory'], refreshed['existing'], console)
            say('answer.md 是模型问答；report.md 是包含版本、证据与运行状态的完整核验报告。')
        elif action == 'settings':
            console.panel('设置', ['1  回答模型', '2  保存目录、语言与阅读深度', '3  证据检索（高级）', '回车返回'])
            value = ask('设置哪一项？ > ')
            if value in ('1', '2', '3'):
                execute({'action': {'1': 'model', '2': 'preferences', '3': 'retrieval'}[value]})
        elif action == 'status':
            context()
            status(session, console)
            retrieval_status(session.retrieval, console)
            console.panel('常用设置', ['下载目录：' + str(memory.preferences['download_dir'] or '未设置'),
                                     '报告目录：' + str(report_root() or store.root / 'reports'),
                                     '回答语言：' + ('中文' if memory.preferences['language'] == 'zh' else 'English'),
                                     '阅读深度：' + {'brief': '简要', 'standard': '标准', 'deep': '精读'}[memory.preferences['reading_depth']]])
        elif action == 'retrieval':
            retrieval_settings(session.retrieval, ask, console, secret_fn, session)
        elif action == 'offline':
            session.active = 'offline'
            session.save()
            session.retrieval.configure({**session.retrieval.config, 'mode': 'lexical'})
            say('已切换到离线分析：不调用聊天或向量模型；在线找论文仍需要网络。')
        elif action == 'test':
            from .llm import complete
            say('正在测试模型连接…（会实际调用并计费）')
            _, call = complete(session, [{'role': 'user', 'content': 'Return JSON: {"ok":true}'}])
            console.panel('连接成功', ['模型：' + str(call['returned_model'] or call['model']),
                                      '只验证接口响应，未评估论文回答质量。'], '32')
        elif action in ('resume', 'graph'):
            paper = require_paper()
            if action == 'resume':
                from .workflow import resume_task
                result = resume_task(store, paper, model_session=session)
                result['source'] = store.get(paper)['spec'].get('source', {})
                show_result(result, memory.last_question)
            else:
                lines = []
                for flow in ('workflow', 'qa'):
                    record = store.stage(paper, 'graph_' + flow)
                    if record:
                        lines.extend([flow + ' · LangGraph ' + record['version'],
                                      '待完成步骤：' + (', '.join(record['next']) or '已完成')])
                console.panel('执行进度', lines or ['此任务还没有新版图记录。'])
        else:
            console.panel('可以这样说', ['帮我读《论文标题》，重点讲实验设置', '它和普通向量检索有什么不同？',
                                       '查看依据 / 找一下代码 / 下载PDF / 比较论文',
                                       '我的文献 / 换一篇 / 设置模型 / 常用设置 / 查看状态',
                                       '查看报告 / 设置报告目录 / 导出报告（整理当前任务，不调用模型）',
                                       '订阅论文 / 我的订阅 / 更新订阅 / 论文收件箱 / 读第1篇',
                                       '检查代码能不能跑 [GitHub地址/本地目录] / 代码检查记录 / 准备代码运行环境',
                                       '原有 /ask /links /download 等命令仍可用；q 或退出结束。'])

    def show_home():
        nonlocal page, shortcuts
        page, shortcuts = 'home', False
        unread, pending_count, subscription_count = 0, 0, 0
        if (store.root / 'researchcheck.sqlite').is_file():
            tables = {r[0] for r in store.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'paper_inbox' in tables:
                columns = {r['name'] for r in store.db.execute('PRAGMA table_info(paper_inbox)')}
                if 'bucket' in columns:
                    unread = store.db.execute("SELECT COUNT(*) FROM paper_inbox WHERE status='unread' AND bucket='recommended'").fetchone()[0]
                    pending_count = store.db.execute("SELECT COUNT(*) FROM paper_inbox WHERE bucket='pending'").fetchone()[0]
                else:
                    unread = store.db.execute("SELECT COUNT(*) FROM paper_inbox WHERE status='unread'").fetchone()[0]
            if 'topic_subscriptions' in tables:
                subscription_count = store.db.execute('SELECT COUNT(*) FROM topic_subscriptions').fetchone()[0]
        model = (session.profile['model'] + (' · 已配置密钥' if session.key() else ' · 需要密钥')) if session.profile else '离线模式'
        console.panel('ResearchCheck · 首页', ['当前工作现场：' + str(store.root), '回答模型：' + model,
            '上次阅读：' + (label or '暂无'), '上次问题：' + memory.last_question if current else '',
            '论文收件箱：%s 篇未读推荐 · %s 篇待确认 · %s 个订阅' % (unread, pending_count, subscription_count),
            '1 继续上次阅读    2 查看新论文（本地收件箱）',
            '3 搜索或阅读论文  4 管理订阅  5 设置',
            '直接输入论文标题 / 问题 / 中文操作；首页、返回可回到这里，q / 退出结束。',
            '首次可说“设置模型”；订阅论文 → 更新订阅 → 论文收件箱。启动不联网或调用模型。',
            '检查代码能不能跑 GitHub地址 / 本地目录：先分析，按需受限试跑。'])
        if unread:
            say('论文收件箱有 %s 篇未读推荐，输入“论文收件箱”查看。' % unread)

    restored = memory.validate_current(store)
    for warning in memory.warnings:
        say(warning)
    if restored:
        current = restored['id']
        label = restored['spec'].get('source', {}).get('title', Path(restored['spec']['paper']).name)
    pending = None
    show_home()
    try:
        while True:
            text = pending if pending is not None else terminal.ask('论文标题 / 问题 / 中文操作 > ', input_fn)
            pending = None
            if not text:
                if page == 'home' and current:
                    text = '1'
                else:
                    continue
            if text in ('取消', '返回', '/back'):
                say('已返回首页，保留原阅读现场。')
                show_home()
                continue
            if reject_accidental_key(text):
                continue
            try:
                execute(resolve(text))
                if current:
                    next_actions()
            except CancelAction:
                say('已返回，当前阅读未改变。')
            except KeepReports:
                say('已保留现有报告，未开始本次生成；可以继续追问或换一篇。')
            except (ValueError, OSError, KeyError, TypeError, ET.ParseError) as error:
                console.panel('这一步未完成', [str(error), '当前资料与已有报告仍保留，可以重试、换来源或稍后继续。'], '33')
    except (terminal.ExitSession, EOFError, KeyboardInterrupt):
        say('\n已退出会话，工作现场与报告已保留，下次可以继续。')
    return 0
