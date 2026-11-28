"""Chinese-first repository check, shared by current-paper and direct sources."""
import re

from .code_check import check_repository, get_check, DEFAULT_LIMITS
from .code_runtime import prepare_runtime, run_check, runtime_status, validate_limits


def route_code(text):
    if text in ('代码检查记录', '查看代码检查', '继续代码检查', '/code-history'):
        return {'action': 'code_history'}
    if text == '/code-check':
        return {'action': 'code_check', 'source': None}
    if text in ('准备代码运行环境', '准备试跑环境', '/code-env'):
        return {'action': 'code_env'}
    if text in ('检查代码能不能跑', '检查代码', '代码运行检查', '/code-check', '试跑代码', '试跑仓库') or (
            re.match(r'^(?:请|帮我|麻烦|检查|测试|验证|试跑|运行)', text)
            and re.search(r'代码|仓库', text) and re.search(r'能不能跑|能否运行|运行|试跑|跑起来', text)):
        url = re.search(r'https?://[^\s，。；;]+', text)
        source = url.group().rstrip('，。；;') if url else None
        if not source:
            path = re.search(r'["“]((?:/|~/|\./|\.\./)[^"”]+)["”]|((?:~/|\./|\.\./|/)[^\s，。；;]+)', text)
            if path:
                source = path.group(1) or path.group(2)
        return {'action': 'code_check', 'source': source}
    return None


def environment_menu(store, console):
    console.say('准备固定的Python CPU环境；会下载基础镜像和依赖，不读取或执行论文仓库的安装脚本。')
    result = prepare_runtime(store)
    console.panel('代码运行环境', ['已准备' if result.get('available') else result['reason'],
                                 result.get('next', ''), '镜像：' + result.get('image', '尚未就绪')])
    return result


def history_menu(store, ask, console):
    exists = store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='code_checks'").fetchone()
    if not exists:
        console.say('还没有代码检查记录；输入“检查代码能不能跑 仓库地址”开始。')
        return
    rows = store.db.execute('SELECT id,source,status FROM code_checks ORDER BY created_at DESC LIMIT 10').fetchall()
    console.panel('最近代码检查', ['%s %s [%s]' % (i, row['source'], row['status']) for i, row in enumerate(rows, 1)])
    value = ask('选择编号继续（回车返回，不重新下载） > ')
    if not value:
        return
    if not value.isdecimal() or not 1 <= int(value) <= len(rows):
        raise ValueError('请选择列表中的编号')
    return check_menu(store, ask, console, check_id=rows[int(value) - 1]['id'])


def check_menu(store, ask, console, source=None, paper_task_id=None, check_id=None):
    if not source and not check_id:
        source = ask('GitHub仓库地址 / 本地目录（回车选择当前论文链接） > ')
    if not source and not check_id and paper_task_id:
        from .paper_assets import inspect_links
        from .assets_ui import show_links
        links = inspect_links(store, paper_task_id)
        show_links(links, console)
        candidates = links.get('candidates', [])
        if not candidates:
            console.say('未找到可选链接；这不代表未开源，可直接提供仓库地址。')
            return
        value = ask('要检查哪个仓库编号？（回车返回） > ')
        if not value:
            return
        if not value.isdecimal() or not 1 <= int(value) <= len(candidates):
            raise ValueError('请选择列表中的仓库编号')
        source = candidates[int(value) - 1]['url']
    if not source and not check_id:
        return
    check = get_check(store, check_id) if check_id else check_repository(
        store, source, paper_task_id=paper_task_id, progress=console.say)
    if check.get('error') or not check.get('snapshot') or not check.get('analysis'):
        console.panel('代码检查未完成', [check.get('error', ''), '报告：' + check['report']])
        return check
    console.panel('代码运行条件 · 静态观察', [
        '检查编号：' + check['id'],
        '版本：' + str(check['snapshot'].get('commit') or '以实际快照哈希标识'),
        '已获取 %s 个文件，省略 %s 项；不是完整仓库下载。' % (
            len(check['snapshot']['files']), len(check['snapshot']['omitted'])),
        *['%s：%s（%s:%s）' % (o['kind'], o['text'], o['path'], o['line'])
          for o in check['analysis']['observations'][:8]],
        '完整来源、语法检查及依赖：' + check['report']])
    if not check['plans']:
        console.say('没有明确且受支持的试跑入口；已保存分析报告，未执行代码。')
        return check
    plan_number, limits = 1, dict(DEFAULT_LIMITS)
    while True:
        plan = check['plans'][plan_number - 1]
        status = runtime_status()
        previous = [r for r in check['runs'] if r['plan'] == plan]
        retry = bool(previous and previous[-1]['status'] in ('failed', 'running'))
        start_label = '1 明确重试此入口（保留历史）' if retry else '1 开始受限试跑'
        if status.get('docker_ready'):
            start_label = '1 准备固定镜像并试跑（需联网下载依赖）'
        console.panel('准备怎样检查？', [
            '当前计划：' + plan['label'], '范围：' + plan['scope'],
            '试跑环境：本机Docker中的Linux / Python 3.11，不代表原生macOS兼容性。',
            '命令：' + ' '.join(plan['argv']),
            '最长%s秒 · 内存%sMiB · CPU%s核 · 可写工作区%sMiB＋临时目录32MiB' % (
                limits['timeout_seconds'], limits['memory_mb'], limits['cpus'], limits['scratch_mb']),
            '不使用GPU、付费模型或宿主密钥；执行时断网。',
            '环境：' + ('已就绪' if status['available'] else status['reason']),
            start_label + '    2 只保留检查报告（回车）',
            '3 选择其他入口    4 调整资源限制'])
        value = ask('选择 > ') or '2'
        if value == '2':
            console.say('已保存静态报告，尚未执行仓库代码：' + check['report'])
            return check
        if value == '3':
            console.panel('试跑入口', ['%s %s' % (i, p['label']) for i, p in enumerate(check['plans'], 1)])
            value = ask('入口编号（回车保留） > ')
            if value:
                if not value.isdecimal() or not 1 <= int(value) <= len(check['plans']):
                    raise ValueError('请输入列表内编号')
                plan_number = int(value)
            continue
        if value == '4':
            draft = dict(limits)
            for key, label in [('timeout_seconds', '最长秒数'), ('memory_mb', '内存MiB'), ('scratch_mb', '可写工作区MiB')]:
                text = ask('%s [%s]（回车保留） > ' % (label, draft[key]))
                if text:
                    draft[key] = int(text)
            limits = validate_limits(draft)
            continue
        if value != '1':
            console.say('请选择1～4。')
            continue
        if status.get('docker_ready'):
            environment_menu(store, console)
        result = run_check(store, check['id'], plan_number, limits, retry=retry, progress=console.say)
        if result.get('cached'):
            console.say('已复用相同输入与环境下的完成记录，本次未重复执行。')
        labels = {'passed': '本次样例检查通过', 'blocked': '尚未执行：运行条件不足', 'failed': '本次试跑未通过'}
        console.panel(labels[result['status']], [
            '入口：' + plan['label'],
            '仓库入口：' + ('尚未执行' if result['status'] == 'blocked' else
                           '正常完成' if result['command_succeeded'] else '未正常完成'),
            '输出检查：' + ('尚未进行' if result['status'] == 'blocked' else
                           '通过' if result['output_validated'] else '未通过'),
            '论文复现：尚未验证', result.get('failure') or result.get('explanation', ''),
            result.get('runtime', {}).get('next', ''),
            '运行记录：' + result['record_path'], '完整报告：' + check['report']])
        return result
