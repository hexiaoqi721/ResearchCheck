"""Readable report publication with explicit, bounded overwrite choices."""
from pathlib import Path

from .report_library import locate_reports, plan_reports, publish_reports


class KeepReports(Exception):
    """The user kept existing reports; do not start another paid generation."""


DESCRIPTIONS = {'report.md': '完整核验报告：问题、版本、证据与运行记录',
                'answer.md': '问答解读：本次模型回答与引用'}


def show_files(directory, existing, console):
    lines = ['位置：' + str(directory)]
    for item in existing[:20]:
        name = item['name']
        lines.append('  ' + name + '  ·  ' + DESCRIPTIONS.get(name, '来源记录/配套数据' if name.endswith('.json') else '其他文件（保留）'))
    if len(existing) > 20:
        lines.append('另有 %s 项，可在目录中查看。' % (len(existing) - 20))
    console.panel('这篇论文已有报告', lines)


def choose_update(directory, existing, ask, console, fingerprint=None):
    show_files(directory, existing, console)
    console.say('1  更新全部报告    2  保留现有报告（回车）    3  选择要更新的报告')
    console.say('保留会停止本次生成；更新只替换展示文件，历史任务仍可追溯。')
    while True:
        value = ask('如何处理？[1/2/3，默认2] > ')
        if value in ('', '2', '不覆盖', '保留', '否', 'n'):
            raise KeepReports
        if value in ('1', '覆盖', '更新全部', '是', 'y'):
            return {'directory': str(directory), 'selected': 'all', 'fingerprint': fingerprint}
        if value == '3':
            console.panel('选择更新项', ['1  report.md 完整核验报告及配套数据',
                                      '2  answer.md 问答解读及配套数据',
                                      '可输入 1、2 或 1 2；其他文件保留。回车取消。'])
            chosen = ask('更新哪些报告？ > ').split()
            if not chosen:
                raise KeepReports
            if chosen and set(chosen) <= {'1', '2'}:
                return {'directory': str(directory),
                        'fingerprint': fingerprint,
                        'selected': [name for number, name in [('1', 'report.md'), ('2', 'answer.md')] if number in chosen]}
            console.say('请输入 1、2 或 1 2。')
        else:
            console.say('请输入1～3；回车保留已有报告。')


def prepare_generation(store, title, ask, console, report_root=None, previous_task=None, bootstrap=True):
    """Confirm a known destination before retrieval/model work, without API calls."""
    matches = locate_reports(store, title, report_root)
    if previous_task:
        plan = plan_reports(store, previous_task, report_root)
        if bootstrap and not plan['existing']:
            # Lazily expose old ID-based reports without rewriting originals.
            publish_reports(store, previous_task, plan)
        matches = locate_reports(store, title, report_root)
        matches = [match for match in matches if match['directory'] == plan['directory']]
    if len(matches) == 1:
        match = matches[0]
        return choose_update(match['directory'], match['existing'], ask, console, match['existing_fingerprint'])
    if len(matches) > 1:
        console.say('该标题有多个版本；会按本次实际论文身份确认报告目录。')
    return None


def export_result(store, task_id, ask, console, report_root=None, approval=None):
    plan = plan_reports(store, task_id, report_root)
    existing = plan['existing']
    if existing and (approval is None or approval['directory'] != str(plan['directory'])
                     or approval.get('fingerprint') != plan['existing_fingerprint']):
        if approval is not None and approval.get('directory') == str(plan['directory']):
            console.say('生成期间已有报告发生变化，请重新确认更新范围。')
        approval = choose_update(plan['directory'], existing, ask, console, plan['existing_fingerprint'])
    selected = approval['selected'] if approval is not None else None
    if selected == 'all':
        selected = [f['name'] for f in plan['files']]
    elif selected is not None:
        available = {f['name'] for f in plan['files']}
        selected = [name for name in selected if name in available]
        if not selected:
            console.say('本次未生成所选报告；已有文件未更新，运行记录已保留。')
            return {'directory': str(plan['directory']), 'written': [],
                    'files': {i['name']: str(Path(plan['directory']) / i['name']) for i in existing},
                    'retained': [i['name'] for i in existing]}
    exported = publish_reports(store, task_id, plan, selected=selected)
    paths = exported['files']
    written = [Path(path).name for path in paths]
    names = set(written) | {i['name'] for i in existing}
    if 'answer.md' in names and 'answer.md' not in written:
        console.say('旧问答解读 answer.md 已保留，内容属于先前运行，并非本次结果。')
    return {'directory': str(plan['directory']), 'written': written,
            'files': {name: str(Path(plan['directory']) / name) for name in names},
            'retained': sorted(names - set(written))}
