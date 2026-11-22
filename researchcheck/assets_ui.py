"""Explicit link inspection and fulltext export actions."""
from pathlib import Path


RELATION_LABELS = {'author_claimed': '作者自述代码链接 · 归属待核验',
                   'mentioned': '文中提及 · 可能为基线/依赖', 'uncertain': '关联不明 · 待确认'}


def show_links(links, console):
    lines = []
    for i, candidate in enumerate(links.get('candidates', []), 1):
        lines.extend(['%d. %s' % (i, candidate['url']),
                      '   ' + RELATION_LABELS.get(candidate['relation'], '关联待确认')])
        if candidate.get('evidence'):
            e = candidate['evidence'][0]
            lines.extend(['   来源位置：' + str(e['locator']), '   ' + e['text'][:260]])
    if not lines:
        lines.append('本次未在已获取论文中发现 GitHub 仓库链接。')
    lines.extend(['', '未发现链接 ≠ 未开源；发现链接 ≠ 官方实现或已获开源许可。'])
    lines.extend(links.get('warnings', []))
    console.panel('论文中的 GitHub 链接  /  附来源', lines)


def download_menu(store, task_id, ask, console, memory=None, directory=None, format=None):
    from .paper_assets import export_paper
    console.panel('保存论文到指定位置', ['1  已获取原文（保留实际 HTML / PDF / Markdown 格式）',
                   '2  PDF（arXiv 论文可额外下载，可能需要联网）',
                   '回车取消。不会覆盖已有文件，同时保存来源与校验信息。'])
    if format not in ('original', 'pdf'):
        choice = ask('文件格式 [1/2] > ')
        if not choice:
            return
        if choice not in ('1', '2'):
            raise ValueError('请输入1或2')
        format = 'original' if choice == '1' else 'pdf'
    default = memory.preferences.get('download_dir') if memory is not None else None
    if directory is None:
        if default and format in ('original', 'pdf'):
            directory = default
            console.say('使用常用目录：' + directory)
        else:
            directory = ask('保存目录（可使用 ~，回车取消） > ')
    if not directory:
        return
    console.say('正在保存论文…')
    result = export_paper(store, task_id, Path(directory).expanduser(), format)
    if memory is not None:
        try:
            memory.set_preferences(download_dir=str(Path(directory).expanduser().absolute()))
        except (ValueError, OSError) as error:
            console.say('论文已成功保存，但常用目录未能记住：' + str(error))
    console.panel('论文已保存', ['文件：' + result['path'], '来源记录：' + result['metadata_path'],
                  '格式：' + result['format'], 'SHA256：' + result['sha256']], '32')
    return result
