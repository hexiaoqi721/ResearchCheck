"""Reusable paper snapshots, independent followups, and explicit condition matrices."""
import copy
import hashlib
from pathlib import Path

from .evidence import parse_document
from .llm import answer_paper
from .models import now
from .report import cell, write_json
from .workflow import run_task


def library(store):
    rows, seen = [], set()
    for row in store.list():
        task = store.get(row['id'])
        spec = task['spec']
        if spec.get('mode') not in ('paper', 'audit', 'full'):
            continue
        ingest = store.stage(row['id'], 'ingest')
        if not ingest:
            continue
        identity = (ingest['paper']['version'], spec.get('source', {}).get('id'))
        if identity in seen:
            continue
        seen.add(identity)
        rows.append({'task_id': row['id'], 'title': spec.get('source', {}).get('title', Path(spec['paper']).name),
                     'version': spec.get('source', {}).get('id', ingest['paper']['version'][:12]),
                     'path': spec['paper'], 'hash': ingest['paper']['version']})
    return rows


def validate_snapshot(store, task_id):
    task = store.get(task_id)
    ingest = store.stage(task_id, 'ingest')
    if not ingest or task['spec'].get('mode') not in ('paper', 'audit', 'full'):
        raise ValueError('请选择有论文证据的任务')
    parsed = parse_document(Path(task['spec']['paper']))
    if parsed['version'] != ingest['paper']['version'] or parsed['parser_version'] != ingest['paper']['parser_version']:
        raise ValueError('论文或解析器已变化，不能把旧快照作为当前事实；请重新导入')
    return task


def followup(store, task_id, question, session=None, preferences=None):
    if not question.strip() or len(question) > 4000:
        raise ValueError('问题必须为1..4000字符')
    parent = validate_snapshot(store, task_id)
    spec = copy.deepcopy(parent['spec'])
    spec.update(question=question, mode='paper', repo=None, provider='offline', parent_task=task_id,
                previous_question=parent['spec']['question'])
    spec.pop('qa_model', None)
    if preferences is not None:
        spec['preferences'] = {k: preferences[k] for k in ('language', 'reading_depth') if k in preferences}
    if session is not None and session.profile:
        spec['qa_model'] = dict(session.profile)
    tid = store.create(spec)['id']
    try:
        result = run_task(store, tid)
        if session is not None and session.profile:
            result['answer'] = answer_paper(store, tid, session)
            if not result['answer']['claims']:
                store.status(tid, 'needs_attention')
                result['status'] = 'needs_attention'
            # Include new QA evidence and usage in the main report too.
            run_task(store, tid)
            if not result['answer']['claims']:
                store.status(tid, 'needs_attention')
        return {**result, 'source': spec.get('source', {})}
    except (ValueError, OSError) as error:
        store.status(tid, 'failed')
        store.event(tid, 'failure', {'stage': 'followup', 'message': str(error)})
        raise


def compare(store, task_ids, question, session=None, preferences=None):
    if not 2 <= len(task_ids) <= 4 or len(set(task_ids)) != len(task_ids):
        raise ValueError('请选择2..4篇不同论文')
    if not question.strip() or len(question) > 4000:
        raise ValueError('比较问题必须为1..4000字符')
    parents = [validate_snapshot(store, tid) for tid in task_ids]
    versions = [store.stage(tid, 'ingest')['paper']['version'] for tid in task_ids]
    if len(set(versions)) != len(versions):
        raise ValueError('不能把相同全文快照当作不同论文比较')
    task = store.create({'mode': 'comparison', 'question': question, 'papers': task_ids,
                         'paper_versions': versions, 'created_at': now()})
    tid = task['id']
    store.status(tid, 'analyzing')
    results, keys = [], []
    for parent in parents:
        try:
            options = {'preferences': preferences} if preferences is not None else {}
            result = followup(store, parent['id'], question, session, **options)
            audit = store.stage(result['task_id'], 'audit')
            checks = {c['key']: c for c in audit['checks']}
            for key in checks:
                if key not in keys:
                    keys.append(key)
            evidence = {e['id']: e for e in audit['evidence']}
            evidence.update({e['id']: e for e in result.get('answer', {}).get('evidence', [])})
            results.append({'paper_task': parent['id'], 'question_task': result['task_id'],
                            'title': parent['spec'].get('source', {}).get('title', Path(parent['spec']['paper']).name),
                            'checks': checks, 'result': result, 'evidence': list(evidence.values())})
        except (ValueError, OSError) as error:
            results.append({'paper_task': parent['id'], 'title': parent['spec'].get('source', {}).get('title', '论文'),
                            'error': str(error), 'checks': {}})
        store.save(tid, 'comparison_progress', {'papers': results})
    lines = ['# 多论文证据对照', '', cell(question), '',
             '固定显式条件矩阵，不依据不同数据集/预算上的数字推断优劣。未知表示未提取到充分证据。', '',
             '| 条件 | ' + ' | '.join(cell(r['title']) for r in results) + ' |',
             '|---|' + '---|' * len(results)]
    for key in keys:
        values = []
        for r in results:
            c = r['checks'].get(key, {})
            value = ', '.join(c.get('paper_values', [])) or '未知'
            values.append(cell(value) + ' ' + ' '.join('`%s`' % ref for ref in c.get('paper_evidence', [])))
        lines.append('| ' + cell(key) + ' | ' + ' | '.join(values) + ' |')
    for r in results:
        lines.extend(['', '## ' + cell(r['title']), '', '源任务：' + r['paper_task'], ''])
        if r.get('error'):
            lines.append('本篇失败：' + cell(r['error']))
            continue
        lines.append('本次问题报告：' + r['result'].get('answer', {}).get('report', r['result']['report']))
        for c in r['result'].get('answer', {}).get('claims', []):
            lines.extend(['', cell(c['text']), '', '来源：' + c['evidence_id'], ''])
            lines.extend('    ' + line for line in c['quote'].splitlines())
        for e in r['evidence']:
            lines.extend(['', '证据 %s；版本 %s；位置 %s' % (e['id'], e['version'], e['locator']), ''])
            lines.extend('    ' + line for line in e['text'].splitlines())
    lines.extend(['', '模型解释只校验引用ID与原文包含，语义支持仍需核验。',
                  '每篇按同一问题独立检索与回答，不生成未经双边证据支持的优劣排名。'])
    path = store.task_dir(tid) / 'comparison.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    result = {'task_id': tid, 'report': str(path), 'papers': results,
              'status': 'needs_attention' if any(r.get('error') or r.get('result', {}).get('status') != 'completed' for r in results) else 'completed',
              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    write_json(path.with_suffix('.json'), result)
    store.save(tid, 'comparison', result)
    store.status(tid, result['status'])
    return result
