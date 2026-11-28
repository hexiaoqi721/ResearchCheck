"""Reproducible pinned public-paper checks; execution must be explicit.

These cases test source acquisition and limited smoke execution, not paper
metrics. Third-party source stays under the ignored workspace, with licenses.
"""
import argparse
import json
from pathlib import Path

from researchcheck.code_check import check_repository, get_check
from researchcheck.code_runtime import run_check
from researchcheck.store import Store

CASES = {
    'bm25s': {'paper': 'BM25S: Orders of magnitude faster lexical search via eager sparse scoring',
              'paper_url': 'https://arxiv.org/abs/2407.03618',
              'repository': 'https://github.com/xhluca/bm25s',
              'commit': 'b335013d0172e8c2aabd1399d60146cc51768458', 'plan_kind': 'bm25s_mini'},
    'lost-middle': {'paper': 'Lost in the Middle: How Language Models Use Long Contexts',
                    'paper_url': 'https://arxiv.org/abs/2307.03172',
                    'repository': 'https://github.com/nelson-liu/lost-in-the-middle',
                    'commit': '29b8a6d042ce29abccee3db1a73171a107d7e6af', 'plan_kind': 'pytest'},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description='固定两篇公开论文的源码检查与可选受限试跑；不评价论文效果')
    parser.add_argument('--state-dir', default='.researchcheck-code-smoke')
    parser.add_argument('--case', choices=['all', *CASES], default='all')
    parser.add_argument('--reuse', action='store_true', help='复用此工作现场中匹配commit的最近一次源码检查')
    parser.add_argument('--execute', action='store_true', help='明确执行受限Docker计划；无Docker时记录blocked')
    parser.add_argument('--retry', action='store_true', help='明确重新执行失败/中断的试跑')
    args = parser.parse_args(argv)
    store = Store(args.state_dir)
    results = []
    try:
        for name, case in CASES.items():
            if args.case != 'all' and args.case != name:
                continue
            check = None
            if args.reuse and store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='code_checks'").fetchone():
                for row in store.db.execute('SELECT id FROM code_checks ORDER BY created_at DESC').fetchall():
                    candidate = get_check(store, row['id'])
                    if (candidate['source'] == case['repository'] and candidate.get('snapshot', {}).get('commit') == case['commit']
                            and candidate.get('plans')):
                        check = candidate
                        break
            check = check or check_repository(store, case['repository'], ref=case['commit'], progress=print)
            result = {'case': name, **case, 'check_id': check['id'],
                      'analysis_status': 'completed' if check.get('analysis') and check.get('snapshot') else check['status'],
                      'source_files': len(check.get('snapshot', {}).get('files', {})),
                      'syntax': check.get('analysis', {}).get('syntax'), 'report': check['report'],
                      'error': check.get('error'), 'run_status': 'not_run', 'paper_reproduction': 'not_verified'}
            plans = [(i, p) for i, p in enumerate(check['plans'], 1) if p['kind'] == case['plan_kind']]
            if args.execute and plans:
                try:
                    run = run_check(store, check['id'], plans[0][0], retry=args.retry, progress=print)
                    result.update(run_status=run['status'], run_id=run['id'],
                                  command_succeeded=run['command_succeeded'], output_validated=run['output_validated'],
                                  failure=run.get('failure'), run_record=run['record_path'])
                except ValueError as error:
                    result.update(run_status='needs_attention', failure=str(error))
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        output = store.root / 'paper-code-validation.json'
        output.write_text(json.dumps({'scope': 'pinned paper code smoke, not reproduction', 'cases': results},
                                     ensure_ascii=False, indent=2), encoding='utf-8')
        print('验证记录：' + str(output))
        return 2 if any(r.get('error') or (args.execute and r['run_status'] != 'passed') for r in results) else 0
    finally:
        store.close()


if __name__ == '__main__':
    raise SystemExit(main())
