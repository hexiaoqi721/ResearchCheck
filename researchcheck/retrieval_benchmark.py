"""Frozen bilingual source-location engineering checks, with independent gold.

No mock embeddings are used here. An optional vector arm is labelled not_run
unless explicitly configured with a real service key. Synthetic passages and
lexicon expansion cannot establish general research or model-quality gains.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from .evidence import parse_document, search
from .models import now
from .report import write_json

BENCHMARK_VERSION = 'bilingual-evidence-v1'
DEFAULT_EVALS = Path(__file__).resolve().parents[1] / 'evals' / 'retrieval'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases(split, root=DEFAULT_EVALS):
    if split not in ('dev', 'test'):
        raise ValueError('split must be dev or test')
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('benchmark_version') != BENCHMARK_VERSION:
        raise ValueError('unsupported retrieval benchmark version')
    for name in ('dev', 'test'):
        if _sha(root / (name + '.json')) != manifest['files'][name + '.json']['sha256']:
            raise ValueError('retrieval fixture hash mismatch: ' + name)
    payload = json.loads((root / (split + '.json')).read_text(encoding='utf-8'))
    if payload.get('split') != split or len(payload.get('cases', [])) < 4:
        raise ValueError('invalid retrieval split')
    seen = set()
    for case in payload['cases']:
        case_id = case.get('id', '')
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,79}', case_id) or case_id in seen:
            raise ValueError('invalid or duplicated case identifier')
        seen.add(case_id)
        if not isinstance(case.get('input'), dict) or not isinstance(case.get('gold'), dict):
            raise ValueError('runtime input and scorer gold must be separate')
    return payload['cases'], manifest


def materialize(case_input, root):
    """Only input reaches the runtime corpus; scorer gold is not an argument."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    units, sources = [], {}
    for document in case_input['documents']:
        name = document['id']
        if not isinstance(name, str) or not re.fullmatch(r'[a-z0-9_-]+\.md', name) or name in sources:
            raise ValueError('invalid or duplicated document name')
        path = root / name
        path.write_text(document['text'], encoding='utf-8')
        parsed = parse_document(path)
        units.extend(parsed['units'])
        sources[name] = {'path': str(path), 'version': parsed['version'],
                         'coordinate_system': 'source_lines'}
    return units, sources


def resolve_gold(gold, sources):
    locations = []
    for expected in gold['locations']:
        source = sources[expected['document']]
        start, end = expected['line_start'], expected['line_end']
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError('invalid gold source interval')
        if end > len(Path(source['path']).read_text(encoding='utf-8').splitlines()):
            raise ValueError('gold interval exceeds original source')
        locations.append({**source, 'line_start': start, 'line_end': end})
    return locations


def covers(unit, location):
    """A source identity and full interval coverage, never an evidence-ID match."""
    loc = unit.get('locator', {})
    try:
        return (unit['path'] == location['path'] and unit['version'] == location['version']
                and loc.get('coordinate_system') == location['coordinate_system']
                and loc.get('page') == location.get('page')
                and loc['line_start'] <= location['line_start']
                and loc['line_end'] >= location['line_end'])
    except (KeyError, TypeError):
        return False


def literal_location_checks(evidence, sources):
    allowed = {s['path']: s for s in sources.values()}
    checks = []
    for unit in evidence:
        valid = False
        try:
            source = allowed[unit['path']]
            raw = Path(unit['path']).read_bytes()
            lines = raw.decode('utf-8').splitlines()
            loc = unit['locator']
            start, end = loc['line_start'], loc['line_end']
            valid = (type(start) is int and type(end) is int and 1 <= start <= end <= len(lines)
                     and loc['coordinate_system'] == 'source_lines'
                     and unit['version'] == source['version'] == hashlib.sha256(raw).hexdigest()
                     and '\n'.join(lines[start - 1:end]) == unit['text'])
        except (KeyError, TypeError, ValueError, OSError):
            pass
        checks.append(bool(valid))
    return checks


def score_evidence(evidence, locations, sources):
    gold_hits = [any(covers(unit, loc) for unit in evidence) for loc in locations]
    relevant = [any(covers(unit, loc) for loc in locations) for unit in evidence]
    first = next((rank for rank, hit in enumerate(relevant, 1) if hit), None)
    return {'gold_count': len(locations), 'gold_hits': sum(gold_hits),
            'returned_count': len(evidence), 'relevant_returned': sum(relevant),
            'reciprocal_rank': 1 / first if first else 0,
            'unanswerable_nonempty': bool(evidence) if not locations else None,
            'literal_location_checks': literal_location_checks(evidence, sources)}


def aggregate(rows):
    positive = [r for r in rows if r['score']['gold_count']]
    unknown = [r for r in rows if not r['score']['gold_count']]
    gold_count = sum(r['score']['gold_count'] for r in rows)
    gold_hits = sum(r['score']['gold_hits'] for r in rows)
    returned = sum(r['score']['returned_count'] for r in rows)
    relevant = sum(r['score']['relevant_returned'] for r in rows)
    locations = [ok for r in rows for ok in r['score']['literal_location_checks']]
    token_usage = [u for r in rows for u in r['trace'].get('usage', [])]
    return {
        'case_count': len(rows),
        'gold_source_recall': {'value': gold_hits / gold_count if gold_count else None,
                               'hit_locations': gold_hits, 'gold_locations': gold_count},
        'mrr_positive_cases': {'value': sum(r['score']['reciprocal_rank'] for r in positive) / len(positive) if positive else None,
                               'positive_cases': len(positive)},
        'returned_source_precision': {'value': relevant / returned if returned else None,
                                      'relevant_units': relevant, 'returned_units': returned},
        'unanswerable_nonempty_rate': {'value': sum(r['score']['unanswerable_nonempty'] for r in unknown) / len(unknown) if unknown else None,
                                       'unanswerable_cases': len(unknown)},
        'literal_location_correctness': {'value': sum(locations) / len(locations) if locations else None,
                                         'correct_units': sum(locations), 'returned_units': len(locations)},
        'context_chars_total': sum(r['trace']['context_chars'] for r in rows),
        'elapsed_seconds_total': sum(r['trace']['elapsed_seconds'] for r in rows),
        'api_calls_dispatched': sum(r['trace'].get('calls', 0) for r in rows),
        'returned_usage': token_usage,
        'actual_api_cost': 0 if not any(r['trace'].get('calls', 0) for r in rows) else None,
        'semantic_evidence_support': None,
    }


def baseline(units, question, top_k, max_chars):
    started = time.monotonic()
    selected, used = [], 0
    for unit in search(units, question, limit=top_k):
        if used + len(unit['text']) <= max_chars:
            selected.append(unit)
            used += len(unit['text'])
    return {'evidence': selected, 'trace': {'mode': 'original_query_lexical', 'context_chars': used,
            'elapsed_seconds': time.monotonic() - started, 'calls': 0, 'usage': [], 'cache_hits': 0}}


def run_benchmark(split, output, root=DEFAULT_EVALS, hybrid=False, state_dir='.researchcheck'):
    from .retrieval import RetrievalSession, retrieve
    cases, manifest = load_cases(split, root)
    protocol = manifest['protocol']
    output = Path(output).expanduser().resolve()
    artifacts = output.with_name(output.stem + '-artifacts')
    if output.exists() or artifacts.exists():
        raise ValueError('output or artifacts exists; choose a fresh path')
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir()
    write_json(artifacts / 'frozen-manifest.json', manifest)
    lexical = RetrievalSession(artifacts / 'lexical-state')
    lexical.configure({'mode': 'lexical', 'top_k': protocol['top_k'], 'expand_neighbors': protocol['expand_neighbors']})
    vector = None
    hybrid_reason = 'not requested; requires explicitly configured real Embedding API'
    if hybrid:
        configured = RetrievalSession(Path(state_dir))
        if configured.config['mode'] != 'hybrid' or not configured.key():
            hybrid_reason = 'hybrid mode / real service credential not configured; not run'
        else:
            vector = RetrievalSession(artifacts / 'hybrid-state')
            vector.configure({**configured.config, 'top_k': protocol['top_k'],
                              'expand_neighbors': protocol['expand_neighbors']}, key=configured.key())
    rows = {'original_query_lexical': [], 'multilingual_lexical': [], 'hybrid_api': []}
    started_at, started = now(), time.monotonic()
    for case in cases:
        units, sources = materialize(case['input'], artifacts / case['id'] / 'documents')
        locations = resolve_gold(case['gold'], sources)
        # Gold remains only in this scorer; runtime retrieves input text/question.
        arms = {'original_query_lexical': baseline(units, case['input']['question'], protocol['top_k'], protocol['max_context_chars']),
                'multilingual_lexical': retrieve(units, case['input']['question'], protocol['max_context_chars'], session=lexical)}
        if vector:
            arms['hybrid_api'] = retrieve(units, case['input']['question'], protocol['max_context_chars'], session=vector)
        for name, observed in arms.items():
            row = {'case_id': case['id'], 'gold_locations': locations, 'evidence': observed['evidence'],
                   'trace': observed['trace'], 'score': score_evidence(observed['evidence'], locations, sources)}
            rows[name].append(row)
            write_json(artifacts / case['id'] / (name + '.json'), row)
    hybrid_rows = [r for r in rows['hybrid_api'] if r['trace']['mode'] == 'hybrid']
    hybrid_result = {'status': 'not_run', 'reason': hybrid_reason, 'metrics': None}
    if vector:
        hybrid_result = {'status': 'completed' if len(hybrid_rows) == len(cases) else 'incomplete',
                         'completed_cases': len(hybrid_rows), 'requested_cases': len(cases),
                         'metrics_real_hybrid_cases_only': aggregate(hybrid_rows),
                         'reason': 'fallback cases excluded from hybrid metrics; inspect per-case trace',
                         'all_attempted_cases_including_fallback': rows['hybrid_api']}
    sources = ['retrieval_benchmark.py', 'retrieval.py', 'evidence.py']
    result = {'benchmark_version': BENCHMARK_VERSION, 'split': split, 'started_at': started_at,
              'ended_at': now(), 'elapsed_seconds': time.monotonic() - started,
              'fixture_sha256': manifest['files'][split + '.json']['sha256'],
              'manifest_sha256': _sha(Path(root) / 'manifest.json'),
              'source_sha256': {name: _sha(Path(__file__).with_name(name)) for name in sources},
              'scope': 'authored synthetic bilingual evidence-location engineering checks',
              'is_model_quality_evaluation': False, 'is_general_optimization_evidence': False,
              'protocol': protocol,
              'arms': {name: {'status': 'completed', 'metrics': aggregate(rows[name]), 'cases': rows[name]}
                       for name in ('original_query_lexical', 'multilingual_lexical')},
              'hybrid_api': hybrid_result,
              'limitations': [
                  'Synthetic tiny English passages and bounded Chinese topic expansion are not real-paper or general semantic retrieval evidence.',
                  'Both lexical arms use the same top-k, context-character budget and disabled neighbor expansion; fallback/skipped vectors never count as real hybrid.',
                  'Gold locations match path, version, coordinate system and full line interval coverage, not chunk IDs.',
                  'An evidence block can cover the gold span while containing irrelevant text; precision measures source coverage, not semantic entailment.',
                  'No-answer cases are excluded from recall/MRR denominators and separately report whether any context was returned.',
                  'Single local timings are diagnostic only; no statistical speed/quality improvement claim.',
                  'Provider monetary cost is unknown whenever an API call was dispatched; usage is copied from actual responses only.',
              ]}
    write_json(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fixed bilingual source-location engineering checks')
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hybrid', action='store_true', help='explicitly include configured real Embedding API')
    parser.add_argument('--state-dir', default='.researchcheck')
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(args.split, args.output, hybrid=args.hybrid, state_dir=args.state_dir)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('Retrieval benchmark: ' + str(error), file=sys.stderr)
        return 1
    print(json.dumps({'output': str(args.output.resolve()), 'split': args.split,
                      'arms': {name: arm['metrics'] for name, arm in result['arms'].items()},
                      'hybrid_api': {k: v for k, v in result['hybrid_api'].items() if k != 'all_attempted_cases_including_fallback'}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
