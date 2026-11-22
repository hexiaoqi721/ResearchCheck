import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.retrieval_benchmark import (DEFAULT_EVALS, aggregate, baseline, covers,
    literal_location_checks, load_cases, materialize, resolve_gold, score_evidence)


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_locked_fixture_hashes_and_runtime_input_separation(self):
        cases, manifest = load_cases('dev')
        self.assertEqual(len(cases), 6)
        self.assertEqual(manifest['protocol']['top_k'], 4)
        self.assertFalse(manifest['protocol']['expand_neighbors'])
        with tempfile.TemporaryDirectory() as directory:
            units, sources = materialize(cases[0]['input'], directory)
            self.assertTrue(units)
            for path in Path(directory).rglob('*.md'):
                self.assertNotIn('"gold"', path.read_text())
                self.assertNotIn('line_start', path.read_text())
            self.assertEqual(set(sources), {'paper.md', 'other.md'})

    def test_changed_fixture_rejected_before_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'evals'
            shutil.copytree(str(DEFAULT_EVALS), str(root))
            path = root / 'dev.json'
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'fixture hash mismatch'):
                load_cases('dev', root)

    def test_location_scorer_uses_identity_and_interval_not_id(self):
        unit = {'id': 'old-chunk', 'path': '/paper.md', 'version': 'sha',
                'locator': {'coordinate_system': 'source_lines', 'line_start': 3, 'line_end': 9}}
        gold = {'path': '/paper.md', 'version': 'sha', 'coordinate_system': 'source_lines',
                'line_start': 5, 'line_end': 7}
        self.assertTrue(covers(unit, gold))
        self.assertTrue(covers(dict(unit, id='expanded-new-id'), gold))
        self.assertFalse(covers(dict(unit, version='other-version'), gold))
        self.assertFalse(covers(dict(unit, path='/other.md'), gold))
        partial = copy.deepcopy(unit)
        partial['locator']['line_end'] = 6
        self.assertFalse(covers(partial, gold))
        partial['locator']['line_end'] = 9
        partial['locator']['coordinate_system'] = 'page_text_lines'
        self.assertFalse(covers(partial, gold))

    def test_recalled_span_still_requires_literal_source_integrity(self):
        cases, _ = load_cases('dev')
        with tempfile.TemporaryDirectory() as directory:
            units, sources = materialize(cases[0]['input'], directory)
            gold = resolve_gold(cases[0]['gold'], sources)
            evidence = [u for u in units if covers(u, gold[0])]
            score = score_evidence(evidence, gold, sources)
            self.assertEqual(score['gold_hits'], 1)
            self.assertEqual(score['reciprocal_rank'], 1)
            self.assertTrue(all(score['literal_location_checks']))
            tampered = dict(evidence[0], text='forged quotation')
            self.assertEqual(literal_location_checks([tampered], sources), [False])

    def test_unknown_cases_are_not_perfect_recall_and_cost_is_not_invented(self):
        positive = {'score': {'gold_count': 1, 'gold_hits': 0, 'returned_count': 0,
                             'relevant_returned': 0, 'reciprocal_rank': 0,
                             'unanswerable_nonempty': None, 'literal_location_checks': []},
                    'trace': {'context_chars': 0, 'elapsed_seconds': .1, 'calls': 0, 'usage': []}}
        unknown = copy.deepcopy(positive)
        unknown['score'].update(gold_count=0, unanswerable_nonempty=False)
        unknown['trace'].update(calls=1, usage=[None])
        metrics = aggregate([positive, unknown])
        self.assertEqual(metrics['gold_source_recall']['gold_locations'], 1)
        self.assertEqual(metrics['gold_source_recall']['value'], 0)
        self.assertEqual(metrics['mrr_positive_cases']['positive_cases'], 1)
        self.assertIsNone(metrics['returned_source_precision']['value'])
        self.assertIsNone(metrics['actual_api_cost'])
        self.assertEqual(metrics['api_calls_dispatched'], 1)
        self.assertIsNone(metrics['semantic_evidence_support'])

    def test_baseline_has_same_count_and_character_limits(self):
        cases, _ = load_cases('dev')
        with tempfile.TemporaryDirectory() as directory:
            units, sources = materialize(cases[0]['input'], directory)
            result = baseline(units, 'dataset method', top_k=1, max_chars=100)
            self.assertLessEqual(len(result['evidence']), 1)
            self.assertLessEqual(result['trace']['context_chars'], 100)
            self.assertEqual(result['trace']['calls'], 0)

    def test_materializer_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                materialize({'documents': [{'id': '../outside.md', 'text': 'not allowed'}]}, directory)


if __name__ == '__main__':
    unittest.main()
