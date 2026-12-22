"""Small deterministic checks for the metrics and selection implementation."""

from itertools import combinations
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from metrics import HeldOut, design_panels, make_folds, molecular_coancestry, select_r1, select_r2
from run_formal import exact_coverage_check
from metrics import coverage_masks


class GateChecks(unittest.TestCase):
    def setUp(self):
        self.calls = np.array([[0, 1, 2, 0, -1], [2, 0, 2, 0, -1], [1, -1, 0, 0, -1],
                               [0, 1, -1, 2, -1], [2, 2, 0, -1, -1], [0, 0, 0, 1, -1]])

    def test_molecular_coancestry_and_missing(self):
        p, f, missing = molecular_coancestry(self.calls)
        self.assertEqual(missing, 1)
        self.assertAlmostEqual(p[2, 1], (0.5 + 0 + 0.5 + 1 + 0) / 5)
        manual = np.array([[np.mean([a * b + (1 - a) * (1 - b) for a, b in zip(left, right)])
                            for right in p] for left in p])
        np.testing.assert_allclose(f, manual, atol=1e-13)
        chosen, result = select_r1(self.calls, 3)
        self.assertEqual(len(set(chosen)), 3)
        self.assertLessEqual(result['final_objective'], result['initial_objective'])
        self.assertLess(result['design_he_identity_error'], 1e-12)
        np.testing.assert_array_equal(chosen, select_r1(self.calls, 3)[0])
        for out in chosen:
            for other in set(range(len(self.calls))) - set(chosen):
                trial = np.where(chosen == out, other, chosen)
                self.assertGreaterEqual(f[np.ix_(trial, trial)].mean() + 1e-12, result['final_objective'])

    def test_observed_coverage(self):
        chosen, result = select_r2(self.calls, 3, np.random.default_rng(42))
        self.assertEqual(len(set(chosen)), 3)
        self.assertGreaterEqual(result['final_objective'], result['initial_objective'])
        np.testing.assert_array_equal(chosen, select_r2(self.calls, 3, np.random.default_rng(42))[0])
        observed = set()
        for animal in chosen:
            for marker, genotype in enumerate(self.calls[animal]):
                alleles = {-1: (), 0: (0,), 1: (0, 1), 2: (1,)}[genotype]
                observed.update((marker, allele) for allele in alleles)
        self.assertEqual(len(observed), result['final_objective'])
        self.assertTrue(all(marker != 4 for marker, _ in observed))
        cases = tuple(combinations(range(len(self.calls)), 3))
        exact = exact_coverage_check(coverage_masks(self.calls), chosen, cases)
        states = {-1: (), 0: (0,), 1: (0, 1), 2: (1,)}
        manual_optimum = max(len({(marker, allele) for i in case for marker, value in enumerate(self.calls[i])
                                  for allele in states[value]}) for case in cases)
        self.assertEqual(exact['combinations'], len(cases))
        self.assertEqual(exact['heuristic_coverage'], len(observed))
        self.assertEqual(exact['optimal_coverage'], manual_optimum)

    def test_coverage_tie_rules(self):
        def coverage(calls, idx):
            s = calls[idx]
            return int((s > 0).any(axis=0).sum() + ((s >= 0) & (s < 2)).any(axis=0).sum())

        _, f, _ = molecular_coancestry(self.calls)
        for matrix in (None, f):
            chosen, result = select_r2(self.calls, 3, np.random.default_rng(71), matrix=matrix)
            self.assertEqual(result['max_possible_coverage'], coverage(self.calls, np.arange(len(self.calls))))
            self.assertEqual(result['is_saturated'], int(result['final_objective'] == result['max_possible_coverage']))
            for leave in chosen:
                for take in set(range(len(self.calls))) - set(chosen):
                    trial = np.where(chosen == leave, take, chosen)
                    trial_coverage = coverage(self.calls, trial)
                    self.assertLessEqual(trial_coverage, result['final_objective'])
                    if matrix is not None and trial_coverage == result['final_objective']:
                        self.assertGreaterEqual(f[np.ix_(trial, trial)].mean() + 1e-12, f[np.ix_(chosen, chosen)].mean())
        symmetric = np.ones((6, 3), dtype=int)
        _, equal_f, _ = molecular_coancestry(symmetric)
        for matrix in (None, equal_f):
            choices = [select_r2(symmetric, 3, np.random.default_rng(i), matrix=matrix)[0] for i in range(100)]
            self.assertGreater(len({tuple(s) for s in choices}), 15)
            counts = np.bincount(np.concatenate(choices), minlength=len(symmetric))
            self.assertTrue(((counts > 30) & (counts < 70)).all())

    def test_random_with_missing(self):
        held = HeldOut(self.calls, 0.65)
        for k in (3, 4):
            subset = np.array(list(combinations(range(len(self.calls)), k)))
            expectation = held.exact(np.arange(len(self.calls)), k)[0]
            metrics = [held.observed_metrics(i)[0] for i in subset]
            draws = held.monte_carlo(subset)
            for index, label in enumerate(('both', 'minor', 'lost')):
                exact = expectation[f'random_{label}_n']
                self.assertAlmostEqual(exact, np.mean([row[f'{label}_n'] for row in metrics]))
                self.assertAlmostEqual(exact, draws[:, index, 0].mean())
            # Direct arithmetic on observed calls, with variable site-level denominators.
            for j, selected in enumerate(subset):
                v = held.calls[selected]
                called = (v >= 0).sum(axis=0)
                p = np.maximum(v, 0).sum(axis=0) / (2 * called)
                nei = (2 * p * (1 - p) * 2 * called / (2 * called - 1)).sum()
                ho = ((v == 1).sum(axis=0) / called).sum()
                np.testing.assert_allclose(draws[j, 5:, 0], [nei, ho], atol=1e-6, rtol=0)
                self.assertAlmostEqual(metrics[j]['he_nei_sum'], nei)
                self.assertAlmostEqual(metrics[j]['ho_sum'], ho)

    def test_marker_separation_and_seeds(self):
        config = json.loads((Path(__file__).parent / 'design.json').read_text())
        markers = pd.DataFrame({'chr': np.repeat([str(i) for i in range(1, 19)], 1000)})
        folds = make_folds(markers, 3)
        self.assertEqual(sum(map(len, folds)), 18)
        self.assertEqual(len({chrom for fold in folds for chrom in fold}), 18)
        for fold in folds:
            hold = markers.chr.isin(fold).to_numpy()
            first = design_panels(markers, hold, config, 42)
            second = design_panels(markers, hold, config, 42)
            for left, right in zip(first, second):
                np.testing.assert_array_equal(left[2], right[2])
                self.assertFalse(hold[left[2]].any())
        # Replacing all held genotypes leaves each optimizer input and selection unchanged.
        x = np.tile(self.calls, 1000)[:, :len(markers)]
        x = np.resize(x, (len(self.calls), len(markers)))
        altered = x.copy()
        altered[:, hold] = 2
        for solve in (select_r1, lambda calls, k: select_r2(calls, k, np.random.default_rng(12)),
                      lambda calls, k: select_r2(calls, k, np.random.default_rng(12), matrix=molecular_coancestry(calls)[1])):
            np.testing.assert_array_equal(solve(x[:, first[1][2]], 3)[0], solve(altered[:, first[1][2]], 3)[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
