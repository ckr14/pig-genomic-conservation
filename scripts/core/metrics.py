"""Selection operators and held-out metrics for Gate 1."""

from math import comb
import hashlib
from functools import reduce
from operator import or_

import numpy as np


def seed_for(seed, *scope):
    key = '|'.join(map(str, (seed, *scope))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')


def select_r1(calls, k, *, coancestry=None):
    p, matrix, missing_loci = molecular_coancestry(calls) if coancestry is None else coancestry
    n = len(p)
    selected = []
    available = set(range(n))
    diagonal = np.diag(matrix)
    for _ in range(k):
        cost = diagonal + 2 * matrix[:, selected].sum(axis=1)
        add = min(sorted(available), key=lambda i: cost[i])
        available.remove(add)
        selected.append(add)
    before = matrix[np.ix_(selected, selected)].sum()
    while available:
        inside = np.array(sorted(selected))
        outside = np.array(sorted(available))
        removed = diagonal[inside] - 2 * matrix[np.ix_(inside, inside)].sum(axis=1)
        added = diagonal[outside] + 2 * matrix[np.ix_(outside, inside)].sum(axis=1)
        delta = removed[:, None] + added - 2 * matrix[np.ix_(inside, outside)]
        i, j = np.unravel_index(delta.argmin(), delta.shape)
        if delta[i, j] >= -1e-12:
            break
        leave, take = int(inside[i]), int(outside[j])
        selected.remove(leave)
        selected.append(take)
        available.remove(take)
        available.add(leave)
    selected = np.array(sorted(selected))
    objective = matrix[np.ix_(selected, selected)].mean()
    allele_frequency = p[selected].mean(axis=0)
    expected_he = np.mean(2 * allele_frequency * (1 - allele_frequency))
    assert abs(objective + expected_he - 1) < 1e-12
    assert objective <= before / k**2 + 1e-12 and len(np.unique(selected)) == k
    return selected, dict(initial_objective=before / k**2, final_objective=objective,
                          design_completely_missing=missing_loci, design_he_identity_error=abs(objective + expected_he - 1))


def molecular_coancestry(calls):
    observed = calls >= 0
    seen = observed.any(axis=0)
    assert seen.any()
    p = calls[:, seen].astype(np.float64) / 2
    observed = observed[:, seen]
    average = np.where(observed, p, 0).sum(axis=0) / observed.sum(axis=0)
    p = np.where(observed, p, average)
    other = 1 - p
    matrix = (p @ p.T + other @ other.T) / p.shape[1]
    assert np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(matrix).min() >= -1e-10
    return p, matrix, int((~seen).sum())


def coverage_masks(calls):
    first = (calls >= 0) & (calls < 2)
    second = calls > 0
    observed_alleles = np.concatenate([first, second], axis=1)
    return [int.from_bytes(row.tobytes(), 'little') for row in np.packbits(observed_alleles, axis=1)]


def select_r2(calls, k, rng, *, matrix=None, masks=None):
    """Maximize observed coverage, optionally breaking coverage ties by minimum F."""
    masks = coverage_masks(calls) if masks is None else masks
    max_possible = reduce(or_, masks, 0).bit_count()
    selected, available = [], set(range(len(calls)))
    covered = 0
    atol = 1e-12
    for _ in range(k):
        ordered = np.array(sorted(available))
        scores = np.array([(covered | masks[i]).bit_count() for i in ordered])
        tied = ordered[scores == scores.max()]
        if matrix is not None and len(tied) > 1:
            costs = matrix[tied, tied] + 2 * matrix[np.ix_(tied, selected)].sum(axis=1)
            tied = tied[costs <= costs.min() + atol * (len(selected) + 1)**2]
        add = int(rng.choice(tied)) if len(tied) > 1 else int(tied[0])
        selected.append(add)
        available.remove(add)
        covered |= masks[add]
    before = covered.bit_count()
    score = before
    while available and (score < max_possible or matrix is not None):
        selected.sort()
        outside = sorted(available)
        prefix, suffix = [0] * (k + 1), [0] * (k + 1)
        for j, i in enumerate(selected):
            prefix[j + 1] = prefix[j] | masks[i]
        for j in range(k - 1, -1, -1):
            suffix[j] = suffix[j + 1] | masks[selected[j]]
        scores = np.array([[(remaining | masks[i]).bit_count() for i in outside]
                           for remaining in (prefix[j] | suffix[j + 1] for j in range(k))])
        best_score = int(scores.max())
        if best_score < score or (best_score == score and matrix is None):
            break
        pairs = np.argwhere(scores == best_score)
        if matrix is not None:
            inside, outside_array = np.array(selected), np.array(outside)
            removed = matrix[inside, inside] - 2 * matrix[np.ix_(inside, inside)].sum(axis=1)
            added = matrix[outside_array, outside_array] + 2 * matrix[np.ix_(outside_array, inside)].sum(axis=1)
            slots, entrants = pairs.T
            cost = (removed[slots] + added[entrants] - 2 * matrix[inside[slots], outside_array[entrants]]) / k**2
            minimum = cost.min()
            if best_score == score and minimum >= -atol:
                break
            tied = cost <= minimum + atol
            if best_score == score:
                tied &= cost < -atol
            pairs = pairs[tied]
        slot, entry = pairs[rng.integers(len(pairs))] if len(pairs) > 1 else pairs[0]
        add = outside[entry]
        available.remove(add)
        available.add(selected[slot])
        selected[slot], score = add, best_score
    assert score >= before and len(set(selected)) == k
    assert score == (calls[selected] > 0).any(axis=0).sum() + ((calls[selected] >= 0) & (calls[selected] < 2)).any(axis=0).sum()
    return np.array(sorted(selected)), dict(initial_objective=before, final_objective=score,
                                            design_completely_missing=int(np.all(calls < 0, axis=0).sum()),
                                            design_he_identity_error=np.nan, max_possible_coverage=max_possible,
                                            is_saturated=int(score == max_possible))


def design_panels(markers, hold, config, seed):
    design = np.flatnonzero(~hold)
    p = markers.chr.iloc[design].to_numpy()
    groups = [design[p == chrom] for chrom in dict.fromkeys(p)]
    panels = [('Full', 0, design, None)]
    for density in config['densities']:
        expected = np.array([len(group) for group in groups]) * density / len(design)
        quota = expected.astype(int)
        quota[np.argsort(-(expected - quota), kind='stable')[:density - quota.sum()]] += 1
        for rep in range(1, config['panel_repeats'] + 1):
            local_seed = seed_for(seed, density, rep)
            rng = np.random.default_rng(local_seed)
            panel = []
            for group, target in zip(groups, quota):
                if target:
                    edges = np.linspace(0, len(group), num=target + 1, dtype=int)
                    panel.extend(group[rng.integers(edges[:-1], edges[1:])])
            selected = np.array(panel, dtype=int)
            assert len(selected) == density and len(np.unique(selected)) == density and not hold[selected].any()
            panels.append((str(density), rep, selected, local_seed))
    return panels


def make_folds(markers, n_folds):
    counts = markers.chr.value_counts()
    folds, totals = [[] for _ in range(n_folds)], np.zeros(n_folds, dtype=int)
    for chrom in sorted(counts.index, key=lambda c: (-counts[c], int(c))):
        fold = int(totals.argmin())
        folds[fold].append(chrom)
        totals[fold] += counts[chrom]
    return [sorted(chrs, key=int) for chrs in folds]


DRAW_METRICS = ('both', 'minor', 'lost', 'he', 'call', 'he_nei', 'ho')


def site_diversity(dose, called, heterozygotes):
    """Sum-ready estimates for observed diploids on a fixed evaluation universe."""
    assert (called >= 2).all(), 'At least two observed diploids are required per held site'
    frequency = dose / (2 * called)
    he = 2 * frequency * (1 - frequency)
    return he, he * (2 * called) / (2 * called - 1), heterozygotes / called


class HeldOut:
    """Fixed polymorphic target and observed minor allele orientation for a population and fold."""

    def __init__(self, calls, min_call):
        observed = calls >= 0
        total = observed.sum(axis=0)
        dose = np.where(observed, calls, 0).sum(axis=0)
        self.mask = (total >= min_call * len(calls)) & (dose > 0) & (dose < 2 * total)
        filtered = calls[:, self.mask]
        flip = dose[self.mask] > total[self.mask]
        self.calls = np.where((filtered >= 0) & flip, 2 - filtered, filtered).astype(np.int8)
        self.observed = self.calls >= 0
        self.dose = np.where(self.observed, self.calls, 0)
        self.heterozygotes = self.calls == 1
        self.original_mac = self.dose.sum(axis=0)
        self.carriers = (self.dose > 0).sum(axis=0)
        self.he_per_site, self.he_nei_per_site, self.ho_per_site = site_diversity(
            self.original_mac, self.observed.sum(axis=0), self.heterozygotes.sum(axis=0))
        self.original_he = float(self.he_per_site.mean())
        self.bins = [('All', 'all', np.ones(len(self.original_mac), dtype=bool))]
        for label, lo, hi in [('1', 1, 1), ('2', 2, 2), ('3-5', 3, 5), ('6+', 6, np.inf)]:
            self.bins.extend([('carriers', label, (self.carriers >= lo) & (self.carriers <= hi)),
                              ('MAC', label, (self.original_mac >= lo) & (self.original_mac <= hi))])

    def exact(self, candidates, k):
        call = self.calls[candidates]
        n = len(call)
        c = (call > 0).sum(axis=0)
        j = ((call >= 0) & (call < 2)).sum(axis=0)
        missing = (call < 0).sum(axis=0)
        denominator = comb(n, k)
        no_carrier = np.array([comb(n - i, k) / denominator for i in range(n + 1)])
        minor_missing, major_missing = no_carrier[c], no_carrier[j]
        both = 1 - minor_missing - major_missing + no_carrier[n - missing]
        result = []
        for label, band, mask in self.bins:
            result.append(dict(stratum=label, band=band, sites=int(mask.sum()), random_both_n=float(both[mask].sum()),
                               random_minor_n=float((1 - minor_missing[mask]).sum()),
                               random_lost_n=float((minor_missing[mask] + major_missing[mask]).sum()),
                               held_original_he_sum=float(self.he_per_site[mask].sum()),
                               held_original_he_nei_sum=float(self.he_nei_per_site[mask].sum()),
                               held_original_ho_sum=float(self.ho_per_site[mask].sum())))
        return result

    def observed_metrics(self, selected):
        dose = self.dose[selected].sum(axis=0)
        called = self.observed[selected].sum(axis=0)
        minor, major = dose > 0, dose < 2 * called
        he, he_nei, ho = site_diversity(dose, called, self.heterozygotes[selected].sum(axis=0))
        result = []
        for _, _, mask in self.bins:
            size = int(mask.sum())
            result.append(dict(both_n=int((minor & major & mask).sum()), minor_n=int((minor & mask).sum()),
                               lost_n=2 * size - int((minor & mask).sum()) - int((major & mask).sum()),
                               he_sum=float(he[mask].sum()), he_observed_sites=int(((called > 0) & mask).sum()),
                               he_nei_sum=float(he_nei[mask].sum()), ho_sum=float(ho[mask].sum()),
                               called_n=int(called[mask].sum())))
        return result

    def monte_carlo(self, subsets):
        reps, k = subsets.shape
        selector = np.zeros((reps, len(self.calls)), dtype=np.float32)
        selector[np.arange(reps)[:, None], subsets] = 1
        bin_matrix = np.column_stack([mask for _, _, mask in self.bins]).astype(np.float32)
        measure = np.zeros((reps, len(DRAW_METRICS), len(self.bins)), dtype=np.float64)
        for start in range(0, self.calls.shape[1], 2048):
            block = slice(start, start + 2048)
            dose = selector @ self.dose[:, block].astype(np.float32)
            called = selector @ self.observed[:, block].astype(np.float32)
            minor, major = dose > 0, dose < 2 * called
            heterozygotes = selector @ self.heterozygotes[:, block].astype(np.float32)
            he, he_nei, ho = site_diversity(dose, called, heterozygotes)
            vectors = [(minor & major).astype(np.float32), minor.astype(np.float32),
                       2 - minor.astype(np.float32) - major, he, called, he_nei, ho]
            for j, count in enumerate(vectors):
                measure[:, j] += count @ bin_matrix[block]
        return measure


def describe_monte_carlo(exact, draws, k):
    records = []
    for j, record in enumerate(exact):
        values = dict(record)
        size = record['sites']
        for metric, raw in zip(DRAW_METRICS, draws[:, :, j].T):
            multiplier = 1 if metric == 'lost' else size * k if metric == 'call' else size
            series = raw / multiplier if multiplier else np.full(len(draws), np.nan)
            quantiles = np.quantile(series, [0.025, 0.5, 0.975])
            values.update({f'random_mc_{metric}_{q}': float(x) for q, x in zip(('q025', 'q50', 'q975'), quantiles)})
            mean, sd = series.mean(), series.std(ddof=1)
            values.update({f'random_mc_{metric}_mean': mean, f'random_mc_{metric}_sd': sd})
            if metric in ('both', 'minor', 'lost') and size:
                error = mean - record[f'random_{metric}_n'] / multiplier
                standard_error = sd / np.sqrt(len(draws))
                values[f'random_mc_{metric}_z'] = error / standard_error if standard_error else 0.0
                assert abs(error) <= 6 * standard_error + 1e-10, (record, metric, error, standard_error)
        records.append(values)
    return records


def pairwise_heterogeneity(calls, mad_multiplier):
    x, y = np.triu_indices(len(calls), k=1)
    ibs = np.eye(len(calls))
    f_observed = np.empty(len(x))
    jointly_called = np.empty(len(x), dtype=int)
    for j, (a, b) in enumerate(zip(x, y)):
        joint = (calls[a] >= 0) & (calls[b] >= 0)
        p, q = calls[[a, b]][:, joint] / 2
        f_observed[j] = np.mean(p * q + (1 - p) * (1 - q))
        jointly_called[j] = joint.sum()
        ibs[a, b] = ibs[b, a] = 1 - np.abs(calls[a, joint] - calls[b, joint]).mean() / 2
    distances = (1 - ibs).sum(axis=1) / (len(calls) - 1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    threshold = median + mad_multiplier * 1.4826 * mad
    flagged = (distances > threshold) if mad > 0 else np.zeros(len(calls), dtype=bool)
    return dict(f_offdiag_mean=f_observed.mean(), f_offdiag_sd=f_observed.std(ddof=1),
                f_offdiag_q05=np.quantile(f_observed, 0.05), f_offdiag_q95=np.quantile(f_observed, 0.95),
                ibs_offdiag_sd=ibs[x, y].std(ddof=1), n_pairwise=len(x), min_joint_sites=int(jointly_called.min()),
                median_joint_sites=float(np.median(jointly_called)), outlier_threshold=threshold,
                distance_mad=mad, n_flagged=int(flagged.sum())), distances, flagged
