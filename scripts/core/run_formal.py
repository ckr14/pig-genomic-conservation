"""Formal eight-density analysis of the two frozen public pig archives."""

import argparse
from contextlib import ExitStack
import csv
from functools import reduce
import gzip
from itertools import combinations
import json
import logging
from operator import or_
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from genotypes import cross_identity, quality_control, read_dryad, read_south
from metrics import (DRAW_METRICS, HeldOut, coverage_masks, design_panels, make_folds,
                     molecular_coancestry, pairwise_heterogeneity, seed_for, select_r1, select_r2, site_diversity)


HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[2]
CONFIG = json.loads((HERE / 'design.json').read_text())
EXACT_FIELDS = ['sites', 'random_both_n', 'random_minor_n', 'random_lost_n', 'held_original_he_sum',
                'held_original_he_nei_sum', 'held_original_ho_sum']
METRICS = EXACT_FIELDS + ['both_n', 'minor_n', 'lost_n', 'he_sum', 'he_observed_sites', 'called_n', 'he_nei_sum', 'ho_sum']
RANDOM_SUMS = ['random_he_sum', 'random_he_nei_sum', 'random_ho_sum']
STRATEGIES = ('R1', 'R2', 'R2_tieR1')
STRATUM = ['stratum', 'band']
GROUP = ['cohort', 'population', 'scenario', 'retention_pct', 'eligible_animals', 'selected_animals']
OUTPUTS = {
    'core': 'S08_Fold_panel_core.tsv.gz', 'rare': 'S09_Carrier_and_MAC_population_effects.tsv',
    'group': 'S01_Population_effects.tsv', 'diag': 'S02_Diversity_and_coancestry_diagnostics.tsv.gz',
    'select': 'S03_Individual_inclusion_and_Jaccard.tsv.gz', 'exact': 'S04_Exact_solution_check.tsv',
    'rel': 'S05_Relatedness_and_outlier_flags.tsv', 'qc': 'S06_QC_populations_and_denominators.tsv',
    'rand': 'S07_Exact_and_empirical_random.tsv.gz',
}


def rng(*scope):
    return np.random.default_rng(seed_for(CONFIG['seed'], *scope))


def all_counts(rows, fields):
    return [dict(zip(STRATUM, [components[0][name] for name in STRATUM])) |
            {name: sum(row[name] for row in components) for name in fields} for components in zip(*rows)]


def summarize_draws(rows, draw, k):
    baseline = []
    for j, row in enumerate(rows):
        sites = row['sites']
        values = dict(row)
        for i, name in enumerate(DRAW_METRICS):
            scale = 1 if name == 'lost' else sites * k if name == 'call' else sites
            if not scale:
                continue
            series = draw[:, i, j] / scale
            avg, sd = series.mean(), series.std(ddof=1)
            lo, mid, hi = np.quantile(series, [0.025, 0.5, 0.975])
            values.update({f'mc_{name}_{field}': x for field, x in zip(('mean', 'sd', 'q025', 'q50', 'q975'), (avg, sd, lo, mid, hi))})
            if name in ('both', 'minor', 'lost') and sites:
                error = avg - row[f'random_{name}_n'] / scale
                se = sd / np.sqrt(len(series))
                assert abs(error) <= 6 * se + 1e-10, (row, name, error, se)
                values[f'mc_{name}_z'] = error / se if se else 0.
        baseline.append(values)
    return baseline


def effects(frame):
    tab = frame.copy()
    n = tab.sites.replace(0, np.nan)
    tab['both_rate'] = tab.both_n / n
    tab['random_both_rate'] = tab.random_both_n / n
    tab['both_gain_pp'] = 100 * (tab.both_n - tab.random_both_n) / n
    tab['relative_loss_reduction'] = (tab.both_n - tab.random_both_n) / (tab.sites - tab.random_both_n).replace(0, np.nan)
    tab['minor_rate'] = tab.minor_n / n
    tab['random_minor_rate'] = tab.random_minor_n / n
    tab['minor_gain_pp'] = 100 * (tab.minor_n - tab.random_minor_n) / n
    tab['allele_losses_avoided'] = tab.random_lost_n - tab.lost_n
    tab['he'] = tab.he_sum / n
    tab['random_he'] = tab.random_he_sum / n
    tab['held_original_he'] = tab.held_original_he_sum / n
    tab['he_change_from_original'] = tab.he - tab.held_original_he
    tab['he_gain'] = tab.he - tab.random_he
    for metric in ('he_nei', 'ho'):
        tab[metric] = tab[f'{metric}_sum'] / n
        tab[f'random_{metric}'] = tab[f'random_{metric}_sum'] / n
        tab[f'{metric}_gain'] = tab[metric] - tab[f'random_{metric}']
        tab[f'held_original_{metric}'] = tab[f'held_original_{metric}_sum'] / n
        tab[f'{metric}_change_from_original'] = tab[metric] - tab[f'held_original_{metric}']
    tab['held_call_rate'] = tab.called_n / (n * tab.selected_animals)
    contrast = ['both_rate', 'minor_rate', 'he', 'he_nei', 'ho']
    by_full = GROUP + STRATUM + ['strategy']
    if 'fold' in tab:
        by_full += ['fold']
    full = tab.loc[tab.density.eq('Full'), by_full + contrast].set_index(by_full).add_prefix('full_')
    tab = tab.join(full, on=by_full, validate='m:1')
    tab['loss_vs_full_pp'] = (tab.full_both_rate - tab.both_rate) * 100
    tab['minor_loss_vs_full_pp'] = (tab.full_minor_rate - tab.minor_rate) * 100
    tab['he_loss_vs_full'] = tab.full_he - tab.he
    tab['nei_loss_vs_full'] = tab.full_he_nei - tab.he_nei
    tab['ho_loss_vs_full'] = tab.full_ho - tab.ho
    return tab


def write_frame(frame, handle):
    frame.to_csv(handle, index=False, sep='\t', header=handle.tell() == 0, lineterminator='\n',
                 na_rep='NA', float_format='%.12g')


def observed_f(calls):
    mask = calls >= 0
    known = mask.astype(np.float32)
    p = np.where(mask, calls * 0.5, 0).astype(np.float32)
    q = known - p
    joint = known @ known.T
    assert (joint > 0).all()
    matrix = (p @ p.T + q @ q.T) / joint
    return matrix[np.triu_indices(len(matrix), 1)]


def diversity(calls):
    sample_n = (calls >= 0).sum(axis=0)
    keep = sample_n >= 2
    called = sample_n[keep]
    dosage = np.where(calls >= 0, calls, 0).sum(axis=0)[keep]
    _, nei, ho = site_diversity(dosage, called, (calls[:, keep] == 1).sum(axis=0))
    return float(ho.mean()), float(nei.mean()), int(keep.sum())


def rank_agreement(left, right):
    ranks = rankdata(left)
    centered = ranks - ranks.mean()
    norm = np.linalg.norm(centered)
    return float(centered @ right / norm) if norm else np.nan


def normalized_ranks(values):
    ranks = rankdata(values)
    centered = ranks - ranks.mean()
    return centered / np.linalg.norm(centered)


def exact_indicator(n, k, cases):
    indicator = np.zeros((len(cases), n), dtype=np.float64)
    indicator[np.arange(len(cases))[:, None], cases] = 1
    return indicator


def exact_check(f, chosen, indicator):
    k = len(chosen)
    all_scores = np.einsum('ij,ij->i', indicator @ f, indicator) / k**2
    best = float(all_scores.min())
    heuristic = float(f[np.ix_(chosen, chosen)].mean())
    gap = heuristic - best
    assert gap >= -1e-12
    return {'combinations': len(indicator), 'optimal_F': best, 'heuristic_F': heuristic,
            'gap_F': max(0., gap), 'hits_global_minimum': int(gap < 1e-12)}


def exact_coverage_check(masks, chosen, cases):
    # All C(n, k) subsets are visited, including those after a saturated subset.
    best = max(reduce(or_, (masks[i] for i in case), 0).bit_count() for case in cases)
    heuristic = reduce(or_, (masks[i] for i in chosen), 0).bit_count()
    assert heuristic <= best
    return dict(combinations=len(cases), optimal_coverage=best, heuristic_coverage=heuristic,
                gap_coverage=best - heuristic, hits_global_maximum=int(best == heuristic))


def jaccard_stats(selections, full, n):
    members = np.zeros((len(selections), n), dtype=int)
    members[np.arange(len(members))[:, None], selections] = 1
    k = selections.shape[1]
    shared = members[:, full].sum(axis=1)
    vs_full = shared / (2 * k - shared)
    overlap = (members @ members.T)[np.triu_indices(len(members), k=1)]
    within = overlap / (2 * k - overlap)
    return members.mean(axis=0), vs_full.mean(), np.median(within) if len(within) else np.nan, within.mean() if len(within) else np.nan


def fold_baseline(evaluation, candidates, subsets, k):
    assert k - (~evaluation.observed[candidates]).sum(axis=0).max(initial=0) >= 2
    return evaluation.exact(candidates, k), evaluation.monte_carlo(subsets)


def analyse_population(cohort, group, indexes, folds, exhaustive, writers):
    indexes = indexes[np.argsort(cohort.samples.iloc[indexes].iid.to_numpy(), kind='stable')]
    iids = cohort.samples.iloc[indexes].iid.to_numpy()
    x = cohort.calls[indexes]
    n = len(iids)
    related, distance, flags = pairwise_heterogeneity(x, CONFIG['outlier_mad_multiplier'])
    rel = [dict(cohort=cohort.name, population=group, row_type='population', n=n, iid='', distance=np.nan, flagged=np.nan, **related)]
    rel.extend(dict(cohort=cohort.name, population=group, row_type='individual', n=n, iid=iid,
                    distance=distance[j], flagged=int(flags[j])) for j, iid in enumerate(iids))
    scopes = [('primary', np.arange(n), CONFIG['retention_percent'])]
    if flags.any() and (~flags).sum() >= CONFIG['min_population']:
        scopes.append(('exclude_flags', np.flatnonzero(~flags), [50]))
    core, carrier, random_log, diagnostics, selections, exact, target_log = [], [], [], [], [], [], []
    for branch, candidates, retentions in scopes:
        sample_n = len(candidates)
        for retention in retentions:
            k = (sample_n * retention + 50) // 100
            seed = seed_for(CONFIG['seed'], cohort.name, group, branch, retention, 'random')
            random_rng = np.random.default_rng(seed)
            subsets = np.array([random_rng.choice(candidates, k, replace=False) for _ in range(CONFIG['random_repeats'])])
            for r, subset in enumerate(subsets, 1):
                writers['random'].writerow((cohort.name, group, branch, retention, r, seed, ','.join(iids[subset])))
            exact_cases = tuple(combinations(range(sample_n), k)) if exhaustive and branch == 'primary' and retention == 50 else ()
            indicator = exact_indicator(sample_n, k, np.asarray(exact_cases)) if exact_cases else None
            pooled = {}
            for fold, (hold, panels, chromosomes, ids) in enumerate(folds, 1):
                held = x[:, hold]
                expected = HeldOut(held, CONFIG['held_population_call'])
                evaluations = [('primary' if branch == 'primary' else 'exclude_fixed', expected, candidates, subsets)]
                if branch != 'primary':
                    # Same optimized and random animals. Only the reference universe and genotype indexing change.
                    recode = np.full(n, -1, dtype=int)
                    recode[candidates] = np.arange(sample_n)
                    evaluations.append(('exclude_redefined', HeldOut(held[candidates], CONFIG['held_population_call']),
                                        np.arange(sample_n), recode[subsets]))
                environments = {}
                for name, held_data, available, draws in evaluations:
                    baseline = dict(zip(GROUP, (cohort.name, group, name, retention, sample_n, k)))
                    exact_random, empirical = fold_baseline(held_data, available, draws, k)
                    means = empirical.mean(axis=0)
                    random_sums = {f'random_{metric}_sum': means[DRAW_METRICS.index(metric), 0]
                                   for metric in ('he', 'he_nei', 'ho')}
                    environments[name] = (held_data, baseline, exact_random, random_sums)
                    pooled.setdefault(name, []).append((exact_random, empirical, baseline))
                    random_log.extend(dict(baseline, fold=fold, random_seed=seed, **r)
                                      for r in summarize_draws(exact_random, empirical, k))
                    if retention == 50:
                        writers['targets'].writerow((cohort.name, group, name, fold, ','.join(chromosomes),
                                                     len(held_data.original_mac), ','.join(ids[hold][held_data.mask])))
                        target_log.append(dict(cohort=cohort.name, population=group, row_type='evaluation', metric=f'{name}_fold{fold}_sites',
                                               n=len(held_data.original_mac), detail=','.join(chromosomes)))
                panel_selections = {}
                # Marker-quality diagnostics use pairwise jointly observed genotypes, including valid monomorphic loci.
                do_diagnostics = branch == 'primary' and retention == 50
                if do_diagnostics:
                    held_ref = held[:, (held >= 0).sum(axis=0) >= CONFIG['held_population_call'] * n]
                    held_div = diversity(held_ref)
                    held_rank = normalized_ranks(observed_f(held_ref))
                    full_x = x[:, panels[0][2]]
                    full_div = diversity(full_x)
                    full_rank = normalized_ranks(observed_f(full_x))
                for density, rep, loci, panel_seed in panels:
                    assert not hold[loci].any()
                    design = x[np.ix_(candidates, loci)]
                    poly = int(((design > 0).any(axis=0) & ((design >= 0) & (design < 2)).any(axis=0)).sum())
                    if do_diagnostics:
                        panel_div = diversity(design)
                        pair = observed_f(design)
                        diagnostics.append(dict(cohort=cohort.name, population=group, fold=fold, density=density, panel_rep=rep,
                                                design_n=len(loci), design_poly=poly, ho=panel_div[0], he_nei=panel_div[1], design_div_sites=panel_div[2],
                                                full_ho=full_div[0], full_he_nei=full_div[1], full_div_sites=full_div[2],
                                                held_ho=held_div[0], held_he_nei=held_div[1], held_div_sites=held_div[2],
                                                rho_vs_design_full=rank_agreement(pair, full_rank), rho_vs_held=rank_agreement(pair, held_rank)))
                    coancestry = molecular_coancestry(design)
                    masks = coverage_masks(design)
                    for strategy in STRATEGIES:
                        tie_seed = None
                        if strategy == 'R1':
                            selected, goals = select_r1(design, k, coancestry=coancestry)
                        else:
                            tie_seed = seed_for(CONFIG['seed'], cohort.name, group, branch, retention,
                                                fold, density, rep, f'{strategy}-tiebreak')
                            secondary = coancestry[1] if strategy == 'R2_tieR1' else None
                            selected, goals = select_r2(design, k, np.random.default_rng(tie_seed),
                                                        matrix=secondary, masks=masks)
                        assert len(selected) == len(set(selected)) == k
                        global_i = candidates[selected]
                        writers['optimized'].writerow((cohort.name, group, branch, retention, fold, density, rep,
                                                       strategy, ','.join(iids[global_i]), tie_seed))
                        if branch == 'primary':
                            panel_selections.setdefault((density, strategy), []).append(global_i)
                        if exact_cases and strategy != 'R2_tieR1' and density in CONFIG['exact_densities']:
                            globally = (exact_check(coancestry[1], selected, indicator) if strategy == 'R1'
                                        else exact_coverage_check(masks, selected, exact_cases))
                            exact.append(dict(cohort=cohort.name, population=group, n=n, k=k, fold=fold, density=density,
                                              panel_rep=rep, strategy=strategy, **globally))
                        for name, (target, baseline, ex, random_sums) in environments.items():
                            picked = selected if name == 'exclude_redefined' else global_i
                            observed = target.observed_metrics(picked)
                            assert observed[0]['he_observed_sites'] == ex[0]['sites']
                            label = dict(baseline, fold=fold, strategy=strategy, density=density, panel_rep=rep)
                            core.append(label | ex[0] | observed[0] | goals | random_sums |
                                        dict(design_n=len(loci), design_poly=poly, selected_flagged=int(flags[global_i].sum())))
                            carrier.extend(label | d | o for d, o in zip(ex[1:], observed[1:]))
                if branch == 'primary':
                    for (density, strategy), selected in panel_selections.items():
                        reference = panel_selections[('Full', strategy)][0]
                        frac, match, jaccard_median, jaccard_mean = jaccard_stats(np.array(selected), reference, n)
                        selections.extend(dict(cohort=cohort.name, population=group, fold=fold, density=density, strategy=strategy,
                                               retention_pct=retention, iid=iid, flagged=int(flags[j]), inclusion_frequency=frac[j],
                                               full_selected=int(j in reference), repetitions=len(selected),
                                               mean_Jaccard_vs_Full=match, median_Jaccard_between_panels=jaccard_median,
                                               mean_Jaccard_between_panels=jaccard_mean) for j, iid in enumerate(iids))
            for name, entries in pooled.items():
                analytic = all_counts([entry[0] for entry in entries], EXACT_FIELDS)
                empirical = sum(entry[1] for entry in entries)
                random_log.extend(dict(entries[0][2], fold='pooled', random_seed=seed, **r)
                                  for r in summarize_draws(analytic, empirical, k))

    shape = GROUP + STRATUM + ['density', 'strategy', 'panel_rep']
    core_fold = pd.DataFrame(core)
    pooled_columns = METRICS + RANDOM_SUMS
    group_rep = core_fold.groupby(shape, sort=False, as_index=False)[pooled_columns].sum()
    group_rep = group_rep.join(core_fold.groupby(shape, sort=False)[
        ['design_n', 'design_poly', 'selected_flagged', 'max_possible_coverage', 'is_saturated']].mean(), on=shape)
    group_rep = group_rep.rename(columns={'is_saturated': 'r2_saturation_rate'})
    group_rep = effects(group_rep)
    group_avg = group_rep.groupby(shape[:-1], sort=False, as_index=False).mean(numeric_only=True).drop(columns='panel_rep')
    carrier = pd.DataFrame(carrier).groupby(shape, sort=False, as_index=False)[METRICS].sum()
    n_rare = carrier.sites.replace(0, np.nan)
    carrier['both_rate'] = carrier.both_n / n_rare
    carrier['random_both_rate'] = carrier.random_both_n / n_rare
    carrier['minor_rate'] = carrier.minor_n / n_rare
    carrier['random_minor_rate'] = carrier.random_minor_n / n_rare
    carrier['minor_gain_pp'] = 100 * (carrier.minor_n - carrier.random_minor_n) / n_rare
    carrier['allele_losses_avoided'] = carrier.random_lost_n - carrier.lost_n
    return {'core': effects(core_fold), 'group': group_avg, 'rare': carrier.groupby(shape[:-1], sort=False, as_index=False)
            .mean(numeric_only=True).drop(columns='panel_rep'), 'rel': pd.DataFrame(rel), 'qc': pd.DataFrame(target_log),
            'exact': pd.DataFrame(exact), 'select': pd.DataFrame(selections), 'diag': pd.DataFrame(diagnostics),
            'rand': pd.DataFrame(random_log)}, iids[flags]


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    audit = output / 'Audit'
    audit.mkdir(exist_ok=True)
    supp = output / 'Supplementary'
    supp.mkdir(exist_ok=True)
    stats = []
    logging.info('Frozen settings %s', CONFIG)
    primary, a = quality_control(read_dryad(STAGE), CONFIG, rng('primary-qc'))
    south, b = quality_control(read_south(STAGE), CONFIG, rng('south-qc'))
    assert (primary.calls.shape, south.calls.shape) == ((597, 46236), (123, 22692))
    cross = cross_identity(primary, south, CONFIG, rng('cross-identity'))
    assert cross['tested_pairs'] == 73431 and cross['candidate_pairs'] == 0
    held = make_folds(primary.markers, CONFIG['fold_count'])
    logging.info('Holdout folds %s, cross identity %s', held, cross)
    with ExitStack() as stack:
        files = {key: stack.enter_context(gzip.open(supp / name, 'wt', newline='', encoding='utf-8') if name.endswith('.gz')
                                           else (supp / name).open('w', newline='', encoding='utf-8')) for key, name in OUTPUTS.items()}
        traces = {'panels': ['cohort', 'fold', 'held_chromosomes', 'density', 'rep', 'seed', 'size', 'marker_ids'],
                  'targets': ['cohort', 'population', 'scenario', 'fold', 'held_chromosomes', 'size', 'marker_ids'],
                  'random': ['cohort', 'population', 'branch', 'retention_pct', 'rep', 'seed', 'selected_iids'],
                  'optimized': ['cohort', 'population', 'branch', 'retention_pct', 'fold', 'density', 'rep', 'strategy',
                                'selected_iids', 'tie_seed']}
        writers = {}
        for name, header in traces.items():
            handle = stack.enter_context(gzip.open(audit / f'{name}_trace.tsv.gz', 'wt', newline='', encoding='utf-8'))
            writers[name] = csv.writer(handle, delimiter='\t', lineterminator='\n')
            writers[name].writerow(header)
        qc = pd.DataFrame(a + b + [dict(cohort='cross', row_type='cross_identity', population='', metric=k, n=v, detail='') for k, v in cross.items()])
        write_frame(qc, files['qc'])
        for cohort, expected_count in [(primary, (498, 28, 21)), (south, (123, 4, 1))]:
            groups = [(group, index) for group, index in cohort.samples.groupby('population', sort=True).indices.items()
                      if len(index) >= CONFIG['min_population']]
            assert (sum(len(i) for _, i in groups), len(groups)) == expected_count[:2]
            exact = {a for a, i in sorted(groups, key=lambda pair: (len(pair[1]), pair[0]))[:CONFIG['exact_targets']] if 15 <= len(i) <= 16}
            if cohort.name == '30tk6':
                assert len(exact) == 4
            ids = cohort.markers.marker.to_numpy()
            folds = []
            for fold, chrs in enumerate(held, 1):
                block = cohort.markers.chr.isin(chrs).to_numpy()
                panels = design_panels(cohort.markers, block, CONFIG, seed_for(CONFIG['seed'], cohort.name, fold, 'panels'))
                for density, rep, panel, seed in panels:
                    writers['panels'].writerow((cohort.name, fold, ','.join(chrs), density, rep, seed, len(panel), ','.join(ids[panel])))
                folds.append((block, panels, chrs, ids))
            flags_n = 0
            for group, indexes in groups:
                frames, flags = analyse_population(cohort, group, indexes, folds, cohort.name == '30tk6' and group in exact, writers)
                flags_n += len(flags)
                for key, frame in frames.items():
                    if not frame.empty:
                        if key == 'qc':
                            frame = frame.reindex(columns=qc.columns)
                        write_frame(frame, files[key])
                stats.append((cohort.name, group, len(indexes), len(flags)))
                logging.info('Completed %s %s n=%s flags=%s', cohort.name, group, len(indexes), len(flags))
            assert flags_n == expected_count[2]
    logging.info('Completed formal output for %d populations.', len(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', stream=sys.stdout)
    run(args.output.resolve())
