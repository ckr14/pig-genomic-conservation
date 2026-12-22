"""Compare cohort-MAF and uniform panels on the frozen P0 holdouts."""

import csv
import gzip

import numpy as np
import pandas as pd

from genotypes import quality_control, read_dryad, read_south
from metrics import (HeldOut, coverage_masks, design_panels, make_folds,
                     molecular_coancestry, seed_for, select_r1, select_r2)
from run_formal import CONFIG, HERE, STAGE, STRATEGIES, rng
from summarize_formal import load, save


DENSITIES = (250, 500, 1000, 3000)
DENSITIES_TEXT = tuple(map(str, DENSITIES))
REPEATS = CONFIG['panel_repeats']
RETENTION = 50
KEYS = ['cohort', 'population', 'density', 'strategy']
METRICS = {
    'design_poly': 'SNPs',
    'both_gain_pp': 'pp',
    'loss_vs_full_pp': 'pp',
    'gain_retained_pct': 'pp of Full gain',
    'he_nei_gain': 'heterozygosity fraction',
    'carrier_1_minor_rate_pp': 'pp',
    'carrier_2_minor_rate_pp': 'pp',
}
COUNTS = ['sites', 'sites_carrier_1', 'sites_carrier_2']


def design_bins(markers, design, density):
    """Use the frozen proportional chromosome quotas and equal-count physical bins."""
    chromosomes = markers.chr.to_numpy()[design]
    groups = [design[chromosomes == chrom] for chrom in dict.fromkeys(chromosomes)]
    expected = np.array([len(group) for group in groups]) * density / len(design)
    quota = expected.astype(int)
    quota[np.argsort(-(expected - quota), kind='stable')[:density - quota.sum()]] += 1
    bins = []
    for group, target in zip(groups, quota):
        assert target <= len(group)
        assert (np.diff(markers.pos.to_numpy()[group]) > 0).all()
        if target:
            edges = np.linspace(0, len(group), num=target + 1, dtype=int)
            bins.extend(group[left:right] for left, right in zip(edges[:-1], edges[1:]))
    assert len(bins) == density
    return bins


def make_maf_panels(cohort, folds, reference, writer):
    markers = cohort.markers
    ids = markers.marker.to_numpy()
    designs = []
    for fold, chromosomes in enumerate(folds, 1):
        hold = markers.chr.isin(chromosomes).to_numpy()
        design = np.flatnonzero(~hold)
        calls = cohort.calls[:, design]
        called = (calls >= 0).sum(axis=0)
        dose = np.maximum(calls, 0).sum(axis=0)
        minor = np.minimum(dose, 2 * called - dose)
        # MAF values exist only for this fold's design chromosomes.
        maf = np.full(len(ids), np.nan)
        maf[design] = minor / (2 * called)
        eligible = np.zeros(len(ids), dtype=bool)
        eligible[design] = 5 * minor >= 2 * called
        p0 = reference.loc[cohort.name, fold]
        assert ','.join(ids[design]) == p0.loc['Full', 0].marker_ids
        assert p0.held_chromosomes.eq(','.join(chromosomes)).all()
        uniform = {(int(density), rep): panel for density, rep, panel, _ in design_panels(
            markers, hold, CONFIG | {'densities': DENSITIES}, seed_for(CONFIG['seed'], cohort.name, fold, 'panels'))
            if density != 'Full'}
        panels = []
        for density in DENSITIES:
            bins = design_bins(markers, design, density)
            options = []
            fallback = 0
            for b in bins:
                passing = b[eligible[b]]
                if not len(passing):
                    passing = b[maf[b] == maf[b].max()]
                    fallback += 1
                options.append(passing)
            sizes = np.array([len(pool) for pool in options])
            lower = np.array([b[0] for b in bins])
            upper = np.array([b[-1] for b in bins])
            for rep in range(1, REPEATS + 1):
                previous = uniform[density, rep]
                assert ','.join(ids[previous]) == p0.loc[str(density), rep].marker_ids
                assert ((previous >= lower) & (previous <= upper)).all()
                seed = seed_for(CONFIG['seed'], cohort.name, fold, 'high_maf_bin', density, rep)
                index = np.random.default_rng(seed).integers(sizes)
                panel = np.array([pool[i] for pool, i in zip(options, index)])
                assert len(panel) == len(np.unique(panel)) == density
                assert not hold[panel].any()
                assert ((panel >= lower) & (panel <= upper)).all()
                assert (~eligible[panel]).sum() == fallback
                panels.append((str(density), rep, panel))
                writer.writerow((cohort.name, fold, ','.join(chromosomes), len(cohort.samples), density, rep,
                                 seed, fallback, f'{maf[panel].mean():.12g}', f'{maf[previous].mean():.12g}',
                                 ','.join(ids[panel])))
        designs.append((hold, panels))
    return designs


def evaluate_population(cohort, population, indices, designs, targets, random):
    iids = cohort.samples.iloc[indices].iid.to_numpy()
    x = cohort.calls[indices[np.argsort(iids, kind='stable')]]
    n = len(x)
    k = (n * RETENTION + 50) // 100
    ids = cohort.markers.marker.to_numpy()
    rows = []
    for fold, (hold, panels) in enumerate(designs, 1):
        held = HeldOut(x[:, hold], CONFIG['held_population_call'])
        assert ','.join(ids[hold][held.mask]) == targets.loc[cohort.name, population, fold].marker_ids
        baseline = random.loc[cohort.name, population, str(fold)]
        assert baseline.eligible_animals.eq(n).all() and baseline.selected_animals.eq(k).all()
        checks = ['sites', 'random_both_n', 'random_minor_n', 'random_lost_n', 'held_original_he_nei_sum']
        for item in held.exact(np.arange(n), k):
            previous = baseline.loc[item['stratum'], item['band']]
            np.testing.assert_allclose([item[c] for c in checks], previous[checks].to_numpy(dtype=float),
                                       rtol=1e-11, atol=1e-9)
        strata = {(stratum, band): i for i, (stratum, band, _) in enumerate(held.bins)}
        for density, rep, loci in panels:
            design = x[:, loci]
            polymorphic = ((design > 0).any(axis=0) & ((design >= 0) & (design < 2)).any(axis=0)).sum()
            coancestry = molecular_coancestry(design)
            masks = coverage_masks(design)
            for strategy in STRATEGIES:
                if strategy == 'R1':
                    selected, _ = select_r1(design, k, coancestry=coancestry)
                else:
                    # Share the optimizer seed for the matched P0 uniform replicate.
                    solver_rng = rng(cohort.name, population, 'primary', RETENTION, fold, density, rep, f'{strategy}-tiebreak')
                    secondary = coancestry[1] if strategy == 'R2_tieR1' else None
                    selected, _ = select_r2(design, k, solver_rng, matrix=secondary, masks=masks)
                assert len(selected) == len(np.unique(selected)) == k
                observed = held.observed_metrics(selected)
                overall = observed[0]
                one, two = [observed[strata['carriers', str(c)]] for c in (1, 2)]
                rows.append(dict(cohort=cohort.name, population=population, density=density, strategy=strategy,
                                 panel_rep=rep, both_n=overall['both_n'], he_nei_sum=overall['he_nei_sum'],
                                 carrier_1_minor_n=one['minor_n'], carrier_2_minor_n=two['minor_n'], design_poly=polymorphic))
    print(f'Completed {cohort.name} {population} with n={n}, k={k}', flush=True)
    return rows


def population_comparison(revised, core, rare, random):
    assert len(revised) == 32 * 3 * len(DENSITIES) * len(STRATEGIES) * REPEATS
    value_cols = ['both_n', 'he_nei_sum', 'carrier_1_minor_n', 'carrier_2_minor_n']
    by_rep = revised.groupby(KEYS + ['panel_rep'], sort=False)
    assert by_rep.size().eq(3).all()
    pooled = by_rep[value_cols].sum().join(by_rep.design_poly.mean()).reset_index()
    assert pooled.groupby(KEYS).size().eq(REPEATS).all()
    hi = pooled.groupby(KEYS)[value_cols + ['design_poly']].mean()
    baseline = random.xs(('pooled', 'All', 'all'), level=('fold', 'stratum', 'band'))
    full = core.query('density == "Full"').set_index(['cohort', 'population', 'strategy'])
    uni = core.query('density in @DENSITIES_TEXT').set_index(KEYS)
    assert len(hi) == len(uni) == 32 * len(DENSITIES) * len(STRATEGIES)
    assert hi.index.is_unique and uni.index.is_unique
    assert hi.index.difference(uni.index).empty
    hi = hi.join(baseline[['sites', 'random_both_n', 'mc_he_nei_mean']], on=['cohort', 'population'], validate='m:1')
    hi = hi.join(full[['both_rate', 'both_gain_pp']].add_prefix('full_'),
                 on=['cohort', 'population', 'strategy'], validate='m:1')
    hi = hi.join(uni[['eligible_animals', 'selected_animals']], validate='1:1')
    np.testing.assert_array_equal(hi.sites, uni.sites.reindex(hi.index))
    np.testing.assert_allclose(hi.random_both_n, uni.random_both_n.reindex(hi.index), rtol=1e-11)
    np.testing.assert_allclose(hi.mc_he_nei_mean, uni.random_he_nei.reindex(hi.index), atol=2e-12, rtol=0)
    hi['both_gain_pp'] = 100 * (hi.both_n - hi.random_both_n) / hi.sites
    hi['loss_vs_full_pp'] = 100 * (hi.full_both_rate - hi.both_n / hi.sites)
    hi['he_nei_gain'] = hi.he_nei_sum / hi.sites - hi.mc_he_nei_mean
    for band in ('1', '2'):
        carrier_base = random.xs(('pooled', 'carriers', band), level=('fold', 'stratum', 'band'))
        n_sites = f'sites_carrier_{band}'
        hi = hi.join(carrier_base[['sites']].rename(columns={'sites': n_sites}), on=['cohort', 'population'], validate='m:1')
        control = rare.query('band == @band').set_index(KEYS).reindex(hi.index)
        np.testing.assert_array_equal(hi[n_sites], control.sites)
        metric = f'carrier_{band}_minor_rate_pp'
        hi[metric] = 100 * hi[f'carrier_{band}_minor_n'] / hi[n_sites]
        uni.loc[control.index, metric] = 100 * control.minor_rate
    assert hi.full_both_gain_pp.gt(0).all()
    uni['gain_retained_pct'] = 100 * uni.both_gain_pp / hi.full_both_gain_pp
    hi['gain_retained_pct'] = 100 * hi.both_gain_pp / hi.full_both_gain_pp
    output = hi[COUNTS + ['eligible_animals', 'selected_animals', 'full_both_gain_pp']].copy()
    output['retention_pct'] = RETENTION
    output['panel_repeats'] = REPEATS
    for metric in METRICS:
        output[f'{metric}_uniform_bin'] = uni[metric]
        output[f'{metric}_high_maf_bin'] = hi[metric]
        output[f'{metric}_delta'] = hi[metric] - uni[metric]
    assert np.isfinite(output.to_numpy()).all()
    return output.reset_index()


def paired_summary(pairs):
    rows = []
    for (cohort, density, strategy), block in pairs.groupby(['cohort', 'density', 'strategy'], sort=False):
        block = block.sort_values('population')
        assert len(block) == {'30tk6': 28, 'South': 4}[cohort]
        generator = rng('P1-maf-paired-bootstrap', cohort, density, strategy)
        draws = generator.integers(len(block), size=(CONFIG['bootstrap_repeats'], len(block)))
        for metric, unit in METRICS.items():
            if metric == 'gain_retained_pct':
                # Match P0: ratio of equally weighted population mean gains.
                full = block.full_both_gain_pp.to_numpy()
                uniform, high = (block[f'both_gain_pp_{arm}'].to_numpy() for arm in ('uniform_bin', 'high_maf_bin'))
                uniform_est = 100 * uniform.mean() / full.mean()
                high_est = 100 * high.mean() / full.mean()
                sampled = 100 * (high - uniform)[draws].mean(axis=1) / full[draws].mean(axis=1)
            else:
                uniform, high = (block[f'{metric}_{arm}'].to_numpy() for arm in ('uniform_bin', 'high_maf_bin'))
                uniform_est, high_est = uniform.mean(), high.mean()
                sampled = (high - uniform)[draws].mean(axis=1)
            lo, hi = np.percentile(sampled, [2.5, 97.5])
            rows.append(dict(cohort=cohort, retention_pct=RETENTION, density=int(density), strategy=strategy,
                             metric=metric, unit=unit, n_populations=len(block), panel_repeats=REPEATS,
                             bootstrap_repeats=len(draws), uniform_bin=uniform_est, high_maf_bin=high_est,
                             delta=high_est - uniform_est, ci_low=lo, ci_high=hi))
    assert len(rows) == 2 * len(DENSITIES) * len(STRATEGIES) * len(METRICS)
    return pd.DataFrame(rows).sort_values(['cohort', 'density', 'strategy', 'metric'])


def write_report(summary, trace):
    """Write a concise English markdown summary of paired high-MAF vs. uniform contrasts."""
    def cell(c, d, s, m):
        r = summary.query('cohort == @c and density == @d and strategy == @s and metric == @m').iloc[0]
        return f'{r.delta:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]'

    def line(c, d, s):
        return (
            f'| {d} | {s} | {cell(c, str(d), s, "both_gain_pp")} | '
            f'{cell(c, str(d), s, "carrier_1_minor_rate_pp")} | '
            f'{cell(c, str(d), s, "carrier_2_minor_rate_pp")} |'
        )

    report = [
        '# High-MAF vs. Uniform Bin-Stratified Panel Sensitivity Summary', '',
        'At 50% animal retention, each high-MAF panel uses the same physical bins as its uniform counterpart. '
        'Cohort MAF is computed strictly on design chromosomes across all QC-passing animals (597 main, 123 South China). '
        'Bins with no SNP at MAF >= 0.20 select the highest-MAF SNP in that bin. Each density has 30 replicates, '
        'and paired differences use 5,000-draw population bootstrap 95% percentile CIs.', '',
        f'All {len(trace)} high-MAF panels passed chromosome-exclusion, exact-density, and uniqueness assertions '
        f'({int(trace.fallback_bins.sum()):,}/{int(trace.density.sum()):,} bin draws used max-MAF fallback).', '',
        'Entries give high-MAF minus uniform in percentage points [95% CI]. Overall refers to both-allele retention; '
        '1- and 2-carrier strata refer to minor-allele retention.', '',
    ]
    for c, title in [('30tk6', 'Main cohort (28 breeds)'), ('South', 'South China cohort (4 populations)')]:
        report.extend([
            f'## {title}', '',
            '| SNPs | Strategy | Overall | 1 carrier | 2 carriers |',
            '| --- | --- | --- | --- | --- |',
        ])
        report.extend(line(c, d, s) for d in DENSITIES for s in STRATEGIES)
        report.append('')
    (HERE / 'MAF_sensitivity_summary.md').write_text('\n'.join(report), encoding='utf-8')

def main():
    assert REPEATS == 30 and CONFIG['bootstrap_repeats'] == 5000
    freeze = 'scenario == "primary" and retention_pct == @RETENTION'
    core = load('S01').query(freeze)
    rare = load('S09').query(f'{freeze} and stratum == "carriers" and band in ["1", "2"] and density in @DENSITIES_TEXT')
    random = load('S07').query(freeze).set_index(['cohort', 'population', 'fold', 'stratum', 'band']).sort_index()
    assert random.index.is_unique
    p0_panels = pd.read_csv(HERE / 'panels_trace.tsv.gz', sep='\t', dtype={'density': str}).set_index(
        ['cohort', 'fold', 'density', 'rep']).sort_index()
    targets = pd.read_csv(HERE / 'targets_trace.tsv.gz', sep='\t').query('scenario == "primary"').set_index(
        ['cohort', 'population', 'fold'])
    qc = load('S06').query('row_type == "sample" and n == 1')
    folds, result = None, []
    with gzip.open(HERE / 'P1_maf_panels_trace.tsv.gz', 'wt', newline='', encoding='utf-8') as file:
        writer = csv.writer(file, delimiter='\t', lineterminator='\n')
        writer.writerow(['cohort', 'fold', 'held_chromosomes', 'maf_training_animals', 'density', 'rep', 'seed',
                         'fallback_bins', 'high_maf_panel_mean_maf', 'uniform_panel_mean_maf', 'marker_ids'])
        for reader, name, qc_seed, shape, counts in [
            (read_dryad, '30tk6', 'primary-qc', (597, 46236), (498, 28)),
            (read_south, 'South', 'south-qc', (123, 22692), (123, 4)),
        ]:
            cohort, _ = quality_control(reader(STAGE), CONFIG, rng(qc_seed))
            ids = qc.query('cohort == @name').detail.str.split(';').str[0]
            assert cohort.calls.shape == shape and set(cohort.samples.iid) == set(ids)
            if folds is None:
                folds = make_folds(cohort.markers, CONFIG['fold_count'])
            panels = make_maf_panels(cohort, folds, p0_panels, writer)
            groups = {p: ix for p, ix in cohort.samples.groupby('population', sort=True).indices.items()
                      if len(ix) >= CONFIG['min_population']}
            assert (sum(map(len, groups.values())), len(groups)) == counts
            assert set(groups) == set(core.query('cohort == @name').population)
            for population, ix in groups.items():
                result.extend(evaluate_population(cohort, population, ix, panels, targets, random))
    paired = population_comparison(pd.DataFrame(result), core, rare, random)
    summary = paired_summary(paired)
    trace = pd.read_csv(HERE / 'P1_maf_panels_trace.tsv.gz', sep='\t')
    assert len(trace) == 2 * 3 * len(DENSITIES) * REPEATS
    assert not trace.duplicated(['cohort', 'fold', 'density', 'rep']).any()
    save(paired, 'S17_MAF_panel_sensitivity.tsv')
    save(summary, 'S18_MAF_panel_summary.tsv')
    write_report(summary, trace)
    print(f'PASS: {len(trace)} panels, {len(result)} fold evaluations, {len(paired)} paired population rows, '
          f'{len(summary)} summary rows.')


if __name__ == '__main__':
    main()
