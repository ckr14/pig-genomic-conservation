"""Build the population-level source tables and manuscript values."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata, spearmanr

from metrics import seed_for
from run_formal import STAGE, STRATEGIES


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUP = ROOT / 'Supplementary'
CONFIG = json.loads((HERE / 'design.json').read_text())
DENSITIES = ['100', '250', '500', '1000', '3000', '5000', '10000', 'Full']
GROUP_KEYS = ['cohort', 'scenario', 'retention_pct', 'strategy', 'density']


def load(prefix, base=SUP):
    return pd.read_csv(next(base.glob(prefix + '_*.tsv*')), sep='\t', low_memory=False,
                       dtype={'density': str, 'band': str, 'fold': str})


def save(df, name):
    df.to_csv(SUP / name, sep='\t', index=False, float_format='%.12g', na_rep='NA')


def uncertainty(values, context):
    series = np.asarray(values, dtype=float)
    finite = series[np.isfinite(series)]
    gen = np.random.default_rng(seed_for(CONFIG['seed'], 'population-bootstrap', *context))
    if len(finite) == 0:
        return dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan, n=0)
    draws = gen.choice(finite, size=(CONFIG['bootstrap_repeats'], len(finite)), replace=True).mean(axis=1)
    a, b, c = np.quantile(finite, [0.1, 0.5, 0.9])
    return dict(estimate=float(finite.mean()), ci_low=float(np.quantile(draws, 0.025)), ci_high=float(np.quantile(draws, 0.975)),
                n=len(finite), q10=float(a), median=float(b), q90=float(c), minimum=float(finite.min()), maximum=float(finite.max()),
                positive=int((finite > 0).sum()))


def density_results(core):
    rows = []
    metrics = ['both_rate', 'random_both_rate', 'both_gain_pp', 'loss_vs_full_pp', 'allele_losses_avoided',
               'relative_loss_reduction', 'he', 'he_gain', 'he_nei', 'he_nei_gain', 'ho', 'ho_gain',
               'random_he_nei', 'random_ho', 'he_nei_change_from_original', 'ho_change_from_original',
               'he_change_from_original', 'held_call_rate',
               'sites', 'design_poly', 'lost_n', 'random_lost_n']
    for key, block in core.groupby(GROUP_KEYS, sort=False):
        for m in metrics + (['r2_saturation_rate'] if key[3] != 'R1' else []):
            row = dict(zip(GROUP_KEYS, key)) | dict(metric=m) | uncertainty(block[m], (*key, m))
            if m == 'loss_vs_full_pp':
                row['worst_population'] = block.loc[block[m].idxmax(), 'population']
            rows.append(row)
        full = (block.full_both_rate - block.random_both_rate).to_numpy()
        partial = (block.both_rate - block.random_both_rate).to_numpy()
        gen = np.random.default_rng(seed_for(CONFIG['seed'], 'paired-gain-ratio', *key))
        ids = gen.integers(0, len(full), size=(CONFIG['bootstrap_repeats'], len(full)))
        denominators = full[ids].mean(axis=1)
        ratios = 100 * partial[ids].mean(axis=1)[denominators > 0] / denominators[denominators > 0]
        rows.append(dict(zip(GROUP_KEYS, key)) | dict(metric='gain_retained_pct', n=len(block),
                         estimate=100 * partial.mean() / full.mean() if full.mean() > 0 else np.nan,
                         ci_low=np.quantile(ratios, 0.025) if len(ratios) else np.nan,
                         ci_high=np.quantile(ratios, 0.975) if len(ratios) else np.nan))
    return pd.DataFrame(rows)


def strategy_results(core):
    selected = core.query('scenario == "primary"')
    predictors = ['cohort', 'retention_pct', 'density']
    rows = []
    metrics = ('both_rate', 'he_nei', 'ho', 'he')
    for key, block in selected.groupby(predictors, sort=False):
        for m in metrics:
            wide = block.pivot(index='population', columns='strategy', values=m)
            for strategy, reference in [('R2', 'R1'), ('R2_tieR1', 'R2')]:
                dif = (wide[strategy] - wide[reference]) * 100
                scope = (*key, m, 'strategy-contrast')
                if strategy != 'R2':
                    scope += (strategy, reference)
                rows.append(dict(zip(predictors, key)) | {'metric': m, 'contrast': f'{strategy} minus {reference} (pp)'} |
                            uncertainty(dif, scope))
    return pd.DataFrame(rows)


def carrier_results(rare):
    rows = []
    for key, block in rare.query('scenario == "primary"').groupby(GROUP_KEYS + ['stratum'], sort=False):
        total = block.allele_losses_avoided.sum()
        for band, by_band in block.groupby('band', sort=False):
            label = dict(zip(GROUP_KEYS + ['stratum'], key)) | dict(band=band)
            for m in ('minor_gain_pp', 'minor_rate', 'random_minor_rate', 'allele_losses_avoided', 'sites'):
                rows.append(label | {'metric': m} | uncertainty(by_band[m], (*key, band, m)))
            rows.append(label | dict(metric='contribution_pct', estimate=100 * by_band.allele_losses_avoided.sum() / total if total else np.nan,
                                     n=by_band.population.nunique()))
    return pd.DataFrame(rows)


def association_results(core, related, rare):
    full = core.query('scenario == "primary" and density == "Full"').copy()
    rates = rare.query('scenario == "primary" and density == "Full" and stratum == "carriers" and band == "1"')
    keys = ['cohort', 'population', 'retention_pct', 'strategy']
    full = full.merge(rates[keys + ['sites']].rename(columns={'sites': 'singleton_sites'}), on=keys, validate='1:1')
    full = full.merge(related.query('row_type == "population"')[['cohort', 'population', 'f_offdiag_sd', 'ibs_offdiag_sd']],
                      on=['cohort', 'population'], validate='m:1')
    full['singleton_fraction'] = full.singleton_sites / full.sites
    rows = []
    family = ['cohort', 'retention_pct', 'strategy']
    predictors = ('f_offdiag_sd', 'ibs_offdiag_sd', 'eligible_animals', 'singleton_fraction', 'random_both_rate')
    for key, block in full.groupby(family, sort=False):
        for outcome in ('both_gain_pp', 'relative_loss_reduction'):
            for predictor in predictors:
                matched = block[[predictor, outcome]].dropna()
                x, y = matched.to_numpy().T
                estimate = spearmanr(x, y)
                gen = np.random.default_rng(seed_for(CONFIG['seed'], 'association-bootstrap', *key, outcome, predictor))
                draws = gen.integers(0, len(matched), size=(CONFIG['bootstrap_repeats'], len(matched)))
                xr, yr = rankdata(x[draws], axis=1), rankdata(y[draws], axis=1)
                xr -= xr.mean(axis=1, keepdims=True)
                yr -= yr.mean(axis=1, keepdims=True)
                denom = np.linalg.norm(xr, axis=1) * np.linalg.norm(yr, axis=1)
                valid = denom > 0
                boot_rho = (xr[valid] * yr[valid]).sum(axis=1) / denom[valid]
                lo, hi = np.quantile(np.clip(boot_rho, -1, 1), [0.025, 0.975]) if valid.any() else (np.nan, np.nan)
                rows.append(dict(zip(family, key)) |
                            dict(predictor=predictor, outcome=f'Full {outcome}', spearman_rho=estimate.statistic,
                                 p_value=estimate.pvalue, ci_low=lo, ci_high=hi, groups=len(matched),
                                 bootstrap_repeats=len(draws), bootstrap_valid=int(valid.sum())))
    stats = pd.DataFrame(rows)
    stats['q_value'] = np.nan
    for _, block in stats.groupby(family + ['outcome'], sort=False):
        p_values = block.p_value.dropna()
        stats.loc[p_values.index, 'q_value'] = false_discovery_control(p_values.to_numpy(), method='bh')
    return full, stats


def freeze_gate_compare(core):
    prior = load('02', STAGE / 'Gate1').query('scenario == "primary" and fold == "population_mean" and density == "Full"')
    main = core.query('cohort == "30tk6" and scenario == "primary" and density == "Full" and strategy != "R2_tieR1"')
    keys = ['population', 'retention_pct', 'strategy']
    prev = prior[keys + ['both_rate', 'random_both_rate', 'held_call_rate', 'he', 'allele_losses_avoided']].set_index(keys)
    new = main[keys + ['both_rate', 'random_both_rate', 'held_call_rate', 'he', 'allele_losses_avoided']].set_index(keys)
    assert len(prev) == len(new) == 112
    matches = np.abs(new - prev)
    assert matches.xs('R1', level='strategy').max().max() < 1e-6
    assert matches.random_both_rate.max() < 1e-6
    return new.add_prefix('formal_').join(prev.add_prefix('gate1_')).join(matches.add_prefix('absolute_diff_')).reset_index()


def key_values(core, density, strategies, carrier, associations, exact, commercial):
    values = {}
    md = density.query('cohort == "30tk6" and scenario == "primary"')
    for p in (50, 30):
        for s in STRATEGIES:
            for d in DENSITIES:
                subset = md.query('retention_pct == @p and strategy == @s and density == @d')
                for r in subset.itertuples():
                    for field in ('estimate', 'ci_low', 'ci_high', 'median', 'q10', 'q90', 'minimum', 'maximum', 'positive', 'worst_population'):
                        if hasattr(r, field) and pd.notna(getattr(r, field)):
                            values[f'{p}.{s}.{d}.{r.metric}.{field}'] = getattr(r, field)
                rows = carrier.query('cohort == "30tk6" and retention_pct == @p and strategy == @s and density == @d and stratum == "carriers"')
                for r in rows.itertuples():
                    if pd.notna(r.estimate):
                        values[f'{p}.{s}.{d}.carrier.{r.band}.{r.metric}'] = r.estimate
            for r in associations.query('cohort == "30tk6" and retention_pct == @p and strategy == @s').itertuples():
                metric = r.outcome.removeprefix('Full ')
                base = f'{p}.{s}.{r.predictor}'
                if metric == 'both_gain_pp':
                    values[f'{base}.rho'] = r.spearman_rho
                for field in ('spearman_rho', 'p_value', 'q_value', 'ci_low', 'ci_high'):
                    if pd.notna(getattr(r, field)):
                        values[f'{base}.{metric}.{field}'] = getattr(r, field)
        for r in strategies.query('cohort == "30tk6" and retention_pct == @p').itertuples():
            contrast = 'R2_vs_R1' if r.contrast == 'R2 minus R1 (pp)' else 'R2_tieR1_vs_R2'
            for field in ('estimate', 'ci_low', 'ci_high', 'positive'):
                values[f'{p}.{r.density}.{r.metric}.{contrast}.{field}'] = getattr(r, field)
    diversity_names = ('he_nei', 'he_nei_gain', 'ho', 'ho_gain', 'random_he_nei', 'random_ho', 'r2_saturation_rate')
    for r in density.query('cohort == "South" and scenario == "primary" and metric in @diversity_names').itertuples():
        for field in ('estimate', 'ci_low', 'ci_high'):
            values[f'South.{r.retention_pct}.{r.strategy}.{r.density}.{r.metric}.{field}'] = getattr(r, field)
    for r in core.query('cohort == "South" and scenario == "primary" and density == "Full"').itertuples():
        for m in ('both_gain_pp', 'relative_loss_reduction', 'random_both_rate', 'eligible_animals', 'he_nei', 'he_nei_gain', 'ho', 'ho_gain'):
            values[f'South.{r.population}.{r.retention_pct}.{r.strategy}.{m}'] = getattr(r, m)
    for s in STRATEGIES:
        subset = core.query('cohort == "30tk6" and density == "Full" and retention_pct == 50 and strategy == @s')
        eligible = set(subset.query('scenario == "exclude_fixed"').population)
        for branch in ('primary', 'exclude_fixed', 'exclude_redefined'):
            rows = subset.loc[subset.population.isin(eligible) & subset.scenario.eq(branch)]
            values[f'outlier.{s}.{branch}.mean'] = float(rows.both_gain_pp.mean())
            values[f'outlier.{s}.{branch}.positive'] = int((rows.both_gain_pp > 0).sum())
    r2_exact = exact.query('strategy == "R2"')
    exact = exact.query('strategy == "R1"')
    values['exact.total'] = len(exact)
    values['exact.hits'] = int(exact.hits_global_minimum.sum())
    for density in ('Full', '500'):
        rows = exact.query('density == @density')
        values[f'exact.{density}.total'] = len(rows)
        values[f'exact.{density}.hits'] = int(rows.hits_global_minimum.sum())
        values[f'exact.{density}.gap_max'] = float(rows.gap_F.max())
        values[f'exact.{density}.gap_median'] = float(rows.gap_F.median())
    for label, rows in [('total', r2_exact), ('Full', r2_exact.query('density == "Full"')),
                        ('500', r2_exact.query('density == "500"'))]:
        prefix = 'exact.R2' if label == 'total' else f'exact.R2.{label}'
        values[f'{prefix}.total'] = len(rows)
        values[f'{prefix}.hits'] = int(rows.hits_global_maximum.sum())
        values[f'{prefix}.gap_max'] = int(rows.gap_coverage.max())
        values[f'{prefix}.gap_median'] = float(rows.gap_coverage.median())
    values['commercial.references'] = int(commercial.commercial_n.iloc[0])
    values['commercial.flagged_closer'] = int((commercial.difference_vs_mean < 0).sum())
    values['commercial.flagged_farther'] = int((commercial.difference_vs_mean > 0).sum())
    values['commercial.median_difference'] = float(commercial.difference_vs_mean.median())
    for key, val in values.items():
        if not isinstance(val, str):
            assert np.isfinite(val), key
    return values


def main():
    core, rare, related = [load(name) for name in ('S01', 'S09', 'S05')]
    assert core.query('scenario == "exclude_fixed"').population.nunique() == 10
    density = density_results(core)
    strategies = strategy_results(core)
    carrier = carrier_results(rare)
    aligned, assoc = association_results(core, related, rare)
    select = load('S03').drop_duplicates(['cohort', 'population', 'fold', 'density', 'strategy', 'retention_pct'])
    stability = select.groupby(['cohort', 'population', 'density', 'strategy', 'retention_pct'], as_index=False)[
        ['mean_Jaccard_vs_Full', 'median_Jaccard_between_panels', 'mean_Jaccard_between_panels']].mean()
    for table, name in [(density, 'S10_Equal_population_density_summary.tsv'), (strategies, 'S11_Strategy_contrasts.tsv'),
                        (carrier, 'S12_Carrier_and_MAC_summary.tsv'), (aligned, 'S13a_Population_predictors.tsv'),
                        (assoc, 'S13b_Population_associations.tsv'), (stability, 'S16_Selection_stability_summary.tsv')]:
        save(table, name)
    freeze_gate_compare(core).to_csv(HERE / 'gate1_diff_audit.tsv', sep='\t', index=False, float_format='%.12g', na_rep='NA')
    exact, commercial = load('S04'), load('S14')
    vals = key_values(core, density, strategies, carrier, assoc, exact, commercial)
    (HERE / 'manuscript_values.json').write_text(json.dumps(vals, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Summaries written for {len(core)} population effects, {len(vals)} manuscript value keys')


if __name__ == '__main__':
    main()
