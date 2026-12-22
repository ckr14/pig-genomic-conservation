"""Build breed background and baseline diversity from frozen P0 populations."""

import pandas as pd

from run_formal import STAGE
from summarize_formal import ROOT, SUP, load


IDS = ['cohort', 'population']
SOUTH_NAMES = {'BS': 'Baoshan', 'SB': 'Saba', 'DA': "Ding'an [Hainan]", 'TC': 'Tunchang [Hainan]'}
COLS = ['Cohort', 'PopCode', 'Breed_FullName', 'Latitude', 'Longitude', 'Eligible_n', 'Selected_50_k',
        'Polymorphic_Held_Sites_Total', 'Mean_Design_Poly_Full', 'Baseline_He_Nei', 'Singleton_Carrier_Fraction',
        'F_Offdiag_SD', 'Flagged_Animals', 'Full_R1_Gain_pp', 'Full_R2_Gain_pp']


def metadata(qc, populations):
    retained = qc.query('cohort == "30tk6" and row_type == "sample" and n == 1').copy()
    retained['iid'] = retained.detail.str.split(';').str[0]
    retained = retained[retained.population.isin(populations)]
    names = pd.read_csv(STAGE / 'audit/A_30tk6_metadata.tsv', sep='\t', dtype=str, usecols=[
        'IndividualName', 'PopName', 'Breed_FullName', 'Latitude', 'Longitiude', 'Description', 'Country_FullName'])
    names = names.query('Country_FullName == "China" and Description == "Asian_Domestic"')
    matched = retained.merge(names, left_on='iid', right_on='IndividualName', validate='1:1')
    assert len(matched) == len(retained) == 498
    assert matched.population.eq(matched.PopName).all()
    cols = IDS + ['Breed_FullName', 'Latitude', 'Longitiude']
    main = matched[cols].drop_duplicates().rename(columns={'Longitiude': 'Longitude'})
    assert len(main) == 28 and main.population.is_unique
    for col in ('Latitude', 'Longitude'):
        main[col] = pd.to_numeric(main[col], errors='raise')
    assert main.Latitude.between(-90, 90).all() and main.Longitude.between(-180, 180).all()
    south = pd.DataFrame([dict(cohort='South', population=p, Breed_FullName=breed)
                          for p, breed in SOUTH_NAMES.items()])
    return pd.concat([main, south], ignore_index=True)


def main():
    scope = 'scenario == "primary" and retention_pct == 50 and density == "Full"'
    core = load('S01').query(scope)
    qc = load('S06')
    r1 = core.query('strategy == "R1"')
    base = r1[IDS + ['eligible_animals', 'selected_animals', 'sites', 'design_poly', 'held_original_he_nei',
                     'both_gain_pp']].rename(columns={
                         'eligible_animals': 'Eligible_n', 'selected_animals': 'Selected_50_k',
                         'sites': 'Polymorphic_Held_Sites_Total', 'design_poly': 'Mean_Design_Poly_Full',
                         'held_original_he_nei': 'Baseline_He_Nei', 'both_gain_pp': 'Full_R1_Gain_pp'})
    r2 = core.query('strategy == "R2"')[IDS + ['both_gain_pp']].rename(columns={'both_gain_pp': 'Full_R2_Gain_pp'})
    rare = load('S09').query(f'{scope} and strategy == "R1" and stratum == "carriers" and band == "1"')
    rare = rare[IDS + ['sites']].rename(columns={'sites': 'singleton_sites'})
    rel = load('S05').query('row_type == "population"')[IDS + ['n', 'f_offdiag_sd', 'n_flagged']]
    rel = rel.rename(columns={'n': 'relatedness_n', 'f_offdiag_sd': 'F_Offdiag_SD', 'n_flagged': 'Flagged_Animals'})
    counts = qc.query('row_type == "population" and metric == "qc_samples" and detail == "eligible"')[IDS + ['n']]
    values = base.merge(r2, on=IDS, validate='1:1').merge(rare, on=IDS, validate='1:1').merge(
        rel, on=IDS, validate='1:1').merge(counts, on=IDS, validate='1:1')
    assert len(values) == len(base) == len(r2) == len(rare) == len(rel) == len(counts) == 32
    assert values.Eligible_n.eq(values.n).all() and values.Eligible_n.eq(values.relatedness_n).all()
    assert values.Selected_50_k.eq((values.Eligible_n + 1) // 2).all()
    values['Singleton_Carrier_Fraction'] = values.singleton_sites / values.Polymorphic_Held_Sites_Total
    values['Flagged_Animals'] = values.Flagged_Animals.astype(int)
    assert values.Singleton_Carrier_Fraction.between(0, 1).all()
    assert values.Baseline_He_Nei.between(0, 1).all()
    names = metadata(qc, values.query('cohort == "30tk6"').population)
    combined = values.merge(names, on=IDS, validate='1:1').rename(columns={'cohort': 'Cohort', 'population': 'PopCode'})
    final = combined[COLS].sort_values(['Cohort', 'PopCode'])
    assert final.groupby('Cohort').size().to_dict() == {'30tk6': 28, 'South': 4}
    assert final.groupby('Cohort').Eligible_n.sum().to_dict() == {'30tk6': 498, 'South': 123}
    assert final.Breed_FullName.notna().all() and final.Breed_FullName.str.strip().ne('').all()
    assert final.query('Cohort == "South"')[['Latitude', 'Longitude']].isna().all().all()
    assert final.drop(columns=['Latitude', 'Longitude']).notna().all().all()
    result = final.to_csv(sep='\t', index=False, na_rep='NA', float_format='%.12g', lineterminator='\n')
    for directory in (ROOT / 'Main_Tables', SUP):
        (directory / 'Table_Breed_Overview.tsv').write_text(result, encoding='utf-8', newline='')
    print(f'PASS: {len(final)} breed rows, 28 30tk6 and 4 South. All breed names verified.')


if __name__ == '__main__':
    main()
