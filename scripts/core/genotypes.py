"""Read the two frozen inputs and apply pre-specified call and identity QC."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


@dataclass
class Cohort:
    name: str
    samples: pd.DataFrame
    markers: pd.DataFrame
    calls: np.ndarray


def read_dryad(root: Path) -> Cohort:
    sample_sheet = pd.read_csv(root / 'audit/A_30tk6_metadata.tsv', sep='\t', dtype=str)
    native = sample_sheet.query('Country_FullName == "China" and Description == "Asian_Domestic"')
    lookup = native.set_index('IndividualName')['PopName'].to_dict()
    alleles = np.zeros(256, dtype=np.uint8)
    for allele, value in zip(b'ACGT', (1, 2, 4, 8)):
        alleles[allele] = value
    with ZipFile(root / 'inputs/A/30tk6_CSIC.zip') as archive:
        with ZipFile(BytesIO(archive.read('GSE_global_pigs.map.zip'))) as zipped_map:
            markers = pd.read_csv(zipped_map.open('JWM_Final.map'), sep=r'\s+', header=None,
                                  names=['chr', 'marker', 'cm', 'pos'], dtype={'chr': str})
        with ZipFile(BytesIO(archive.read('GSE_global_pigs.ped.zip'))) as zipped_ped:
            samples, records = [], []
            with zipped_ped.open('JWM_Final.ped') as lines:
                for line in lines:
                    fid, iid, _, _, sex, _, payload = line.split(None, 6)
                    individual = iid.decode()
                    if individual not in lookup:
                        continue
                    assert lookup[individual] == fid.decode()
                    genotype = np.frombuffer(payload.translate(None, b' \t\r\n'), dtype=np.uint8)
                    assert genotype.size == 2 * len(markers)
                    assert np.isin(genotype, list(b'0ACGT')).all(), individual
                    pairs = alleles[genotype].reshape(-1, 2)
                    pairs[(pairs == 0).any(axis=1)] = 0
                    records.append(pairs)
                    samples.append((individual, fid.decode(), sex.decode()))
    samples = pd.DataFrame(samples, columns=['iid', 'population', 'sex'])
    assert samples.iid.is_unique and set(samples.iid) == set(lookup)
    base = np.stack(records)
    marker_mask = np.bitwise_or.reduce(np.bitwise_or.reduce(base, axis=2), axis=0)
    lookup_popcount = np.array([i.bit_count() for i in range(16)])
    markers['allele_n'] = lookup_popcount[marker_mask]
    # Count the first alphabetically ordered observed allele. Evaluation reorients independently per group.
    reference = marker_mask & (-marker_mask)
    calls = (base == reference[None, :, None]).sum(axis=2).astype(np.int8)
    calls[base[:, :, 0] == 0] = -1
    markers['allele0'] = [b'0AC0G000T'[int(value):int(value)+1].decode() for value in reference]
    markers['allele1'] = [b'0AC0G000T'[int(value):int(value)+1].decode() for value in (marker_mask ^ reference)]
    # Dosage counts allele1 in both input readers.
    calls = np.where(calls < 0, -1, 2 - calls).astype(np.int8)
    return Cohort('30tk6', samples, markers, calls)


def read_south(root: Path) -> Cohort:
    base = root / 'inputs/A'
    samples = pd.read_csv(base / 'south_china.fam', sep=r'\s+', header=None, dtype=str,
                          names=['fid', 'iid', 'father', 'mother', 'sex', 'phenotype'])
    samples['population'] = samples.iid.str.extract(r'(^[A-Za-z]+)')[0]
    assert samples.iid.is_unique and set(samples.population) == {'BS', 'SB', 'DA', 'TC'}
    markers = pd.read_csv(base / 'south_china.bim', sep=r'\s+', header=None,
                          names=['chr', 'marker', 'cm', 'pos', 'allele0', 'allele1'], dtype={'chr': str})
    raw = (base / 'south_china.bed').read_bytes()
    width = (len(samples) + 3) // 4
    assert raw[:3] == b'\x6c\x1b\x01' and len(raw) == 3 + width * len(markers)
    packed = np.frombuffer(raw, offset=3, dtype=np.uint8).reshape(-1, width)
    codes = ((packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3)
    calls = np.array([0, -1, 1, 2], dtype=np.int8)[codes.reshape(len(markers), -1)[:, :len(samples)]].T
    markers['allele_n'] = 2 * (markers.allele0.isin(list('ACGT')) & markers.allele1.isin(list('ACGT'))
                              & markers.allele0.ne(markers.allele1)).astype(int)
    return Cohort('South', samples, markers, calls)


def remove_duplicates(calls, sample_table, config, rng):
    polymorphic = (calls > 0).any(axis=0) & ((calls >= 0) & (calls < 2)).any(axis=0)
    screen = rng.choice(np.flatnonzero(polymorphic), min(config['identity_screen_sites'], polymorphic.sum()), replace=False)
    frame = calls[:, screen]
    called = (frame >= 0).astype(np.float32)
    joint = called @ called.T
    agree = np.zeros_like(joint)
    for genotype in range(3):
        indicators = (frame == genotype).astype(np.float32)
        agree += indicators @ indicators.T
    flagged_pairs = np.triu((joint >= config['identity_min_joint_fraction'] * len(screen)) & (agree >= config['identity_screen'] * joint), k=1)
    confirmed = []
    for left, right in zip(*np.where(flagged_pairs)):
        valid = (calls[left] >= 0) & (calls[right] >= 0)
        concordance = np.mean(calls[left, valid] == calls[right, valid])
        if valid.mean() >= config['identity_min_joint_fraction'] and concordance >= config['identity_confirm']:
            confirmed.append((int(left), int(right), int(valid.sum()), float(concordance)))
    neighbors = {i: set() for pair in confirmed for i in pair[:2]}
    for left, right, _, _ in confirmed:
        neighbors[left].add(right)
        neighbors[right].add(left)
    rate = (calls >= 0).mean(axis=1)
    order = sorted(neighbors, key=lambda i: (-rate[i], sample_table.iloc[i].iid))
    blocked = set()
    for index in order:
        if index not in blocked:
            blocked.update(neighbors[index])
    keep = np.array([i not in blocked for i in range(len(calls))])
    return keep, confirmed, len(screen), int(flagged_pairs.sum())


def quality_control(cohort: Cohort, config, rng):
    markers = cohort.markers.copy()
    samples = cohort.samples.copy()
    autosomal = markers.chr.isin([str(i) for i in range(1, 19)]) & (markers.pos > 0)
    coordinate_unique = ~markers.loc[autosomal, ['chr', 'pos']].duplicated(keep=False)
    unique = coordinate_unique.reindex(markers.index, fill_value=False) & ~markers.marker.duplicated(keep=False)
    biallelic = markers.allele_n.eq(2)
    calls = cohort.calls
    candidate = autosomal & unique & biallelic
    call_before = (calls >= 0).mean(axis=0)
    site = candidate & (call_before >= config['site_call'])
    call_rate = (calls[:, site] >= 0).mean(axis=1)
    sample_pass = call_rate >= config['sample_call']
    candidate_idx = np.flatnonzero(sample_pass)
    kept_ids, pairs, identity_sites, identity_candidates = remove_duplicates(calls[candidate_idx][:, site], samples.iloc[candidate_idx], config, rng)
    candidate_idx = candidate_idx[kept_ids]
    # Update call and biallelic status after identity filtering. Removing samples may remove one allele.
    while True:
        frame = calls[candidate_idx]
        called = frame >= 0
        site = candidate & (called.mean(axis=0) >= config['site_call']) & (frame > 0).any(axis=0) & (called & (frame < 2)).any(axis=0)
        rate = called[:, site].mean(axis=1)
        fail = rate < config['sample_call']
        if not fail.any():
            break
        candidate_idx = candidate_idx[~fail]
    final_mask = np.zeros(len(samples), dtype=bool)
    final_mask[candidate_idx] = True
    samples['raw_eligible_call'] = call_rate
    samples['final_site_call'] = (calls[:, site] >= 0).mean(axis=1)
    samples['kept_after_individual_qc'] = final_mask
    columns = ['cohort', 'row_type', 'population', 'metric', 'n', 'detail']
    events = []

    def event(row_type, population, metric, n, detail=''):
        events.append(dict(zip(columns, (cohort.name, row_type, population, metric, n, detail))))

    for label, value in [('input_samples', len(samples)), ('input_markers', len(markers)), ('positive_autosomal', autosomal.sum()),
                         ('unique_coord_and_id', (autosomal & unique).sum()), ('biallelic_before_call', candidate.sum()),
                         ('initial_site_call', (candidate & (call_before >= config['site_call'])).sum()),
                         ('initial_sample_call', sample_pass.sum()), ('identity_screen_sites', identity_sites),
                         ('identity_candidate_pairs', identity_candidates), ('identity_confirmed_pairs', len(pairs)),
                         ('final_samples', len(candidate_idx)), ('final_markers', site.sum())]:
        event('cohort', '', label, int(value))
    initial_idx = np.flatnonzero(sample_pass)
    for left, right, joint, agreement in pairs:
        a, b = samples.iloc[initial_idx[[left, right]]].itertuples()
        event('identity_pair', f'{a.population}/{b.population}', 'joint_calls', joint,
              f'{a.iid}:{int(a.kept_after_individual_qc)};{b.iid}:{int(b.kept_after_individual_qc)};agreement={agreement:.8g}')
    for row in samples.itertuples():
        event('sample', row.population, 'retained_individual_qc', int(row.kept_after_individual_qc),
              f'{row.iid};sex={row.sex};initial_call={row.raw_eligible_call:.8f};final_call={row.final_site_call:.8f}')
    final_counts = samples.loc[final_mask].population.value_counts()
    for group, initial in samples.population.value_counts().sort_index().items():
        final = int(final_counts.get(group, 0))
        event('population', group, 'input_samples', int(initial))
        event('population', group, 'qc_samples', final, 'eligible' if final >= config['min_population'] else 'below_15')
    chosen = markers.loc[site].sort_values(['chr', 'pos', 'marker'], key=lambda s: s.astype(int) if s.name == 'chr' else s).index
    return Cohort(cohort.name, samples.iloc[candidate_idx].reset_index(drop=True),
                  markers.loc[chosen].reset_index(drop=True), calls[np.ix_(candidate_idx, chosen)]), events


def cross_identity(primary, external, config, rng):
    linked = primary.markers.reset_index().merge(external.markers.reset_index(), on='marker', suffixes=('_p', '_e'))
    comp = str.maketrans('ACGT', 'TGCA')
    orientations = []
    for row in linked.itertuples():
        a, b, x, y = row.allele0_p, row.allele1_p, row.allele0_e, row.allele1_e
        if row.chr_p != row.chr_e or {a, b} in ({'A', 'T'}, {'C', 'G'}):
            continue
        if (x, y) in [(a, b), (a.translate(comp), b.translate(comp))]:
            orientations.append((row.index_p, row.index_e, False))
        elif (x, y) in [(b, a), (b.translate(comp), a.translate(comp))]:
            orientations.append((row.index_p, row.index_e, True))
    ordered = np.array(orientations)
    selected = ordered[rng.choice(len(ordered), min(len(ordered), config['identity_screen_sites']), replace=False)]
    a = primary.calls[:, selected[:, 0]]
    b = external.calls[:, selected[:, 1]].copy()
    b[:, selected[:, 2] == 1] = np.where(b[:, selected[:, 2] == 1] < 0, -1, 2 - b[:, selected[:, 2] == 1])
    joint = (a >= 0).astype(np.float32) @ (b >= 0).astype(np.float32).T
    match = sum((a == g).astype(np.float32) @ (b == g).astype(np.float32).T for g in range(3))
    valid = joint >= 0.8 * len(selected)
    assert np.any(valid)
    flagged = np.argwhere(valid & (match >= config['identity_screen'] * joint))
    result = {'shared_ids': len(linked), 'harmonizable_ids': len(ordered), 'screen_sites': len(selected),
              'tested_pairs': int(valid.sum()), 'untested_pairs': int(valid.size - valid.sum()),
              'max_agreement': float((match[valid] / joint[valid]).max()), 'candidate_pairs': len(flagged)}
    if len(flagged):
        raise ValueError(f'Cross-cohort identity candidates require full-marker reconciliation: {result}')
    return result
