"""Describe distance to commercial reference animals already present in the Dryad PED."""

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from genotypes import quality_control, read_dryad
from metrics import pairwise_heterogeneity, seed_for


HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[2]
CONFIG = json.loads((HERE / 'design.json').read_text())


def load_commercial(markers):
    samples = pd.read_csv(STAGE / 'audit/A_30tk6_metadata.tsv', sep='\t', dtype=str)
    commercial = samples.loc[samples.Description.isin(CONFIG['commercial_breeds']) &
                             samples.Country_FullName.isin(CONFIG['commercial_countries'])].set_index('IndividualName')
    with ZipFile(STAGE / 'inputs/A/30tk6_CSIC.zip') as archive:
        with ZipFile(BytesIO(archive.read('GSE_global_pigs.map.zip'))) as m:
            names = [row.split()[1] for row in m.read('JWM_Final.map').decode().splitlines()]
        index = pd.Series(np.arange(len(names)), index=names)
        first = 2 * index.loc[markers.marker].to_numpy()
        allele0 = markers.allele0.to_numpy().astype('S1').view(np.uint8)
        allele1 = markers.allele1.to_numpy().astype('S1').view(np.uint8)
        genotypes, ids = [], []
        with ZipFile(BytesIO(archive.read('GSE_global_pigs.ped.zip'))) as p, p.open('JWM_Final.ped') as ped:
            for row in ped:
                _, iid, _, _, _, _, payload = row.split(None, 6)
                name = iid.decode()
                if name not in commercial.index:
                    continue
                gt = np.frombuffer(payload.translate(None, b' \t\r\n'), dtype=np.uint8)
                left, right = gt[first], gt[first + 1]
                observed = ((left == allele0) | (left == allele1)) & ((right == allele0) | (right == allele1))
                gt = (left == allele1).astype(np.int8) + (right == allele1)
                gt[~observed] = -1
                genotypes.append(gt)
                ids.append(name)
    assert set(ids) == set(commercial.index)
    return commercial.loc[ids], np.stack(genotypes)


def distance_to_references(x, ref):
    called_x = (x >= 0).astype(np.float32)
    called_ref = (ref >= 0).astype(np.float32)
    joint = called_x @ called_ref.T
    difference = np.zeros_like(joint)
    for threshold in (1, 2):
        high_x, high_ref = (x >= threshold).astype(np.float32), (ref >= threshold).astype(np.float32)
        difference += high_x @ (called_ref - high_ref).T + (called_x - high_x) @ high_ref.T
    assert joint.min() > 0
    return (difference / (2 * joint)).mean(axis=1), joint


def main():
    g, _ = quality_control(read_dryad(STAGE), CONFIG, np.random.default_rng(seed_for(CONFIG['seed'], 'primary-qc')))
    assert g.calls.shape == (597, 46236)
    commercial, calls = load_commercial(g.markers)
    selected = (calls >= 0).mean(axis=1) >= CONFIG['sample_call']
    refs = commercial.iloc[np.flatnonzero(selected)]
    assert len(refs) and len(commercial) == 283
    rows = []
    for group, indexes in g.samples.groupby('population', sort=True).indices.items():
        if len(indexes) < CONFIG['min_population']:
            continue
        own = g.calls[indexes]
        _, _, flags = pairwise_heterogeneity(own, CONFIG['outlier_mad_multiplier'])
        if not flags.any():
            continue
        means, joint = distance_to_references(own, calls[selected])
        others = means[~flags]
        for j in np.flatnonzero(flags):
            rows.append(dict(population=group, iid=g.samples.iloc[indexes[j]].iid, n_nonflagged=len(others),
                             commercial_pre_qc=len(commercial), commercial_n=len(refs), min_joint_sites=int(joint[j].min()),
                             flagged_IBS_distance=float(means[j]), nonflagged_mean=float(others.mean()),
                             nonflagged_median=float(np.median(others)), difference_vs_mean=float(means[j] - others.mean())))
    assert len(rows) == 21
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE.parent / 'Supplementary/S14_Commercial_reference_IBS.tsv', sep='\t', index=False, float_format='%.12g')
    refs.reset_index()[['IndividualName', 'PopName', 'Description', 'Country_FullName']].to_csv(
        HERE.parent / 'Supplementary/S15_Commercial_reference_members.tsv', sep='\t', index=False)
    print(f'{len(summary)} flagged individuals compared against {len(refs)} of {len(commercial)} archived commercial references')


if __name__ == '__main__':
    main()
