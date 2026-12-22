"""Fixed 15-candidate sensitivity. Run with python -B fixed15.py from any directory."""
import os
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys, json, gzip, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from functools import reduce
from operator import or_
import numpy as np
import pandas as pd

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=HERE.parents[1]
STAGE=Path(os.environ.get('PIG_DATA_ROOT', REPO/'inputs'))
WF=Path(os.environ.get('PIG_OUT_DIR', REPO/'outputs'))
SRC=HERE.parent/'core'
SUP=WF/'Supplementary'
OUT=WF/'Supplementary'
sys.path.insert(0,str(SRC))
from genotypes import read_dryad, quality_control
from metrics import HeldOut, seed_for, design_panels, make_folds, coverage_masks, molecular_coancestry, select_r1, select_r2
cfg=json.loads((REPO/'config'/'design.json').read_text())
seed=cfg['seed']
densities=['500','1000','3000','Full']

def run_pool(x,group,folds):
    counts=defaultdict(list)
    expected={50:0.,30:0.}
    sites=0
    for fold,(hold,panels) in enumerate(folds,1):
        held=HeldOut(x[:,hold],cfg['held_population_call'])
        size=len(held.original_mac)
        sites+=size
        held_masks=coverage_masks(held.calls)
        for frac in expected:
            k=(len(x)*frac+50)//100
            expected[frac]+=held.exact(np.arange(len(x)),k)[0]['random_both_n']
        for density,rep,loci in panels:
            design=x[:,loci]
            coancestry=molecular_coancestry(design)
            masks=coverage_masks(design)
            for frac in expected:
                k=(len(x)*frac+50)//100
                tie=seed_for(seed,'30tk6',group,'primary',frac,fold,density,rep,'R2-tiebreak')
                first,_=select_r1(design,k,coancestry=coancestry)
                second,_=select_r2(design,k,np.random.default_rng(tie),masks=masks)
                for strategy,ids in [('R1',first),('R2',second)]:
                    # The call-rate rule ensures at least one allele is seen at every target.
                    both=reduce(or_,(held_masks[i] for i in ids)).bit_count()-size
                    if rep in (0,1):
                        assert both==held.observed_metrics(ids)[0]['both_n']
                    counts[frac,strategy,density].append(both)
    rows=[]
    for (frac,strategy,density),values in counts.items():
        assert len(values)==(3 if density=='Full' else 90)
        total=np.mean(values)*3
        baseline=expected[frac]
        rows.append(dict(population=group,retention_pct=frac,k=(len(x)*frac+50)//100,
                         strategy=strategy,density=density,sites=sites,random_both_n=baseline,
                         mean_both_n=total,both_gain_pp=100*(total-baseline)/sites,
                         reduction_pct=100*(total-baseline)/(sites-baseline)))
    return pd.DataFrame(rows)

def process_group(group,x,iids,folds):
    original=run_pool(x,group,folds)
    orig=pd.read_csv(SUP/'S01_Population_effects.tsv',sep='\t',dtype={'density':str})
    keys=['population','retention_pct','strategy','density']
    orig=orig.loc[(orig.cohort=='30tk6') & (orig.scenario=='primary')]
    check=original.merge(orig[keys+['both_gain_pp','sites','random_both_n']],on=keys,validate='one_to_one')
    assert len(check)==16
    for col in ['sites','random_both_n','both_gain_pp']:
        np.testing.assert_allclose(check[col+'_x'],check[col+'_y'],rtol=1e-10,atol=1e-9)
    check['abs_gain_error']=(check.both_gain_pp_x-check.both_gain_pp_y).abs()
    check.to_csv(HERE/'checks'/f'{group}.tsv',sep='\t',index=False)
    rng=np.random.default_rng(seed_for(seed,'v3-fixed15',group))
    cache={}
    data=[]
    for draw in range(1,101):
        chosen=tuple(sorted(rng.choice(len(x),15,replace=False).tolist()))
        if chosen not in cache:
            cache[chosen]=original if len(x)==15 else run_pool(x[list(chosen)],group,folds)
        data.append(cache[chosen].assign(draw=draw,pool=','.join(str(i+1) for i in chosen),n_original=len(iids)))
    df=pd.concat(data,ignore_index=True)
    df.to_csv(HERE/'draws'/f'{group}.tsv.gz',sep='\t',index=False)
    return group,len(cache),float(check.abs_gain_error.max())

def main():
    for folder in [HERE/'checks',HERE/'draws',OUT]:
        folder.mkdir(exist_ok=True)
    cohort,_=quality_control(read_dryad(STAGE),cfg,np.random.default_rng(seed_for(seed,'primary-qc')))
    assert cohort.calls.shape==(597,46236)
    ids=cohort.markers.marker.to_numpy()
    folds=[]
    csv.field_size_limit(4000000)
    with gzip.open(SRC/'panels_trace.tsv.gz','rt') as stream:
        trace=csv.DictReader(stream,delimiter='\t')
        for fold,chrs in enumerate(make_folds(cohort.markers,3),1):
            hold=cohort.markers.chr.isin(chrs).to_numpy()
            panels=[]
            for d,rep,loci,_ in design_panels(cohort.markers,hold,cfg,seed_for(seed,'30tk6',fold,'panels')):
                rec=next(trace)
                assert rec['cohort']=='30tk6' and rec['marker_ids']==','.join(ids[loci])
                assert rec['density']==d and rec['held_chromosomes']==','.join(chrs)
                if d in densities:
                    panels.append((d,rep,loci))
            folds.append((hold,panels))
    print('QC and all three folds including 633 panel ID lists verified.',flush=True)
    groups=[(g,idx) for g,idx in cohort.samples.groupby('population').indices.items() if len(idx)>=15]
    assert len(groups)==28 and sum(len(idx) for _,idx in groups)==498
    with ProcessPoolExecutor(max_workers=10) as executor:
        futures=[]
        for group,idx in sorted(groups,key=lambda pair:-len(pair[1])):
            idx=idx[np.argsort(cohort.samples.iloc[idx].iid.to_numpy(),kind='stable')]
            futures.append(executor.submit(process_group,group,cohort.calls[idx],cohort.samples.iloc[idx].iid.to_numpy(),folds))
        for j,future in enumerate(as_completed(futures),1):
            print(j,future.result(),flush=True)
    print('28/28 completed',flush=True)

if __name__=='__main__':
    main()
