"""Summarize breed-level interaction and density deficits. Process fixed-size results when present."""
from fixed15 import HERE,OUT,SUP,WF,seed_for,seed,densities
import pandas as pd
import numpy as np
from scipy.stats import false_discovery_control

def write(df,name):
    df.to_csv(OUT/name,sep='\t',index=False,float_format='%.12g',na_rep='NA')

def source(prefix):
    return pd.read_csv(next(SUP.glob(prefix+'*tsv')),sep='\t',dtype={'density':str})

def draws(block):
    return np.random.default_rng(seed_for(seed,'V3-bootstrap',block)).integers(0,28,(5000,28))

def summarize(x,indices):
    estimate=x.mean()
    lo,hi=np.percentile(x[indices].mean(axis=1),[2.5,97.5])
    return estimate,lo,hi

def interaction():
    data=source('S17_').query("strategy in ['R1','R2']")
    assert data.retention_pct.eq(50).all() and data.panel_repeats.eq(30).all()
    np.testing.assert_allclose(data.both_gain_pp_delta,data.both_gain_pp_high_maf_bin-data.both_gain_pp_uniform_bin,atol=1e-9)
    paired=data.pivot(index=['cohort','density','population'],columns='strategy',values='both_gain_pp_delta').reset_index()
    paired['D_pp']=paired.R2-paired.R1
    assert len(paired)==128 and not paired.isna().any().any()
    write(paired,'S20b_interaction_by_population.tsv')
    reference=source('S18_').query("metric=='both_gain_pp'").set_index(['cohort','density','strategy'])
    rows=[]
    boot=draws('interaction')
    # Common null draws across the four matched densities. Ties included.
    signs=np.random.default_rng(seed_for(seed,'V3-signflip')).choice([-1,1],size=(99999,28))
    for (cohort,d),block in paired.groupby(['cohort','density']):
        x=block.sort_values('population').D_pp.to_numpy()
        means=block[['R1','R2']].mean()
        for st in ['R1','R2']:
            assert abs(means[st]-reference.loc[(cohort,d,st),'delta'])<1e-9
        row=dict(cohort=cohort,density=int(d),n=len(x),R1_delta_pp=means.R1,R2_delta_pp=means.R2,D_pp=x.mean(),negative=int(sum(x<0)))
        if cohort=='30tk6':
            assert len(x)==28
            _,lo,hi=summarize(x,boot)
            extreme=(np.abs(signs@x)>=abs(x.sum())-1e-12).sum()
            row.update(ci_low=lo,ci_high=hi,p_signflip=(1+extreme)/100000)
        rows.append(row)
    result=pd.DataFrame(rows).sort_values(['cohort','density'])
    mask=result.cohort.eq('30tk6')
    result.loc[mask,'q_BH']=false_discovery_control(result.loc[mask,'p_signflip'].to_numpy())
    write(result,'S20_MAF_by_objective.tsv')
    print(result.to_string(index=False))

def deficits():
    data=source('S01_').query("scenario=='primary' and cohort=='30tk6' and strategy in ['R1','R2']")
    heat=data.query("retention_pct==50 and density!='Full'")[['population','strategy','density','loss_vs_full_pp']].copy()
    heat['density']=heat.density.astype(int)
    assert heat.shape==(392,4)
    write(heat,'FigureS5_source.tsv')
    rows=[]
    for (st,d),b in heat.groupby(['strategy','density']):
        x=b.loss_vs_full_pp
        assert len(x)==28
        rows.append(dict(strategy=st,density=d,breeds=28,mean_loss_pp=x.mean(),minimum=x.min(),maximum=x.max(),
                         above_0_5_pp=(x>0.5).sum(),above_1_pp=(x>1).sum(),worst=b.loc[x.idxmax(),'population']))
    summary=pd.DataFrame(rows)
    write(summary,'S22_breed_deficits.tsv')
    print(summary.to_string(index=False))

def standardized():
    paths=sorted((HERE/'draws').glob('CN*.tsv.gz'))
    assert len(paths)==28
    data=pd.concat([pd.read_csv(f,sep='\t',dtype={'density':str}) for f in paths],ignore_index=True)
    assert len(data)==44800
    idx=['population','retention_pct','strategy','density']
    assert not data.duplicated(idx+['draw']).any()
    assert data.groupby(idx).size().eq(100).all()
    assert data.groupby(['population','draw']).sites.nunique().eq(1).all()
    assert (data.k==np.where(data.retention_pct.eq(50),8,5)).all()
    np.testing.assert_allclose(data.reduction_pct,100*(data.mean_both_n-data.random_both_n)/(data.sites-data.random_both_n),atol=1e-9)
    group=data.groupby(idx,as_index=False).agg(n_original=('n_original','first'),draws=('draw','size'),distinct_pools=('pool','nunique'),
                      mean_sites=('sites','mean'),gain_pp=('both_gain_pp','mean'),reduction_pct=('reduction_pct','mean'))
    primary=source('S01_').query("cohort=='30tk6' and scenario=='primary'")
    group=group.merge(primary[idx+['both_gain_pp','relative_loss_reduction']],on=idx,validate='one_to_one')
    group=group.rename(columns={'both_gain_pp':'original_gain_pp','relative_loss_reduction':'original_reduction_fraction'})
    assert len(group)==448
    group['difference_pp']=group.gain_pp-group.original_gain_pp
    write(group,'S21b_fixed15_by_breed.tsv')
    print(group.drop_duplicates('population').groupby('n_original').distinct_pools.agg(['count','min','max','sum']))
    rows=[]
    boot=draws('fixed15')
    for (pct,st),block in group.groupby(['retention_pct','strategy']):
        full=block.query("density=='Full'").sort_values('population')
        for d in densities:
            b=block.loc[block.density==d].sort_values('population')
            assert len(b)==28 and b.population.tolist()==full.population.tolist()
            row=dict(retention_pct=pct,k=8 if pct==50 else 5,strategy=st,density=d,breeds=28,draws_per_breed=100,
                     positive_breeds=(b.gain_pp>0).sum())
            for var in ['gain_pp','reduction_pct','original_gain_pp','difference_pp']:
                row[var],row[var+'_lo'],row[var+'_hi']=summarize(b[var].to_numpy(),boot)
            row['original_gain_retained_pct']=100*b.original_gain_pp.mean()/full.original_gain_pp.mean()
            row['gain_retained_pct']=100*b.gain_pp.mean()/full.gain_pp.mean()
            ratio=100*b.gain_pp.to_numpy()[boot].mean(axis=1)/full.gain_pp.to_numpy()[boot].mean(axis=1)
            row['retained_lo'],row['retained_hi']=np.percentile(ratio,[2.5,97.5])
            rows.append(row)
    res=pd.DataFrame(rows)
    write(res,'S21_fixed15.tsv')
    print(res.round(4).to_string(index=False))

if __name__=='__main__':
    interaction()
    deficits()
    if len(list((HERE/'draws').glob('CN*.tsv.gz')))==28:
        standardized()
