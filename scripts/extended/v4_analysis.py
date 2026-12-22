"""Rebuild V4 additions using the local archived V3 tables only. Python 3.12."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
sup=root/'Supplementary'
qa=root/'QA'
def read(prefix,**kw):
    f,=sup.glob(prefix+'_*.tsv*')
    return pd.read_csv(f,sep='\t',**kw)
def write(frame,path):
    frame.to_csv(path,sep='\t',index=False,float_format='%.15g')
def primary(x):
    return x.query("cohort=='30tk6' and scenario=='primary'").copy()
idx=np.random.default_rng(20261221).integers(0,28,(10000,28))
# S9b. Pooled site-allele totals, with paired breed bootstrap for contrasts.
x=primary(read('S09')).query("density=='Full' and stratum=='carriers' and strategy in ['R1','R2']")
np.testing.assert_allclose(x.random_lost_n-x.lost_n,x.allele_losses_avoided,atol=1e-7)
rows=[]
for (pct,s),g in x.groupby(['retention_pct','strategy']):
    assert len(g)==112 and not g.duplicated(['population','band']).any()
    def group_sum(b):
        t=b.groupby('population')[['sites','random_lost_n','allele_losses_avoided']].sum().sort_index()
        assert t.shape==(28,3) and t.random_lost_n.min()>0
        return t.to_numpy()
    total=group_sum(g)
    for band in ['1','2','3-5','6+','1+2']:
        sub=group_sum(g[g.band.isin(['1','2'] if band=='1+2' else [band])])
        shares=100*sub.sum(axis=0)/total.sum(axis=0)
        ratios=100*sub[idx].sum(axis=1)/total[idx].sum(axis=1)
        ci=np.percentile(ratios[:,2]-ratios[:,1],[2.5,97.5])
        rows.append([pct,s,band,*sub.sum(axis=0),*shares,shares[2]-shares[1],*ci,
            100*sub[:,2].sum()/sub[:,1].sum(),100*(sub[:,2]/sub[:,1]).mean()])
carrier=pd.DataFrame(rows,columns='target_pct strategy carriers sites expected_lost avoided site_share_pct expected_loss_share_pct avoided_share_pct excess_pp lo_pp hi_pp pooled_rescue_pct equal_breed_rescue_pct'.split())
check=read('S12').query("cohort=='30tk6' and scenario=='primary' and density=='Full' and stratum=='carriers' and metric=='contribution_pct' and strategy in ['R1','R2']")
match=carrier.merge(check,left_on=['target_pct','strategy','carriers'],right_on=['retention_pct','strategy','band'],validate='1:1')
assert len(match)==16
np.testing.assert_allclose(match.avoided_share_pct,match.estimate,atol=1e-8,rtol=0)
assert carrier.groupby(['target_pct','carriers']).expected_loss_share_pct.nunique().max()==1
write(carrier,sup/'S09b_loss_composition.tsv')
print(carrier.query("carriers=='1+2'").to_string(index=False))

# Three different fold-specific selections per replicate. Sum counts before rates.
cols='cohort population scenario retention_pct fold strategy density panel_rep sites both_n random_both_n'.split()
x=primary(read('S08',usecols=cols)).query("retention_pct==50")
keys=['population','strategy','density','panel_rep']
assert not x.duplicated(keys+['fold']).any() and x.groupby(keys).fold.nunique().eq(3).all()
p=x.groupby(keys,as_index=False)[['sites','both_n','random_both_n']].sum()
assert p.groupby('population').sites.nunique().eq(1).all()
assert p.groupby('population').random_both_n.nunique().eq(1).all()
p['gain_pp']=100*(p.both_n-p.random_both_n)/p.sites
p['rate_pct']=100*p.both_n/p.sites
ref=primary(read('S01')).query('retention_pct==50').set_index(keys[:3]).sort_index()
avg=p.groupby(keys[:3]).gain_pp.mean().sort_index()
assert avg.index.equals(ref.index) and len(avg)==672
print('S08 vs S01 maximum absolute discrepancy (pp)',(avg-ref.both_gain_pp).abs().max())
np.testing.assert_allclose(avg,ref.both_gain_pp,rtol=0,atol=1e-8)
base=p[p.density=='Full'][keys[:2]+['both_n','gain_pp']].rename(columns={'both_n':'full_both_n','gain_pp':'full_gain_pp'})
p=p[p.density!='Full'].merge(base,on=keys[:2],validate='m:1')
p['density']=p.density.astype(int)
delta=p.full_both_n-p.both_n
p['loss_pp']=100*delta/p.sites
# Compare counts directly to avoid rounding on exact thresholds.
p['gt05']=200*delta>p.sites
p['gt1']=100*delta>p.sites
p['below_random']=p.gain_pp<0
write(p,qa/'replicate_counts.tsv')
def summary(keys):
    t=p.groupby(keys,as_index=False).agg(n=('loss_pp','size'),mean_loss_pp=('loss_pp','mean'),
        p90_loss_pp=('loss_pp',lambda a:a.quantile(.90)),n_gt_05pp=('gt05','sum'),
        n_gt_1pp=('gt1','sum'),n_below_random_mean=('below_random','sum'))
    for v in ['gt_05pp','gt_1pp','below_random_mean']:
        t[v+'_pct']=100*t['n_'+v]/t.n
    t.insert(0,'target_pct',50)
    return t
ss=summary(['strategy','density'])
bb=summary(['strategy','density','population'])
assert len(ss)==21 and ss.n.eq(840).all() and len(bb)==588 and bb.n.eq(30).all()
heat=bb.merge(read('FigureS5'),validate='1:1')
assert len(heat)==392
np.testing.assert_allclose(heat.mean_loss_pp,heat.loss_vs_full_pp,atol=1e-8,rtol=0)
write(ss,sup/'S23_panel_summary.tsv')
write(bb,sup/'S23b_panels_by_breed.tsv')
print(ss.query('density==3000').to_string(index=False))
# Spearman correlations with paired resampling and average ranks for ties.
cov=read('Table_Breed').query("Cohort=='30tk6'").set_index('PopCode').F_Offdiag_SD.sort_index()
def ranked(x):
    r=pd.DataFrame(x).rank(axis=1).to_numpy()
    r-=r.mean(axis=1,keepdims=True)
    return r/np.sqrt((r*r).sum(axis=1,keepdims=True))
rows=[]
rc=ranked(cov.to_numpy()[idx])
detail=cov.to_frame()
for strategy in ['R1','R2']:
    for name,table,col in [('Full_gain',base,'full_gain_pp'),('Full_minus_3000',bb.query('density==3000'),'mean_loss_pp')]:
        y=table[table.strategy==strategy].set_index('population')[col].loc[cov.index]
        assert y.notna().all() and len(y)==28
        detail[strategy+'_'+name+'_pp']=y
        boot=(rc*ranked(y.to_numpy()[idx])).sum(axis=1)
        assert np.isfinite(boot).all()
        rows.append([strategy,name,cov.rank().corr(y.rank()),*np.percentile(boot,[2.5,97.5]),28,50,10000])
assoc=pd.DataFrame(rows,columns='strategy outcome spearman lo hi n_breeds target_pct bootstrap_draws'.split())
write(assoc,sup/'S24_coancestry.tsv')
write(detail.reset_index(),qa/'S24_inputs.tsv')
print(assoc.to_string(index=False))

