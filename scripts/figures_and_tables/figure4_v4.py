"""V4. Panels A, C and D follow the archived Workflow/Figures/plot_figures.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SUP, FIG, AUD = (ROOT / d for d in ("Supplementary", "Figures", "QA"))

D = ["100", "250", "500", "1000", "3000", "5000", "10000", "Full"]
DL = ["100", "250", "500", "1k", "3k", "5k", "10k", "Full"]
COL = {
    "R1": "#1F6F9F",
    "R2": "#B84F2C",
    "R2_tieR1": "#288776",
    "R1_light": "#DCEBF3",
    "R2_light": "#F7E3DA",
    "main": "#1F6F9F",
    "south": "#B84F2C",
    "c50": "#243447",
    "c30": "#2A9D8F",
    "ink": "#1F2933",
    "muted": "#52606D",
    "grid": "#ECEFF2",
    "zero": "#7B8794",
}
P = [("R1", 50, "o", "-"), ("R2", 50, "s", "-"), ("R1", 30, "o", "--"), ("R2", 30, "s", "--")]
PRIMARY = ("R1", "R2")
MARKER = {"R1": "o", "R2": "s", "R2_tieR1": "^"}
LOW = D[:5]
S3 = "FigureS3_South_China_density_curves"
S4 = "FigureS4_MAF_panel_and_tiebreak_sensitivity"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8.3,
    "axes.labelcolor": COL["ink"],
    "axes.edgecolor": "#3E4C59",
    "axes.linewidth": 0.72,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.color": COL["ink"],
    "ytick.color": COL["ink"],
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "legend.handlelength": 2.8,
})


def read(prefix):
    return pd.read_csv(
        next(SUP.glob(f"{prefix}_*.tsv*")),
        sep="\t",
        dtype={"density": str, "band": str, "fold": str},
        low_memory=False,
    )


def style_ax(ax, letter, ylabel=None, grid=True):
    """Set the panel letter, units and subtle reference grid."""
    ax.set_title(letter, loc="left", pad=6, fontsize=11, fontweight="bold", color=COL["ink"])
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color=COL["grid"], lw=0.65)
    else:
        ax.grid(False)


def grid(rows=2, cols=2, height=6.15, width=7.15):
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained")



from io import BytesIO
from matplotlib.transforms import Bbox
plt.rcParams['svg.fonttype']='none'

def export(fig,stem,box=None):
    fig.savefig(FIG/(stem+'.pdf'),bbox_inches=box,metadata={'CreationDate':None})
    fig.savefig(FIG/(stem+'.svg'),bbox_inches=box)
    with BytesIO() as buff:
        fig.savefig(buff,format='png',dpi=600,bbox_inches=box)
        buff.seek(0)
        im=Image.open(buff).convert('RGB')
        im.save(FIG/(stem+'.png'),dpi=(600,600))
        im.save(FIG/(stem+'.tiff'),dpi=(600,600),compression='tiff_lzw')
    fig.savefig(AUD/(stem+'_preview.png'),dpi=165,bbox_inches=box)

def composition(ax):
    t=read('S09b')
    bands=['1','2','3-5','6+']
    palette=['#285A78','#60A9AC','#E5B965','#7A6D85']
    style_ax(ax,'B',ylabel=None,grid=False)
    ax.set_xlim(0,125)
    ax.set_ylim(-.70,7.8)
    ax.set_xticks([0,25,50,75,100])
    ax.set_xlabel('Share of expected or avoided losses (%)')
    ax.spines['bottom'].set_bounds(0,100)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=3)
    ys=[6.05,5.1,4.15,2.35,1.4,.45]
    ax.set_yticks(ys,['Random loss','R1 avoided','R2 avoided']*2,fontsize=7.0)
    ax.text(.10,1.046,'Carriers',fontsize=7.2,transform=ax.transAxes,va='center',color=COL['ink'])
    ax.legend(handles=[Patch(color=c,label=s) for c,s in zip(palette,['1','2','3–5','≥6'])],
              ncol=4,fontsize=7,handlelength=1.1,columnspacing=1.18,handletextpad=.45,
              loc='lower center',bbox_to_anchor=(.64,1.005),borderaxespad=0,frameon=False)
    rows=[]
    for i,pct in enumerate([50,30]):
        y=ys[3*i]+.84
        ax.text(0,y,f'{pct}% target',color=COL['ink'],weight='bold',size=7.3,va='center')
        ax.text(113,y,'1–2',ha='center',color=COL['ink'],weight='bold',size=7.3,va='center')
        for j,s in enumerate(['Random','R1','R2']):
            col='expected_loss_share_pct' if j==0 else 'avoided_share_pct'
            q=t[(t.target_pct==pct)&(t.strategy==('R1' if not j else s))].set_index('carriers')
            vals=q.loc[bands,col].to_numpy()
            assert abs(vals.sum()-100)<1e-8 and min(vals)>0
            assert abs(vals[:2].sum()-q.loc['1+2',col])<1e-8
            left=0
            for band,color,v in zip(bands,palette,vals):
                ax.barh(ys[3*i+j],v,left=left,height=.69,color=color,edgecolor='none',linewidth=0)
                left+=v
                rows.append([pct,s,band,col,v,vals[:2].sum()])
            ax.text(113,ys[3*i+j],f'{vals[:2].sum():.2f}%',ha='center',va='center',
                    color=COL['ink'],fontsize=7.0)
    ax.axhline(3.52,lw=.6,color='#CFD6DE')
    return pd.DataFrame(rows,columns=['retention_pct','strategy','band','metric','estimate','one_two_pct'])

def main():
    r=read('S12').query("cohort=='30tk6' and scenario=='primary' and density=='Full' and stratum=='carriers' and strategy in @PRIMARY and metric=='minor_gain_pp'")
    c=read('S11').query("cohort=='30tk6' and contrast=='R2 minus R1 (pp)' and metric in ['both_rate','he_nei']")
    assert len(r)==16 and len(c)==32
    fig,a=grid(height=6.15,width=7.35)
    ax=a[0,0]
    style_ax(ax,'A','Minor-allele retention gain (pp)')
    for i,(s,p,mk,_) in enumerate(P):
        t=r.query('strategy==@s and retention_pct==@p').set_index('band').loc[['1','2','3-5','6+']]
        x=np.arange(4)+(i-1.5)*.16
        ax.vlines(x,t.ci_low,t.ci_high,color=COL[s],lw=1.0,zorder=2)
        ax.scatter(x,t.estimate,s=28,marker=mk,facecolor=COL[s] if p==50 else 'white',
                   edgecolor='white' if p==50 else COL[s],linewidth=.65 if p==50 else 1,zorder=3)
    ax.axhline(0,color=COL['zero'],lw=.7,ls=':')
    ax.set_xticks(range(4),['1','2','3–5','≥6'])
    ax.set_xlabel('Observed minor-allele carriers')
    b=composition(a[0,1])
    a[0, 0].legend(
        handles=[
            Line2D(
                [0], [0], color=COL[s], marker=m, ls="none", ms=5.0,
                markerfacecolor=COL[s] if p == 50 else "white",
                markeredgecolor=COL[s], markeredgewidth=0.9, label=f"{s} ({p}%)",
            )
            for s, p, m, _ in P
        ],
        frameon=False, ncol=2, loc="upper right", fontsize=7.2,
    )

    for j, (m, ylab, leg_loc) in enumerate([
        ("both_rate", "R2 − R1 both-allele retention (pp)", "upper left"),
        ("he_nei", "R2 − R1 Nei-corrected He (pp)", "lower left"),
    ]):
        ax = a[1, j]
        style_ax(ax, "CD"[j], ylabel=ylab)
        for p, ls, mk, color in [(50, "-", "o", COL["c50"]), (30, "--", "s", COL["c30"])]:
            t = c.query("metric == @m and retention_pct == @p").set_index("density").reindex(D)
            ax.fill_between(range(len(D)), t.ci_low, t.ci_high, color=color, alpha=0.14, lw=0)
            ax.plot(
                range(len(D)), t.estimate, ls=ls, marker=mk, ms=4.0, lw=1.45, color=color,
                markerfacecolor=color if p == 50 else "white",
                markeredgecolor="white" if p == 50 else color,
                markeredgewidth=0.6 if p == 50 else 0.9,
                label=f"{p}% retained", zorder=3,
            )
        ax.axhline(0, color=COL["zero"], lw=0.75, ls=":")
        ax.set_xticks(range(len(D)), DL)
        ax.set_xlabel("Design SNPs")
        ax.legend(frameon=False, loc=leg_loc, fontsize=7.3)


    tabs=[r.assign(panel='A'),b.assign(panel='B'),c.assign(panel=np.where(c.metric.eq('both_rate'),'C','D'))]
    pd.concat(tabs,ignore_index=True).to_csv(FIG/'Figure4_source.tsv',sep='\t',index=False,float_format='%.15g')
    b.to_csv(FIG/'Figure4B_source.tsv',sep='\t',index=False,float_format='%.15g')
    fig.canvas.draw()
    fig.set_layout_engine('none')
    export(fig,'Figure4')
    box=a[0,1].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(.045)
    export(fig,'Figure4B',box)
    plt.close(fig)

if __name__=='__main__':
    main()

