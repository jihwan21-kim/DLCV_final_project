"""Recompute the distributional and paired-error diagnostics used in the paper."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype']=42

def main(data,results,out):
    out.mkdir(parents=True,exist_ok=True)
    g=pd.read_json(data/'games.jsonl', lines=True)
    pred=pd.read_json(results/'split_1000_s4908/predictions.jsonl',lines=True)
    tr=g[(g.reviews>=1000) & (g.split=='train')]
    q=pred.copy()
    for k in ['M1','M2','M5']:q[k+'e']=(q[k]-q.actual).abs()
    gain=q.M1e-q.M5e
    q['rating_bin']=pd.cut(q.actual,[0,60,75,90,101],right=False)
    bins=q.groupby('rating_bin',observed=True).agg(n=('actual','size'),observed=('actual','mean'),predicted=('M5','mean'),M1_MAE=('M1e','mean'),M5_MAE=('M5e','mean'))
    bins.to_csv(out/'rating_bins.csv')
    typical=tr.actual.median()
    print('Median baseline',typical,(q.actual-typical).abs().mean(),np.mean((q.actual-typical)**2)**.5)
    print('Games helped',int((gain>0).sum()),'games hurt',int((gain<0).sum()))
    print('Per-game gain quartiles',gain.quantile([.25,.5,.75]).to_list())
    fig,ax=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
    for a in ax:
        a.spines[['top','right']].set_visible(False)
        a.tick_params(labelsize=8)
    ax[0].hist(q.actual,bins=np.arange(0,101,5),color='#297975',edgecolor='white',linewidth=.5)
    ax[0].axvline(typical,c='#713724',ls='--',lw=1.4,label='Training median')
    ax[0].set(xlabel='Observed positive reviews (%)',ylabel='Test games',title='Ratings in the primary test set')
    ax[0].legend(fontsize=7,loc='upper left',frameon=False)
    ax[1].hist(gain,bins=np.arange(-20,21,1),color='#517086',edgecolor='white',linewidth=.4)
    ax[1].axvline(0,c='#713724',ls='--',lw=1.3)
    ax[1].set(xlabel='MAE gain for a game (points)',ylabel='Test games',title='Change from adding the cover')
    for a in ax:
        a.title.set_fontsize(10);a.xaxis.label.set_fontsize(8);a.yaxis.label.set_fontsize(8)
    fig.savefig(out/'distribution.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','results','figures']:p.add_argument('--'+k,type=Path,default=Path(k))
    a=p.parse_args();main(a.data,a.results,a.figures)
