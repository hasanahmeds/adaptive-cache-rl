# Differences are paired by seed and trace. Bootstrap intervals are exploratory; events are not independent training seeds.
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import CONDITIONS,FAMILIES

ORDER=['Random','LRU','LFU','WindowLFU','A','B','C','D','Belady']

def crossed_interval(matrix,reps=1000,seed=8808):
    """Resample independent training-seed rows and trace columns, preserving pairing."""
    matrix=np.asarray(matrix,float)
    ns,nt=matrix.shape
    if ns<2 or nt<2: return float('nan'),float('nan')
    rng=np.random.default_rng(seed)
    boot=[matrix[np.ix_(rng.integers(ns,size=ns),rng.integers(nt,size=nt))].mean() for _ in range(reps)]
    return tuple(float(x) for x in np.quantile(boot,[.025,.975]))

def effects(c,scores,events):
    metrics={'overall_hit_rate':scores[['method','seed','family','trace_id','hit_rate']]}
    for event,label in [('shift','post_shift_hit_rate'),('scan_end','post_scan_hit_rate')]:
        sub=events[events.event==event]
        agg=sub.groupby(['method','seed','family','trace_id'])[['requests','misses']].sum().reset_index()
        agg['hit_rate']=1-agg.misses/agg.requests
        metrics[label]=agg
    output=[]
    contrasts={'D-B (training, enhanced)':{'D':1,'B':-1},'C-A (training, basic)':{'C':1,'A':-1},
      'D-C (features, ordered)':{'D':1,'C':-1},'B-A (features, shuffled)':{'B':1,'A':-1},
      'interaction (D-C)-(B-A)':{'D':1,'C':-1,'B':-1,'A':1},'D-WindowLFU':{'D':1,'WindowLFU':-1},'D-LRU':{'D':1,'LRU':-1}}
    for metric,data in metrics.items():
        for family,group in data.groupby('family'):
            traces=sorted(group.trace_id.unique())
            mats={}
            for method in set(m for cs in contrasts.values() for m in cs):
                sub=group[group.method==method]
                if method in CONDITIONS:
                    mat=sub.pivot(index='seed',columns='trace_id',values='hit_rate').reindex(index=list(c.seeds),columns=traces).to_numpy()
                else:
                    vals=sub.set_index('trace_id').reindex(traces).hit_rate.to_numpy()
                    mat=np.tile(vals,(len(c.seeds),1))
                if np.isnan(mat).any(): raise AssertionError('Incomplete comparison data')
                mats[method]=mat
            for name,coeff in contrasts.items():
                diff=sum(mats[m]*w for m,w in coeff.items())
                lo,hi=crossed_interval(diff,c.bootstrap_reps)
                output.append({'metric':metric,'family':family,'contrast':name,'mean_difference_pp':diff.mean()*100,
                  'ci_low_pp':lo*100,'ci_high_pp':hi*100,'training_seeds':len(c.seeds),'traces':len(traces),
                  'interval_note':'exploratory crossed bootstrap; not multiplicity adjusted' if len(c.seeds)>1 else 'not estimated: only one training seed'})
    return pd.DataFrame(output)

def make_analysis(c,root,split='test'):
    root=Path(root); source=root/'evaluation'/split; out=root/'analysis'/split; out.mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(source/'scores.csv'); events=pd.read_csv(source/'events.csv'); bins=pd.read_csv(source/'event_bins.csv')
    summary=scores.groupby(['family','method']).hit_rate.agg(['mean','std','count']).reset_index()
    summary.to_csv(out/'descriptive_summary.csv',index=False)
    effect=effects(c,scores,events); effect.to_csv(out/'factorial_effects.csv',index=False)
    # All per-seed results retained; pooled SD is descriptive only.
    scores.groupby(['family','method','seed']).hit_rate.mean().reset_index().to_csv(out/'seed_means.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,family in zip(axes.flat,FAMILIES):
        sub=summary[summary.family==family].set_index('method').reindex(ORDER)
        ax.bar(ORDER,sub['mean'],color=['#b1bdc7']*4+['#4093a7']*4+['#705e9c'])
        ax.set(title=family,ylabel='Mean hit rate',ylim=(0,1)); ax.tick_params(axis='x',rotation=40)
    fig.suptitle(f'{c.profile.upper()}: held-out {split} traces; {len(c.seeds)} training seed(s) per DQN condition')
    fig.savefig(out/'hit_rates.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,event in zip(axes,['shift','scan_end']):
        for method in ['LRU','LFU','WindowLFU','A','B','C','D']:
            sub=bins[(bins.family=='combined')&(bins.event==event)&(bins.method==method)]
            # Aggregate events within trace first; then average traces/seeds.
            s=sub.groupby(['seed','trace_id','offset'])[['requests','misses']].sum()
            s['miss_rate']=s.misses/s.requests
            curve=s.reset_index().groupby('offset').miss_rate.mean()
            ax.plot(curve.index,curve.values,label=method)
        ax.set(title=event.replace('_',' '),xlabel='Requests since event (bin start)',ylabel='Mean miss rate',ylim=(0,1))
    axes[0].legend(ncol=2,fontsize=8); fig.suptitle('Combined workload: descriptive event curves')
    fig.savefig(out/'post_event_misses.png',dpi=150); plt.close(fig)
    # Rolling curve for an explicitly selected example, not the best trace/run.
    tid=f'{split}_combined_0_0'
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    for m in ['LRU','WindowLFU','A','B','C','D','Belady']:
        seed=c.seeds[0] if m in CONDITIONS else -1
        h=np.load(source/'hits'/f'{m}_{seed}_{tid}.npy')
        y=np.convolve(h,np.ones(c.rolling_window)/c.rolling_window,mode='valid')
        ax.plot(np.arange(c.rolling_window-1,len(h)),y,label=m)
    meta=json.loads((root/'traces'/split/(tid+'.json')).read_text())
    for e in meta['events']:
        if e['type']=='shift': ax.axvline(e['index'],color='#222222',alpha=.2,linestyle='--')
        elif e['type']=='scan_start': ax.axvspan(e['index'],min(c.eval_length,e['index']+meta['scan_length']),color='#d9a448',alpha=.12)
    ax.set(xlabel='Request index',ylabel='Rolling hit rate',ylim=(0,1),title=f'Preselected example: {tid}; first training seed')
    ax.legend(ncol=4,fontsize=8); fig.savefig(out/'rolling_example.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    for cond in CONDITIONS:
        for seed in c.seeds:
            log=pd.read_csv(root/'models'/f'{cond}_seed{seed}'/'learning_curve.csv')
            if len(log): ax.plot(log.steps,log.hit_rate.rolling(5,min_periods=1).mean(),label=f'{cond}/{seed}',alpha=.7)
    ax.set(xlabel='Training requests',ylabel='Episode hit rate (5-episode moving mean)',title='Training diagnostics; ordered/shuffled episode rewards are not a fair test comparison')
    ax.legend(ncol=4,fontsize=7); fig.savefig(out/'learning_curves.png',dpi=150); plt.close(fig)
    if (root/'overhead.csv').exists():
        overhead=pd.read_csv(root/'overhead.csv').groupby('method').processing_us_per_request.median()
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for method in overhead.index:
            hit=summary[(summary.family=='combined')&(summary.method==method)]['mean'].iloc[0]
            ax.scatter(overhead[method],hit); ax.annotate(method,(overhead[method],hit),xytext=(4,4),textcoords='offset points')
        ax.set(xlabel='Median prototype management microseconds/request (CPU)',ylabel='Combined-workload test hit rate',title='Hit rate versus overhead: separate fixed benchmark trace')
        fig.savefig(out/'overhead_tradeoff.png',dpi=150); plt.close(fig)
    return effect
