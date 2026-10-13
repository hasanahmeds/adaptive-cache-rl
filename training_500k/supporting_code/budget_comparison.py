"""Compare saved historical scores with the new run, without selecting models."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def compare_budget(root,project):
    root,project=Path(root),Path(project)
    c=json.loads((root/'config.json').read_text())
    if c['profile']!='extended':
        return {'skipped':True,'reason':'Only the 500k extended profile matches the historical experiment design.'}
    out=root/'budget_comparison';out.mkdir(exist_ok=True)
    provenance=json.loads((project/'historical_reference_metadata.json').read_text())
    reference=project/'reference_main_scores.csv'
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==provenance['reference_scores_sha256']
    old=pd.read_csv(reference);new=pd.read_csv(root/'evaluation/test/scores.csv')
    keys=['method','seed','family','trace_id']
    assert not old.duplicated(keys).any() and not new.duplicated(keys).any()
    paired=new.merge(old,on=keys,suffixes=('_current','_previous'),validate='one_to_one',how='outer',indicator=True)
    assert paired['_merge'].eq('both').all(), 'Training-budget comparison requires the same methods, seeds and traces.'
    assert paired.trace_sha256_current.eq(paired.trace_sha256_previous).all()
    assert paired.requests_current.eq(paired.requests_previous).all()
    paired['change_pp']=(paired.hit_rate_current-paired.hit_rate_previous)*100
    classical=paired[~paired.method.isin(list('ABCD'))]
    assert classical.hits_current.eq(classical.hits_previous).all(), 'Classical baseline totals changed on the same traces.'
    paired.drop(columns='_merge').to_csv(out/'paired_scores.csv',index=False)
    learned=paired[paired.method.isin(list('ABCD'))]
    summary=learned.groupby(['family','method'])[['hit_rate_previous','hit_rate_current','change_pp']].mean().reset_index()
    summary['previous_percent']=summary.hit_rate_previous*100
    summary['current_percent']=summary.hit_rate_current*100
    summary.to_csv(out/'summary.csv',index=False)
    learned.groupby(['family','method','seed'])[['hit_rate_previous','hit_rate_current','change_pp']].mean().reset_index().to_csv(out/'per_seed_summary.csv',index=False)
    colors={'A':'#4477aa','B':'#228833','C':'#cc6677','D':'#aa3377'}
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    for ax,family in zip(axes.flat,['stationary','shift','scan','combined']):
        for method in 'ABCD':
            r=summary[(summary.family==family)&(summary.method==method)].iloc[0]
            ax.plot([100000,c['train_steps']],[r.previous_percent,r.current_percent],marker='o',color=colors[method],label=method)
        for method,color in [('LRU','#444444'),('WindowLFU','#bb9900')]:
            rate=classical[(classical.family==family)&(classical.method==method)].hit_rate_current.mean()*100
            ax.axhline(rate,color=color,ls='--',label=method)
        ax.set(title=family,xlabel='Training requests per model',ylabel='Test hit rate (%)',ylim=(0,100),xticks=[100000,c['train_steps']],xticklabels=['100k (historical)','500k (current)'])
    axes[0,0].legend(ncol=3,fontsize=7)
    fig.suptitle('Descriptive budget comparison; retraining/runtime differences also apply')
    fig.savefig(out/'training_budget_comparison.png',dpi=160);plt.close(fig)
    checks={'passed':True,'paired_score_rows':len(paired),'all_trace_hashes_match':True,
            'classical_baseline_rows_unchanged':len(classical),'previous_training_requests_per_model':100000,
            'current_training_requests_per_model':c['train_steps'],'exploration_decay_requests':round(c['train_steps']*c['exploration_fraction']),
            'reference':provenance,
            'interpretation':'Historical descriptive comparison, not a within-run checkpoint experiment or causal proof. Same seeds are not additional independent seeds. Test traces were previously examined.'}
    (out/'checks.json').write_text(json.dumps(checks,indent=2))
    return checks
