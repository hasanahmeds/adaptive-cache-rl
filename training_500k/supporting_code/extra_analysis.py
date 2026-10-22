"""Additional figures and paired summaries from saved results. No model training."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FAMILIES=['stationary','shift','scan','combined']
CONDITIONS=['A','B','C','D']
COLORS={'A':'#4477aa','B':'#228833','C':'#cc6677','D':'#aa3377','LRU':'#444444','WindowLFU':'#ddaa33','LFU':'#66ccee'}
MARKERS=['o','s','^','D','v']

def crossed_interval(values,reps=1000):
    values=np.asarray(values,float);ns,nt=values.shape
    if ns<2 or nt<2:return np.nan,np.nan
    rng=np.random.default_rng(8808)
    samples=[values[np.ix_(rng.integers(ns,size=ns),rng.integers(nt,size=nt))].mean() for _ in range(reps)]
    return tuple(np.quantile(samples,[.025,.975]))

def make_extra_analysis(root,out=None):
    root=Path(root).resolve();out=Path(out or root/'additional_results').resolve();out.mkdir(parents=True,exist_ok=True)
    figures=out/'figures';tables=out/'tables';figures.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
    config=json.loads((root/'config.json').read_text());seeds=list(config['seeds'])
    s=pd.read_csv(root/'evaluation/test/scores.csv')
    effects=pd.read_csv(root/'analysis/test/factorial_effects.csv')
    probe_path=root/'capacity_probe/scores.csv'
    probe=pd.read_csv(probe_path) if probe_path.exists() else None
    overhead=pd.read_csv(root/'overhead.csv');cost=pd.read_csv(root/'cost_sensitivity.csv')
    input_files=[root/'config.json',root/'evaluation/test/scores.csv',root/'analysis/test/factorial_effects.csv',
                 root/'overhead.csv',root/'cost_sensitivity.csv']
    if probe is not None:input_files.append(probe_path)
    before={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files}
    plots=[]
    def save(fig,name,title,caption,source):
        path=figures/(name+'.png');fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)
        plots.append({'name':name,'path':str(path),'title':title,'caption':caption,'source':source})

    # A seed mean averages matched test traces before seeds are compared.
    seedmeans=s.groupby(['family','method','seed']).hit_rate.mean().reset_index()
    seedmeans.to_csv(tables/'policy_seed_means.csv',index=False)
    summary=seedmeans.groupby(['family','method']).hit_rate.agg(['mean','std','min','max','count']).reset_index()
    summary.rename(columns={'std':'between_seed_sd','count':'seed_groups'},inplace=True)
    summary['training_seeds']=np.where(summary.method.isin(CONDITIONS),summary.seed_groups,0)
    summary.to_csv(tables/'policy_seed_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,family in zip(axes.flat,FAMILIES):
        sub=seedmeans[seedmeans.family==family]
        for i,method in enumerate(CONDITIONS):
            g=sub[sub.method==method]
            for j,row in enumerate(g.itertuples()):
                ax.scatter(i+(j-(len(g)-1)/2)*.10,row.hit_rate*100,color=COLORS[method],marker=MARKERS[j%len(MARKERS)],s=40)
            ax.scatter(i,g.hit_rate.mean()*100,color='black',marker='D',s=28)
        for method in ['LRU','LFU','WindowLFU']:
            ax.axhline(sub[sub.method==method].hit_rate.iloc[0]*100,color=COLORS[method],linestyle='--',label=method,alpha=.8)
        ax.set(xticks=range(4),xticklabels=CONDITIONS,title=family,ylabel='Test hit rate (%)',ylim=(0,100))
    axes[0,0].legend(fontsize=8,ncol=3)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker=MARKERS[j%len(MARKERS)],linestyle='',color='gray',label=f'seed {seed}') for j,seed in enumerate(seeds)]
    axes[0,1].legend(handles=handles,fontsize=7,loc='lower right')
    fig.suptitle('Individual training seeds, black diamonds show condition means')
    save(fig,'01_seed_variability','Seed variability',
         'Each colored point is one training seed averaged across test traces. Black diamonds are condition means. Dashed lines are classical-policy trace means. Seed spread is descriptive, not a confidence interval.',
         'evaluation/test/scores.csv')

    # Preserve the paired seed-by-trace structure for baseline differences.
    gains=[]
    for family in FAMILIES:
        g=s[s.family==family];trace_ids=sorted(g.trace_id.unique())
        for reference in ['LRU','WindowLFU']:
            ref=g[g.method==reference].set_index('trace_id').reindex(trace_ids).hit_rate.to_numpy()
            for method in CONDITIONS:
                matrix=g[g.method==method].pivot(index='seed',columns='trace_id',values='hit_rate').reindex(index=seeds,columns=trace_ids).to_numpy()-ref
                assert not np.isnan(matrix).any()
                lo,hi=crossed_interval(matrix,config['bootstrap_reps'])
                gains.append({'family':family,'method':method,'reference':reference,'gain_pp':matrix.mean()*100,
                    'ci_low_pp':lo*100,'ci_high_pp':hi*100,'misses_avoided_per_1000':matrix.mean()*1000,
                    'ci_low_misses_per_1000':lo*1000,'ci_high_misses_per_1000':hi*1000,
                    'training_seeds':len(seeds),'traces':len(trace_ids)})
    gains=pd.DataFrame(gains);gains.to_csv(tables/'paired_baseline_gains.csv',index=False)

    contrasts=['D-B (training, enhanced)','C-A (training, basic)','D-C (features, ordered)',
               'B-A (features, shuffled)','interaction (D-C)-(B-A)','D-WindowLFU','D-LRU']
    metrics=[('overall_hit_rate','Overall'),('post_shift_hit_rate','After shifts'),('post_scan_hit_rate','After scans')]
    fig,axes=plt.subplots(1,3,figsize=(14,6),sharey=True,layout='constrained')
    for ax,(metric,label) in zip(axes,metrics):
        g=effects[(effects.family=='combined')&(effects.metric==metric)].set_index('contrast').reindex(contrasts)
        for i,row in enumerate(g.itertuples()):
            if pd.notna(row.ci_low_pp):ax.plot([row.ci_low_pp,row.ci_high_pp],[i,i],color='#4477aa',lw=2)
            ax.scatter(row.mean_difference_pp,i,color='#aa3377',s=25,zorder=3)
        ax.axvline(0,color='gray',linestyle=':');ax.set(title=label,xlabel='Paired difference (percentage points)',yticks=range(len(contrasts)),yticklabels=contrasts)
    axes[0].invert_yaxis();fig.suptitle('Combined workload: means and exploratory 95% intervals')
    save(fig,'02_factorial_intervals','Paired factorial effects',
         'Intervals are the existing crossed bootstrap intervals, preserving seed and trace pairing. They are exploratory and not adjusted for multiple comparisons. A one-seed profile has no interval. Positive values favor the first named condition.',
         'analysis/test/factorial_effects.csv')

    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    grid=gains[gains.reference=='LRU'].pivot(index='family',columns='method',values='misses_avoided_per_1000').reindex(index=FAMILIES,columns=CONDITIONS)
    limit=max(1,float(np.abs(grid.to_numpy()).max()))
    im=ax.imshow(grid.to_numpy(),cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    ax.set(xticks=range(4),xticklabels=CONDITIONS,yticks=range(4),yticklabels=FAMILIES)
    for i in range(4):
        for j in range(4):
            v=grid.iloc[i,j];ax.text(j,i,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>.65*limit else 'black')
    fig.colorbar(im,ax=ax,label='Misses avoided per 1,000 requests vs LRU')
    ax.set_title('Negative values mean more misses than LRU')
    save(fig,'03_misses_vs_lru','Misses relative to LRU',
         'One percentage point of hit-rate gain corresponds to 10 fewer misses per 1,000 requests. Values average matched seed/trace differences. The companion CSV includes paired intervals and a windowed-LFU comparison.',
         'tables/paired_baseline_gains.csv')

    if probe is not None:
        methods=CONDITIONS+['LRU','LFU','WindowLFU','Belady'];caps=sorted(probe.capacity.unique())
        grid=probe.groupby(['capacity','family','method']).hit_rate.mean().unstack()*100
        idx=pd.MultiIndex.from_product([caps,FAMILIES],names=['capacity','family']);grid=grid.reindex(index=idx,columns=methods)
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        im=ax.imshow(grid.to_numpy(),cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
        ax.set(xticks=range(len(methods)),xticklabels=['A','B','C','D','LRU','LFU','W-LFU','Belady'],
               yticks=range(len(grid)),yticklabels=[f'{cap} slots / {family}' for cap,family in idx])
        for i in range(len(grid)):
            for j in range(len(methods)):
                value=grid.iloc[i,j];ax.text(j,i,f'{value:.1f}',ha='center',va='center',fontsize=8,color='white' if value>65 else 'black')
        for i in range(4,len(grid),4):ax.axhline(i-.5,color='white',lw=3)
        fig.colorbar(im,ax=ax,label='Validation hit rate (%)');ax.set_title('Capacity probe: frozen scoring weights, no new training')
        save(fig,'04_capacity_heatmap','Workload and cache-capacity overview',
             'These are the separate capacity-probe validation traces. Each capacity has identical inputs across methods. DQN means include all trained seeds. Belady uses future requests and serves only as a bound. Larger caches also help classical policies.',
             'capacity_probe/scores.csv')
    
        control=config['capacity'];highest=max(caps)
        raw=probe.pivot(index=['family','method','seed','trace_id'],columns='capacity',values='hit_rate')
        raw.columns.name=None
        transfer=[]
        for (family,method,seed,tid),row in raw.iterrows():
            for cap in caps:
                transfer.append({'family':family,'method':method,'seed':seed,'trace_id':tid,'capacity':cap,
                    'trained_capacity':control,'control_hit_rate':row[control],'probe_hit_rate':row[cap],
                    'change_pp':(row[cap]-row[control])*100})
        transfer=pd.DataFrame(transfer);transfer.to_csv(tables/'capacity_transfer_by_trace.csv',index=False)
        transfer_means=transfer.groupby(['family','method','seed','capacity']).change_pp.mean().reset_index()
        transfer_means.to_csv(tables/'capacity_transfer_seed_means.csv',index=False)
        failures=transfer_means[(transfer_means.method.isin(CONDITIONS))&(transfer_means.capacity>control)].sort_values('change_pp')
        failures.to_csv(tables/'larger_cache_seed_changes.csv',index=False)
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
        gap_rows=[]
        for ax,family in zip(axes.flat,FAMILIES):
            lru_change=transfer_means[(transfer_means.family==family)&(transfer_means.method=='LRU')&(transfer_means.capacity==highest)].change_pp.iloc[0]
            for i,method in enumerate(CONDITIONS):
                g=transfer_means[(transfer_means.family==family)&(transfer_means.method==method)&(transfer_means.capacity==highest)]
                values=[]
                for j,row in enumerate(g.itertuples()):
                    delta=row.change_pp-lru_change;values.append(delta)
                    ax.scatter(i+(j-(len(g)-1)/2)*.10,delta,color=COLORS[method],marker=MARKERS[j%len(MARKERS)],s=45)
                    gap_rows.append({'family':family,'method':method,'seed':row.seed,'capacity':highest,'control':control,'change_in_gap_vs_lru_pp':delta})
                ax.scatter(i,np.mean(values),marker='D',color='black',s=28)
            ax.axhline(0,color='gray',linestyle=':');ax.set(title=family,xticks=range(4),xticklabels=CONDITIONS,ylabel='Change in gap vs LRU (pp)')
        axes[0,1].legend(handles=handles,fontsize=7,loc='lower right')
        pd.DataFrame(gap_rows).to_csv(tables/'capacity_relative_to_lru.csv',index=False)
        fig.suptitle(f'Transfer from {control} to {highest} slots: every trained seed')
        save(fig,'05_transfer_seed_sensitivity','Seed sensitivity under capacity transfer',
             'Each point is the change in the learned policy\'s gap against LRU when moving to the largest cache. Positive values improve relative to LRU. Black diamonds are seed means. This separates extra cache space from relative policy robustness. No confidence interval is shown.',
             'tables/capacity_relative_to_lru.csv')
    
    learning=[]
    for method in CONDITIONS:
        for seed in seeds:
            folder=root/'models'/f'{method}_seed{seed}'
            curve=pd.read_csv(folder/'learning_curve.csv')
            audits=[json.loads(line) for line in (folder/'training_traces.jsonl').read_text().splitlines()]
            for episode,row in enumerate(curve.itertuples()):
                assert audits[episode]['episode']==episode
                learning.append({'method':method,'seed':seed,'family':audits[episode]['family'],
                                 'steps':row.steps,'training_hit_rate':row.hit_rate})
    learning=pd.DataFrame(learning);learning.to_csv(tables/'training_by_workload.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,family in zip(axes.flat,FAMILIES):
        for method in CONDITIONS:
            g=learning[(learning.family==family)&(learning.method==method)].groupby('steps').training_hit_rate.agg(['mean','min','max'])
            ax.plot(g.index,g['mean']*100,label=method,color=COLORS[method],marker='.',lw=1.5)
            ax.fill_between(g.index,g['min']*100,g['max']*100,color=COLORS[method],alpha=.12)
        ax.set(title=family,xlabel='Training requests',ylabel='Episode hit rate (%)',ylim=(0,100))
    axes[0,0].legend(ncol=4,fontsize=8);fig.suptitle('Training diagnostics by workload, bands show seed min-max')
    save(fig,'06_training_by_workload','Training progress by workload',
         'Episodes are labeled from their saved training audit, rather than mixing all workload families in one moving average. Bands show seed minima/maxima, not confidence intervals. Ordered and shuffled training rewards differ by construction, so these are diagnostics rather than held-out comparisons.',
         'models/*/learning_curve.csv and training_traces.jsonl')

    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for method in CONDITIONS:
        g=cost[cost.method==method].groupby('assumed_extra_miss_cost_us').estimated_net_saved_us_per_request.agg(['mean','min','max'])
        ax.plot(g.index,g['mean'],marker='o',label=method,color=COLORS[method])
        ax.fill_between(g.index,g['min'],g['max'],alpha=.12,color=COLORS[method])
    lru=cost[cost.method=='LRU'].sort_values('assumed_extra_miss_cost_us')
    ax.plot(lru.assumed_extra_miss_cost_us,lru.estimated_net_saved_us_per_request,'k--',label='LRU')
    ax.axhline(0,color='gray',linestyle=':');ax.set_xscale('log')
    ax.set(xlabel='Assumed additional miss cost (us, logarithmic scale)',ylabel='Modeled net saved us/request vs windowed LFU',title='Cost sensitivity on the separate timing benchmark')
    ax.legend(ncol=5,fontsize=8)
    save(fig,'07_cost_sensitivity','Hit gains after processing overhead',
         'Positive values indicate modeled net savings relative to windowed LFU. Lines use the existing four assumed miss costs. Bands show seed min-max, not confidence intervals. This is a sensitivity calculation on the separate timing trace, not measured backend latency or whole-test hit rate.',
         'cost_sensitivity.csv')

    methods=['Random','LRU','LFU','WindowLFU']+CONDITIONS
    memory=overhead.groupby('method')[['metadata_bytes_end','q_weight_bytes']].median().reindex(methods)/1024
    memory.to_csv(tables/'memory_kib.csv')
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    ax.bar(methods,memory.metadata_bytes_end,label='Approximate policy metadata')
    ax.bar(methods,memory.q_weight_bytes,bottom=memory.metadata_bytes_end,label='Inference Q weights')
    ax.set(ylabel='KiB',title='Approximate inference storage, framework memory excluded');ax.legend()
    save(fig,'08_memory','Metadata and neural-weight storage',
         'Bars separate approximate end-state Python/NumPy metadata from inference Q-network tensor bytes. These are not peak process-memory measurements. Training replay arrays, optimizer state, target networks and framework allocation are excluded from these inference-storage bars.',
         'overhead.csv')

    for p in input_files:assert hashlib.sha256(p.read_bytes()).hexdigest()==before[str(p.relative_to(root))]
    write_pdf(plots,out/'Additional_Results_and_Graphs.pdf',root.name)
    (out/'analysis_checks.json').write_text(json.dumps({'figures':len(plots),'input_files_unchanged':True,
        'new_training_requests':0,'source_run':root.name,'training_seeds':len(seeds),
        'note':'Extra summaries reuse existing observations. They are not independent experiments.'},indent=2))
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Created',len(plots),'figures and',len(list(tables.glob('*.csv'))),'tables in',out)
    return plots

def write_pdf(plots,path,run_name):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Image,Spacer,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.pagesizes import landscape,A4
    from reportlab.lib.utils import ImageReader
    from xml.sax.saxutils import escape
    try:
        from report_fonts import register_report_fonts
        register_report_fonts()
    except ImportError:pass
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='CaptionX',fontName='Helvetica',fontSize=9,leading=12,spaceAfter=6))
    styles['Heading1'].fontName='Helvetica-Bold';styles['Heading1'].fontSize=15;styles['Heading1'].leading=18
    story=[]
    for i,item in enumerate(plots):
        story.append(Paragraph(escape(f'{i+1}. '+item['title']),styles['Heading1']))
        story.append(Paragraph(escape('Additional results | '+run_name+' | Current-run observations; no extra training for these plots'),styles['CaptionX']))
        w,h=ImageReader(item['path']).getSize();scale=min(760/w,290/h)
        story.append(Image(item['path'],width=w*scale,height=h*scale));story.append(Spacer(1,6))
        story.append(Paragraph(escape(item['caption']),styles['CaptionX']))
        story.append(Paragraph(escape('Source: '+item['source']),styles['CaptionX']))
        if i<len(plots)-1:story.append(PageBreak())
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.drawString(36,21,'Cache RL | Additional analysis');canvas.drawRightString(806,21,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=landscape(A4),leftMargin=36,rightMargin=36,topMargin=24,bottomMargin=34).build(story,onFirstPage=footer,onLaterPages=footer)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--out',default=None)
    args=parser.parse_args();make_extra_analysis(args.run,args.out)
