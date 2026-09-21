# The PDF reads the actual output tables. It does not assume that RL or either intervention improves performance.
"""Write a progress report using this run's results, without assuming RL wins."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
from datetime import datetime
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from report_fonts import register_report_fonts

def build_report(c,root,student_id=''):
    register_report_fonts()
    root=Path(root); a=root/'analysis/test'
    scores=pd.read_csv(root/'evaluation/test/scores.csv')
    effects=pd.read_csv(a/'factorial_effects.csv')
    events=pd.read_csv(root/'evaluation/test/events.csv')
    training=pd.read_csv(root/'training_summary.csv')
    overhead=pd.read_csv(root/'overhead.csv')
    cost=pd.read_csv(root/'cost_sensitivity.csv')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=9.2,leading=12.5,spaceAfter=7))
    styles.add(ParagraphStyle(name='SmallX',parent=styles['BodyX'],fontSize=7.7,leading=10,spaceAfter=5))
    story=[]
    def p(text,style='BodyX'): story.append(Paragraph(text,styles[style]))
    def head(text):p(text,'Heading2')
    def table(rows,widths):
        cells=[[Paragraph(escape(str(v)),styles['SmallX']) for v in row] for row in rows]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef3')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#cedbe4'))]))
        story.extend([t,Spacer(1,8)])
    head('Title')
    p('Cache Replacement Under Changing Workloads','Title')
    date=datetime.now(ZoneInfo('America/Chicago')).strftime('%B %d, %Y')
    p('Project progress report | '+escape(date)+((' | Student: '+escape(student_id)) if student_id else ''),'SmallX')
    p(f'<b>Evidence level: {c.profile}.</b> {len(c.seeds)} training seeds per condition; {c.train_steps:,} requests per model. '+('This reduced smoke run checks the software, not the research hypotheses.' if c.profile=='smoke' else 'This report summarizes the completed core experiment; conclusions remain exploratory.'))
    head('Research Questions')
    p('<b>Do short-window request features and temporally structured training improve cache hit rate after unseen popularity shifts and scan bursts?</b> The contribution is a controlled feature and workload study, including adaptation and processing cost, rather than using DQN alone.')
    head('Setup')
    p(f'The simulator holds {c.capacity} equal-size objects from a catalog of {c.catalog}. Every step processes one request. Reward is 1 for a hit and 0 for a miss, measured before insertion. Fixed slot actions select the victim on full-cache misses; hits and initial fills ignore actions. Histories update after access, so the observation includes the current request but no future requests, regime labels or future counts. Discounting is per request (gamma {c.gamma}); test hit rates are undiscounted.')
    table([['Condition','Observation','Training order'],['A','Occupancy, recency, long-window counts','Shuffled'],['B','Basic + short counts and window diversity','Shuffled'],['C','Basic','Ordered'],['D','Enhanced','Ordered']],[55,275,155])
    p('All four conditions use one shared scorer applied to each cached object, with request/global context and symmetric mean-pooled slot context. This prevents arbitrary slot positions from having separate scoring rules. Basic and enhanced feature bundles have different input sizes and parameter counts; the comparison does not isolate short counts from diversity or model capacity.')
    p('Workloads and separation of data')
    p(f'Training episodes contain {c.episode_length:,} requests and cycle through stationary, shift, scan and combined families. Source traces are paired across A-D; shuffling preserves each episode\'s request multiset. Training intervals are {c.train_intervals}, scan lengths {c.train_scans}. Test intervals {c.test_intervals} and scans {c.test_scans} were absent from training. Tests contain {scores.trace_id.nunique()} traces of {c.eval_length:,} requests; validation contains {4*c.validation_traces_per_family} separate traces. Cold-start misses are retained. Random, LRU, cumulative LFU and {c.long}-request windowed LFU use the same evaluation traces. Belady uses future requests solely as an oracle bound; ARC is deferred.')
    p('The architecture was selected during earlier development and a validation pilot. This self-contained rerun preserves revised test namespace 6606, which was already examined in the earlier completed v2 run. It reuses an examined protocol, not a new independent confirmation. The extended profile increases training to 500,000 requests per model while preserving the original 30,000-request exploration decay. Do not tune against these test results or count this rerun as extra training seeds.','SmallX')
    story.append(PageBreak())
    head('Observations')
    verification=json.loads((root/'verification.json').read_text())
    p(f'I completed {len(training)} main models, totaling {int(training.steps.sum()):,} training requests. Summed training time was {training.seconds.sum()/60:.2f} minutes. The code suite recorded {verification["tests_run"]} tests, {verification["failures"]} failures and {verification["errors"]} errors. The saved files include initial-weight signatures, CPU/build details, model hashes, learning curves and per-request hit records.')
    p('This experiment reuses a previously examined test protocol. The extended profile changes the training budget, not the cache size, seed count or evaluation protocol. A fresh Colab runtime starts new training. Identical seeds do not establish exact cross-runtime training reproduction. I retain each run separately and do not select the higher-scoring run or count repeated seeds as extra independent evidence. The capacity probe uses the current run’s trained models without further learning.','SmallX')

    head('Results')
    p('Overall test hit rates (%)')
    means=scores.groupby(['family','method']).hit_rate.mean().unstack()*100
    methods=['Random','LRU','LFU','WindowLFU','A','B','C','D','Belady']
    rows=[['Family']+[('W-LFU' if m=='WindowLFU' else m) for m in methods]]
    for f in ['stationary','shift','scan','combined']:
        rows.append([f]+[f'{means.loc[f,m]:.2f}' for m in methods])
    table(rows,[68]+[46.3]*9)
    p('DQN entries average training seeds and traces; classical entries average traces. W-LFU means windowed LFU. Belady is a future-aware bound. Random, per-seed results and raw hit arrays are also retained.','SmallX')
    p('Paired factorial comparisons on combined traces')
    selected=effects[(effects.family=='combined')&(effects.metric=='overall_hit_rate')]
    rows=[['Contrast','Mean difference (pp)','Exploratory 95% interval']]
    for row in selected.itertuples():
        ci='Not estimated: one seed' if pd.isna(row.ci_low_pp) else f'[{row.ci_low_pp:+.2f}, {row.ci_high_pp:+.2f}]'
        rows.append([row.contrast,f'{row.mean_difference_pp:+.2f}',ci])
    table(rows,[245,90,150])
    p(f'Positive differences favor the first named condition. Intervals resample independent training-seed rows and trace columns while preserving method pairing. This run has {len(c.seeds)} seed(s) and {c.eval_traces_per_family} traces per family. Intervals are exploratory and not adjusted for multiple comparisons; one-seed runs have no interval. Requests and repeated events are not treated as independent training replicates.')
    p('I interpret the feature effects, training-order effects and interaction separately. Their signs need not agree. The table retains the observed differences even when a classical policy remains stronger. The uncertainty estimates are exploratory, not a guarantee of general performance.','SmallX')
    story.append(PageBreak())
    p('Results continued: recovery after changes')
    p(f'Post-event windows cover up to {c.event_window} requests after a shift or scan end, stopping at the next labeled event or trace end. Events are pooled within each trace before averaging across traces and seeds. Post-scan metrics describe recovery after a burst, not hits during the burst.')
    post=events.groupby(['family','event','method','seed','trace_id'])[['requests','misses']].sum().reset_index()
    post['hit_rate']=1-post.misses/post.requests
    summary=post.groupby(['family','event','method']).hit_rate.mean().unstack()*100
    summary.to_csv(a/'post_event_summary_percent.csv')
    rows=[['Family / event','B','D','LRU','W-LFU']]
    for f,e in [('shift','shift'),('combined','shift'),('scan','scan_end'),('combined','scan_end')]:
        row=summary.loc[(f,e)]
        rows.append([f+' / '+e]+[f'{row[m]:.2f}%' for m in ['B','D','LRU','WindowLFU']])
    table(rows,[185,75,75,75,75])
    story.append(Image(str(a/'post_event_misses.png'),width=485,height=176))
    p(f'Descriptive combined-workload miss curves in {c.event_bin}-request bins. Later bins may contain fewer events because windows stop at the next event. No confidence bands are shown.','SmallX')
    for event,label in [('post_shift_hit_rate','After shifts'),('post_scan_hit_rate','After scans')]:
        subset=effects[(effects.family=='combined')&(effects.metric==event)]
        values={row.contrast:row.mean_difference_pp for row in subset.itertuples()}
        p(f'{label} on combined traces, D differs from B by {values["D-B (training, enhanced)"]:+.2f} points, LRU by {values["D-LRU"]:+.2f}, and windowed LFU by {values["D-WindowLFU"]:+.2f}. A win against one baseline in a recovery window is not an overall win.')
    p('Limits of the evidence')
    p('The study uses synthetic demand, equal-size objects, mandatory insertion, a single training cache size and a fixed budget. Scan objects are unique within a burst, not globally unique. Feature histories are partially observed. Training may be insufficient, and gamma optimizes a discounted objective rather than the reported total hit rate. No real-trace or deployment result is claimed. The longer budget and frozen-weight cache-size probe are measured extensions in this run. More independent seeds, ARC, real traces and untouched test traces remain future work.')
    story.append(PageBreak())
    p('Results continued: processing and memory cost')
    agg=overhead.groupby('method')[['processing_us_per_request','metadata_bytes_end','q_weight_bytes']].median()
    rows=[['Policy','CPU us/request','Metadata bytes','Q-weight bytes']]
    for m in ['Random','LRU','LFU','WindowLFU','A','B','C','D']:
        row=agg.loc[m];rows.append([m,f'{row.processing_us_per_request:.2f}',f'{row.metadata_bytes_end:,.0f}',f'{row.q_weight_bytes:,.0f}'])
    table(rows,[95,120,135,135])
    p(f'These are medians over a separate fixed {int(overhead.requests.iloc[0]):,}-request benchmark, {c.overhead_repeats} timing repeats and DQN seeds. Timing includes causal metadata maintenance and eviction inference, but excludes trace generation/loading. Metadata is an approximate end-state recursive Python/NumPy size; weights exclude framework memory. This is prototype performance, not optimized production latency. Training replay allocations and network parameter counts are retained separately.')
    basic=training[training.condition=='A'].iloc[0]
    enhanced=training[training.condition=='B'].iloc[0]
    p(f'The basic and enhanced scorers contain {int(basic.q_parameters):,} and {int(enhanced.q_parameters):,} Q-network parameters. Their training replay arrays occupy {basic.replay_allocated_array_bytes/1000000:.2f} MB and {enhanced.replay_allocated_array_bytes/1000000:.2f} MB. Replay storage is separate from deployment metadata.','SmallX')
    sub=cost[(cost.method.isin(list('ABCD')))]
    negative=int((sub.estimated_net_saved_us_per_request<0).sum())
    p(f'In {negative} of {len(sub)} DQN sensitivity cases, modeled net savings versus windowed LFU are negative. The model multiplies the benchmark hit-rate gain by an assumed extra miss cost (10, 100, 1,000 or 10,000 microseconds), then subtracts extra mean management time. It is not a measured backend speedup.')
    probe_file=root/'capacity_probe/scores.csv'
    if probe_file.exists():
        story.append(PageBreak())
        p('Results continued: frozen-weight cache-size probe')
        probe=pd.read_csv(probe_file)
        p('I evaluated the current trained scoring weights at half, original and double cache capacity. I rebuilt the action and observation spaces and copied all trained tensors without updates. The catalog, feature windows, request traces and reward rules remain fixed. This is a separate zero-shot robustness check. Its validation indices repeat the earlier exploratory probe, so these are not a new independent holdout.')
        mean=probe[probe.family=='combined'].groupby(['capacity','method']).hit_rate.mean().unstack()*100
        rows=[['Slots','A','B','C','D','LRU','W-LFU']]
        for cap,row in mean.iterrows():
            cells=[str(cap)]
            for method in ['A','B','C','D','LRU','WindowLFU']:
                group=probe[(probe.capacity==cap)&(probe.family=='combined')&(probe.method==method)]
                value=Decimal(int(group.hits.sum()))*100/Decimal(int(group.requests.sum()))
                cells.append(str(value.quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))+'%')
            rows.append(cells)
        table(rows,[47]+[73]*6)
        p('Combined-workload validation means. DQN values average the current training seeds and two traces. Classical values average two traces. All other workload and per-seed results are retained in the CSV files.','SmallX')
        story.append(Image(str(root/'capacity_probe/capacity_probe.png'),width=485,height=159))
        per_seed=probe[(probe.family=='combined')&probe.method.isin(list('ABCD'))].groupby(['method','seed','capacity']).hit_rate.mean().unstack()*100
        low=c.capacity;high=min(c.catalog,2*c.capacity)
        delta=per_seed[high]-per_seed[low]
        key=delta.idxmin();fall=float(delta.loc[key])
        if fall<0:
            p(f'The largest observed fall from {low} to {high} slots was {key[0]}, seed {key[1]}: {per_seed.loc[key,low]:.2f}% to {per_seed.loc[key,high]:.2f}%, a change of {fall:+.2f} points. I retain this failure rather than averaging it away. This probe does not identify its internal cause.')
        else:
            p(f'No model’s combined-workload mean fell between {low} and {high} slots in this run. The earlier failure therefore did not repeat on this measure. I do not insert the historical failure into the current results.')
        if ('C',2) in per_seed.index and c.capacity==32:
            c2=per_seed.loc[('C',2)]
            p(f'C seed 2 in this run reached {c2.loc[low]:.2f}% at {low} slots and {c2.loc[high]:.2f}% at {high} slots. Its current change is {c2.loc[high]-c2.loc[low]:+.2f} points. This is the directly comparable current pair, regardless of which model has the largest decline.','SmallX')
        p('An earlier exploratory run had a C seed-2 fall from 65.28% to 31.54% when moving from 32 to 64 slots. The current table and paragraph are calculated from this new run. A flexible network interface does not establish robust decisions at another capacity.','SmallX')
    budget_file=root/'budget_comparison/summary.csv'
    if budget_file.exists():
        story.append(PageBreak())
        p('Results continued: training-budget extension')
        comparison=pd.read_csv(budget_file)
        p('The saved 100,000-request results are compared with this new 500,000-request run on identical test-request hashes. This is a descriptive historical comparison. Different runtime or library builds also influence retraining, so the difference does not isolate the causal effect of training length. Earlier test traces were examined before this extension.')
        rows=[['Condition','Family','Previous 100k (%)','Current 500k (%)','Change (pp)']]
        for row in comparison[comparison.family=='combined'].itertuples():
            rows.append([row.method,row.family,f'{row.previous_percent:.2f}',f'{row.current_percent:.2f}',f'{row.change_pp:+.2f}'])
        table(rows,[65,100,115,115,90])
        story.append(Image(str(root/'budget_comparison/training_budget_comparison.png'),width=485,height=290))
        p('Lines connect historical and current condition means across all three seeds and matched traces. They are not within-model checkpoint curves. Baselines use their existing online rules and receive no offline training. All conditions and negative changes are retained.','SmallX')
    head('What Left to Do')
    p('The code, main experiment, capacity probe, figures and analysis are complete for this run. Remaining work is personal review of the findings, checking submission details and references, obtaining peer feedback, assessing repeated-run variation, and preparing any required final report or presentation. The earlier 80% description was an informal effort estimate. More training or an RL win is not required. No unfinished review task is represented as completed.')
    p('Supporting documentation and references')
    p('The exported ZIP includes source, tests, settings, runtime, trace manifests, models, training logs, raw hits, overall/event CSVs, bootstrap contrasts, figures, overhead, sensitivity analysis, a feedback checklist and reproduction instructions. The notebook creates all source files itself. This notebook uses CPU for training and timing. It does not measure a CPU/GPU performance comparison. Verify personal details and add any instructor-required cover page before submission.')
    p('Research and software attribution: Mnih et al. (2015), Human-level control through deep reinforcement learning, doi:10.1038/nature14236. Rodriguez et al. (2021), Learning Cache Replacement with CACHEUS, FAST 21. Belady (1966), doi:10.1147/sj.52.0078. Stable-Baselines3 2.6.0 DQN and Gymnasium documentation. Full links and scope notes are in supporting_code/REFERENCES.md.','SmallX')
    out=root/'Progress_Report.pdf'
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#596f80'))
        canvas.drawString(54,28,'Cache RL | '+c.profile+' | exploratory progress findings');canvas.drawRightString(558,28,str(doc.page))
    SimpleDocTemplate(str(out),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=40,bottomMargin=46).build(story,onFirstPage=footer,onLaterPages=footer)
    return out
