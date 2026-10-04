"""Read-only audit of primary evidence. Derived evidence is written elsewhere."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from cache_study.config import Config,CONDITIONS
from cache_study.workloads import Trace
from cache_study.experiment import replay,weights_hash,score_trace,write_json
from cache_study.analysis import effects
from reproducibility import runtime_details

def load_config(root):
    data=json.loads((Path(root)/'config.json').read_text())
    return Config(**{k:v for k,v in data.items() if k not in ('fingerprint','source_fingerprint')}).validate()

def extract_archive(archive,target):
    target=Path(target).resolve();target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (target/item.filename).resolve().is_relative_to(target):
                raise ValueError('Archive contains an unsafe path')
        z.extractall(target)
    roots=list(target.glob('*/config.json'))
    if len(roots)!=1:raise ValueError('Expected one experiment root')
    return roots[0].parent

def audit(root,out,replay_models=False):
    root=Path(root).resolve();out=Path(out).resolve()
    if out==root or out.is_relative_to(root):raise ValueError('Audit output must be separate from primary evidence')
    out.mkdir(parents=True,exist_ok=True)
    c=load_config(root);checks={};manifest=json.loads((root/'artifact_manifest.json').read_text())
    for name,digest in manifest.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Unsafe manifest path')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise AssertionError('File hash differs: '+name)
    checks['manifest_files_verified']=len(manifest)
    cfg=json.loads((root/'config.json').read_text());assert c.fingerprint()==cfg['fingerprint']
    source=root/'supporting_code/src/cache_study'
    h=hashlib.sha256()
    for p in sorted(source.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    assert h.hexdigest()==cfg['source_fingerprint']
    records=pd.read_csv(root/'training_summary.csv');assert len(records)==4*len(c.seeds)
    for row in records.itertuples():
        folder=root/'models'/f'{row.condition}_seed{row.seed}'
        record=json.loads((folder/'completed.json').read_text())
        assert row.steps==record['steps']==c.train_steps
        assert hashlib.sha256((folder/'model.zip').read_bytes()).hexdigest()==record['model_sha256']==row.model_sha256
        with zipfile.ZipFile(folder/'model.zip') as z:
            data=json.loads(z.read('data'));assert data['num_timesteps']==c.train_steps
        logs=pd.read_csv(folder/'learning_curve.csv')
        assert len(logs)==c.train_steps//c.episode_length
        if len(logs):assert logs.steps.iloc[-1]<=c.train_steps
    for seed in c.seeds:
        logs={k:[json.loads(x) for x in (root/'models'/f'{k}_seed{seed}'/'training_traces.jsonl').read_text().splitlines()] for k in CONDITIONS}
        assert len(set(map(len,logs.values())))==1
        for rows in zip(*(logs[k] for k in 'ABCD')):
            assert len({r['ordered_sha256'] for r in rows})==1
            assert rows[0]['used_sha256']==rows[1]['used_sha256']
            assert rows[2]['used_sha256']==rows[3]['used_sha256']==rows[2]['ordered_sha256']
    for split,n in [('validation',c.validation_traces_per_family),('test',c.eval_traces_per_family)]:
        directory=root/'evaluation'/split
        s=pd.read_csv(directory/'scores.csv');assert len(s)==4*n*(5+4*len(c.seeds))
        assert not s.duplicated(['method','seed','trace_id']).any()
        event_rows=[];bin_rows=[];trace_map={}
        for p in sorted((root/'traces'/split).glob('*.npy')):
            meta=json.loads(p.with_suffix('.json').read_text())
            trace=Trace(np.load(p,allow_pickle=False),meta['events'],meta)
            assert trace.digest==meta['sha256'];trace_map[trace.id]=trace
        assert len(trace_map)==4*n
        for row in s.itertuples():
            hits=np.load(directory/'hits'/f'{row.method}_{row.seed}_{row.trace_id}.npy',allow_pickle=False)
            assert np.isin(hits,[0,1]).all() and len(hits)==c.eval_length
            tr=trace_map[row.trace_id];summary,ev,bn=score_trace(c,tr,hits,row.method,row.seed)
            assert summary['hits']==row.hits and np.isclose(summary['hit_rate'],row.hit_rate,atol=1e-14)
            assert tr.digest==row.trace_sha256
            event_rows.extend(ev);bin_rows.extend(bn)
        for filename,rows,keys in [('events.csv',event_rows,['method','seed','trace_id','event_index']),
                                   ('event_bins.csv',bin_rows,['method','seed','trace_id','event_index','offset'])]:
            original=pd.read_csv(directory/filename).sort_values(keys).reset_index(drop=True)
            rebuilt=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
            pd.testing.assert_frame_equal(original,rebuilt[original.columns],check_exact=False,rtol=1e-12,atol=1e-12)
            checks[split+'_'+filename+'_rows_verified']=len(original)
        oracle=s[s.method=='Belady'].set_index('trace_id').hits
        assert all(row.hits<=oracle[row.trace_id] for row in s.itertuples())
        if split=='test':
            recomputed=effects(c,s,pd.DataFrame(event_rows));saved=pd.read_csv(root/'analysis/test/factorial_effects.csv')
            for col in ['mean_difference_pp','ci_low_pp','ci_high_pp']:
                np.testing.assert_allclose(recomputed[col],saved[col],rtol=1e-10,atol=1e-10,equal_nan=True)
            recomputed.to_csv(out/'recomputed_factorial_effects.csv',index=False)
        checks[split+'_score_rows_verified']=len(s)
    overhead=pd.read_csv(root/'overhead.csv')
    assert overhead.trace_sha256.nunique()==1
    assert len(overhead)==(4+4*len(c.seeds))*c.overhead_repeats
    avg=overhead.groupby(['method','seed']).mean(numeric_only=True)
    sensitivity=pd.read_csv(root/'cost_sensitivity.csv');ref=avg.loc[('WindowLFU',-1)]
    for row in sensitivity.itertuples():
        r=avg.loc[(row.method,row.seed)]
        gain=r.hit_rate-ref.hit_rate;extra=r.processing_us_per_request-ref.processing_us_per_request
        assert np.isclose(gain*row.assumed_extra_miss_cost_us-extra,row.estimated_net_saved_us_per_request,atol=1e-9)
    checks.update(passed=True,models_verified=len(records),training_pairing_verified=True,
        factorial_effects_recomputed=True,cost_sensitivity_recomputed=True,
        historical_cross_runtime_training_cause='unresolved')
    if replay_models:
        checks['checkpoint_replay']=checkpoint_replay(c,root,out)
    write_json(out/'audit.json',checks);write_json(out/'audit_runtime.json',runtime_details())
    print(json.dumps(checks,indent=2));return checks

def checkpoint_replay(c,root,out):
    import torch
    torch.set_num_threads(c.torch_threads);rows=[]
    for seed in c.seeds:
        for condition,(enhanced,order) in CONDITIONS.items():
            model=DQN.load(root/'models'/f'{condition}_seed{seed}'/'model.zip',device='cpu')
            signature=weights_hash(model)
            expected=json.loads((root/'models'/f'{condition}_seed{seed}'/'completed.json').read_text())
            assert signature==expected['weights_sha256']
            for p in sorted((root/'traces/test').glob('*.npy')):
                meta=json.loads(p.with_suffix('.json').read_text())
                tr=Trace(np.load(p,allow_pickle=False),meta['events'],meta)
                hits=replay(c,tr,condition,model,enhanced)
                saved=np.load(root/'evaluation/test/hits'/f'{condition}_{seed}_{tr.id}.npy',allow_pickle=False)
                rows.append({'condition':condition,'seed':seed,'trace_id':tr.id,
                    'exact_hit_sequence_match':bool(np.array_equal(hits,saved)),
                    'replayed_hits':int(hits.sum()),'recorded_hits':int(saved.sum()),
                    'hit_difference':int(hits.sum())-int(saved.sum())})
            assert signature==weights_hash(model)
            print('Replayed',condition,seed,flush=True);del model
    frame=pd.DataFrame(rows);frame.to_csv(out/'checkpoint_replay.csv',index=False)
    return {'comparisons':len(frame),'exact_matches':int(frame.exact_hit_sequence_match.sum()),
            'maximum_absolute_hit_difference':int(frame.hit_difference.abs().max()),
            'note':'Numerical differences on a new runtime are recorded, not substituted into primary scores.'}
