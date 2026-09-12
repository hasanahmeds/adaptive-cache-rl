# Training, frozen-model evaluation and CPU timing share one implementation. Completed model hashes protect resumed runs.
import csv, hashlib, json, os, platform, shutil, sys, time, gc
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from .config import CONDITIONS, FAMILIES
from .shared_policy import SharedPolicy,permutation_check
from .environment import CacheEnv, CacheState
from .baselines import Classical, Belady
from .workloads import bank, generate


def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,default=str)); tmp.replace(path)

def weights_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.policy.state_dict().items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def runtime_info():
    from importlib.metadata import version
    return {'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),
      'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),
      'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      'packages':{p:version(p) for p in ['stable-baselines3','gymnasium','numpy','pandas','matplotlib','reportlab']}}

def source_fingerprint():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()

def prepare(c,root):
    c.validate(); root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if (root/'config.json').exists():
        old=json.loads((root/'config.json').read_text())
        if old['fingerprint']!=c.fingerprint() or old.get('source_fingerprint')!=source_fingerprint(): raise ValueError('Config changed: choose a new RUN_NAME/output folder.')
    write_json(root/'config.json',dict(c.asdict(),fingerprint=c.fingerprint(),source_fingerprint=source_fingerprint()))
    # Keep environment history when resuming on another machine.
    info=runtime_info(); write_json(root/'runtime_latest.json',info)
    with (root/'runtime_history.jsonl').open('a') as f: f.write(json.dumps(info)+'\n')
    return root

class TrainingLog(BaseCallback):
    def __init__(self,folder,every):
        super().__init__(); self.folder=Path(folder); self.every=every; self.rows=[]; self.started=time.perf_counter()
    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                ep=info['episode']; self.rows.append({'steps':self.num_timesteps,'hit_rate':ep['r']/ep['l'],'episode_length':ep['l']})
        if self.num_timesteps%self.every==0:
            # Partial model is a diagnostic snapshot, never treated as a completed run.
            self.model.save(self.folder/'partial_model')
            pd.DataFrame(self.rows).to_csv(self.folder/'learning_curve.csv',index=False)
            elapsed=time.perf_counter()-self.started
            print(f'  {self.folder.name}: {self.num_timesteps:,} requests; {elapsed:.1f}s',flush=True)
        return True

def new_model(c,env,seed):
    model=DQN(SharedPolicy,env,learning_rate=c.learning_rate,buffer_size=c.buffer_size,
      learning_starts=c.learning_starts,batch_size=c.batch_size,tau=1.,gamma=c.gamma,
      train_freq=c.train_freq,gradient_steps=1,target_update_interval=c.target_update_interval,
      exploration_fraction=c.exploration_fraction,exploration_initial_eps=1.,
      exploration_final_eps=c.exploration_final_eps,policy_kwargs={'net_arch':list(c.hidden)},
      seed=int(seed),device=c.device,verbose=0)
    permutation_check(model,c,env.enhanced)
    return model

def train_all(c,root):
    root=prepare(c,root); torch.set_num_threads(c.torch_threads)
    if c.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; choose cpu in a NEW run folder.')
    records=[]
    for seed in c.seeds:
        for condition,(enhanced,order) in CONDITIONS.items():
            folder=root/'models'/f'{condition}_seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
            done=folder/'completed.json'
            if done.exists():
                record=json.loads(done.read_text())
                if record['config_fingerprint']!=c.fingerprint() or file_hash(folder/'model.zip')!=record['model_sha256']:
                    raise RuntimeError('Saved run does not match config/model. Use a new run folder.')
                print('Skipping completed',folder.name,flush=True); records.append(record); continue
            # Incomplete run restarts from its original seed. This preserves equal budgets.
            for name in ['training_traces.jsonl','learning_curve.csv']:
                (folder/name).unlink(missing_ok=True)
            env=CacheEnv(c,enhanced,order,seed,audit=folder/'training_traces.jsonl')
            model=new_model(c,env,seed); callback=TrainingLog(folder,c.checkpoint_every)
            print(f'Training {folder.name} for {c.train_steps:,} requests on {c.device}',flush=True)
            start=time.perf_counter(); model.learn(total_timesteps=c.train_steps,callback=callback)
            elapsed=time.perf_counter()-start
            model.save(folder/'model')
            pd.DataFrame(callback.rows,columns=['steps','hit_rate','episode_length']).to_csv(folder/'learning_curve.csv',index=False)
            replay_bytes=sum(getattr(model.replay_buffer,k).nbytes for k in ['observations','next_observations','actions','rewards','dones','timeouts'])
            record={'condition':condition,'seed':seed,'enhanced':enhanced,'order':order,
              'steps':model.num_timesteps,'seconds':elapsed,'requests_per_second':model.num_timesteps/elapsed,
              'q_parameters':sum(p.numel() for p in model.q_net.parameters()),
              'q_weight_bytes':sum(p.numel()*p.element_size() for p in model.q_net.parameters()),
              'replay_allocated_array_bytes':replay_bytes,'config_fingerprint':c.fingerprint(),
              'weights_sha256':weights_hash(model),'model_sha256':file_hash(folder/'model.zip'),
              'device':c.device,'runtime':runtime_info()}
            write_json(done,record); (folder/'partial_model.zip').unlink(missing_ok=True)
            records.append(record); pd.DataFrame([{k:v for k,v in r.items() if k!='runtime'} for r in records]).to_csv(root/'training_summary.csv',index=False)
            env.close(); del model; gc.collect()
    pd.DataFrame([{k:v for k,v in r.items() if k!='runtime'} for r in records]).to_csv(root/'training_summary.csv',index=False)
    return records

def replay(c,trace,method,model=None,enhanced=False,seed=0):
    hits=np.zeros(len(trace.requests),dtype=np.uint8)
    if method=='Belady':
        policy=Belady(c,trace.requests)
        for i,r in enumerate(trace.requests): hits[i]=policy.access(r)
        return hits
    state=CacheState(c,enhanced) if model is not None else Classical(c,method,seed)
    for i,r in enumerate(trace.requests):
        r=int(r); action=0
        if state.needs_eviction(r):
            action=int(model.predict(state.observe(r),deterministic=True)[0]) if model is not None else state.choose()
        hits[i]=state.access(r,action)
    return hits

def score_trace(c,trace,hits,method,seed):
    base={'method':method,'seed':seed,'family':trace.meta['family'],'trace_id':trace.id,'trace_sha256':trace.digest}
    summary=dict(base,requests=len(hits),hits=int(hits.sum()),hit_rate=float(hits.mean()))
    event_rows=[]; bin_rows=[]
    for j,event in enumerate(trace.events):
        if event['type'] not in ('shift','scan_end'): continue
        t=event['index']; end=min(t+c.event_window,len(hits),trace.events[j+1]['index'] if j+1<len(trace.events) else len(hits))
        segment=hits[t:end]
        if not len(segment): continue
        event_rows.append(dict(base,event=event['type'],event_index=t,requests=len(segment),misses=int(len(segment)-segment.sum()),hit_rate=float(segment.mean())))
        for offset in range(0,len(segment),c.event_bin):
            h=segment[offset:offset+c.event_bin]
            bin_rows.append(dict(base,event=event['type'],event_index=t,offset=offset,requests=len(h),misses=int(len(h)-h.sum())))
    return summary,event_rows,bin_rows

def evaluate(c,root,split='test'):
    if split not in ('validation','test'): raise ValueError(split)
    root=prepare(c,root); torch.set_num_threads(c.torch_threads)
    # Full matched evaluation required: never silently compare unequal training coverage.
    for seed in c.seeds:
        for condition in CONDITIONS:
            folder=root/'models'/f'{condition}_seed{seed}'
            record=json.loads((folder/'completed.json').read_text())
            if record['steps']!=c.train_steps or record['config_fingerprint']!=c.fingerprint() or file_hash(folder/'model.zip')!=record['model_sha256']:
                raise RuntimeError('Missing/mismatched trained model')
    traces=bank(c,split,root/'traces'/split)
    out=root/'evaluation'/split; out.mkdir(parents=True,exist_ok=True)
    (out/'hits').mkdir(exist_ok=True)
    summary=[]; events=[]; bins=[]
    methods=[(m,-1,None,False) for m in ['Random','LRU','LFU','WindowLFU','Belady']]
    methods += [(k,s,root/'models'/f'{k}_seed{s}'/'model.zip',CONDITIONS[k][0]) for s in c.seeds for k in CONDITIONS]
    for method,seed,path,enhanced in methods:
        model=None if path is None else DQN.load(path,device=c.device)
        before=weights_hash(model) if model is not None else None
        for trace in traces:
            h=replay(c,trace,method,model,enhanced,seed=max(seed,0))
            np.save(out/'hits'/f'{method}_{seed}_{trace.id}.npy',h,allow_pickle=False)
            row,ev,bn=score_trace(c,trace,h,method,seed); summary.append(row); events.extend(ev); bins.extend(bn)
        if model is not None and weights_hash(model)!=before: raise AssertionError('Weights changed during evaluation')
        print(f'{split}: evaluated {method} seed {seed}',flush=True)
        del model
    pd.DataFrame(summary).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(events).to_csv(out/'events.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'event_bins.csv',index=False)
    table=pd.DataFrame(summary)
    oracle=table[table.method=='Belady'].set_index('trace_id').hits
    assert all(row.hits<=oracle[row.trace_id] for row in table.itertuples())
    write_json(out/'checks.json',{'frozen_weights':True,'belady_total_bound':True,'identical_traces':True,'rows':len(table),'config_fingerprint':c.fingerprint()})
    return table

def deep_bytes(obj,seen=None):
    from collections import deque,Counter
    seen=set() if seen is None else seen
    if id(obj) in seen: return 0
    seen.add(id(obj)); n=sys.getsizeof(obj)
    if isinstance(obj,dict): n+=sum(deep_bytes(k,seen)+deep_bytes(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple,deque,set)): n+=sum(deep_bytes(x,seen) for x in obj)
    elif hasattr(obj,'__dict__'): n+=deep_bytes(vars(obj),seen)
    return n

def benchmark(c,root):
    """Same-machine CPU inference for all methods; policy-specific metadata."""
    root=Path(root); torch.set_num_threads(c.torch_threads)
    trace=generate(c,'combined','benchmark',0)
    requests=trace.requests[:c.overhead_length]
    records=[]
    items=[(m,-1,None,False) for m in ['Random','LRU','LFU','WindowLFU']]
    items += [(k,s,root/'models'/f'{k}_seed{s}'/'model.zip',CONDITIONS[k][0]) for s in c.seeds for k in CONDITIONS]
    for method,seed,path,enhanced in items:
        model=None if path is None else DQN.load(path,device='cpu')
        if model is not None:
            obs=CacheState(c,enhanced).observe(0)
            for _ in range(20): model.predict(obs,deterministic=True)
        for rep in range(c.overhead_repeats):
            state=CacheState(c,enhanced) if model else Classical(c,method,max(seed,0))
            hits=0; count=0; decision_seconds=0.
            start=time.perf_counter()
            for r in requests:
                r=int(r); action=0
                if state.needs_eviction(r):
                    ds=time.perf_counter()
                    action=int(model.predict(state.observe(r),deterministic=True)[0]) if model else state.choose()
                    decision_seconds+=time.perf_counter()-ds; count+=1
                hits+=state.access(r,action)
            elapsed=time.perf_counter()-start
            records.append({'method':method,'seed':seed,'repeat':rep,'hit_rate':hits/len(requests),
                'processing_us_per_request':elapsed/len(requests)*1e6,'decision_us':decision_seconds/max(1,count)*1e6,
                'metadata_bytes_end':deep_bytes(state),'q_weight_bytes':sum(p.numel()*p.element_size() for p in model.q_net.parameters()) if model else 0,
                'requests':len(requests),'evictions':count,'inference_device':'cpu','trace_sha256':hashlib.sha256(requests.astype('<i4').tobytes()).hexdigest()})
        del model
    frame=pd.DataFrame(records); frame.to_csv(root/'overhead.csv',index=False)
    write_json(root/'benchmark_runtime.json',runtime_info())
    # A sensitivity analysis, not measured application latency.
    means=frame.groupby(['method','seed']).mean(numeric_only=True)
    ref=means.loc[('WindowLFU',-1)]; sensitivity=[]
    for (m,s),r in means.iterrows():
        gain=r.hit_rate-ref.hit_rate; extra=r.processing_us_per_request-ref.processing_us_per_request
        threshold=max(0.,extra/gain) if gain>0 else None
        for miss_extra_us in [10,100,1000,10000]:
            sensitivity.append({'method':m,'seed':s,'reference':'WindowLFU','hit_rate_gain':gain,
              'extra_management_us':extra,'assumed_extra_miss_cost_us':miss_extra_us,
              'estimated_net_saved_us_per_request':gain*miss_extra_us-extra,
              'minimum_miss_cost_us_if_positive_hit_gain':threshold})
    pd.DataFrame(sensitivity).to_csv(root/'cost_sensitivity.csv',index=False)
    return frame

def runtime_pilot(c,root,steps=10000):
    """Separate from main study: compare identical short CPU/GPU pilot jobs."""
    folder=Path(root)/'runtime_pilot'; folder.mkdir(parents=True,exist_ok=True)
    results=[]
    devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
    torch.set_num_threads(c.torch_threads)
    for device in devices:
        pilot=replace(c,device=device,train_steps=steps,learning_starts=min(c.learning_starts,steps//4))
        env=CacheEnv(pilot,True,'ordered',999)
        model=new_model(pilot,env,999)
        start=time.perf_counter(); model.learn(steps); elapsed=time.perf_counter()-start
        results.append({'device':device,'requests':model.num_timesteps,'seconds':elapsed,
          'estimated_main_training_seconds':elapsed/model.num_timesteps*c.train_steps*len(c.seeds)*4,
          'note':'Estimate excludes main evaluation, reports and benchmark; not a guarantee.'})
        env.close(); del model; gc.collect()
    frame=pd.DataFrame(results); frame.to_csv(folder/'timings.csv',index=False)
    print(frame.to_string(index=False)); return frame
