"""Evaluate newly trained shared scorers at half, original and double cache capacity."""
from pathlib import Path
from dataclasses import replace
import sys,json,gc
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import numpy as np,pandas as pd,torch
from stable_baselines3 import DQN
from cache_study.config import CONDITIONS,FAMILIES
from cache_study.environment import CacheEnv
from cache_study.shared_policy import SharedPolicy,permutation_check
from cache_study.experiment import replay,score_trace,weights_hash,write_json,runtime_info
from cache_study.workloads import generate
from audit_results import load_config

class FrozenScorer:
    def __init__(self,source,c,enhanced):
        env=CacheEnv(c,enhanced)
        self.policy=SharedPolicy(env.observation_space,env.action_space,lambda _:0.0,net_arch=list(c.hidden)).to('cpu')
        self.policy.load_state_dict(source.policy.state_dict(),strict=True)
        self.policy.set_training_mode(False)
        self.q_net=self.policy.q_net;self.q_net_target=self.policy.q_net_target
        assert weights_hash(self)==weights_hash(source)
        env.close()
    def predict(self,observation,deterministic=True):
        if not deterministic:raise ValueError('Evaluation-only scorer')
        return self.policy.predict(observation,deterministic=True)

def run_probe(primary,out=None,indices=(100,101)):
    primary=Path(primary);out=Path(out or primary/'capacity_probe');out.mkdir(parents=True,exist_ok=True)
    base=load_config(primary);torch.set_num_threads(base.torch_threads)
    capacities=[max(1,base.capacity//2),base.capacity,min(base.catalog,2*base.capacity)]
    if len(set(capacities))!=3:raise ValueError('Choose a profile with three distinct probe capacities')
    plan={'capacities':capacities,'trained_capacity':base.capacity,'catalog':base.catalog,
          'seeds':list(base.seeds),'conditions':list(CONDITIONS),'validation_indices':list(indices),
          'new_training_requests':0,'trace_length':base.eval_length,
          'note':'Rebuild action/observation spaces and copy all trained tensors. No gradient updates. These indices repeat the earlier optional probe in progress mode.'}
    if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==plan
    else:write_json(out/'plan.json',plan)
    write_json(out/'runtime.json',runtime_info());(out/'traces').mkdir(exist_ok=True)
    traces=[]
    for family in FAMILIES:
        for index in indices:
            tr=generate(base,family,'validation',index)
            np.save(out/'traces'/f'{tr.id}.npy',tr.requests,allow_pickle=False)
            write_json(out/'traces'/f'{tr.id}.json',dict(tr.meta,events=tr.events,sha256=tr.digest));traces.append(tr)
    rows=[];events=[];checks=[]
    def store(c,tr,hits,method,seed):
        folder=out/'hits'/str(c.capacity);folder.mkdir(parents=True,exist_ok=True)
        np.save(folder/f'{method}_{seed}_{tr.id}.npy',hits,allow_pickle=False)
        row,ev,_=score_trace(c,tr,hits,method,seed)
        rows.append(dict(capacity=c.capacity,**row));events.extend(dict(capacity=c.capacity,**x) for x in ev)
    for capacity in capacities:
        c=replace(base,capacity=capacity)
        for method in ['LRU','LFU','WindowLFU','Belady']:
            for tr in traces:store(c,tr,replay(c,tr,method),method,-1)
    for seed in base.seeds:
        for condition,(enhanced,order) in CONDITIONS.items():
            folder=primary/'models'/f'{condition}_seed{seed}'
            record=json.loads((folder/'completed.json').read_text())
            source=DQN.load(folder/'model.zip',device='cpu');signature=weights_hash(source)
            assert signature==record['weights_sha256'] and source.num_timesteps==base.train_steps
            for capacity in capacities:
                c=replace(base,capacity=capacity);model=FrozenScorer(source,c,enhanced)
                check=permutation_check(model,c,enhanced)
                if capacity==base.capacity:
                    obs=np.random.default_rng(9331).random((20,model.policy.observation_space.shape[0]),dtype=np.float32)
                    x,_=model.policy.obs_to_tensor(obs)
                    with torch.no_grad():np.testing.assert_array_equal(source.q_net(x).numpy(),model.q_net(x).numpy())
                    np.testing.assert_array_equal(source.predict(obs,deterministic=True)[0],model.predict(obs,deterministic=True)[0])
                for tr in traces:store(c,tr,replay(c,tr,condition,model,enhanced,seed),condition,seed)
                assert weights_hash(model)==signature==weights_hash(source)
                checks.append({'condition':condition,'seed':seed,'capacity':capacity,'weights_unchanged':True,
                               'score_equivariance_passed':check['passed'],'trained_size_control':capacity==base.capacity})
                del model
            print('Capacity probe:',condition,'seed',seed,flush=True)
            del source;gc.collect()
    scores=pd.DataFrame(rows);scores.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(events).to_csv(out/'events.csv',index=False)
    for (_,tid),group in scores.groupby(['capacity','trace_id']):
        assert len(group)==4+4*len(base.seeds)
        assert (group.hits<=group[group.method=='Belady'].hits.iloc[0]).all()
    assert scores.groupby('trace_id').trace_sha256.nunique().eq(1).all()
    for row in scores.itertuples():
        hits=np.load(out/'hits'/str(row.capacity)/f'{row.method}_{row.seed}_{row.trace_id}.npy',allow_pickle=False)
        assert len(hits)==base.eval_length and hits.sum()==row.hits and np.isclose(hits.mean(),row.hit_rate)
    means=scores.groupby(['capacity','family','method']).hit_rate.mean().unstack()*100
    means.to_csv(out/'summary_percent.csv')
    seedmeans=scores[scores.method.isin(CONDITIONS)].groupby(['capacity','family','method','seed']).hit_rate.mean().reset_index()
    seedmeans['hit_rate_percent']=seedmeans.hit_rate*100;seedmeans.to_csv(out/'per_seed_means.csv',index=False)
    plot_probe(scores,out,base.capacity)
    write_json(out/'checks.json',{'passed':True,'score_rows':len(scores),'new_training_requests':0,
        'matched_trace_hashes':True,'raw_hits_verified':True,'belady_total_bound':True,'checks':checks})
    return scores

def plot_probe(scores,out,trained_capacity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    combined=scores[scores.family=='combined']
    for method in ['A','B','C','D','LRU','WindowLFU']:
        line=combined[combined.method==method].groupby('capacity').hit_rate.mean()*100
        axes[0].plot(line.index,line.values,marker='o',label=method)
    for seed,group in combined[combined.method=='C'].groupby('seed'):
        line=group.groupby('capacity').hit_rate.mean()*100
        axes[1].plot(line.index,line.values,marker='o',label=f'C seed {seed}')
    for ax in axes:
        ax.axvline(trained_capacity,color='gray',linestyle=':',alpha=.5)
        ax.set(xlabel='Cache slots',ylabel='Hit rate (%)',ylim=(0,100));ax.legend(fontsize=7)
    axes[0].set_title('Combined workload: policy means');axes[1].set_title('Condition C: each trained seed')
    fig.savefig(Path(out)/'capacity_probe.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    args=parser.parse_args();run_probe(args.run)
