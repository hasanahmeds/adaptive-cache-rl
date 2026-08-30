# Independent random streams separate training, validation, test and timing data. Only the evaluator uses change labels.
"""Independent data splits; paired ordering interventions; labels for evaluator only."""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, time
import numpy as np
from .config import FAMILIES

SPLIT_KEYS={'train':1101,'validation':2202,'test':6606,'benchmark':7707}

@dataclass
class Trace:
    requests: np.ndarray
    events: list
    meta: dict

    @property
    def digest(self):
        return hashlib.sha256(self.requests.astype('<i4').tobytes()).hexdigest()

    @property
    def id(self): return self.meta['trace_id']


def generate(c, family, split, index, training_seed=0):
    if split not in SPLIT_KEYS or family not in FAMILIES: raise ValueError('Bad split/family')
    start=time.perf_counter()
    key=[SPLIT_KEYS[split],int(training_seed),FAMILIES.index(family),int(index)]
    rng=np.random.default_rng(np.random.SeedSequence(key))
    if split=='train': intervals,scans,length=c.train_intervals,c.train_scans,c.episode_length
    elif split=='validation': intervals,scans,length=c.validation_intervals,c.validation_scans,c.eval_length
    else: intervals,scans,length=c.test_intervals,c.test_scans,c.eval_length
    interval=int(rng.choice(intervals)); scan=int(rng.choice(scans))
    hot_size=max(1,c.catalog//8)
    hot=rng.choice(c.catalog,hot_size,replace=False)
    hot_set=set(hot.tolist()); requests=np.empty(length,dtype=np.int32); events=[]
    t=0
    while t<length:
        if t and t%interval==0 and family in ('shift','combined'):
            pool=np.array([x for x in range(c.catalog) if x not in hot_set])
            hot=rng.choice(pool,hot_size,replace=False); hot_set=set(hot.tolist())
            events.append({'index':t,'type':'shift'})
        if family in ('scan','combined') and t%interval==interval//2:
            n=min(scan,length-t)
            pool=np.array([x for x in range(c.catalog) if x not in hot_set])
            requests[t:t+n]=rng.choice(pool,n,replace=False)
            events.append({'index':t,'type':'scan_start'}); t+=n
            if t<length: events.append({'index':t,'type':'scan_end'})
            continue
        requests[t]=rng.choice(hot) if rng.random()<.9 else rng.integers(c.catalog)
        t+=1
    return Trace(requests,events,{'trace_id':f'{split}_{family}_{training_seed}_{index}',
        'split':split,'family':family,'index':index,'seed_key':key,'interval':interval,
        'scan_length':scan,'generation_seconds':time.perf_counter()-start})


def shuffle_requests(requests, training_seed, episode):
    result=requests.copy()
    np.random.default_rng(np.random.SeedSequence([5505,training_seed,episode])).shuffle(result)
    return result


def bank(c, split, folder):
    n=c.validation_traces_per_family if split=='validation' else c.eval_traces_per_family
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    traces=[]; manifest=[]
    for f in FAMILIES:
        for i in range(n):
            t=generate(c,f,split,i)
            np.save(folder/(t.id+'.npy'),t.requests,allow_pickle=False)
            meta=dict(t.meta,sha256=t.digest,events=t.events)
            (folder/(t.id+'.json')).write_text(json.dumps(meta,indent=2))
            manifest.append(meta); traces.append(t)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return traces
