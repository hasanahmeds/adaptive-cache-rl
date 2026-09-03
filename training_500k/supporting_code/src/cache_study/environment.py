# One request is one step. We check the hit before insertion and update histories last.
"""Each step is one request. Histories are causal; cache slots never reorder."""
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .workloads import generate, shuffle_requests
from .config import FAMILIES

class CacheState:
    def __init__(self,c,enhanced=False):
        self.capacity=c.capacity; self.catalog=c.catalog; self.long=c.long; self.short=c.short
        self.enhanced=enhanced; self.t=0
        self.slots=[-1]*c.capacity
        self.last=np.full(c.catalog,-1,dtype=np.int64)
        self.windows=sorted(set([c.long]+([c.short] if enhanced else [])))
        self.histories={w:deque() for w in self.windows}
        self.counts={w:np.zeros(c.catalog,dtype=np.int32) for w in self.windows}
        self.distinct={w:0 for w in self.windows}

    def needs_eviction(self,r): return r not in self.slots and -1 not in self.slots

    def observe(self,r):
        ids=np.asarray(self.slots+[int(r)],dtype=np.int32)
        safe=np.maximum(ids,0); present=ids>=0
        last=self.last[safe]
        age=np.where(last<0,self.long,np.minimum(self.t-last,self.long))/self.long
        values=[present.astype(float),np.where(present,age,1.),np.where(present,self.counts[self.long][safe]/self.long,0.)]
        if self.enhanced: values.append(np.where(present,self.counts[self.short][safe]/self.short,0.))
        flat=np.stack(values,axis=1).reshape(-1)
        tail=[float(r in self.slots)]
        if self.enhanced: tail += [self.distinct[w]/w for w in (self.short,self.long)]
        return np.concatenate([flat,tail]).astype(np.float32)

    def access(self,r,action=0):
        r=int(r); action=int(action)
        if not 0<=r<self.catalog or not 0<=action<self.capacity: raise ValueError('Invalid request/action')
        hit=r in self.slots
        if not hit:
            i=self.slots.index(-1) if -1 in self.slots else action
            self.slots[i]=r
        # Update histories only after hit detection and eviction.
        self.last[r]=self.t
        for w in self.windows:
            q=self.histories[w]; count=self.counts[w]
            if len(q)==w:
                old=q.popleft(); count[old]-=1
                if count[old]==0: self.distinct[w]-=1
            if count[r]==0: self.distinct[w]+=1
            count[r]+=1; q.append(r)
        self.t+=1
        return int(hit)

class CacheEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,c,enhanced=False,order='ordered',training_seed=0,trace=None,audit=None):
        super().__init__(); self.c=c; self.enhanced=enhanced; self.order=order
        if order not in ('ordered','shuffled'): raise ValueError(order)
        self.training_seed=int(training_seed); self.fixed_trace=None if trace is None else np.asarray(trace,dtype=np.int32).copy()
        if self.fixed_trace is not None and (len(self.fixed_trace)==0 or np.any(self.fixed_trace<0) or np.any(self.fixed_trace>=c.catalog)):
            raise ValueError('Invalid trace')
        self.audit=audit; self.episode_index=0; self.done=True
        self.state=CacheState(c,enhanced)
        self.action_space=spaces.Discrete(c.capacity)
        self.observation_space=spaces.Box(0,1,shape=self.state.observe(0).shape,dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None: self.episode_index=0
        self.state=CacheState(self.c,self.enhanced); self.done=False
        if self.fixed_trace is None:
            ep=self.episode_index
            family=FAMILIES[ep%len(FAMILIES)]
            trace=generate(self.c,family,'train',ep,self.training_seed)
            self._requests=trace.requests if self.order=='ordered' else shuffle_requests(trace.requests,self.training_seed,ep)
            if self.audit:
                import hashlib,json
                row=dict(trace.meta,episode=ep,ordered_sha256=trace.digest,
                         used_sha256=hashlib.sha256(self._requests.astype('<i4').tobytes()).hexdigest(),order=self.order)
                with open(self.audit,'a') as f: f.write(json.dumps(row)+'\n')
            self.episode_index+=1
        else: self._requests=self.fixed_trace
        return self.state.observe(int(self._requests[0])),{}

    def step(self,action):
        if self.done: raise RuntimeError('Reset after terminal request')
        if not self.action_space.contains(action): raise ValueError('Invalid slot action')
        r=int(self._requests[self.state.t]); reward=self.state.access(r,int(action))
        self.done=self.state.t==len(self._requests)
        obs=np.zeros(self.observation_space.shape,dtype=np.float32) if self.done else self.state.observe(int(self._requests[self.state.t]))
        return obs,float(reward),self.done,False,{'hit':bool(reward)}
