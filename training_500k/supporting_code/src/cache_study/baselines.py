# Each online baseline keeps only the metadata it uses. Belady is isolated because it knows the future.
"""Native online baselines maintain only their required metadata."""
from collections import Counter,deque,defaultdict
import random

class Classical:
    def __init__(self,c,name,seed=0):
        if name not in ('Random','LRU','LFU','WindowLFU'): raise ValueError(name)
        self.name=name; self.capacity=c.capacity; self.slots=[-1]*c.capacity; self.t=0
        self.last={} if name!='Random' else None
        self.count=Counter() if name in ('LFU','WindowLFU') else None
        self.queue=deque() if name=='WindowLFU' else None
        self.window=c.long if name=='WindowLFU' else None
        self.rng=random.Random(seed) if name=='Random' else None

    def needs_eviction(self,r): return r not in self.slots and -1 not in self.slots
    def choose(self):
        if self.name=='Random': return self.rng.randrange(self.capacity)
        if self.name=='LRU': return min(range(self.capacity),key=lambda i:(self.last[self.slots[i]],i))
        return min(range(self.capacity),key=lambda i:(self.count[self.slots[i]],self.last[self.slots[i]],i))
    def access(self,r,action=0):
        r=int(r); hit=r in self.slots
        if not hit:
            i=self.slots.index(-1) if -1 in self.slots else int(action)
            old=self.slots[i]
            if self.last is not None: self.last.pop(old,None)
            self.slots[i]=r
        if self.last is not None: self.last[r]=self.t
        if self.count is not None:
            if self.queue is not None:
                if len(self.queue)==self.window:
                    old=self.queue.popleft(); self.count[old]-=1
                    if not self.count[old]: del self.count[old]
                self.queue.append(r)
            self.count[r]+=1
        self.t+=1
        return int(hit)

class Belady:
    """Mandatory insertion oracle, isolated from all online policy interfaces."""
    def __init__(self,c,requests):
        self.slots=[-1]*c.capacity; self.capacity=c.capacity; self.future=defaultdict(deque)
        for i,r in enumerate(requests): self.future[int(r)].append(i)
    def access(self,r):
        r=int(r); self.future[r].popleft(); hit=r in self.slots
        if not hit:
            if -1 in self.slots: i=self.slots.index(-1)
            else:
                i=max(range(self.capacity),key=lambda j:self.future[self.slots[j]][0] if self.future[self.slots[j]] else float('inf'))
            self.slots[i]=r
        return int(hit)
