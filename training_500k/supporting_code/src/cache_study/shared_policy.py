# The same small network scores every slot. Permuting cache rows must permute Q scores in the same way.
import numpy as np
import torch
from torch import nn
from stable_baselines3.dqn.policies import DQNPolicy,QNetwork
from .environment import CacheState

class SharedQNetwork(QNetwork):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.n=self.action_space.n
        dim=self.observation_space.shape[0]
        if dim==3*(self.n+1)+1: self.width=3
        elif dim==4*(self.n+1)+3: self.width=4
        else: raise ValueError('Unknown observation layout')
        context=dim-self.n*self.width
        self.q_net=nn.Sequential(nn.Linear(2*self.width+context,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,obs):
        x=self.extract_features(obs,self.features_extractor)
        slots=x[:,:self.n*self.width].reshape(-1,self.n,self.width)
        context=x[:,self.n*self.width:].unsqueeze(1).expand(-1,self.n,-1)
        pooled=slots.mean(dim=1,keepdim=True).expand(-1,self.n,-1)
        return self.q_net(torch.cat([slots,context,pooled],dim=-1)).squeeze(-1)

class SharedPolicy(DQNPolicy):
    def make_q_net(self):
        return SharedQNetwork(**self._update_features_extractor(self.net_args,features_extractor=None)).to(self.device)

def permutation_check(model,c,enhanced):
    rng=np.random.default_rng(8051); state=CacheState(c,enhanced); observations=[]
    width=4 if enhanced else 3
    for r in rng.integers(c.catalog,size=200):
        state.access(int(r),int(rng.integers(c.capacity)))
        if -1 not in state.slots: observations.append(state.observe(int(rng.integers(c.catalog))))
    observations=observations[:30]
    observations+=list(rng.random((10,len(state.observe(0))),dtype=np.float32))
    error=0.
    with torch.no_grad():
        for obs in observations:
            perm=rng.permutation(c.capacity); altered=obs.copy()
            altered[:c.capacity*width]=obs[:c.capacity*width].reshape(c.capacity,width)[perm].reshape(-1)
            tensor,_=model.policy.obs_to_tensor(np.stack([obs,altered]))
            for net in [model.q_net,model.q_net_target]:
                q=net(tensor).cpu().numpy()
                error=max(error,float(np.abs(q[1]-q[0,perm]).max()))
                np.testing.assert_allclose(q[1],q[0,perm],rtol=1e-5,atol=1e-5)
    return {'passed':True,'states':len(observations),'max_absolute_error':error,'rtol':1e-5,'atol':1e-5}
