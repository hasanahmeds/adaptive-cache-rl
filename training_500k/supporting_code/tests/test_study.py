import unittest, itertools, tempfile
from functools import lru_cache
from pathlib import Path
from dataclasses import replace
import numpy as np
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check
from cache_study.config import configuration,CONDITIONS,FAMILIES
from cache_study.environment import CacheState,CacheEnv
from cache_study.baselines import Classical,Belady
from cache_study.workloads import generate,shuffle_requests,Trace
from cache_study.experiment import replay,score_trace,weights_hash,new_model
from cache_study.analysis import crossed_interval

class Tests(unittest.TestCase):
    def setUp(self): self.c=configuration('smoke')
    def tiny(self): return replace(self.c,capacity=2,catalog=4,short=2,long=3)
    def test_lru_example(self):
        c=self.tiny(); p=Classical(c,'LRU'); out=[]
        for r in [0,1,0,2,0,1]: out.append(p.access(r,p.choose() if p.needs_eviction(r) else 0))
        self.assertEqual(out,[0,0,1,0,1,0])
    def test_reward_and_stable_slots(self):
        s=CacheState(self.tiny(),True)
        self.assertEqual(s.access(0),0); s.access(1); s.access(0,1)
        self.assertEqual(s.slots,[0,1]); self.assertEqual(s.access(2,1),0)
        self.assertEqual(s.slots,[0,2]); self.assertEqual(s.access(2),1)
    def test_delayed_credit(self):
        a,b=CacheState(self.tiny()),CacheState(self.tiny())
        for s in [a,b]: s.access(0); s.access(1)
        self.assertEqual(a.access(2,0),b.access(2,1))
        self.assertEqual(a.access(0),0); self.assertEqual(b.access(0),1)
    def test_histories_exclude_current(self):
        s=CacheState(self.tiny(),True)
        before=s.observe(0).copy(); self.assertEqual(s.counts[2][0],0)
        np.testing.assert_array_equal(before,s.observe(0)); s.access(0)
        self.assertEqual(s.counts[2][0],1)
        for r in [0,1,2]: s.access(r)
        np.testing.assert_array_equal(s.counts[2],[0,1,1,0])
        np.testing.assert_array_equal(s.counts[3],[1,1,1,0])
        self.assertEqual(s.distinct[2],2)
    def test_baseline_frequency_rules(self):
        c=self.tiny()
        for name,victim in [('LFU',1),('WindowLFU',0)]:
            p=Classical(c,name)
            for r in [0,0,0,0,1,1,1]: p.access(r)
            self.assertEqual(p.choose(),victim)
    def test_invariants(self):
        t=generate(self.c,'combined','test',0)
        for enhanced in [False,True]:
            s=CacheState(self.c,enhanced)
            for r in t.requests:
                obs=s.observe(int(r)); self.assertTrue(np.all((obs>=0)&(obs<=1)))
                s.access(r,0); residents=[x for x in s.slots if x>=0]
                self.assertEqual(len(residents),len(set(residents)))
                self.assertLessEqual(len(residents),self.c.capacity)
    def test_gym_and_sb3(self):
        for enhanced in [False,True]:
            env=CacheEnv(self.c,enhanced)
            gym_check(env,skip_render_check=True); sb3_check(env)
    def test_reset_terminal_invalid(self):
        e=CacheEnv(self.tiny(),trace=[0,0]); e.reset()
        self.assertEqual(e.step(0)[1:4],(0.,False,False))
        self.assertEqual(e.step(0)[1:4],(1.,True,False))
        with self.assertRaises(RuntimeError): e.step(0)
        e.reset()
        with self.assertRaises(ValueError): e.step(99)
        self.assertEqual(e.state.t,0)
    def test_no_future_leakage(self):
        a=CacheEnv(self.c,True,trace=[0,1,0,2,3]); b=CacheEnv(self.c,True,trace=[0,1,0,3,2])
        np.testing.assert_array_equal(a.reset()[0],b.reset()[0])
        for _ in range(2):
            x=a.step(0); y=b.step(0); np.testing.assert_array_equal(x[0],y[0]); self.assertEqual(x[1:],y[1:])
    def test_shuffle_counts_and_pairing(self):
        envs={k:CacheEnv(self.c,e,o,2) for k,(e,o) in CONDITIONS.items()}
        for _ in range(4):
            for env in envs.values(): env.reset()
            np.testing.assert_array_equal(envs['A']._requests,envs['B']._requests)
            np.testing.assert_array_equal(envs['C']._requests,envs['D']._requests)
            np.testing.assert_array_equal(np.sort(envs['A']._requests),np.sort(envs['C']._requests))
    def test_splits_and_reproducibility(self):
        for f in FAMILIES:
            a=generate(self.c,f,'test',0); b=generate(self.c,f,'test',0)
            np.testing.assert_array_equal(a.requests,b.requests)
            train=generate(self.c,f,'train',0)
            self.assertNotEqual(a.meta['seed_key'],train.meta['seed_key'])
            self.assertNotIn(a.meta['interval'],self.c.train_intervals)
            self.assertNotIn(a.meta['scan_length'],self.c.train_scans)
    def test_scan_uniqueness_and_events(self):
        t=generate(self.c,'combined','test',0)
        self.assertTrue(any(e['type']=='shift' for e in t.events))
        for e in t.events:
            if e['type']=='scan_start':
                sub=t.requests[e['index']:e['index']+t.meta['scan_length']]
                self.assertEqual(len(sub),len(set(sub)))
    def test_belady_exhaustive(self):
        c=replace(self.tiny(),catalog=3)
        for trace in itertools.product(range(3),repeat=6):
            @lru_cache(None)
            def optimal(t,cache):
                if t==len(trace): return 0
                r=trace[t]; s=set(cache)
                if r in s: return 1+optimal(t+1,cache)
                if len(s)<2: return optimal(t+1,tuple(sorted(s|{r})))
                return max(optimal(t+1,tuple(sorted((s-{v})|{r}))) for v in s)
            p=Belady(c,trace)
            self.assertEqual(sum(p.access(r) for r in trace),optimal(0,()))
    def test_event_window_stops_at_next_event(self):
        c=self.c; t=Trace(np.arange(20)%4,[{'index':3,'type':'shift'},{'index':7,'type':'scan_start'}],{'family':'combined','trace_id':'tiny'})
        _,events,bins=score_trace(c,t,np.zeros(20,dtype=np.uint8),'A',0)
        self.assertEqual(events[0]['requests'],4); self.assertEqual(sum(x['requests'] for x in bins),4)
    def test_bootstrap_preserves_constant_paired_difference(self):
        lo,hi=crossed_interval(np.full((3,5),.02),100)
        self.assertAlmostEqual(lo,.02); self.assertAlmostEqual(hi,.02)
        self.assertTrue(np.isnan(crossed_interval(np.zeros((1,5)),10)[0]))
    def test_actual_dqn_update_and_roundtrip(self):
        import torch
        from stable_baselines3 import DQN
        torch.set_num_threads(1)
        c=replace(self.c,learning_starts=32,train_steps=160)
        model=new_model(c,CacheEnv(c,True),0); before=weights_hash(model)
        model.learn(160); self.assertNotEqual(before,weights_hash(model))
        trace=generate(c,'combined','test',0)
        h=replay(c,trace,'D',model,True); frozen=weights_hash(model)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model'; model.save(path)
            loaded=DQN.load(path,device='cpu')
            np.testing.assert_array_equal(h,replay(c,trace,'D',loaded,True))
        self.assertEqual(frozen,weights_hash(model))
    def test_all_profiles_keep_factorial(self):
        for name in ['smoke','progress','full']: configuration(name).validate()
        self.assertEqual(len(CONDITIONS),4)

if __name__=='__main__': unittest.main()
