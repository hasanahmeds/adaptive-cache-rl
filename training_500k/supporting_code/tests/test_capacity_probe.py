import unittest
from dataclasses import replace
import numpy as np,torch
from cache_study.config import configuration
from cache_study.environment import CacheEnv
from cache_study.experiment import new_model,weights_hash
from capacity_probe import FrozenScorer

class CapacityProbeTests(unittest.TestCase):
    def test_rebuilt_trained_size_matches_original(self):
        torch.set_num_threads(1);c=configuration('smoke')
        model=new_model(c,CacheEnv(c,True),7);copy=FrozenScorer(model,c,True)
        obs=CacheEnv(c,True).reset()[0];x,_=copy.policy.obs_to_tensor(obs)
        with torch.no_grad():np.testing.assert_array_equal(copy.q_net(x),model.q_net(x))
        self.assertEqual(weights_hash(model),weights_hash(copy))
    def test_new_capacities_have_valid_action_counts(self):
        torch.set_num_threads(1);c=configuration('smoke')
        for enhanced in [False,True]:
            model=new_model(c,CacheEnv(c,enhanced),7)
            for capacity in [4,8,16]:
                target=replace(c,capacity=capacity);copy=FrozenScorer(model,target,enhanced)
                env=CacheEnv(target,enhanced);obs=env.reset()[0];x,_=copy.policy.obs_to_tensor(obs)
                with torch.no_grad():self.assertEqual(tuple(copy.q_net(x).shape),(1,capacity))
                self.assertTrue(env.action_space.contains(int(copy.predict(obs)[0])))
                self.assertEqual(weights_hash(copy),weights_hash(model))

class FreshRunGuardTests(unittest.TestCase):
    def test_completed_models_require_explicit_resume(self):
        import tempfile
        from pathlib import Path
        from fresh_pipeline import run_all
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'models/A_seed0';folder.mkdir(parents=True)
            (folder/'completed.json').write_text('{}')
            with self.assertRaises(ValueError):run_all(root,profile='smoke',include_probe=False,resume=False)
