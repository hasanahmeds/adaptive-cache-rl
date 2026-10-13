import unittest
from dataclasses import replace
from cache_study.config import configuration
from cache_study.environment import CacheEnv
from cache_study.experiment import new_model
from cache_study.shared_policy import permutation_check

class SharedTests(unittest.TestCase):
    def test_both_layouts_before_and_after_updates(self):
        import torch
        torch.set_num_threads(1)
        c=replace(configuration('smoke'),learning_starts=32)
        for enhanced in [False,True]:
            model=new_model(c,CacheEnv(c,enhanced),7)
            self.assertTrue(permutation_check(model,c,enhanced)['passed'])
            model.learn(160)
            self.assertTrue(permutation_check(model,c,enhanced)['passed'])
