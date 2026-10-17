"""Protect the requested training-budget change and fixed exploration duration."""
import unittest
from dataclasses import asdict
from cache_study.config import configuration

class BudgetExtensionTests(unittest.TestCase):
    def test_only_budget_and_exploration_fraction_change(self):
        original=configuration('progress');extended=configuration('extended')
        a=asdict(original);b=asdict(extended)
        different={key for key in a if a[key]!=b[key]}
        self.assertEqual(different,{'profile','train_steps','exploration_fraction'})
        self.assertEqual(extended.train_steps,500000)
        self.assertEqual(extended.seeds,(0,1,2))
        self.assertEqual(extended.train_steps//extended.episode_length,125)
        self.assertEqual(extended.train_steps*extended.exploration_fraction,30000)
        self.assertEqual(original.train_steps*original.exploration_fraction,30000)
