import unittest,tempfile,zipfile
from pathlib import Path
from dataclasses import replace
from cache_study.config import configuration
from cache_study.experiment import train_all
from reproducibility import train_with_logging,duplicate_training_check
from audit_results import extract_archive

class FinalChecks(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.c=replace(configuration('smoke'),train_steps=160,learning_starts=32,checkpoint_every=160)
    def test_logging_preserves_training_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            baseline=train_all(self.c,p/'plain')
            logged=train_with_logging(self.c,p/'logged')
            self.assertEqual([r['weights_sha256'] for r in baseline],[r['weights_sha256'] for r in logged])
            self.assertEqual(len(list((p/'logged').glob('models/*/initial_signature.json'))),4)
    def test_short_duplicate_training_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            r=duplicate_training_check(self.c,directory,steps=160)
            self.assertTrue(all(x['same_initial_weights'] and x['same_final_weights'] and x['same_validation_hits'] for x in r['checks']))
    def test_archive_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);z=p/'bad.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('../escaped','bad')
            with self.assertRaises(ValueError):extract_archive(z,p/'output')
            self.assertFalse((p/'escaped').exists())
