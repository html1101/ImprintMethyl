"""Matched experiments must override ambient knobs and restore the environment."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from models.cnn.experiments import BASE, VARIANTS, run_experiment


class ExperimentTests(unittest.TestCase):
    def test_isolated_factors_and_environment(self):
        self.assertEqual(VARIANTS['weight2'], {'LOW_METHYLATION_WEIGHT':'2'})
        self.assertEqual(VARIANTS['pooling'], {'CNN_POOLING':'central_global'})
        captured = []
        def run(root, fold, folds):
            captured.append((root,fold,folds,dict(os.environ)))
            return 'ok'
        with patch.dict(os.environ, {'HEAD_WIDTH':'999','CONTRAST_WEIGHT':'99','SEED':'123'}), \
             patch('models.cnn.experiments.run_fold', side_effect=run):
            result = run_experiment('/tmp/experiments','weight2',2,3,width=32,epochs=2)
            self.assertEqual(result,'ok')
            self.assertEqual(os.environ['HEAD_WIDTH'],'999')
            self.assertEqual(os.environ['SEED'],'123')
        root,fold,folds,env = captured[0]
        self.assertEqual(root,Path('/tmp/experiments/weight2/seed_2'))
        self.assertEqual((fold,folds),(3,5))
        self.assertEqual(env['HEAD_WIDTH'],BASE['HEAD_WIDTH'])
        self.assertEqual(env['CONTRAST_WEIGHT'],'0')
        self.assertEqual(env['LOW_METHYLATION_WEIGHT'],'2')
        self.assertEqual(env['HIDDEN_SIZE'],'32')
        self.assertEqual(env['SEED'],'2')

    def test_environment_restored_on_failed_run(self):
        with patch.dict(os.environ, {'HEAD_DROPOUT':'0.7'}), \
             patch('models.cnn.experiments.run_fold', side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError):
                run_experiment('/tmp/unused','dropout',0,0)
            self.assertEqual(os.environ['HEAD_DROPOUT'],'0.7')
