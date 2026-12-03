import json
from pathlib import Path
import tempfile
import unittest

from models.cnn.cross_validate import CONDITIONS, summarize
from models.common.regions import RegionLayout


class CrossValidationTests(unittest.TestCase):
    def test_each_non_chr19_group_is_held_out_once(self):
        rows = [dict(chrom='chr1', start_mm9=i*3000+1, end_mm9=i*3000+100,
                     locus=str(i), methylated_parent='maternal') for i in range(15)]
        rows.append(dict(chrom='chr19', start_mm9=1, end_mm9=100, locus='chr19', methylated_parent='paternal'))
        heldout = {}
        for fold in range(5):
            layout = RegionLayout(rows, win=100, folds=5, fold=fold, group_gap=1000)
            for row in layout.manifest:
                heldout[row['locus']] = heldout.get(row['locus'], 0) + (row['split'] == 'dmr')
        self.assertEqual(heldout.pop('chr19'), 5)
        self.assertEqual(set(heldout.values()), {1})

    def test_summary_and_missing_or_mismatched_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for architecture in ('legacy', 'context'):
                for fold in range(2):
                    path = Path(tmp)/architecture/f'fold_{fold}'
                    path.mkdir(parents=True)
                    config = dict(win=1000, train_pct=5, mincov=5, epochs=1, batch=64,
                                  encoder_lr=.001, head_lr=.001, sequence={},
                                  encoder_config=dict(architecture=architecture, hidden_size=64),
                                  region_sampling=dict(dmr_fold=fold, dmr_folds=2))
                    run = dict(config=config)
                    for condition in CONDITIONS:
                        run[condition] = {split: dict(mse=.1 + fold*.2, diagnostics={
                            'methylation_accuracy': .6 + fold*.2, 'p_spearman': None})
                            for split in ('dmr', 'test_chr19')}
                    (path/'metrics.json').write_text(json.dumps(run))
            result = summarize(Path(tmp)/'context', folds=2)
            self.assertEqual(set(summarize(tmp, folds=2)['architectures']), {'legacy'})
            metric = result['architectures']['context'][CONDITIONS[2]]['dmr']['methylation_accuracy']
            self.assertAlmostEqual(metric['mean'], .7)
            self.assertAlmostEqual(metric['std'], 2**.5*.1)
            self.assertEqual(metric['per_fold'], [.6, .8])
            last = Path(tmp)/'context/fold_1/metrics.json'
            run = json.loads(last.read_text())
            run['config']['loss_config'] = {'low_methylation_weight': 2}
            last.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                summarize(Path(tmp)/'context', folds=2)
            del run['config']['loss_config']
            run['config']['epochs'] = 2
            last.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                summarize(Path(tmp)/'context', folds=2)
            last.unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(Path(tmp)/'context', folds=2)
