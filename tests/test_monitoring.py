"""Numerical checks for ranks, reciprocal G/P targets, region labels, and support."""
import math
import unittest

from models.common.monitoring import binary_ranking, diagnostics, logit, spearman, methylation_accuracy
from models.common.regions import strain_for


def synthetic():
    records, predictions = [], []
    # Two signed imprinted loci, two pure strain loci, and two background loci.
    for i in range(6):
        category = ('imprinted' if i < 2 else 'strain_associated' if i < 4 else 'background')
        parent = ('maternal' if i == 0 else 'paternal') if i < 2 else ''
        for cross in ('F1i', 'F1r'):
            for par in (0, 1):
                strain = strain_for(cross,par)
                b = .13*(i+1) + (.9 if strain=='129' and i in (2,3) else -.6)
                p = (1.2 if i==0 else -1.7) if i<2 else 0
                y = 1/(1+math.exp(-(b + (p if par==0 else -p))))
                records.append((i,cross,par,y,'train',parent,f'locus{i}',category,f'region{i}'))
                predictions.append(y)
    return records,predictions


class MonitoringTests(unittest.TestCase):
    def test_methylation_accuracy_threshold_and_imbalance(self):
        out = methylation_accuracy([0, .1, .2, .3, .5], [.1, .2, .3, .4, .49])
        self.assertEqual(out['methylation_accuracy'], .8)
        self.assertEqual(out['methylation_balanced_accuracy'], .5)
        self.assertEqual(out['methylation_majority_class_accuracy'], .8)
        self.assertEqual(out['methylation_fn'], 1)
        self.assertEqual(out['methylation_tn'], 4)
        out = methylation_accuracy([.49, .5], [.5, .5])
        self.assertEqual(out['methylation_fp'], 1)
        self.assertEqual(out['methylation_tp'], 1)
        self.assertIsNone(methylation_accuracy([1], [1])['methylation_balanced_accuracy'])
        self.assertIsNone(methylation_accuracy([], [])['methylation_accuracy'])
        with self.assertRaises(ValueError):
            methylation_accuracy([0], [])

    def test_f1_macro_and_mcc(self):
        out = methylation_accuracy([1, 1, 0, 0], [1, 0, 1, 0])
        for key in ('methylation_precision', 'methylation_recall', 'methylation_f1',
                    'methylation_f1_low', 'methylation_macro_f1'):
            self.assertEqual(out[key], .5)
        self.assertEqual(out['methylation_mcc'], 0)
        skewed = methylation_accuracy([1] * 9 + [0], [1] * 10)
        self.assertAlmostEqual(skewed['methylation_f1'], 18 / 19)
        self.assertAlmostEqual(skewed['methylation_macro_f1'], 9 / 19)
        self.assertEqual(skewed['methylation_f1_low'], 0)
        self.assertIsNone(skewed['methylation_mcc'])
        self.assertIsNone(methylation_accuracy([], [])['methylation_f1'])
        self.assertIsNone(methylation_accuracy([1], [1])['methylation_macro_f1'])
        records, predictions = synthetic()
        out = diagnostics(records, predictions)
        self.assertEqual(out['imprinting_f1'], 1)
        self.assertEqual(out['imprinting_macro_f1'], 1)
        self.assertEqual(out['imprinting_mcc'], 1)
        self.assertAlmostEqual(out['classification_positive_fraction'], 1 / 3)

    def test_spearman_and_ties(self):
        self.assertAlmostEqual(spearman([1,2,3],[3,2,1]),-1)
        self.assertAlmostEqual(spearman([1,1,2],[4,4,5]),1)
        self.assertIsNone(spearman([1,1],[2,3]))
        self.assertIsNone(spearman([1],[2]))

    def test_auc_ap_and_tie_groups(self):
        roc, ap = binary_ranking([0,0,1,1],[.1,.4,.35,.8])
        self.assertAlmostEqual(roc,.75)
        self.assertAlmostEqual(ap,5/6)
        self.assertEqual(binary_ranking([0,1],[.5,.5]),(.5,.5))
        self.assertEqual(binary_ranking([1,1],[.3,.6]),(None,None))
        self.assertEqual(binary_ranking([],[]),(None,None))
        self.assertEqual(binary_ranking([1,0,1],[.5,.5,.5]),(.5,2/3))

    def test_perfect_predictions_and_duplicate_invariance(self):
        records,preds = synthetic()
        out = diagnostics(records,preds)
        self.assertAlmostEqual(out['g_spearman'],1)
        self.assertAlmostEqual(out['p_spearman'],1)
        self.assertEqual(out['imprinting_direction_accuracy'],1)
        self.assertEqual(out['methylation_accuracy'],1)
        self.assertEqual(out['methylation_balanced_accuracy'],1)
        self.assertEqual(out['dmr_mae'],0)
        self.assertEqual(out['dmr_difference_mae'],0)
        self.assertEqual(out['imprinting_auroc'],1)
        self.assertEqual(out['imprinting_auprc'],1)
        self.assertEqual(out['gp_n_strains'],12)
        self.assertEqual(out['dmr_n_loci'],2)
        self.assertEqual(out['classification_n_positive'],2)
        self.assertEqual(out['classification_n_negative'],4)
        self.assertEqual(diagnostics(records+records[:4],preds+preds[:4]),out)

    def test_raw_heads_and_same_strain_targets(self):
        records,preds = synthetic()
        heads = {'baseline':[], 'imprinting':[]}
        for r in records:
            strain = strain_for(r[1],r[2])
            counterparts = {other[2]: other[3] for other in records
                            if other[0]==r[0] and strain_for(other[1],other[2])==strain}
            lm,lp = logit(counterparts[0]),logit(counterparts[1])
            heads['baseline'].append((lm+lp)/2)
            heads['imprinting'].append((lm-lp)/2)
        out = diagnostics(records,preds,heads)
        self.assertAlmostEqual(out['g_spearman'],1)
        self.assertAlmostEqual(out['p_spearman'],1)
        self.assertEqual(out['gp_prediction_source'],'heads')
        inverted = dict(heads, imprinting=[-v for v in heads['imprinting']])
        self.assertAlmostEqual(diagnostics(records,preds,inverted)['p_spearman'],-1)

    def test_zero_direction_and_undefined_subsets(self):
        records,preds = synthetic()
        out = diagnostics(records,[.5]*len(records))
        self.assertEqual(out['imprinting_direction_accuracy'],0)
        self.assertIsNone(out['g_spearman'])
        self.assertIsNone(out['p_spearman'])
        self.assertAlmostEqual(out['imprinting_auroc'],.5)
        self.assertAlmostEqual(out['imprinting_auprc'],1/3)
        single_cross = [r for r in records if r[1]=='F1i']
        out = diagnostics(single_cross,[r[3] for r in single_cross])
        self.assertEqual(out['gp_n_strains'],0)
        self.assertIsNone(out['g_spearman'])
        self.assertIsNone(out['imprinting_auroc'])
        # Unclassified chr19 sites must not be labeled as non-imprinted controls.
        unclassified = [r[:7]+('unclassified',r[8]) for r in records]
        self.assertEqual(diagnostics(unclassified,preds)['classification_n_regions'],0)
        self.assertTrue(math.isfinite(logit(0)) and math.isfinite(logit(1)))

    def test_equal_locus_mae_not_cpg_weighted(self):
        records,preds = synthetic()
        records = records[:8]
        preds = [r[3]+.05 if r[0]==0 else r[3] for r in records]
        # Additional CpGs at locus 0 do not increase that locus's weight.
        extra = [(99,)+r[1:] for r in records[:4]]
        result = diagnostics(records+extra,preds+preds[:4])
        self.assertAlmostEqual(result['dmr_mae'],.025)
        self.assertEqual(result['dmr_n_loci'],2)


if __name__ == '__main__':
    unittest.main()
