import unittest
from models.cnn.plot_heldout_regions import locus_contrasts, aggregate_loci


class HeldoutPlotTests(unittest.TestCase):
    def test_equal_cross_weight_and_parent_sign(self):
        rows = [(0,'F1i',0,.9,'dmr','maternal','locus','imprinted','chr1:1-2'),
                (0,'F1i',1,.1,'dmr','maternal','locus','imprinted','chr1:1-2'),
                (1,'F1r',0,.7,'dmr','maternal','locus','imprinted','chr1:1-2'),
                (1,'F1r',1,.3,'dmr','maternal','locus','imprinted','chr1:1-2')]
        result = locus_contrasts(rows+rows[:2],[.6,.4,.4,.6,.6,.4],0)[0]
        self.assertAlmostEqual(result['observed_difference'],.6)
        self.assertAlmostEqual(result['predicted_difference'],0)
        self.assertEqual(result['published_parent'],'maternal')

    def test_repeated_chr19_is_not_multiple_points_or_extra_seed_weight(self):
        def row(p,fold):
            return dict(locus='repeat',region='chr19:1-2',published_parent='maternal',fold=fold,
                        observed_difference=.5,predicted_difference=p,mae=.2)
        result = aggregate_loci([[row(.1,0),row(.3,1)],[row(.4,0)]])
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['predicted_difference'],.3)
        self.assertEqual(result[0]['n_seeds'],2)
        with self.assertRaises(ValueError):
            aggregate_loci([[row(.1,0)],[]])
        bad = row(.2,0);bad['observed_difference'] = .6
        with self.assertRaises(ValueError):
            aggregate_loci([[row(.1,0)],[bad]])
