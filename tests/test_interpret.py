"""Interpretation math and mutation validity, without genomic data."""
import unittest
import numpy as np
import torch
from models.cnn.model import CNNImprintingModel
from models.cnn.interpret import mutagenesis, predict, fisher_greater, bh, hexamers, reverse_complement


class InterpretationTests(unittest.TestCase):
    def test_mutation_matches_direct_forward_and_preserves_target(self):
        torch.manual_seed(3)
        model = CNNImprintingModel(hidden_size=4).eval()
        seq = 'AAAACGAA'
        ref, maps = mutagenesis(model, seq, batch=7)
        direct = predict(model, ['TAAACGAA'])
        for key in ('maternal','paternal','baseline','imprinting'):
            self.assertAlmostEqual(maps[key][3,0],direct[key][0]-ref[key],places=6)
            self.assertEqual(maps[key][0,0],0)
            self.assertTrue(np.isnan(maps[key][0,4]))
            self.assertTrue(np.isnan(maps[key][0,5]))
        np.testing.assert_allclose(maps['parental_contrast'],maps['maternal']-maps['paternal'],equal_nan=True)

    def test_enrichment_math(self):
        self.assertAlmostEqual(fisher_greater(2,0,0,2),1/6)
        self.assertEqual(fisher_greater(0,2,0,2),1)
        np.testing.assert_allclose(bh([.01,.04,.03]),[.03,.04,.04])
        self.assertEqual(hexamers('TGCCGC'),hexamers(reverse_complement('TGCCGC')))
        self.assertEqual(hexamers('NNNNNN'),set())
