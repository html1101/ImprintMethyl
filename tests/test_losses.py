import unittest
import torch
from models.common.losses import methylation_mse


class LossTests(unittest.TestCase):
    def test_default_and_weighted_gradient(self):
        target = torch.tensor([.1, .9])
        prediction = torch.tensor([.6, .4], requires_grad=True)
        torch.testing.assert_close(methylation_mse(prediction, target),
                                   torch.nn.functional.mse_loss(prediction, target))
        methylation_mse(prediction, target, 2).backward()
        self.assertAlmostEqual(abs(prediction.grad[0] / prediction.grad[1]).item(), 2, places=6)
        for invalid in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                methylation_mse(prediction, target, invalid)

    def test_weight_reduces_false_positive_in_shared_prediction_example(self):
        # A constant regressor fits the ordinary mean .58 (high). Weighting
        # the two low observations twice fits .4714 (low), demonstrating the
        # intended tradeoff without promising a gain on real genomic data.
        target = torch.tensor([.2, .2, .8, .8, .9])
        fitted = []
        for weight in (1., 2.):
            prediction = torch.nn.Parameter(torch.tensor(.5))
            opt = torch.optim.SGD([prediction], lr=.1)
            for _ in range(80):
                opt.zero_grad()
                methylation_mse(prediction.expand_as(target), target, weight).backward()
                opt.step()
            fitted.append(prediction.item())
        self.assertGreater(fitted[0], .5)
        self.assertLess(fitted[1], .5)
