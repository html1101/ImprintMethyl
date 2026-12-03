"""CNN input, pooling, and shared signed-head behavior."""
import unittest

import torch
from torch.nn import functional as F

from models.cnn.model import CNNEncoder, CNNImprintingModel, CNNBackend, encode_sequences
from models.common.imprinting import pooled_embedding


class CNNTests(unittest.TestCase):
    def test_backend_width(self):
        backend = CNNBackend(hidden_size=32)
        self.assertEqual(backend.make_encoder().features[0].out_channels, 32)
        self.assertEqual(backend.metadata['architecture'], 'legacy')
        with self.assertRaises(ValueError):
            CNNBackend(hidden_size=0)

    def test_encoding_and_original_convolution_pooling(self):
        ids, mask = encode_sequences(['acgtn?', 'AACGTA'])
        self.assertEqual(ids.tolist()[0], [0, 1, 2, 3, 4, 4])
        encoder = CNNEncoder()
        x = F.one_hot(ids.long(), 5).transpose(1, 2).float()
        expected = encoder.features(x).amax(-1)
        torch.testing.assert_close(pooled_embedding(encoder, ids, mask), expected)
        self.assertEqual(expected.shape, (2, 64))
        with self.assertRaises(ValueError):
            encode_sequences(['AC', 'ACG'])

    def test_gp_sign_and_gradients(self):
        torch.manual_seed(1)
        model = CNNImprintingModel()
        ids, mask = encode_sequences(['AAACGAAA', 'TTTCGTTT'])
        # Zero p means the two parent predictions coincide for the same window.
        with torch.no_grad():
            model.imprinting_head[-1].weight.zero_()
            model.imprinting_head[-1].bias.zero_()
        out = model.predict_both(ids, mask)
        torch.testing.assert_close(out['maternal'], out['paternal'])
        for offset in (-1., 1.):
            with torch.no_grad():
                model.imprinting_head[-1].bias.fill_(offset)
            out = model.predict_both(ids, mask)
            self.assertTrue(((out['maternal']-out['paternal'])*offset > 0).all())
            selected = model(ids, mask, torch.tensor([0, 1]))
            torch.testing.assert_close(selected, torch.stack([out['maternal'][0],out['paternal'][1]]))
        # A normally initialized model propagates the task loss into both heads
        # and the convolutional stack, not just the last bias terms.
        model = CNNImprintingModel()
        loss = F.mse_loss(model(ids,mask,torch.tensor([0,1])),torch.tensor([.9,.1]))
        loss.backward()
        for module in (model.b, model.baseline_head, model.imprinting_head):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()),0)


if __name__ == '__main__':
    unittest.main()
