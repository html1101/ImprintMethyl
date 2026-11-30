"""CNN input, pooling, and shared signed-head behavior."""
import unittest

import torch
from torch.nn import functional as F

from models.cnn.model import CNNEncoder, CNNImprintingModel, ContextCNNEncoder, encode_sequences
from models.common.imprinting import pooled_embedding


class CNNTests(unittest.TestCase):
    def test_context_position_padding_and_gradients(self):
        torch.manual_seed(2)
        encoder = ContextCNNEncoder(hidden_size=4)
        ids, mask = encode_sequences(['A'*256, 'A'*256])
        ids[0, 25:30] = 1
        ids[1, 180:185] = 1
        embeddings = pooled_embedding(encoder, ids, mask)
        self.assertEqual(embeddings.shape, (2, 64))
        self.assertFalse(torch.allclose(embeddings[0], embeddings[1]))
        mask[:, :20] = False
        first = pooled_embedding(encoder, ids, mask)
        ids[:, :20] = 3
        torch.testing.assert_close(first, pooled_embedding(encoder, ids, mask))
        # The central representation must depend on bases well outside the
        # legacy 11-base receptive field. Inspect the differentiable stem input.
        saved = []
        def capture(module, inputs):
            inputs[0].requires_grad_(True)
            saved.append(inputs[0])
        handle = encoder.stem.register_forward_pre_hook(capture)
        encoder(ids, mask)[0][:, 128].sum().backward()
        handle.remove()
        self.assertGreater(saved[0].grad[:, :, 64].abs().sum().item(), 0)
        model = CNNImprintingModel('context', hidden_size=4)
        model(ids, mask, torch.tensor([0, 1])).sum().backward()
        for module in (model.b, model.baseline_head, model.imprinting_head):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)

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
