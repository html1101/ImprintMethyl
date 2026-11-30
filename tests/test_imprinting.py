"""Offline CPU checks: python -m unittest discover -s tests -v."""
import json
import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from models.dnabert2.imprinting import ARCHITECTURE, CONDITION, BaselineImprintingModel
from models.dnabert2.evaluation import evaluate


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=7)
        self.embedding = nn.Embedding(16, 7)

    def forward(self, ids, attention_mask):
        return (self.embedding(ids),)


class ImprintingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = BaselineImprintingModel(TinyEncoder())
        self.ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.mask = torch.ones_like(self.ids)

    def test_zero_and_signed_imprinting(self):
        final = self.model.imprinting_head[-1]
        with torch.no_grad():
            final.weight.zero_()
            for value in (0., 2., -2.):
                final.bias.fill_(value)
                out = self.model.predict_both(self.ids, self.mask)
                torch.testing.assert_close(out['imprinting'], torch.full((2,), value))
                if value == 0:
                    torch.testing.assert_close(out['maternal'], out['paternal'])
                else:
                    self.assertTrue(torch.all((out['maternal'] - out['paternal']) * value > 0))
                for parent in ('maternal', 'paternal'):
                    self.assertTrue(torch.all((out[parent] >= 0) & (out[parent] <= 1)))
                torch.testing.assert_close(out['maternal'], torch.sigmoid(out['baseline'] + value))
                torch.testing.assert_close(out['paternal'], torch.sigmoid(out['baseline'] - value))

    def test_parent_selection(self):
        out = self.model.predict_both(self.ids, self.mask)
        for parents in (torch.tensor([0, 1]), torch.tensor([1, 0])):
            actual = self.model(self.ids, self.mask, parents)
            expected = torch.stack([out['maternal' if p == 0 else 'paternal'][i] for i, p in enumerate(parents)])
            torch.testing.assert_close(actual, expected)

    def test_pooling_and_configured_hidden_size(self):
        self.assertEqual(self.model.baseline_head[0].in_features, 7)
        self.assertEqual(self.model.imprinting_head[0].in_features, 7)
        mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
        out = self.model.predict_both(self.ids, mask)
        trimmed = self.model.predict_both(self.ids[:, :2], mask[:, :2])
        for key in out:
            torch.testing.assert_close(out[key], trimmed[key])
        pooled = self.model.b.embedding(self.ids[:, :2]).mean(1)
        torch.testing.assert_close(out['baseline'], self.model.baseline_head(pooled).squeeze(-1))

    def test_gradients_and_optimizer_coverage(self):
        prediction = self.model(self.ids, self.mask, torch.tensor([0, 1]))
        nn.functional.mse_loss(prediction, torch.tensor([0.9, 0.2])).backward()
        for module in (self.model.b, self.model.baseline_head, self.model.imprinting_head):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
        params = list(self.model.b.parameters()) + list(self.model.head_parameters())
        self.assertEqual(len(params), len({id(p) for p in params}))
        self.assertEqual({id(p) for p in params}, {id(p) for p in self.model.parameters()})

    def test_training_and_evaluation_smoke(self):
        # Three complete maternal/paternal pairs at a synthetic maternal DMR.
        records = [(i, 'cross', p, .8 if p == 0 else .2, 'dmr', 'maternal', 'locus')
                   for i in range(3) for p in (0, 1)]

        def batches(rs, bs, shuffle):
            for start in range(0, len(rs), bs):
                batch = rs[start:start + bs]
                ids = torch.tensor([[r[0] + 1, 2, 3] for r in batch])
                yield ids, torch.ones_like(ids), torch.tensor([r[2] for r in batch]), torch.tensor([r[3] for r in batch]), batch

        opt = torch.optim.AdamW([
            {'params': self.model.b.parameters(), 'lr': 3e-5},
            {'params': self.model.head_parameters(), 'lr': 1e-3}], weight_decay=.01)
        initial, _ = evaluate(self.model, records, batches, device_type='cpu')
        for _ in range(12):
            for ids, mask, parent, y, _ in batches(records, 6, False):
                opt.zero_grad()
                nn.functional.mse_loss(self.model(ids, mask, parent), y).backward()
                opt.step()
        metrics, predictions = evaluate(self.model, records, batches, device_type='cpu')
        self.assertLess(metrics['mse'], initial['mse'])
        self.assertEqual(metrics['n'], 6)
        self.assertEqual(metrics['dmr_loci'], 1)
        self.assertEqual(metrics['dmr_obs_direction_matches_published'], 1)
        self.assertEqual(metrics['dmr_pred_direction_matches_published'], 1)
        self.assertAlmostEqual(metrics['mse'], sum((p-r[3])**2 for p, r in zip(predictions, records))/6)
        self.assertAlmostEqual(metrics['mean_abs_obs_diff'], .6)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))))
        self.assertIn("diagnostics", metrics)
        payload = {'config': {CONDITION: ARCHITECTURE}, CONDITION: {'test_chr19': metrics, 'dmr': metrics}}
        self.assertIn('diff_pearson', json.loads(json.dumps(payload))[CONDITION]['dmr'])


if __name__ == '__main__':
    unittest.main()
