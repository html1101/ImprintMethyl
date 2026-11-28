"""Sequence-derived baseline and signed parent-of-origin methylation model."""

from itertools import chain

import torch
from torch import nn


CONDITION = "C_baseline_imprinting"
ARCHITECTURE = {
    "encoder": "DNABERT-2",
    "pooling": "attention_mask_weighted_mean",
    "heads": "hidden_size -> 256 -> GELU -> 1 (independent)",
    "maternal": "sigmoid(b(S) + p(S))",
    "paternal": "sigmoid(b(S) - p(S))",
    "parent_index": {"maternal": 0, "paternal": 1},
    "imprinting_sign": "positive means higher maternal methylation",
    "imprinting_scale": "half the maternal-minus-paternal logit difference",
}


class BaselineImprintingModel(nn.Module):
    """Accept an encoder returning token states as its first output.

    ``predict_both`` returns batch-shaped baseline/imprinting logits and
    maternal/paternal probabilities. ``forward`` selects by parent index.
    """

    def __init__(self, encoder):
        super().__init__()
        self.b = encoder
        hidden_size = encoder.config.hidden_size

        def head():
            return nn.Sequential(
                nn.Linear(hidden_size, 256), nn.GELU(), nn.Linear(256, 1)
            )

        self.baseline_head = head()
        self.imprinting_head = head()

    def head_parameters(self):
        return chain(self.baseline_head.parameters(), self.imprinting_head.parameters())

    def predict_both(self, ids, am):
        h = self.b(ids, attention_mask=am)[0]
        x = ((h * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True).clamp_min(1)).float()
        baseline = self.baseline_head(x).squeeze(-1)
        imprinting = self.imprinting_head(x).squeeze(-1)
        return {
            "baseline": baseline,
            "imprinting": imprinting,
            "maternal": torch.sigmoid(baseline + imprinting),
            "paternal": torch.sigmoid(baseline - imprinting),
        }

    def forward(self, ids, am, parent):
        outputs = self.predict_both(ids, am)
        return torch.stack((outputs["maternal"], outputs["paternal"]), dim=-1).gather(
            1, parent.unsqueeze(-1)
        ).squeeze(-1)
