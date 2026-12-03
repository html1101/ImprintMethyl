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


def pooled_embedding(encoder, ids, mask):
    """Reduce per-position features to one sequence embedding.

    DNABERT uses masked mean pooling over BPE tokens; the CNN uses masked
    global max pooling over bases, matching the original notebook encoder.
    Both encoders return [batch, positions, hidden_size] as their first output.
    """
    h = encoder(ids, attention_mask=mask)[0]
    if hasattr(encoder, "pool_features"):
        return encoder.pool_features(h, mask).float()
    if getattr(encoder.config, "pooling", "mean") == "max":
        return h.masked_fill(~mask.bool().unsqueeze(-1), float("-inf")).amax(1).float()
    # Padding tokens carry features too, so exclude them from both numerator
    # and denominator. Keep the small regression heads in floating point.
    return ((h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)).float()


def regression_head(inputs, width=256, dropout=0.0):
    if width < 1 or not 0 <= dropout < 1:
        raise ValueError("Require HEAD_WIDTH>=1 and 0<=HEAD_DROPOUT<1")
    layers = [nn.Linear(inputs, width), nn.GELU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(width, 1))


class SequenceMethylationModel(nn.Module):
    """Shared A (sequence only) / B (sequence plus parent embedding) controls."""

    def __init__(self, encoder, use_parent, head_width=256, dropout=0.0):
        super().__init__()
        self.b = encoder
        self.use = use_parent
        self.pe = nn.Embedding(2, 32)
        self.head = regression_head(encoder.config.hidden_size + (32 if use_parent else 0), head_width, dropout)

    def head_parameters(self):
        return chain(self.head.parameters(), self.pe.parameters())

    def forward(self, ids, am, parent):
        embedding = pooled_embedding(self.b, ids, am)
        if self.use:
            embedding = torch.cat([embedding, self.pe(parent)], -1)
        return torch.sigmoid(self.head(embedding)).squeeze(-1)


class BaselineImprintingModel(nn.Module):
    """Accept an encoder returning token states as its first output.

    ``predict_both`` returns batch-shaped baseline/imprinting logits and
    maternal/paternal probabilities. ``forward`` selects by parent index.
    """

    def __init__(self, encoder, head_width=256, dropout=0.0):
        super().__init__()
        self.b = encoder
        hidden_size = encoder.config.hidden_size

        def head():
            return regression_head(hidden_size, head_width, dropout)

        self.baseline_head = head()
        self.imprinting_head = head()

    def head_parameters(self):
        return chain(self.baseline_head.parameters(), self.imprinting_head.parameters())

    def predict_both(self, ids, am):
        x = pooled_embedding(self.b, ids, am)
        # The two outputs are logits, not methylation fractions. A shared
        # baseline and signed offset make the parental contrast explicit.
        baseline = self.baseline_head(x).squeeze(-1)
        imprinting = self.imprinting_head(x).squeeze(-1)
        # p=0 gives identical predictions for the same sequence; positive p
        # raises maternal methylation and lowers paternal methylation.
        return {
            "baseline": baseline,
            "imprinting": imprinting,
            "maternal": torch.sigmoid(baseline + imprinting),
            "paternal": torch.sigmoid(baseline - imprinting),
        }

    def forward(self, ids, am, parent):
        outputs = self.predict_both(ids, am)
        # Records use 0=maternal and 1=paternal, independently of strain.
        # Strain selection happened upstream using the reciprocal-cross map.
        return torch.stack((outputs["maternal"], outputs["paternal"]), dim=-1).gather(
            1, parent.unsqueeze(-1)
        ).squeeze(-1)
