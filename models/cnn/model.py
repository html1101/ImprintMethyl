"""CNN sequence encoder using the historical notebook's convolutional stack."""
from types import SimpleNamespace

import torch, os
from torch import nn
from torch.nn import functional as F

from models.common.imprinting import BaselineImprintingModel


HIDDEN_SIZE = int(os.environ.get("HIDDEN_SIZE", "64"))

def encode_sequences(sequences):
    """Encode A/C/G/T/N as compact base IDs; expand to one-hot per batch.

    Keeping uint8 IDs in the CPU cache avoids storing the entire dataset as
    float32 one-hot tensors. Unknown/IUPAC bases use the fifth (N) channel.
    """
    if not sequences or len({len(s) for s in sequences}) != 1:
        raise ValueError('CNN sequences must be nonempty and have equal lengths')
    lookup = {base: i for i, base in enumerate('ACGT')}
    ids = torch.tensor([[lookup.get(b, 4) for b in s.upper()] for s in sequences], dtype=torch.uint8)
    return ids, torch.ones_like(ids, dtype=torch.bool)


class CNNEncoder(nn.Module):
    """Return [batch, bases, 64] features for the common pooling/head interface."""
    def __init__(self, hidden_size=None, pooling="global_max", central_bases=101):
        super().__init__()
        width = HIDDEN_SIZE if hidden_size is None else hidden_size
        if pooling not in ('global_max', 'central_global') or central_bases < 1:
            raise ValueError('Invalid CNN_POOLING or CENTRAL_BASES')
        self.config = SimpleNamespace(hidden_size=64, pooling=pooling)
        self.central_bases = central_bases
        self.features = nn.Sequential(
            nn.Conv1d(5, width, kernel_size=7, padding=3), nn.ReLU(),
            nn.Conv1d(width, 64, kernel_size=5, padding=2), nn.ReLU())
        # Keep convolution initialization identical for matched pooling seeds.
        self.projection = nn.Linear(128, 64) if pooling == 'central_global' else None

    def pool_features(self, h, mask):
        # The target cytosine is at L//2. Preserve its local neighborhood while
        # retaining the original whole-window maximum; padding never competes.
        def maximum(valid):
            value = h.masked_fill(~valid.bool().unsqueeze(-1), float('-inf')).amax(1)
            return torch.where(valid.any(1, keepdim=True), value, torch.zeros_like(value))
        whole = maximum(mask)
        if self.projection is None:
            return whole
        positions = torch.arange(h.shape[1], device=h.device)
        left = h.shape[1] // 2 - self.central_bases // 2
        central = mask.bool() & (positions >= left) & (positions < left + self.central_bases)
        return self.projection(torch.cat((whole, maximum(central)), -1))

    def forward(self, ids, attention_mask):
        # Conv1d expects channels first: [batch, 5, bases]. All selected windows
        # have the same length; masking also makes explicit padding inert.
        x = F.one_hot(ids.long(), num_classes=5).transpose(1, 2).float()
        x = x * attention_mask.unsqueeze(1)
        return (self.features(x).transpose(1, 2),)


class CNNImprintingModel(BaselineImprintingModel):
    """CNN + shared b(S)/p(S) heads; supports forward and predict_both."""
    def __init__(self, hidden_size=None, pooling="global_max", central_bases=101, head_width=256, dropout=0.0):
        super().__init__(CNNEncoder(hidden_size, pooling, central_bases), head_width, dropout)


class CNNBackend:
    name = 'cnn'
    encoder_name = 'CNN_legacy'
    pooling = 'global_max'
    encoder_lr = 1e-3  # Train the convolutional encoder from scratch.
    save_checkpoints = True
    encode = staticmethod(encode_sequences)
    def __init__(self, hidden_size=None):
        self.hidden_size = int(os.environ.get('HIDDEN_SIZE', str(HIDDEN_SIZE))) if hidden_size is None else hidden_size
        if self.hidden_size < 1:
            raise ValueError('HIDDEN_SIZE must be positive')
        self.pooling = os.environ.get('CNN_POOLING', 'global_max')
        self.central_bases = int(os.environ.get('CENTRAL_BASES', '101'))
        self.metadata = dict(architecture='legacy', hidden_size=self.hidden_size,
                             receptive_field=11, spatial_bins=0, pooling=self.pooling, central_bases=self.central_bases)

    def make_encoder(self):
        return CNNEncoder(self.hidden_size, self.pooling, self.central_bases)


def restore_imprinting_model(checkpoint):
    """Restore old and new checkpoints using their recorded architecture."""
    cfg = checkpoint['config']
    enc, head = cfg['encoder_config'], cfg.get('head_config', {})
    model = CNNImprintingModel(enc['hidden_size'], enc.get('pooling', 'global_max'),
        enc.get('central_bases', 101), head.get('width', 256), head.get('dropout', 0.0))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model
