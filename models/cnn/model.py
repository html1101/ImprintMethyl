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
    def __init__(self, hidden_size=None):
        super().__init__()
        width = HIDDEN_SIZE if hidden_size is None else hidden_size
        self.config = SimpleNamespace(hidden_size=64, pooling='max')
        self.features = nn.Sequential(
            nn.Conv1d(5, width, kernel_size=7, padding=3), nn.ReLU(),
            nn.Conv1d(width, 64, kernel_size=5, padding=2), nn.ReLU())

    def forward(self, ids, attention_mask):
        # Conv1d expects channels first: [batch, 5, bases]. All selected windows
        # have the same length; masking also makes explicit padding inert.
        x = F.one_hot(ids.long(), num_classes=5).transpose(1, 2).float()
        x = x * attention_mask.unsqueeze(1)
        return (self.features(x).transpose(1, 2),)


class CNNImprintingModel(BaselineImprintingModel):
    """CNN + shared b(S)/p(S) heads; supports forward and predict_both."""
    def __init__(self, architecture='legacy', hidden_size=None):
        super().__init__(make_encoder(architecture, hidden_size))


class ContextCNNEncoder(nn.Module):
    """Dilated local context plus ordered spatial summaries around the CpG.

    The center feature sees 261 bases (7 + 2*sum(1,2,...,64)). Eight
    ordered bins summarize the entire window without discarding left/right
    position. A projection keeps the shared A/B/C head input at 64 features.
    """
    def __init__(self, hidden_size=None):
        super().__init__()
        width = HIDDEN_SIZE if hidden_size is None else hidden_size
        if width < 1:
            raise ValueError('hidden_size must be positive')
        self.config = SimpleNamespace(hidden_size=64, pooling='center_and_ordered_bins')
        self.stem = nn.Conv1d(5, width, 7, padding=3)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d)
                                    for d in (1, 2, 4, 8, 16, 32, 64))
        self.projection = nn.Linear(width * 9, 64)

    def forward(self, ids, attention_mask):
        mask = attention_mask.unsqueeze(1)
        x = F.one_hot(ids.long(), 5).transpose(1, 2).float() * mask
        x = F.gelu(self.stem(x)) * mask
        for block in self.blocks:
            # Clear masked states between convolutions to prevent padding bias
            # or arbitrary padded base IDs from propagating into valid bases.
            x = F.gelu(x + block(x)) * mask
        return (x.transpose(1, 2),)

    def pool_features(self, features, mask):
        length = features.shape[1]
        if length < 8:
            raise ValueError('Context CNN requires WIN >= 8')
        # Windows are fixed-length and centered by extract_strain_windows;
        # the central cytosine is at WIN//2, including for even WIN.
        center = length // 2
        parts = [features[:, center] * mask[:, center, None]]
        for i in range(8):
            start, end = i * length // 8, (i + 1) * length // 8
            weights = mask[:, start:end, None]
            parts.append((features[:, start:end] * weights).sum(1)
                         / weights.sum(1).clamp_min(1))
        return F.gelu(self.projection(torch.cat(parts, -1)))


def make_encoder(architecture='legacy', hidden_size=None):
    if architecture == 'context':
        return ContextCNNEncoder(hidden_size)
    if architecture == 'legacy':
        return CNNEncoder(hidden_size)
    raise ValueError(f'Unknown CNN architecture: {architecture}')


class CNNBackend:
    name = 'cnn'
    encoder_name = 'CNN'
    pooling = 'global_max'
    encoder_lr = 1e-3  # Train the convolutional encoder from scratch.
    save_checkpoints = True
    encode = staticmethod(encode_sequences)
    def __init__(self, architecture=None, hidden_size=None):
        self.architecture = architecture or os.environ.get('CNN_ARCH', 'legacy')
        self.hidden_size = int(os.environ.get('HIDDEN_SIZE', str(HIDDEN_SIZE))) if hidden_size is None else hidden_size
        if self.architecture not in ('legacy', 'context') or self.hidden_size < 1:
            raise ValueError('Require CNN_ARCH=legacy/context and positive HIDDEN_SIZE')
        self.encoder_name = 'CNN_' + self.architecture
        self.pooling = 'global_max' if self.architecture == 'legacy' else 'center_and_ordered_bins'
        self.metadata = dict(architecture=self.architecture, hidden_size=self.hidden_size,
                             receptive_field=11 if self.architecture == 'legacy' else 261,
                             spatial_bins=0 if self.architecture == 'legacy' else 8)

    def make_encoder(self):
        return make_encoder(self.architecture, self.hidden_size)
