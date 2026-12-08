"""Weighted ridge on clipped methylation logits; no test-fitted transforms."""
from collections import Counter
from itertools import product
import numpy as np
import torch

KMERS = tuple(map(''.join, product('ACGT', repeat=4)))
FEATURE_NAMES = ('gc_content', 'cpg_density', 'cpg_observed_expected') + KMERS
_BASE_CODES = np.full(256, -1, dtype=np.int16)
_BASE_CODES[list(b'ACGT')] = np.arange(4)


def sequence_features(sequence):
    """GC/valid bases; CG/valid adjacent pairs; CG*N/(C*G); 256 overlapping 4-mers.

    Ambiguous bases break words, never join their flanking bases. A denominator
    with no valid observations produces zero. Features retain forward orientation.
    """
    raw = np.frombuffer(sequence.upper().encode('ascii', errors='replace'), dtype=np.uint8)
    codes = _BASE_CODES[raw]
    counts = np.bincount(codes[codes >= 0], minlength=4)
    n = int(counts.sum())
    pairs = int(np.sum((codes[:-1] >= 0) & (codes[1:] >= 0)))
    cg = int(np.sum((codes[:-1] == 1) & (codes[1:] == 2)))
    words = np.zeros(256, dtype=np.float64)
    if len(codes) >= 4:
        a, b, c, d = codes[:-3], codes[1:-2], codes[2:-1], codes[3:]
        valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        ids = 64*a[valid] + 16*b[valid] + 4*c[valid] + d[valid]
        words = np.bincount(ids, minlength=256).astype(float)
        words /= max(words.sum(), 1)
    return np.r_[(counts[1]+counts[2])/max(n, 1), cg/max(pairs, 1),
                 cg*n/(counts[1]*counts[2]) if counts[1]*counts[2] else 0, words]



def training_weights(records):
    """Equal category, then region, then allele weight (no direction balancing)."""
    cells = Counter((r[7], r[8]) for r in records)
    regions = Counter(c for c, _ in cells)
    if set(regions) != {'imprinted', 'strain_associated', 'background'}:
        raise ValueError('Training requires all three categories')
    w = np.array([1/(len(regions)*regions[r[7]]*cells[r[7], r[8]]) for r in records])
    return w / w.sum()


def design(x, parent, mode):
    s = 1 - 2*np.asarray(parent)
    if mode == 'sequence':
        return np.column_stack((np.ones(len(x)), x))
    if mode == 'parent':
        return np.column_stack((np.ones(len(x)), x, s))
    if mode == 'interaction':
        return np.column_stack((np.ones(len(x)), x, s, s[:, None]*x))
    raise ValueError(mode)


class LogitRidge:
    """Minimize sum(w*(logit(clip(y))-D theta)^2) + alpha*||theta[1:]||^2.

    Weights sum to one. Only beta0 is unpenalized; gamma0 is penalized.
    This is exact ridge in logit space, not sigmoid-MSE or logistic classification.
    """
    def __init__(self, mode='interaction', alpha=.01, eps=1e-4):
        if not np.isfinite(alpha) or alpha <= 0 or not 0 < eps < .5:
            raise ValueError('Require positive finite alpha and 0 < eps < .5')
        self.mode, self.alpha, self.eps = mode, alpha, eps

    def fit(self, x, parent, y, weights=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError('Features must be finite and targets in [0,1]')
        w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        if np.any(w <= 0) or not np.isfinite(w).all():
            raise ValueError('Weights must be positive and finite')
        w = w/w.sum()
        self.mean = w @ x
        self.scale = np.sqrt(w @ ((x-self.mean)**2))
        self.scale[self.scale < 1e-12] = 1
        d = design((x-self.mean)/self.scale, parent, self.mode)
        t = np.clip(y, self.eps, 1-self.eps)
        t = np.log(t/(1-t))
        # Torch uses the existing repository dependency; no scipy/sklearn needed.
        dt = torch.from_numpy(d)
        wt = torch.from_numpy(w)
        self._gram = dt.T @ (dt * wt[:, None])
        self._rhs = dt.T @ torch.from_numpy(w*t)
        self.coef = self.with_alpha(self.alpha).coef
        return self

    def with_alpha(self, alpha):
        """Refit from training-only sufficient statistics without rebuilding D."""
        model = type(self)(self.mode, alpha, self.eps)
        model.mean, model.scale = self.mean, self.scale
        model._gram, model._rhs = self._gram, self._rhs
        gram = self._gram.clone()
        gram.diagonal()[1:] += alpha
        model.coef = torch.linalg.solve(gram, self._rhs).numpy()
        return model

    def predict(self, x, parent):
        logits = design((np.asarray(x)-self.mean)/self.scale, parent, self.mode) @ self.coef
        return 1/(1+np.exp(-np.clip(logits, -700, 700)))

    def predict_both(self, x):
        """G/P logits and parental counterfactuals for each identical sequence."""
        z = (np.asarray(x)-self.mean)/self.scale
        width = z.shape[1]
        baseline = self.coef[0] + z @ self.coef[1:width+1]
        imprinting = np.zeros(len(z))
        if self.mode in ('parent', 'interaction'):
            imprinting += self.coef[width+1]
        if self.mode == 'interaction':
            imprinting += z @ self.coef[width+2:]
        return dict(baseline=baseline, imprinting=imprinting,
                    maternal=1/(1+np.exp(-np.clip(baseline+imprinting, -700, 700))),
                    paternal=1/(1+np.exp(-np.clip(baseline-imprinting, -700, 700))))

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, scale=self.scale, coef=self.coef,
                            mode=self.mode, alpha=self.alpha, eps=self.eps)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            model = cls(str(f['mode']), float(f['alpha']), float(f['eps']))
            model.mean, model.scale, model.coef = f['mean'], f['scale'], f['coef']
        return model
