# Conventional-feature imprinting probe

`model.py` implements the requested G/P statistical analogue:

```
x = training-standardized [GC, CpG density, CpG O/E, 256 oriented 4-mer frequencies]
s = +1 maternal, -1 paternal
logit(y_hat) = beta0 + beta*x + s*(gamma0 + gamma*x)
```

The 259 sequence features give 520 coefficients including both intercepts.
GC is `(C+G)/N_valid`; CpG density is `count(CG)/valid_adjacent_pairs`;
CpG O/E is `count(CG)*N_valid/(count(C)*count(G))`. Overlapping 4-mer counts
are divided by the number of valid 4-mer windows. Ambiguous bases break words;
zero denominators give zero. Forward-strand 4-mers are not reverse-complement
collapsed. Windows and their central-CG QC come from `models.common.regions`.

This is **ridge regression on clipped methylation logits**, followed by a
sigmoid, not binary logistic regression and not least squares after a sigmoid:

```
sum_i w_i [logit(clip(y_i, eps, 1-eps)) - D_i theta]^2
    + alpha * sum(theta[1:]^2)
```

`eps=1e-4`; weights sum to one, so alpha uses a mean-loss convention. All
coefficients except beta0 are penalized, including the parent main effect.
Weighted training means/scales are saved with coefficients; validation/test
never fit scaling. Constant training features use scale one. Parent effects
are centered by the complete reciprocal quartet design. The training objective
differs from the neural pipeline's fraction-space MSE; compare predictions on
shared fraction-space metrics, not training losses. Endpoint clipping can affect
this baseline and should be sensitivity-tested in inner validation if needed.

Three independently tuned ablations are fitted: `sequence`, `parent` (additive
parent indicator), and `interaction` (full formula). Training gives equal weight
to each category, then region, then observation; it is the deterministic
expectation of the common sampler with direction balancing disabled. It does
not use the repaired CNN's direction balancing, contrast loss, or low-methylation
weighting, so comparisons to those existing runs are descriptive, not a matched
pretraining experiment.

Run from the repository root:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u -m models.ridge.run \
  --base genetic_data --out analyses/ridge_02
```

The destination must be new. Defaults match the shared 1kb windows, 5% bin
sample, 400k training cap, 40k chr19 cap, seed-0 pool caps, coverage 5, and five
outer DMR folds. The next DMR fold and 20% of 1Mb non-DMR blocks form inner
validation. The existing 1Mb DMR grouping, exclusion buffers, strain mapping,
negative-control selection and QC apply unchanged. The archive is streamed once
for all requested folds. Alpha is selected only on the shared balanced inner
validation score from `[.0001, .001, .01, .1, 1, 10, 100, 1000, 10000, 1000000]`; no outer-label refitting.
Detection thresholds also use inner validation only. Fixed defaults are those
of the shared region functions; environment overrides used by neural runs are
not read by this command.

Each fold saves split/DMR manifests, coefficients/scalers, validation candidates,
standard shared metrics, exact sequences/hashes, and per-observation predictions
with genomic coordinates. `summary.json` keeps fold-level results. Repeated chr19
controls are not independent samples. AP depends on the selected control panel.

## Test the foundation-model claim

A CNN trained from scratch is not evidence for genomic pretraining. A positive
answer needs matched **frozen pretrained** features to improve imprinting-specific
held-out metrics beyond conventional features and matched **random** encoder
features. Fine-tuning alone cannot separate transferred information from learning
during the downstream task.

In the existing DNABERT-2 environment, provide a local original pretrained
snapshot (not an imprinting-fine-tuned checkpoint) and export both controls:

```bash
python -m models.ridge.embed --model /path/to/local/DNABERT-2-117M \
  --sequences analyses/ridge_02/fold_*/sequences.npz --out pretrained.npz
python -m models.ridge.embed --model /path/to/local/DNABERT-2-117M --random \
  --sequences analyses/ridge_02/fold_*/sequences.npz --out random.npz
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m models.ridge.run \
  --out analyses/ridge_frozen_01 --embeddings pretrained=pretrained.npz random=random.npz
python -m models.ridge.compare --runs analyses/ridge_frozen_01 \
  --reference conventional__interaction --candidate conventional+pretrained__interaction \
  --out analyses/ridge_frozen_01/pretrained_gain.json
python -m models.ridge.compare --runs analyses/ridge_frozen_01 \
  --reference conventional+random__interaction --candidate conventional+pretrained__interaction \
  --out analyses/ridge_frozen_01/pretraining_gain.json
```

The embedding extractor freezes all parameters, disables dropout, uses the same
masked-mean pooling and 512-token truncation as the shared DNABERT backend, and
records initialization, seed, config and pooling. It needs the DNABERT environment's
Transformers dependencies. It does not download weights. Random initialization
retains the pretrained tokenizer, isolating the encoder weight contribution.
Repeat random initialization with multiple seeds for a stronger control. Inputs
are matched by exact sequence SHA256, so window changes or missing embeddings
fail rather than silently misaligning alleles. Additional sequence inputs are
safe for frozen embedding computation; any supervised transforms must still fit
on outer-training records only.

The runner fits embedding-only and conventional-plus-embedding versions under
the same alpha grid, labels, split and objective. Primary comparison:
**equal-group same-strain reciprocal fraction-contrast MSE**, excluding chr19
because it repeats across folds. `compare.py` reports candidate minus reference
(negative is better), paired group-bootstrap intervals and every group value.
Intervals are descriptive: training folds overlap and there are no biological
replicates. Inspect direction accuracy, P correlation, and detection AUROC/AP as
secondary metrics. Ordinary methylation MSE alone does not establish imprinting
information. A gain is relative to this linear conventional-feature baseline;
it can reflect useful nonlinear transformations of conventional features. A
stronger claim about information unavailable from those features would need a
well-tuned nonlinear conventional-feature control as well. A reproducible gain supports transfer to DMR groups unseen during supervised
probe fitting (not necessarily absent from genomic pretraining), not causal
imprinting mechanisms, tissue transfer, or generalization to
new organisms. A null result means no demonstrated gain under this probe, not
proof the representation contains no such information.

Sources: [ridge objective](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html),
[DNABERT-2 paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b633e7052970b8f5aa1a69164d99e9e8-Abstract-Conference.html),
[official DNABERT-2 implementation](https://github.com/MAGICS-LAB/DNABERT_2).

## Reload and predict

```python
import numpy as np
from models.ridge.model import LogitRidge, sequence_features
model = LogitRidge.load('analyses/ridge_02/fold_0/conventional__interaction.npz')
x = np.stack([sequence_features(sequence) for sequence in sequences])
outputs = model.predict_both(x)  # baseline/imprinting logits, maternal/paternal fractions
```

Both parental counterfactuals describe the same input sequence. Observed allele
pairs must still use the correct strain sequence for each cross and parent.
Summarize the five completed folds and draw the baseline figure with
`python -m models.ridge.summarize --runs analyses/ridge_02`.
