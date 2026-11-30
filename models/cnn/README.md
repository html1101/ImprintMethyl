# CNN baseline/imprinting pipeline

The CNN now runs the same A/B/C experiment as DNABERT-2 using the shared
`models/common` library:

- **A:** sequence-only regression.
- **B:** sequence plus a maternal/paternal embedding.
- **C:** independent baseline `b(S)` and imprinting `p(S)` heads, with
  `maternal = sigmoid(b + p)` and `paternal = sigmoid(b - p)`.

Positive `p` means higher maternal methylation for the same sequence. Actual
parental predictions select different strain windows when appropriate: F1i
maternal=129, paternal=CAST; F1r reverses that mapping.

## Encoder and shared training

The encoder preserves the notebook's five-channel A/C/G/T/N input and two
convolution layers (`5 → HIDDEN_SIZE`, kernel 7; `HIDDEN_SIZE → 64`, kernel 5), each followed by
ReLU. Global max pooling produces a 64-dimensional sequence embedding. Each
G/P head is `64 → 256 → GELU → 1`. Base IDs are cached on CPU; only the current
batch is expanded to one-hot floats, limiting memory use.

The common pipeline handles methylation counts, strand merging, strain FASTA
windows, coverage/QC, DMR-group folds, three-category batches, and evaluation.
Every training unit contains both parents in both reciprocal crosses at one CpG.
Batches mix annotated imprinted DMRs, reciprocal-cross strain-associated
candidates, and low-difference background, choosing regions uniformly within
each category. See the [DNABERT data documentation](../dnabert2/README.md#region-balanced-data-and-batches)
for exact thresholds, holdouts, and configuration.

For comparability, this runner uses the same per-allele MSE, window length
(default `WIN=1000`), sampling seeds, and epoch budget as DNABERT. The CNN is
trained from scratch with encoder learning rate `1e-3`; the pretrained DNABERT
encoder uses `3e-5`. All regression heads use `1e-3`. This is not the old
notebook's coverage-weighted BCE experiment with 201 bp windows and chr18
validation. The historical notebook and checkpoint remain available; their
results/checkpoints are not interchangeable with this experiment.

## Run locally or on Delta

From the repository root, using an environment with PyTorch and pyfaidx:

```bash
export IMPRINT_BASE=/path/to/imprintmethyl
python -m models.cnn.finetune
# CPU-only smoke/pilot run (still requires the data and reference FASTAs):
DEVICE=cpu MAXTRAIN=1200 MAXTEST=400 EPOCHS=1 python -m models.cnn.finetune
```

It reads `processed/processed.zip` and the same `ref/` files as DNABERT.
`FASTA_129` and `FASTA_CAST` override reference paths. `BATCH` defaults to 64,
must be at least 12 and divisible by four. All `DMR_FOLD`, `TRAIN_PCT`, and
region-selection settings are shared. The CNN needs no Transformers install,
model download, or Hugging Face cache.

On Delta, you can reuse the private environment prepared by
[`setup_delta.sh`](../dnabert2/setup_delta.sh):

```bash
module load pytorch-conda/2.8
export IMPRINT_BASE=/path/to/imprintmethyl
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$IMPRINT_BASE/conda/dnabert2"
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/cnn/finetune_delta.slurm
```

Deploy the repository's `models/` directory, including `models/common/`, with
its directory structure intact. Submit from the repository root; `IMPRINT_CODE_DIR`
can point to the CNN directory in another checkout. The four-hour Slurm limit is
an initial budget, not a measured runtime. Logs use `cnn-imprint-abc-<jobid>`.

Local outputs default to `$IMPRINT_BASE/runs/cnn_run_local`; Delta outputs to
`$IMPRINT_BASE/runs/cnn_delta_<jobid>`. Set `OUT` for a different destination.
Outputs include `metrics.json`, `regions.json`, and final-weight checkpoints
`A_sequence_only.pt`, `B_sequence_plus_parent.pt`, `C_baseline_imprinting.pt`.
The checkpoints contain model parameters, condition, and experiment config;
they do not contain optimizer/scheduler state for resuming training. Nothing
is written over the historical notebook checkpoint.

## G/P inference

Use strain windows prepared with the same window length and QC as training:

```python
import torch
from models.cnn.model import CNNImprintingModel, encode_sequences

checkpoint = torch.load("/path/to/C_baseline_imprinting.pt", map_location="cpu", weights_only=True)
model = CNNImprintingModel()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
# sequences is a list of equal-length DNA strings (WIN bases).
ids, mask = encode_sequences(sequences)
with torch.no_grad():
    outputs = model.predict_both(ids, mask)
    # outputs: baseline/imprinting logits, maternal/paternal probabilities.
    selected = model(ids, mask, parent=torch.tensor([0] * len(sequences)))
```

Both outputs from `predict_both` describe the **same input sequence** under the
two parental labels. To compare an observed CpG pair, select the appropriate
parental output from each allele's strain sequence.

Run offline tests with `python -m unittest discover -s tests -v`. The synthetic
integration test runs the real CNN and a tiny substitute DNABERT encoder through
the same input files, checks identical region manifests, and reloads a CNN G/P
checkpoint. Full genomic/GPU training still needs validation on Delta.

## Step-level progress

Training logs loss, methylation accuracy/balanced accuracy, G/P Spearman
correlations, imprinting direction accuracy, DMR MAE, and imprinting AUROC/AUPRC
for all A/B/C conditions. The default is `LOG_EVERY=100`; set `LOG_EVERY=1`
for every step. The last step is always logged.
Structured logs are flushed to `OUT/<condition>.steps.jsonl` and printed to
stdout. Final held-out diagnostics are included in `metrics.json`.

See the [metric definitions and support counts](../common/README.md#per-step-metrics)
for the same-strain reciprocal G/P targets, classification labels, and null
values when a batch or evaluation split cannot support a metric. Training-step
values are not held-out validation scores.

## Context encoder and DMR-fold comparison

`CNN_ARCH=context` selects a new encoder; `CNN_ARCH=legacy` (default) preserves
existing runs. `HIDDEN_SIZE` controls convolution width for both (default 64).
The context encoder uses a kernel-7 stem and seven residual kernel-3 convolutions
with dilations 1, 2, 4, 8, 16, 32, 64. Each position sees up to 261 bases.
It concatenates the feature at the central CpG with masked means in eight ordered
bins across the whole window, then projects to 64 features for the unchanged
A/B/C heads. This preserves coarse position relative to the CpG and provides
both local and window-wide context; it does not retain exact position within
each bin. Padding is masked between convolutions and during pooling.

Run a single new-encoder experiment using a fresh output directory:

```bash
CNN_ARCH=context OUT="$IMPRINT_BASE/runs/cnn_context_trial" python -m models.cnn.finetune
```

For the five-fold comparison, activate the existing Delta environment as above,
then submit from the repository root:

```bash
export CV_OUT="$IMPRINT_BASE/runs/cnn_context_cv_01"  # use a new experiment name
export HIDDEN_SIZE=64  # set this to the width you want to compare, for both encoders
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/cnn/cross_validate_delta.slurm
```

The array has ten jobs, at most two running simultaneously: tasks 0–4 use the
legacy encoder and tasks 5–9 use the context encoder. Each task trains fresh
A/B/C models on one fold, with matching seeds, MSE objective, batch construction,
width setting, and training budget. Context has more parameters and compute;
this compares architectures rather than equal parameter counts. Thirty model
fits plus ten data-preparation passes cost substantially more than one A/B/C
run. Existing fold directories are rejected to prevent overwriting results.
A failed job must use a fresh destination or have its incomplete directory moved
aside explicitly before retrying.

After all jobs complete, aggregate results with:

```bash
python -m models.cnn.cross_validate summarize --out "$CV_OUT" --folds 5
```

`cross_validation.json` contains per-fold values, equal-fold means and sample
standard deviations for each architecture/condition/split. It includes accuracy,
balanced accuracy, DMR direction/MAE, G/P correlations, sensitivity, and false
positive rate `FP/(FP+TN)`, plus per-fold confusion counts. Comparing raw FP and
TN counts alone is less useful than comparing this rate across architectures
on the same fold. Thresholds remain fixed at 0.5; no threshold is tuned on test
folds. Missing runs or inconsistent recorded settings fail aggregation.

Each non-chr19 DMR group is tested once across the folds; nearby loci remain in
the same group, with the existing exclusion buffers. Chr19 and any chr19 DMRs
remain held out in every run. Consequently, fold standard deviations are
**not confidence intervals**, and chr19 predictions are repeated measurements
on the same sites. DMR detection AUROC still lacks labeled held-out negatives.
Cross-validation does not add early stopping or an inner validation split;
use separate group-held-out validation for subsequent hyperparameter tuning.

For local sequential execution, repeat for folds 0 through 4 and both
`legacy` and `context`:

```bash
python -m models.cnn.cross_validate run --out "$CV_OUT" --architecture context --fold 0 --folds 5
```

New checkpoints record `config.encoder_config`. Restore them without relying
on the current environment's width/architecture settings:

```python
settings = checkpoint['config']['encoder_config']
model = CNNImprintingModel(architecture=settings['architecture'], hidden_size=settings['hidden_size'])
model.load_state_dict(checkpoint['model_state_dict'])
```
