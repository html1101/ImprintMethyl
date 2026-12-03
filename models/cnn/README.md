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
settings = checkpoint["config"]["encoder_config"]
model = CNNImprintingModel(hidden_size=settings["hidden_size"])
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

## DMR-fold runs

The legacy CNN is the supported encoder. The context experiment was retired
following the [completed-fold review](FOLD_REVIEW.md). Saved experiment outputs
are retained; loading old context checkpoints requires the historical code.
There is no architecture selector or `CNN_ARCH` setting. New folds are written
to `OUT/fold_N`; the summarizer also reads historical `OUT/legacy/fold_N` runs.
`HIDDEN_SIZE` still defaults to 64, but the reviewed runs used **32**. Set it
explicitly to reproduce those experiments. This controls the first convolution's
width; the second convolution remains 64. `HEAD_WIDTH` separately controls each
head's hidden layer (default 256).

Local execution, from the repository root in the existing Python environment:

```bash
export IMPRINT_BASE="$PWD/genetic_data"
export CV_OUT="$IMPRINT_BASE/runs/cnn_legacy_cv_02"  # fresh destination
export HIDDEN_SIZE=32
export DEVICE=cpu  # cuda for an available CUDA GPU
for fold in 0 1 2 3 4; do
    python -u -m models.cnn.cross_validate run --out "$CV_OUT" --fold "$fold" --folds 5 || break
done
python -m models.cnn.cross_validate summarize --out "$CV_OUT" --folds 5
```

On Delta, activate the environment described above and submit:

```bash
export CV_OUT="$IMPRINT_BASE/runs/cnn_legacy_cv_02"
export HIDDEN_SIZE=32
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/cnn/cross_validate_delta.slurm
```

The array has five jobs, at most two simultaneously. Each trains fresh A/B/C
models for one fold: 15 fits and five data-preparation passes. Existing fold
directories are rejected to prevent overwriting results. A failed job needs a
fresh destination or its incomplete directory explicitly moved aside.

`cross_validation.json` contains per-fold values, equal-fold means and sample
standard deviations, accuracy, balanced accuracy, DMR direction/MAE, G/P
correlations, sensitivity, false-positive rate `FP/(FP+TN)` and confusion counts.
The default summary requires all five legacy folds. Archived context metrics
can still be summarized by pointing `--out` at their `context/` directory,
provided all requested folds are complete; this does not enable context training. The
historical partial comparison is recorded in `fold_review.json`.

Each non-chr19 DMR group is tested once; nearby loci stay together, with the
existing exclusion buffers. Chr19 and any chr19 DMRs remain held out every run.
Fold standard deviations are **not confidence intervals**; chr19 predictions
repeat the same sites. The DMR-only split lacks negatives; the new mixed
`imprinting_detection` split adds empirical chr19 controls.
New runs use an inner group-held-out validation split for checkpoint and threshold
selection. The outer DMR fold and chr19 remain untouched by these decisions; see
[the shared selection protocol](../common/README.md#validation-and-performance-experiments).

## Negative controls, F1 and false-positive weighting

The shared pipeline now adds `imprinting_detection` evaluation with held-out
DMRs plus empirical chr19 negative controls, and logs precision, recall,
positive/negative F1, macro-F1, MCC and false-positive rate for methylation and
imprinting separately. See [definitions and caveats](../common/README.md#held-out-negative-controls-and-imbalance-experiments).

Try weighted MSE locally, keeping the reviewed convolution width:

```bash
export IMPRINT_BASE="$PWD/genetic_data"
export HIDDEN_SIZE=32
export LOW_METHYLATION_WEIGHT=2
export CV_OUT="$IMPRINT_BASE/runs/cnn_weight2_cv_01"
for fold in 0 1 2 3 4; do
    DEVICE=cpu python -u -m models.cnn.cross_validate run --out "$CV_OUT" --fold "$fold" --folds 5 || break
done
python -m models.cnn.cross_validate summarize --out "$CV_OUT" --folds 5
```

On Delta, export the same weight/output settings before submitting
`models/cnn/cross_validate_delta.slurm`. For a comparable unweighted baseline,
run the updated code with `LOW_METHYLATION_WEIGHT=1` in a different fresh output
root. Old metrics lack the new negative-control predictions; they cannot supply
the new detection results without evaluating checkpoints or rerunning.
No full genomic weighted experiment has yet been run to establish improvement.

## Out-of-fold interpretation

`python -m models.cnn.interpret --runs runs/01 --archive genetic_data/processed/processed.zip --out analyses/cnn_01`
replays five saved G/P checkpoints against held-out DMRs, verifies agreement
with stored metrics, plots parental counterfactuals, performs single-base
mutagenesis at six named known loci in both strains, and screens hexamer
presence against composition-matched controls. It requires NumPy, matplotlib,
PyTorch and pyfaidx. Run from the repository root so recorded FASTA paths resolve.
See the [completed analysis](../../analyses/cnn_01/README.md) for results,
selection criteria, plots and limitations. Mutagenesis explains a fitted model;
it does not establish causal regulatory or variant effects.

## Priorities 1–6: matched performance experiments

The [shared protocol](../common/README.md#validation-and-performance-experiments)
implements direction balancing, inner validation/early stopping, reciprocal
contrast loss, validation-only threshold selection, and stratified error reports.
These also apply to DNABERT-2. CNN adds `CNN_POOLING=central_global`: the same two
convolutions produce 64 features per base; concatenate masked global maxima
with masked maxima over the central `CENTRAL_BASES=101` bases, then project
128 → 64 before the heads. The target cytosine is at `L//2`. This adds 8,256
parameters and retains an 11-base convolutional receptive field; it does not
restore the removed large context architecture. Default pooling is still
`global_max`. Checkpoints record pooling/head settings; `restore_imprinting_model`
and the interpretation script restore both old and new checkpoints.

Run a small matched comparison locally from the repository root:

```bash
export IMPRINT_BASE="$PWD/genetic_data"
export DEVICE=cpu OMP_NUM_THREADS=4
export EXPERIMENT_OUT="$IMPRINT_BASE/runs/cnn_priorities_01"
# Use your existing environment's interpreter (e.g. .venv/bin/python).
for variant in reference weight2 pooling; do
  for seed in 0 1 2; do
    for fold in 0 1 2 3 4; do
      .venv/bin/python -u -m models.cnn.experiments run \
        --out "$EXPERIMENT_OUT" --variant "$variant" --seed "$seed" \
        --fold "$fold" --width 64 --epochs 1 || exit 1
    done
  done
done
.venv/bin/python -m models.cnn.experiments summarize \
  --out "$EXPERIMENT_OUT" --variants reference weight2 pooling --seeds 0 1 2
```

Start with one invocation (`--variant reference --seed 0 --fold 0`) to measure
runtime. The example above entails **135 model fits**, since every job trains
A/B/C. Use the same width, maximum epochs and data settings throughout. The
runner overrides ambient experimental switches to make these comparisons
matched; direct `finetune`/`cross_validate` runs remain fully configurable.
Output is isolated as `variant/seed_N/fold_N`; existing fold folders are refused.

| Variant | Change from the validated reference |
|---|---|
| `reference` | Validation on, direction balancing off, original pooling/heads, loss weight 1 |
| `direction` | Direction → group → locus → quartet balancing |
| `small_head` | Head width 64 |
| `dropout` | Head dropout .2 |
| `weight_decay` | AdamW decay .05 |
| `contrast` | Reciprocal contrast weight .25 |
| `weight2` | Low-methylation loss weight 2 |
| `pooling` | Central + global pooling; same convolution/head widths |
| `combined` | Direction, small head, dropout, decay, contrast and pooling together; low-methylation weight stays 1 |

The combined variant tests a package, so it cannot identify individual causes
of improvement. The weight-1/weight-2 pair changes only that loss weight.
All variants use the same validation selection rules and maximum budgets;
early stopping can yield different actual step counts. The summary checks
matched settings and reports fold/seed-paired deltas from `reference`, retaining
all per-fold results. These are descriptive differences, not independent
replicates or significance tests. The full nine-variant sweep is 405 model fits;
shortlist variants before spending that compute.

On Delta, use the existing private environment prepared from
`pytorch-conda/2.8` and submit one variant at a time:

```bash
module load pytorch-conda/2.8
export IMPRINT_BASE=/path/to/data
export EXPERIMENT_OUT="$IMPRINT_BASE/runs/cnn_priorities_01"
export VARIANT=reference
export EXPERIMENT_WIDTH=64 EXPERIMENT_EPOCHS=1
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/cnn/experiments_delta.slurm
# Repeat with VARIANT=weight2, pooling, etc., using the same experiment root.
```

Each array contains 15 jobs (five folds × three seeds), two concurrent by
default. `PYTHON_BIN` can point to your prepared environment's interpreter.
Nothing is submitted automatically. Full genomic runs have not yet been
performed for these changes, so performance gains remain to be measured.

## Reproduce the every-held-out-region scatter plot

`plot_heldout_regions.py` replays all saved folds, checks their DMR sample counts,
MSE and locus MAE against `metrics.json`, and draws one observed-versus-predicted
maternal-minus-paternal contrast per published locus. It averages CpGs within
parent/cross, then weights reciprocal crosses equally. Repeated chr19 loci are
collapsed before averaging independent seeds. JSON beside each image records
all plotted values, checkpoint hashes and replay checks.

The best **complete five-fold G/P run by DMR MAE** currently available is
`runs/01` (C, 64 convolution channels). The smallest five-fold DMR MAE across
all retained models is the older B model with 32 channels; its advantage is
small (0.2785 versus 0.2802), not evidence of a decisive overall winner.
These are retrospective choices using historical test results.

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m models.cnn.plot_heldout_regions \
  --runs runs/01 --condition C_baseline_imprinting \
  --counts analyses/cnn_01/dmr_counts.json \
  --out plots/fig2_every_heldout_region_best_gp.png

OMP_NUM_THREADS=2 .venv/bin/python -m models.cnn.plot_heldout_regions \
  --runs runs/cnn_context_cv_local_01/legacy --condition B_sequence_plus_parent \
  --counts analyses/cnn_01/dmr_counts.json \
  --out plots/fig2_every_heldout_region_best_mae.png
```

Use `--archive genetic_data/processed/processed.zip` instead of `--counts` to
re-extract measurements from the original archive. The cache is optional and
all replays must match saved evaluation metrics. Run from the repository root
so saved FASTA paths resolve. `--runs ROOT1 ROOT2 ROOT3` supports genuine
independent seeds, each containing all folds; duplicate seed IDs are rejected.
The available runs above have **one seed**, so their figures deliberately do
not repeat the supplied reference image's “average of 3 seeds” claim. The
original `plots/fig2_every_heldout_region.png` is preserved.


## Repairing the validation-enabled fold regression

The default CNN convolutions and strain-specific inputs are retained. The
[checkpoint-selection repair](../common/README.md#checkpoint-selection-repair)
replaces DMR-MAE-only selection with category/direction-balanced allele and
reciprocal-contrast errors, excludes warmup-era snapshots, and preserves a last
checkpoint. It leaves loss weight, head width and pooling unchanged for the
selection-only matched diagnostic run. A separate matched fold-0 ablation found
that adding `CONTRAST_WEIGHT=0.25` modestly improved reciprocal-difference fit,
so the repaired local protocol now uses that value by default (override it by
setting `CONTRAST_WEIGHT` before launch).

From the repository root, run one new fold without overwriting old results:

```bash
FOLD=0 CV_OUT="$PWD/genetic_data/runs/cnn_repaired_local_02" bash models/cnn/local.sh
```

Omit `FOLD=0` for all five folds. `PYTHON_BIN` can select another environment.
For a historical full-budget reference with the 32-channel CNN, unweighted MSE
and no inner validation or direction balancing:

```bash
PROTOCOL=previous FOLD=0 bash models/cnn/local.sh
```

These protocols use different training splits, so compare them descriptively.
On the matched fold-0 contrast ablation, DMR MAE changed from 0.328 to 0.322,
reciprocal-difference correlation from -0.021 to 0.166, and held-out imprinted
region AUROC/AP from 0.481/0.037 to 0.590/0.082. Correct parental direction
rose from 6/13 to 7/13 overall, entirely from the maternal group: paternal-high
direction remained 1/7. These are preliminary single-fold results, not evidence
that the change will generalize across folds. The selection-only run and the
contrast ablation both use the newer split and low-methylation weight 2.
`models.cnn.audit_inputs` independently checks every raw table row's strain and
maternal/paternal count correspondence; it does not validate wet-lab identity:

```bash
.venv/bin/python -m models.cnn.audit_inputs   --archive genetic_data/processed/processed.zip --out analyses/repair_input_audit.json
```


The one condition selector is useful for focused ablations: set
`TRAIN_CONDITIONS=C_baseline_imprinting` to train only G/P. The resulting run
contains that condition's metrics/checkpoints and must not be passed to the
three-condition cross-validation summarizer.
