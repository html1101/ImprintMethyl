# Shared methylation experiment code

Both `models.dnabert2.finetune` and `models.cnn.finetune` call `training.run(backend)`.
The runner is import-safe: importing it never reads data or starts training.

| Module | Responsibility |
|---|---|
| `regions.py` | Reciprocal-cross mapping, annotation-based folds, candidate region classification, complete CpG-quartet sampling, and strain-window QC. |
| `imprinting.py` | Masked pooling, A/B regression controls, and C's signed baseline/imprinting heads. |
| `monitoring.py` | G/P rank correlations, DMR accuracy/MAE, and region-classification AUROC/AP used by step logs and held-out evaluation. |
| `evaluation.py` | Per-allele, paired-parent, published-direction, and region-by-cross metrics. |
| `selection.py` | Inner-validation checkpoint selection, direction audit, operating points and stratified errors. |
| `losses.py` | Weighted allele MSE and same-strain reciprocal contrast MSE. |
| `training.py` | Shared data preparation, input cache, optimizer/scheduler loop, and output metadata. |

A backend supplies `encode(sequences) -> (ids, attention_mask)` and
`make_encoder() -> torch.nn.Module`, plus its name, pooling description, encoder
learning rate, and checkpoint preference. The encoder exposes
`config.hidden_size`, optionally `config.pooling='max'` (mean is the default),
or a `pool_features(features, mask)` method for learned pooling,
and returns per-position features `[batch, positions, hidden_size]` as its first
output. The sequence mask must match those positions and include a valid
position for every example. CNN uses base positions; DNABERT uses BPE tokens.

Records are tuples of `(cpg_index, cross, parent_index, fraction, split,
published_parent, published_locus, category, region_id)`. CpG identity is shared
across strain windows so paired evaluation joins genomic observations correctly.
Inputs are cached separately by `(cpg_index, strain)`; parent and cross affect
which cached input is used, but are not inserted into the sequence itself.

Compatibility imports remain at `models.dnabert2.imprinting`, `.regions`, and
`.evaluation`. There is only one implementation of these operations. Deploy the
whole `models/` tree rather than copying individual scripts into a flat folder.

## Per-step metrics

Both runners log every 100 training steps by default (`LOG_EVERY=100`). Set
`LOG_EVERY=1` to log every step. Each `STEP`
console line is JSON following the timestamp; the same JSON object is flushed
to `OUT/<condition>.steps.jsonl`. Set `LOG_EVERY=50` to reduce logging overhead;
the final step is always logged. Each entry includes condition/backend, step,
total steps, current MSE loss, smoothed loss, throughput, and the diagnostics
below. Values refer to the **pre-update training forward**, including training
mode dropout; they are not held-out validation scores. Logging adds no second
encoder forward. Final `metrics.json` contains the same fields under each
split's `diagnostics` key, computed in evaluation mode over the full retained
split.

| Field | Definition |
|---|---|
| `methylation_accuracy` | Fraction of unique allele observations with matching predicted/observed high-methylation labels; both fractions use `>= 0.5`. This is not imprinting detection accuracy. |
| `methylation_balanced_accuracy` | Mean sensitivity and specificity for those labels; null unless both observed classes are present. |
| `methylation_majority_class_accuracy` | Accuracy of always predicting the more frequent observed class in this scored subset. A descriptive comparator, not a fitted predictor. |
| `methylation_tp`, `methylation_tn`, `methylation_fp`, `methylation_fn` | Confusion counts, with high methylation as the positive class. `methylation_n_positive`/`methylation_n_negative` report observed class support. |
| `g_spearman` | Rank correlation of predicted baseline **G = b(S)** and the empirical baseline logit for the same strain across reciprocal crosses. |
| `p_spearman` | Rank correlation of predicted P and the empirical parent-effect logit for that same strain. |
| `imprinting_direction_accuracy` | Fraction of sampled annotated DMR loci whose mean predicted maternal-minus-paternal methylation has the published sign; zero differences are incorrect. |
| `dmr_mae` | For each annotated locus, average absolute error of mean maternal/paternal methylation in each cross; then average equally across loci. Units are methylation fraction (0.05 = five percentage points). |
| `dmr_difference_mae` | Analogous error of maternal-minus-paternal differences per locus/cross. |
| `imprinting_auroc` | Region-level ranking of annotated imprinted regions (positive) versus strain-associated/background regions (negative). |
| `imprinting_auprc` | Non-interpolated average precision (AP), with tied scores evaluated at a common threshold; not trapezoidal PR integration. |

For each strain at a CpG, let `y_m` be its observed methylation when maternally
inherited and `y_p` when paternally inherited. These come from **different
crosses**: 129 maternal=F1i and paternal=F1r; CAST is the reverse. Targets are:

```text
G_target = (logit(y_m) + logit(y_p)) / 2
P_target = (logit(y_m) - logit(y_p)) / 2
```

Fractions are clipped to `[1e-4, 1-1e-4]` for the logit transform only. G here is
the baseline head, not a separate estimate of a causal genetic effect. C uses
its raw head outputs averaged over the same strain's sampled observations;
A/B have no G/P heads, so their corresponding quantities are reconstructed from
predicted logits. `gp_prediction_source` distinguishes `heads` from
`implied_logits`. Only complete reciprocal pairs contribute.

Classification scores average, over the region's sampled complete CpGs,
`abs((predicted_difference_F1i + predicted_difference_F1r) / 2)`. A pure strain
effect reverses parental sign across crosses and cancels in this score. Known
DMR fold groups and non-DMR bins define the classification regions. Unclassified
chr19 sites are excluded from classification; they are not assumed to be known
negatives. Thus the current DMR-only held-out split has no labeled negatives,
and its AUROC/AUPRC will be **null**. Mixed training batches do supply both
classes; their classification metrics describe the enriched training sample,
not genome-wide detection performance.

Each diagnostic includes support counts: `gp_n_strains`, `dmr_n_loci`,
`classification_n_regions`, `classification_n_positive`,
`classification_n_negative`, and `n_unique_examples`. Repeated observations
from replacement sampling are averaged before scoring. Correlations with fewer
than two pairs or constant ranks, classification metrics without both classes,
and DMR metrics without annotated loci are null. Batch-level values can be
noisy because each step includes only a few unique regions; the final held-out
metrics remain the generalization assessment. Missing reciprocal observations
reduce G/P and classification support without discarding usable DMR pairs.

Watch a run, for example:

```bash
tail -f "$OUT/C_baseline_imprinting.steps.jsonl"
```

A running job must be restarted with the updated code to produce these logs.

Compare A (sequence only) against B (parent embedding) and C (signed G/P heads)
on the **same held-out split**, using both accuracy and balanced accuracy alongside
MSE/DMR MAE. Threshold accuracy discards the magnitude of errors, and fractions
close to 0.5 can change class with small measurement errors. Keep the continuous
MSE training objective; accuracy is a reporting metric only. Old `metrics.json`
files cannot supply this accuracy from aggregate errors or region means: they
require another evaluation with the individual predictions and targets.

The legacy `dmr_pred_direction_matches_published` count weights all CpG/cross
pairs equally within each locus; `diagnostics.imprinting_direction_accuracy`
first averages within each cross and then weights crosses equally. They can
differ with unequal cross coverage, especially for near-zero differences.
Use the diagnostics definition consistently for the A/B/C comparison.

## Held-out negative controls and imbalance experiments

Both CNN and DNABERT now evaluate an additional `imprinting_detection` split:
held-out annotated DMRs (positive), plus empirical negative controls from chr19.
The original `dmr` split stays DMR-only, preserving its MAE/direction comparison;
`test_chr19` keeps its existing observation sampling. Training membership and
balanced batches are unchanged. The new split uses the uncapped chr19 pool so
`MAXTEST` cannot break the quartets needed for region-level classification.

Negative bins must lie outside annotated DMRs and their WIN buffers, have at
least `REGION_MIN_CPGS` complete reciprocal CpGs, and satisfy one of these rules:

- **Background:** each cross's mean absolute parental difference is at most
  `BACKGROUND_DELTA` (default 0.1).
- **Strain-associated control:** reciprocal mean differences have opposite
  signs and each magnitude is at least `ASM_DELTA` (default 0.2). Additionally,
  the mean over CpGs of the absolute reciprocal-averaged parental difference
  must be at most `BACKGROUND_DELTA`, excluding large residual origin effects.

These are **empirical labels from observed methylation**, not independently
validated absence of imprinting. Ambiguous/unclassified regions remain unlabeled.
All controls stay on held-out chr19, never entering training. There is no
requirement for low absolute methylation: a high-methylation region can be a
negative control for imprinting if both origins have similar methylation.

Defaults: `MAX_NEGATIVE_REGIONS=200`, `MAX_NEGATIVE_CPGS=32`. Deterministic
selection alternates the two categories while available, keeping complete
quartets and at least the minimum CpGs after sequence QC. The caps bound input
memory and evaluation cost. There is no replacement sampling in evaluation.
The actual selected regions and retained mm9 positions are saved under
`regions.json: imprinting_detection_negatives`. Region labels are assigned
before window QC and CpG capping, using all coverage-eligible matched CpGs.
A selected region that drops below the minimum after QC is removed; there is
no automatic backfill from other bins. No eligible negatives produces a warning
and null AUROC/AP, rather than treating unlabeled regions as negatives.

AUROC/AP for detection are at `metrics.json: <condition>.imprinting_detection.diagnostics`.
Support counts and `classification_positive_fraction` are included; that fraction
is the no-skill AP reference for the selected benchmark. AP depends on the
positive/negative mixture. These selected controls do not estimate genome-wide
false discovery rates; selected controls can differ from DMRs in chromosome,
CpG density and coverage. Chr19 controls repeat across folds, so fold results are
not independent replicates. Labeled negatives improve evaluation, not training.

The older DMR-only split still has null AUROC/AP. Classification on chr19 alone
also has no annotated positives. Use the new mixed split to assess detection.

### New step and final metrics

All A/B/C step logs and final splits include the following. The `methylation_`
metrics threshold measured and predicted fractions at 0.5. The `imprinting_`
versions operate on region labels and the existing reciprocal contrast score,
with a **fixed score threshold of 0.1**, not a probability threshold. It has not
been tuned on held-out data and should not be interpreted as an optimal cutoff.

| Suffix (after `methylation_` or `imprinting_`) | Definition |
|---|---|
| `precision` | TP/(TP+FP); null if no positive predictions |
| `recall` | TP/(TP+FN); null if no observed positives |
| `specificity` | TN/(TN+FP); null if no observed negatives |
| `false_positive_rate` | FP/(FP+TN); null if no observed negatives |
| `f1` | 2TP/(2TP+FP+FN), positive-class F1 |
| `f1_low` | 2TN/(2TN+FP+FN), negative-class F1; for imprinting this means non-imprinted controls |
| `macro_f1` | Equal mean of the two class F1s; null without both observed classes |
| `mcc` | (TP×TN−FP×FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)); null if denominator is zero |

F1 is zero when its denominator is zero on a nonempty input, and null for an
empty input. MCC ranges from −1 to +1; macro-F1 ranges from 0 to 1. A high
positive-class F1 can coexist with failure on the negative class; examine
macro-F1, low-class F1, specificity and the existing balanced accuracy together.
Undefined values remain JSON null, not NaN. Imprinting confusion counts and
accuracy are logged separately from methylation counts/accuracy.

### Optional weighted MSE

`LOW_METHYLATION_WEIGHT=1` preserves the original objective. To try stronger
penalties on measured low-methylation observations, set it to 2:

```text
w_i = LOW_METHYLATION_WEIGHT if observed_fraction_i < 0.5 else 1
loss = sum(w_i * (prediction_i - observed_fraction_i)^2) / sum(w_i)
```

Weights depend only on each training label, not predictions, test labels or
class frequencies estimated from held-out data. The same weighting is applied
to A/B/C and both backends. Values must be finite and positive. This increases
penalties on both kinds of regression error for low observations, including
overprediction that creates false positives; it is not a direct F1 objective.

Weighted regression changes the fitted conditional mean. It can reduce false
positives at the expense of recall or fraction calibration. It is not guaranteed
to improve real-data performance. Each step logs `loss` (the training objective)
and `mse` (ordinary unweighted MSE); all held-out metrics stay unweighted for a
fair comparison. `config.loss_config` records the setting and normalization.
The CNN fold summarizer includes the new metrics/split and rejects aggregation
of folds with different loss/evaluation configurations.

Run weight 1 and weight 2 in separate output roots with otherwise identical
settings. Select the weight and any future thresholds on separate group-held-out
validation, with an explicit recall floor, then assess an untouched test set.
Do not tune on the repeated chr19 controls or choose a threshold per test fold.
New runs support inner validation and automatic validation-only operating-point
selection as described below. The historical fixed-threshold fields remain intact.

## Validation and performance experiments

New training runs enable `VALIDATION=1` and `BALANCE_DIRECTION=1` by default.
Other experimental changes remain opt-in so they can be compared separately.
To reproduce the previous **training protocol**, set `VALIDATION=0
BALANCE_DIRECTION=0`; use the same data/settings/code version for exact replay.
Do not compare new scores to historical runs as though their training sets match.

**Splits.** Outer DMR group assignment is unchanged. For outer fold `f`, the
next group fold `(f+1) % DMR_FOLDS` supplies inner-validation DMRs; all remaining
non-chr19 DMR groups train. This requires at least three folds. Chr19 is always
outer test. Non-DMR controls use fixed, target-independent hash selection of
1 Mb genomic blocks (`VALIDATION_BLOCK`); 20% are reserved for validation
(`VALIDATION_PCT`). Whole candidate bins within `WIN` of block boundaries are
excluded, and the existing DMR/group exclusion buffers apply. No overlapping
sequence windows cross the training/validation boundary. `TRAIN_PCT` still
subsamples candidate bins before this partition; it is not the training fraction
of the DMR dataset. Fold/data selection is fixed independently of `SEED`.

Validation keeps complete reciprocal quartets, all eligible DMR sites, and a
fixed control panel bounded by `MAX_NEGATIVE_REGIONS`/`MAX_NEGATIVE_CPGS`.
Controls require `REGION_MIN_CPGS` after sequence QC. Strain controls must also
have mean absolute reciprocal origin residual at most `BACKGROUND_DELTA`, as
for chr19 controls. Missing DMRs or either control category causes a clear error;
the runner never substitutes outer-test data. Increase candidate coverage or
review the partition if a very small dataset cannot support validation.
`regions.json` records the training/validation region IDs and direction audit.

**Batches and direction.** Categories still receive approximately equal numbers
of complete CpG quartets. Within imprinted training data, sampling chooses a
published methylated-parent direction uniformly, then a genomic group, then a
locus within that group/direction, then a CpG quartet. This avoids letting large
maternal-high loci dominate. If only one direction is available, sampling uses
it and logs a warning. Measured methylation targets are never flipped or forced
to match publication labels. The audit marks loci `consistent`, `weak` (either
cross absolute contrast <0.1), `conflicting`, or `incomplete`; these flags do not
filter training data. Direction accuracy is also reported separately by parent
and as `imprinting_direction_balanced_accuracy` (null without both directions).

**Checkpoint selection.** `VAL_EVERY=100` checks and the final budgeted step
measure a balanced validation score (defined below). The best snapshot
is retained in CPU memory and restored before evaluation/checkpoint saving.
After the minimum training period, `PATIENCE=5` stops after five eligible checks without an improvement exceeding
`MIN_DELTA=0`; `PATIENCE=0` disables early stopping but still restores the best
snapshot. `EPOCHS` remains the maximum training budget. Each condition trains
independently from the same `SEED`, not as sequential fine-tuning phases.
Validation history is flushed to `<condition>.validation.jsonl`; `selected_step`
and `steps_trained` distinguish selected and final optimization steps. DNABERT
still follows its backend's existing checkpoint-save preference, but restores
the selected model for all metrics. Validation adds inference work and CPU
snapshot memory; three seeds and five folds multiply training cost accordingly.

**Objective and regularization.** For all A/B/C conditions:

```text
L = weighted_allele_MSE + CONTRAST_WEIGHT * mean((pred_m(S)-pred_p(S)
                                              - (obs_m(S)-obs_p(S)))²)
```

The second term compares the **same strain at the same CpG across reciprocal
crosses**, in methylation-fraction space. Duplicate sampled observations are
averaged before making these contrasts. `CONTRAST_WEIGHT=0` preserves the old
objective; `.25` is an experimental starting value, not an established optimum.
For sequence-only A, a deterministic same-strain parent contrast is zero by
construction. Existing `LOW_METHYLATION_WEIGHT` defaults to 1; test 2 against 1
with identical settings. Both loss components are included in step logs.
`HEAD_WIDTH=256`, `HEAD_DROPOUT=0`, and `WEIGHT_DECAY=.01` preserve previous
parameterization; width 64, dropout .2 and decay .05 are available ablations.
These controls apply equally to the A/B head and both C heads. Encoder/head
learning rates are unchanged. The normal OneCycle schedule is retained, with
a safe warmup setting for tiny smoke runs of at most 40 steps.

**Operating points.** After restoring the best checkpoint, select on inner
validation (1) maximum precision with recall >= `MIN_RECALL=.8`, and (2) maximum
recall with precision >= `MIN_PRECISION=.5`. Ties prefer the larger threshold.
An unattainable requirement is recorded as null, not replaced with a test-tuned
cutoff. Selection uses unique regions and the same reciprocal score as existing
imprinting diagnostics. Frozen cutoffs are applied to outer predictions under
`operating_points`; original fixed-0.1 diagnostic keys remain unchanged. Each
report includes precision/recall/F1, AUROC, AP, prevalence, AP/prevalence, and
separate background-versus-positive and strain-control-versus-positive results.
A validation precision target is **not a guarantee of test precision**. AP and
precision depend on this selected panel's prevalence, not genomic prevalence.
Changing a cutoff cannot improve AUROC/AP rankings.

`methylation_strata` reports unweighted MAE, support, high/low F1, recall,
specificity and FPR for targets `[0,.1)`, `[.1,.4)`, `[.4,.5)`, `[.5,.6)`, and
`[.6,1]`. This distinguishes gross false positives near zero from threshold
errors near .5. Empty or unsupported quantities are null. Fold summaries retain
these reports separately to preserve denominators.

Use inner validation to choose hyperparameters. Outer-fold comparisons are
estimates of generalization for the predefined experiments; repeatedly choosing
settings based on those scores turns them into another development set. A
fresh final dataset and biological replication are still needed for strong
claims, and neither contrast loss nor model attribution establishes causality.


## Checkpoint-selection repair

The first validation-enabled genomic run exposed a failure of DMR-mean MAE as
our sole selection metric: it restored a nearly constant step-100 model even
while overall validation methylation improved. The inputs and CNN are retained;
selection now defaults to `VAL_SCORE=balanced` in both backends and experiment
presets. This is a training-protocol repair, not proof of better paternal biology.

The score is the equal mean of four terms: allele MSE for imprinted,
strain-associated and background regions, plus reciprocal contrast MSE divided
by four. The contrast term averages the three categories equally; division by
four brings its possible squared-error range to [0,1]. Allele errors are
calculated per observed CpG, before averaging within locus/region. Imprinted
terms average loci within published maternal/paternal directions, then give
the available directions equal weight. Both the baseline methylation and the
signed same-strain parental difference therefore affect selection. Every term
is logged in `balanced_score`; outer data never enter this calculation.

`SELECT_AFTER=.1` excludes the first 10% of the planned step budget from
checkpoint eligibility. `STOP_AFTER=.5` prevents stopping before half of that
budget. Scores are still recorded throughout. These are fractions of planned
steps, not epochs or wall time. Final-step validation ensures an eligible
snapshot exists even in tiny runs. `VAL_SCORE=dmr_mae SELECT_AFTER=0 STOP_AFTER=0`
replays the previous selection policy for controlled comparisons.

CNN runs now save `<condition>.last.pt` before restoring the selected snapshot,
in addition to the usual selected `<condition>.pt`. Last snapshots are for
reproducible diagnosis; their outer-test performance must not choose the final
model. This doubles checkpoint storage, not GPU model memory. Existing saved
checkpoints and their inference interfaces remain compatible.
