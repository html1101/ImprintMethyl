# Shared methylation experiment code

Both `models.dnabert2.finetune` and `models.cnn.finetune` call `training.run(backend)`.
The runner is import-safe: importing it never reads data or starts training.

| Module | Responsibility |
|---|---|
| `regions.py` | Reciprocal-cross mapping, annotation-based folds, candidate region classification, complete CpG-quartet sampling, and strain-window QC. |
| `imprinting.py` | Masked pooling, A/B regression controls, and C's signed baseline/imprinting heads. |
| `monitoring.py` | G/P rank correlations, DMR accuracy/MAE, and region-classification AUROC/AP used by step logs and held-out evaluation. |
| `evaluation.py` | Per-allele, paired-parent, published-direction, and region-by-cross metrics. |
| `training.py` | Shared data preparation, input cache, optimizer/scheduler loop, and output metadata. |

A backend supplies `encode(sequences) -> (ids, attention_mask)` and
`make_encoder() -> torch.nn.Module`, plus its name, pooling description, encoder
learning rate, and checkpoint preference. The encoder exposes
`config.hidden_size`, optionally `config.pooling='max'` (mean is the default),
and returns per-position features `[batch, positions, hidden_size]` as its first
output. The sequence mask must match those positions and include a valid
position for every example. CNN uses base positions; DNABERT uses BPE tokens.
An encoder may additionally implement `pool_features(features, mask)` to supply
its own embedding of size `config.hidden_size`; the context CNN uses this to
combine the central CpG with ordered spatial summaries.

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
