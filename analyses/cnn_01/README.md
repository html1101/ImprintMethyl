# Out-of-fold interpretation of runs/01

The CNN contains detectable predictive signal, but is not accurate enough to
establish regulatory mechanisms or quantitative mutation effects. The analyses
below explain its behavior and generate hypotheses. In particular, its apparent
65% imprinting-direction accuracy is worse than a constant maternal-direction
baseline on these annotations.

## What was analyzed and verified

- Five completed folds in `runs/01`, conditions A/B/C for performance comparison.
- Actual configuration: first convolution width **64**, **loss weight 1.0**,
  1,000-base strain windows, one epoch. This run does not test weight 2.
- C checkpoints were reconstructed with their saved widths and used only on DMR
  groups held out from that checkpoint's training. All 54 covered annotated loci
  in 28 independent DMR fold groups were analyzed. Neighboring loci in a group
  are not independent replicates.
- Counts were streamed from the exact `processed.zip` member used by training.
  Strand merging, coverage, strain mapping and sequence QC were replayed. All
  five DMR record counts matched (4672, 5006, 860, 776, 1106); MSE discrepancies
  were below 1e-9 and DMR MAE matched within the replay tolerance (1e-5).
- Files: [replay checks](replay_checks.json), [checkpoint provenance](provenance.json),
  [analysis configuration](analysis_config.json), [full metrics](metrics_overview.json).
  The archive member CRC and checkpoint/source SHA-256 hashes are recorded.

## Performance interpretation

Values are equal-fold means, not independent-test confidence intervals.

| Metric | A: sequence only | B: parent embedding | C: G/P |
|---|---:|---:|---:|
| Held-out DMR MAE | 0.3132 | 0.2877 | 0.2802 |
| DMR methylation accuracy | 58.95% | 61.17% | 61.76% |
| DMR macro-F1 | 0.5586 | 0.5799 | 0.5887 |
| Published-direction accuracy | 24.25% | 65.78% | 64.71% |
| DMR P Spearman | undefined/near-zero numerical contrasts | 0.2343 | 0.1461 |
| Mixed detection AUROC | 0.4979 | 0.7793 | 0.7483 |
| Mixed detection average precision (AUPRC) | 0.0285 | 0.1458 | 0.1557 |
| Mixed detection F1 at fixed score 0.1 | 0.0000 | 0.1272 | 0.1149 |

C's AP is about 5.5 times the selected benchmark's 0.0285 positive prevalence.
That is evidence of ranking signal, not sufficient precision for reliable calls.
Its mean precision is 0.0628 at the current cutoff: 19 true-positive and 295
false-positive region calls summed across folds. These totals include the same
191 chr19 controls repeatedly and are descriptive, not independent observations.
Across folds, C's AUROC spans 0.594–0.894, AP 0.070–0.267, precision 0.029–0.089.
B remains a useful comparator and has higher mean AUROC and P Spearman.

A newly checked baseline changes the interpretation of direction accuracy:
**always predict higher maternal methylation** scores 75.42% averaged over folds,
versus C's 64.71%. Across the 54 loci, C gets 30/40 maternal annotations correct
but only 2/14 paternal annotations. This pooled breakdown is distinct from the
equal-fold mean. The parental-direction classifier has a substantial maternal
bias; its accuracy should not be compared to 50% chance without accounting for
that imbalance. The detection task (is the region imprinted?) remains separate
from the direction task (which parent is more methylated?).

For chr19 methylation, C's accuracy is 87.44%, macro-F1 0.7731 and false-positive
rate 47.00%; the many high-methylation observations still inflate raw accuracy.
The empirical negatives are selected from observed reciprocal patterns, not
independent mechanistic validation. These data cannot establish genome-wide
precision, and chromosome/composition differences may contribute to detection.

![Detection by fold](fold_detection.png)

## DMR-level and parent-origin predictions

[All locus predictions and same-sequence origin swaps](locus_results.json)
include both strain sequences, both parental labels, cross-specific observations,
counts and the checkpoint fold. The plots average across retained CpGs at each
locus, first within cross/parent and then across crosses for the contrasts.

| Known locus | Observed maternal−paternal | Predicted maternal−paternal | Interpretation |
|---|---:|---:|---|
| Impact | +0.813 | +0.384 | Correct sign; strong shrinkage |
| Kcnq1ot1 | +0.834 | +0.304 | Correct sign; strong shrinkage |
| Snurf/Snrpn | +0.760 | +0.139 | Most observed effect missed |
| Plagl1 | +0.658 | +0.042 | Almost no predicted contrast |
| Airn/Igf2r | +0.808 | +0.014 | Almost no predicted contrast |
| H19 ICR | −0.702 | +0.076 | Wrong parental direction |

![All held-out DMR loci](dmr_parental_contrasts.png)

The counterfactual fixes the strain sequence and changes only its parent label.
For example, the 129 sequence at Impact averages 0.380 lower predicted methylation
when switched from maternal to paternal origin. At H19 ICR it also predicts a
maternal→paternal decrease (0.078), contrary to the measured paternal-high locus.
A mathematical counterfactual is therefore not automatically biologically right.
Actual within-cross contrasts use different strain sequences and can differ
from these same-sequence swaps. Cross-specific observations need not involve
identical retained CpG sets; counts/QC are retained in the source data.

![Same-sequence parent-origin swaps](parent_counterfactuals.png)

## In-silico mutagenesis and CNN priorities

Six named known loci were selected before inspecting mutation effects: H19 ICR,
Kcnq1ot1, Airn/Igf2r, Snurf/Snrpn, Plagl1 and Impact. Within each locus, the median
retained CpG by coordinate was selected, with its 129 and CAST windows. This is
one target CpG per locus per strain, not exhaustive mutagenesis of each whole DMR.
All three alternative bases at 998 positions were tested: **35,928 substitutions**.
Changes destroying the central target CpG were excluded because that CpG's
methylation would no longer be defined. Mutations can create/destroy other CpGs.

Each map contains mutation-minus-reference changes in maternal methylation,
paternal methylation, and maternal-minus-paternal contrast. Red means an increase;
blue a decrease. Panels use their own symmetric color scale; compare colorbar
numbers rather than color saturation between panels or loci. Reference alleles
are zero; excluded target-CpG alternatives are NaN in the arrays.

| Locus | 129 map | CAST map |
|---|---|---|
| Impact | [PNG](Impact_129.png) | [PNG](Impact_CAST.png) |
| H19 ICR | [PNG](H19_ICR_129.png) | [PNG](H19_ICR_CAST.png) |
| Kcnq1ot1 | [PNG](Kcnq1ot1_129.png) | [PNG](Kcnq1ot1_CAST.png) |
| Snurf/Snrpn | [PNG](Snurf_Snrpn_129.png) | [PNG](Snurf_Snrpn_CAST.png) |
| Plagl1 | [PNG](Plagl1_129.png) | [PNG](Plagl1_CAST.png) |
| Airn/Igf2r | [PNG](Airn_Igf2r_129.png) | [PNG](Airn_Igf2r_CAST.png) |

Every PNG also has a PDF and a compressed NPZ of the original [4,1000] arrays,
including raw baseline/imprinting logit changes and the input sequence.
[Mutation summaries](mutagenesis_summary.json) provide genomic coordinates,
reference/alternate bases, sequence context, active max-pool winners and effect
sizes. Those coordinates refer to the edit, not necessarily the target CpG;
`selected_windows.json` identifies the target CpGs.

What the CNN prioritizes in these selected windows:

- About 36–44% of valid substitutions change the predicted parental contrast by
  less than 1e-6. The top 1% of positions contribute about 6–9% of total positional
  sensitivity, where position sensitivity is the largest absolute contrast
  change among its alternative alleles. Some short sequence features matter
  disproportionately, but sensitivity is not confined to a single motif.
- About 85–94% of positional sensitivity lies outside the central ±50 bases.
  Approximately 90% of the window is outside that interval, so this is **not**
  evidence for preferential distal regulation. It is consistent with global
  max pooling considering patterns throughout the window.
- Each second-layer activation sees only 11 bases. Global max pooling loses
  location and counts. The model can respond to a strong short pattern far
  from the target but cannot establish a long-range regulatory interaction.
  Max-pool locations in the summary exclude channels whose activations are all
  zero; otherwise an arbitrary argmax at the left edge would be misleading.
- Both G and P respond to mutations. At the selected H19 target, baseline-logit
  RMS changes are about twice imprinting-logit RMS changes; this suggests much
  of its response there concerns general methylation rather than parental
  specificity. It does not identify a transcription factor.

Examples are **model sensitivities, not validated variant effects**:

- At Impact, mm9 chr18:13131662 T→G in the 129 window changes the predicted
  parental contrast at the selected target by −0.240.
- At Kcnq1ot1, chr7:150481906 C→T changes it by +0.273 in 129 and +0.284 in CAST.
- At H19 ICR, chr7:149766681 G→C changes it by −0.171 in 129, but this model already
  gets the unmodified locus's parental direction wrong, so this should not be
  promoted as a trustworthy biological effect prediction.

The 129/CAST maps are often similar, but these are related sequences evaluated
by the same checkpoint, not independent model replications. There is only one
seed per fold. Large mutation sensitivities could reflect spurious learned
features or out-of-distribution sequence edits.

## Motif enrichment and biological interpretation

The screen takes one 129 window per independent non-chr19 DMR group, choosing
by genomic position rather than model score. It pairs each with one unique,
nonoverlapping chr19 empirical-negative window, requiring GC fraction within
0.05 and CpG count within 5 in equal 1 kb windows. Only **12 of 28** foreground
groups had an eligible matched control. Results therefore describe this small
matched subset, not every DMR or every CpG.

All 2,080 reverse-complement-collapsed six-base patterns were tested for presence
per window using one-sided Fisher tests, with Benjamini–Hochberg correction
across the entire screen. No motif passed q<0.05. Matching controls composition
partially, not tissue, chromosome or every dinucleotide/repeat feature. The
small number of pairs limits power. This exploratory screen is not a PWM-based
transcription-factor binding analysis or a de novo motif discovery validation.
See [all motif tests](motif_enrichment.json) and [matched windows](motif_matched_windows.json).

The literature-supported ZFP57 exact sequence TGCCGC (and its reverse complement
GCGGCA) occurs in 7/12 foreground windows and 4/12 controls: raw p=0.207,
screen-adjusted q=1.0. We **cannot claim significant enrichment**. Its sequence
occurs in five of the six selected mutation windows (not the selected H19
window). In Plagl1, mean positional contrast sensitivity within exact occurrences
is about twice that outside them; in Snurf/Snrpn it is about 1.5–1.6 times higher.
In Impact, Kcnq1ot1 and Airn/Igf2r it is similar or lower. These within-window
comparisons are descriptive and confounded by sequence composition, not tests
that the CNN learned ZFP57 function. An absent motif in one sampled H19 window
does not imply absence elsewhere in its DMR.

ZFP57 recognizes a methylated sequence and recruits KAP1-associated machinery;
raw sequence and parent labels do not encode pre-existing methylation or binding.
H19/Igf2 has an experimentally established methylation-sensitive CTCF mechanism,
but we did **not** run a CTCF PWM/binding analysis, and the CNN's wrong baseline
H19 direction argues against claiming it recovered that mechanism.
Primary sources: [ZFP57/KAP1](https://www.sciencedirect.com/science/article/pii/S1097276511007659),
[CTCF at H19/Igf2](https://www.nature.com/articles/35013100),
[CNN motif representation limits](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1007560).

## What to do next

1. Address the maternal-direction bias: report per-parent sensitivity and a
   constant-direction baseline, and test balancing maternal-high versus
   paternal-high DMR groups within the training imprinted stratum. Keep genomic
   groups intact. This is separate from weighting low-methylation alleles.
2. Actually compare loss weights 1 and 2 at the same convolution width, with
   group-held-out validation and a chosen recall floor. Runs/01 is not that
   comparison. Do not optimize the detection cutoff on these test folds.
3. Repeat held-out fits across seeds and require mutation/motif effects to be
   stable. Do not average predictions from models trained on the locus when
   claiming out-of-fold validation.
4. Expand independent DMRs and composition-matched negatives. A curated motif-PWM
   analysis, repeat controls, and binding/chromatin measurements can strengthen
   hypotheses. Sequence substitutions alone cannot identify the epigenetic
   establishment/maintenance mechanism or simulate germline imprint resetting.
5. Prioritize experimental edits at loci whose baseline direction/magnitude are
   predicted reasonably, with matched control edits and allele-specific
   methylation/binding/expression readouts. Use wrong-direction loci such as H19
   as model failure tests before using their predictions to design interventions.

Reproduce from the repository root using the existing environment (PyTorch,
NumPy, matplotlib and pyfaidx):

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m models.cnn.interpret \
  --runs runs/01 --archive genetic_data/processed/processed.zip \
  --out analyses/cnn_01 --threads 4
```

This scans the original archive and overwrites generated analysis artifacts at
the chosen output directory. It does not retrain models or alter checkpoints.
