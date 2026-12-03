# CNN fold review and interpretation

## Decision and evidence

Retire this context encoder and continue with the legacy CNN. This is a compute
and generalization decision for the tested setup, not evidence that long-range
sequence is biologically irrelevant or that all context architectures fail.

Source: `runs/cnn_context_cv_local_01`. Five legacy folds and three context folds
have final `metrics.json`. Context fold 3 stops during B; exclude it from the
paired comparison, including its completed A, to keep conditions comparable.
Context fold 4 is absent. Compare legacy/context on folds **0, 1, 2** only.
Configurations (except architecture metadata), sequence paths, counts and region
manifests match for each pair. Both use width 32, 1,000 bases, one epoch, batch
64 and seed 0. Recorded paths do not prove input file contents were unchanged.
`fold_review.json` records source SHA-256 hashes, configurations, all per-fold
metrics, equal-fold means and sample SDs. No new genomic training was performed.

| G/P condition C, paired folds 0–2 | Legacy | Context |
|---|---:|---:|
| Held-out DMR MSE (lower better) | 0.1135 | 0.1251 |
| DMR locus MAE (lower better) | 0.2701 | 0.2687 |
| DMR methylation accuracy | 66.47% | 66.49% |
| DMR balanced accuracy | 61.54% | 60.81% |
| DMR methylation false-positive rate | 43.69% | 48.14% |
| DMR direction accuracy | 60.41% | 62.61% |
| DMR P Spearman | 0.2402 | 0.0911 |
| Chr19 methylation accuracy | 87.09% | 86.39% |
| Chr19 balanced accuracy | 73.88% | 71.49% |
| Chr19 methylation false-positive rate | 47.75% | 52.89% |
| Training minutes per C fit (excludes data preparation/evaluation) | 1.21 | 3.79 |

Context C improves DMR MSE in folds 0 and 1, but deteriorates sharply in fold 2
(0.1294 legacy versus 0.1736 context). Its mean MAE advantage is only 0.0013
methylation fraction, about 0.13 percentage points. Its B model also has worse
mean DMR MAE (0.2738 versus 0.2602). These mixed small-sample results do not
justify the extra runtime. Three paired folds and one seed do not establish
statistical superiority; chr19 is repeated, not three independent test sets.
The retired context encoder used a kernel-7 stem, seven residual dilated
kernel-3 convolutions (dilations 1–64), a 261-base receptive field at each
position, and a central feature plus eight ordered spatial means projected to
64 features. It had more parameters than legacy despite matching width.

The context class and custom pooling path were removed. Training and the Delta
array now support legacy only. Historical metrics can still be summarized
explicitly. Raw results/checkpoints were preserved; historical context weights
require the earlier code to load. Legacy width defaults remain unchanged (64);
set `HIDDEN_SIZE=32` to reproduce the reviewed runs.

## What A, B and C do

These are independent experimental conditions, not successive training phases.
Each receives a fresh encoder, fresh heads, optimizer and scheduler. A does not
pretrain B, and B does not pretrain C. Nothing is frozen. A drop in G Spearman
when B starts is therefore not evidence that B damaged A's learned encoder.
Training-batch correlations also fluctuate with which regions are sampled.

| Condition | Question | Prediction |
|---|---|---|
| A: sequence only | What can strain-specific sequence explain without parental labels? | sigmoid(MLP(sequence embedding)) |
| B: parent embedding | Does adding maternal/paternal identity improve prediction? | sigmoid(MLP(concat(sequence embedding, 32-dimensional learned parent embedding))) |
| C: G/P | Can a shared baseline and signed parental offset describe the methylation? | maternal sigmoid(G+P), paternal sigmoid(G−P) |

A must predict the same methylation for the same strain sequence under both
parental labels. Different strains can still receive different predictions.
B can learn sequence/parent interactions in its nonlinear head. C explicitly
exposes the two components. A's implementation allocates an unused parent
embedding for compatibility, but never includes it in the prediction.

For C, G=b(S) is the midpoint of the two predicted logits and P=p(S) is half
their difference. Both are unconstrained signed numbers; neither is a
methylation fraction. Positive P means higher maternal prediction **for the
same sequence**. The two heads are trained jointly using per-allele MSE only.
There is no separate G/P target loss or imprinting classification loss.
G is an operational baseline, not a measured causal genetic effect.

## Legacy CNN in detail

The reviewed checkpoints use this shape progression (N is batch size):

| Stage | Operation | Shape |
|---|---|---|
| Window | 1,000-base strain-specific window centered on target cytosine | N × 1000 |
| Encoding | A/C/G/T/N one-hot; unknown bases use N channel | N × 5 × 1000 |
| First convolution | 32 filters, kernel 7, stride 1, padding 3, bias; ReLU | N × 32 × 1000 |
| Second convolution | 64 filters, kernel 5, stride 1, padding 2, bias; ReLU | N × 64 × 1000 |
| Pooling | Maximum over valid positions, independently for each feature | N × 64 |
| A head | Linear 64→256, GELU, linear 256→1, sigmoid | N |
| B head | Concatenate parent embedding, then 96→256→1 with GELU and sigmoid | N |
| C heads | Two separate 64→256→1 MLPs with GELU; combine logits then sigmoid | Two N predictions |

Each second-layer position depends on at most 11 neighboring input bases
(7+5−1). The embedding sees the whole 1,000-base window through global maxima,
but loses the positions and multiplicities of those activations. It can learn
short sequence patterns and their strongest occurrence, not reliable distant
motif spacing or exact position relative to the target. Padding affects edge
features. This is not a pretrained motif detector: filters start randomly.

At width 32, the convolutional encoder has 11,456 parameters. Each C head has
16,897 parameters, for 45,250 total. There are no dropout or normalization
layers. `HIDDEN_SIZE` changes only the first convolution's width; it does not
change the fixed 64-feature embedding or 256-unit head layers.

The loss is the mean squared difference between predicted and observed
methylation fractions over allele observations. AdamW uses maximum learning
rates 0.001 for encoder and heads, weight decay 0.01, and a OneCycle schedule
with a 5% increasing segment followed by decay. Coverage is filtered at five
reads; the remaining alleles receive equal loss weight regardless of coverage.

## Data, folds and batches

Watson/Crick counts are merged at each CpG before taking methylation fractions.
Both parents in both reciprocal crosses form a quartet. F1i uses maternal 129
and paternal CAST sequences; F1r reverses them. The reference currently uses
129S1 as a proxy for 129X1 and SNP-adjusted mm9 coordinates; that limits claims
about exact allelic sequence. Windows must retain the central CpG in both
strains and pass sequence QC.

Nearby annotated DMRs are grouped within the configured 1 Mb gap. Fold
assignment happens at the group level, with exclusion buffers around held-out
groups. Non-chr19 groups are tested once across the five folds; chr19 and its
DMRs are always held out. Folds contain different numbers of loci and CpGs.

`TRAIN_PCT=5` deterministically selects 5% of eligible non-DMR bins before
methylation-based category selection. It is not a random 5% training/95% test
partition. Training DMRs bypass this subsampling. Strain-associated candidates
have opposite parental differences in reciprocal crosses, each at least 0.2
in magnitude; background has differences at most 0.1. Ambiguous bins are
excluded. The candidate categories are observational labels, not mechanistic
proof of sequence causation or absence of imprinting.

A batch of 64 consists of 16 complete quartets. Roughly equal numbers come
from imprinted DMRs, strain-associated regions and background (6/5/5, with the
extra rotating). Regions are chosen uniformly within category, then quartets
within region, with replacement. One epoch is a fixed number of sampled
batches, not a guarantee that every training record is seen once. There are
only 22–23 imprinted training groups per fold, so many overlapping windows
repeat. Evaluation visits each retained record once without this oversampling.

## Conclusions from all five legacy folds

All entries below are equal-fold means, not pooled accuracy or independent
replicate estimates. Accuracy thresholds both observed/predicted methylation
at 0.5; it does not measure imprinting detection.

| Held-out metric | A: sequence | B: parent embedding | C: G/P |
|---|---:|---:|---:|
| DMR methylation accuracy | 59.39% | 62.48% | 61.71% |
| DMR balanced accuracy | 56.20% | 59.55% | 58.40% |
| DMR MSE | 0.1465 | 0.1402 | 0.1363 |
| DMR locus MAE | 0.3050 | 0.2785 | 0.2861 |
| DMR direction accuracy | 21.75% | 65.90% | 59.58% |
| DMR P Spearman | — | 0.1308 | 0.2557 |
| Chr19 methylation accuracy | 88.33% | 87.53% | 87.15% |
| Chr19 balanced accuracy | 74.66% | 74.13% | 73.93% |

Parental input helps DMR prediction on average, with metric-dependent tradeoffs.
B has the best locus MAE and direction/threshold accuracy; C has the best MSE
and P ranking. Keep both controls: these results do not establish C as the
best predictor. Chr19 accuracy slightly declines with parental input; these
models do not improve general methylation prediction everywhere.

High chr19 accuracy coexists with poor specificity. About 80.54% of its
observations are high-methylation, so a constant high call already reaches
80.54% accuracy. Legacy C falsely calls about 47.72% of observed low-methylation
alleles high. Those are methylation false positives, not false calls of
imprinting. Threshold changes trade sensitivity for specificity and must be
chosen on separate validation data. They do not fix continuous prediction error.

C's held-out DMR accuracy spans 52.71–71.81%. Its mean DMR MAE of 0.286 means
28.6 percentage points of error in locus/cross/parent means. Mean absolute
observed parental difference is 0.555 versus predicted 0.133 (equal-fold means
of each fold's CpG-pair statistic): parental contrasts are strongly compressed.
The last five logged C training batches have mean DMR MAEs 0.073–0.118 across
folds and direction accuracies 92–100%. These enriched, noisy batch statistics
are not directly matched to the test distribution, but the large gap is
consistent with poor transfer to unseen DMRs. It cannot identify a single cause.

G/P Spearman measures ranking, not calibration, explained variance or a causal
effect. P Spearman 0.256 is a modest positive association. A's same-sequence
parental contrast should be zero; tiny floating-point differences can produce
numerically nonzero implied P correlations, which should not be interpreted
as learned parental effects. Direction accuracy also needs a constant-parent
baseline because published maternal/paternal labels may be imbalanced; 50%
is not automatically the appropriate comparator.

Held-out imprinting AUROC/AP are null: the DMR split has labeled positives
but no labeled negatives, while unclassified chr19 bins are not assumed
negative. Late training AUROCs around 0.90–0.98 describe sampled training
regions only. We cannot yet claim genome-wide imprinting detection performance.

Next performance experiments should first add group-held-out validation and
labeled held-out negative regions, then tune sampling ratios, regularization,
training duration and thresholds on validation. Evaluate confidence intervals
by DMR group and variation over seeds. The current folds were used to choose
an architecture, so they are now development evidence; reserve new untouched
regions or an external dataset for a final performance claim. Methylation count
likelihoods or modest coverage weighting could be tested for noisy low-coverage
labels, with caps to avoid domination by deeply sequenced regions.

## From prediction to sequence features and mechanisms

1. **Interpret the out-of-fold C model at each held-out DMR.** Score G, signed P,
   maternal/paternal fractions and their difference separately. Start with
   in-silico single-base substitutions, which already work through the current
   integer-ID encoder. A 1 kb sequence requires up to 3,000 alternate sequences,
   efficiently batched. Aggregate neighboring target-CpG predictions at locus
   level as well as examining single targets.
2. **Extract reproducible motifs.** Cluster high-impact subsequences, compare
   against transcription-factor motifs and GC/CpG/dinucleotide-matched control
   windows, and check stability across independent seeds and strains. Raw first
   convolution weights alone do not explain downstream P. Integrated gradients
   is another attribution method, but would require exposing differentiable
   one-hot inputs rather than differentiating integer base IDs. Attribution
   clustering with TF-MoDISco is established in regulatory sequence modeling.
   See [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)
   and [BPNet/TF-MoDISco](https://pmc.ncbi.nlm.nih.gov/articles/PMC8812996/).
3. **Test biological hypotheses, not just motif matches.** ZFP57 recognizes a
   methylated TGCCGC motif and recruits KAP1-associated machinery; sequence
   presence alone does not encode the required methylation state. At H19/Igf2,
   methylation-sensitive CTCF binding is a locus-specific mechanistic candidate.
   Prioritize model-sensitive instances for allele-specific binding/chromatin
   measurements and targeted perturbation. These are literature-supported
   candidates, not mechanisms discovered in our results. See
   [ZFP57/KAP1 experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC3210328/),
   [H19/Igf2 CTCF experiments](https://pubmed.ncbi.nlm.nih.gov/10839546/), and
   [ICR sequence/chromatin perturbations](https://www.nature.com/articles/s41588-022-01210-z).
4. **Validate effects experimentally and on independent data.** Motif disruption
   and matched control edits, with allele-specific methylation, binding and
   expression readouts in the relevant tissue/developmental stage, can test
   hypotheses. Broader tissues, stages, strains and germline methylation/chromatin
   measurements would help separate establishment, maintenance and tissue
   specificity. Avoid using target methylation as an input when predicting it.

For a fixed sequence S and an edited sequence S', calculate:

```text
mutation effect under maternal origin = sigmoid(G(S')+P(S')) − sigmoid(G(S)+P(S))
mutation effect under paternal origin = sigmoid(G(S')−P(S')) − sigmoid(G(S)−P(S))
parent switch, maternal → paternal   = sigmoid(G(S)−P(S)) − sigmoid(G(S)+P(S))
sequence × parent interaction       = mutation effect maternal − mutation effect paternal
```

The logit-scale maternal→paternal change is −2P(S); its fraction-scale change
is not −2P because sigmoid is nonlinear. Compare the four combinations of
reference/edited sequence and maternal/paternal origin. Hold the sequence fixed
when changing origin: switching strain at the same time confounds the two.
Use the model that held that DMR group out; models trained on it are not
independent validators. Multiple seeds of that same split are preferable to
averaging all five models, since four may have trained on the target DMR.

These are model-conditional counterfactuals, not demonstrated intervention
effects. P was learned across reciprocal crosses and can include cross-specific
or maternal-environment confounding. Changing a parental label does not model
germline imprint resetting or the developmental consequences of a real origin
change. A mutation deleting the target CpG makes that target's CpG methylation
undefined, not zero. Such edits should be flagged and neighboring retained CpGs
assessed separately. Indels need coordinate-aware recentering and additional
validation; current training only used windows with a shared central CpG.
