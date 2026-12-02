# ImprintMethyl: results for the poster

Everything needed to build the poster: figures, the numbers to quote, captions, methods text and limitations.
All numbers come from the tables in [`tables/`](tables/), which [`scripts/collect_results.py`](scripts/collect_results.py)
builds from the run outputs (188 trained DNABERT-2 models plus 2 CPU baselines, all with 5 DMR folds).
Raw prediction files (about 4 GB) are not in git.

## In one paragraph

We fine-tuned DNABERT-2 to predict the methylation of each parental copy of a CpG in reciprocal 129 × CAST mouse
crosses (Xie et al., 2012). Given which parent a DNA copy came from, the model predicts the mother-minus-father
methylation difference at **imprinted regions it never saw in training (r = 0.38, p = 0.01)**. A sequence-only model,
and the same model trained with shuffled parent labels, score r ≈ 0. The signal is unchanged when both copies get
identical DNA (no SNPs), so the model is not reading strain differences: it recognises imprinted-region sequence and
uses the parent label. What it learned is the **maternal imprint**: it gets most regions where the mother's copy is
methylated right (29 of 40) and few where the father's copy is (5 of 14). Pretraining also improves overall
methylation prediction (r 0.75 vs 0.69 from scratch and 0.71 for a k-mer baseline). Training longer or on 4× more
data fits the training regions better but does not help on new regions.

## Key findings (numbers to quote)

Unless stated otherwise: model C, seed 0, mean over 5 folds. "diff r" = correlation between predicted and observed
mother-minus-father methylation. p = one-sided sign-flip permutation test pooling all 54 held-out regions.

1. **Parent-of-origin signal at unseen imprinted regions** (Figure 1)
   - Held-out diff r: **C 0.38 (p = 0.011)**, B 0.28 (p = 0.075), A 0.01, shuffled-label controls −0.02 and 0.02 (p = 0.86, 0.47).
   - C is significant for every seed: p = 0.011, 0.022, 0.017 (seeds 0, 1, 2). B is borderline: p = 0.075, 0.039, 0.12.
   - Averaging 3 seeds: C 0.38 (pooled p = 0.014), B 0.32 (up from 0.26 for single seeds; p = 0.066).
   - On the imprinted regions used for training: B and C get the direction right at 214–216 of 216 (diff r 0.93).
2. **No SNPs needed** (Figure 3): with identical mm9 DNA for both copies, C 0.37 (p = 0.009), B 0.26 (p = 0.058).
3. **It learned the maternal imprint** (Figure 2): right direction at 29 of 40 maternally methylated regions
   (within-group diff r 0.40) but 5 of 14 paternally methylated ones. At those, it predicts the mother's copy is
   more methylated (mean predicted +0.07 vs observed −0.43). Same pattern in every seed and every variant.
4. **Fold 1 fails for a known reason**: 82% of its CpG measurements lie in the paternally methylated Dlk1–Gtl2 cluster
   (Gtl2–Mirg, Dlk1–Gtl2 IG, Gtl2, Dlk1), which the model predicts with the wrong sign. Fold 1 is negative in every
   seed and every experiment; the other 4 folds are positive (C: 0.57, 0.26, 0.54, 0.64).
5. **Pretraining helps overall accuracy** (Figure 4), chr19 r: fine-tuned DNABERT-2 0.75 (A 0.749, B 0.746, C 0.748);
   frozen pretrained encoder 0.713; ridge on 4-mers + CpG/GC 0.710; same architecture from scratch 0.685; ridge on
   CpG/GC only 0.681. Versus the 4-mer ridge: +5% r and 8% lower MSE (0.041 vs 0.044). Versus training from scratch:
   +9% r and 14% lower MSE (0.041 vs 0.047). Predicting the training mean gives MSE 0.090.
6. **More training memorises** (Figure 5): 4× data and 2 epochs raise training-region diff r to 0.98 and chr19 r to
   0.760, but held-out C drops to 0.18 (B 0.24). Three epochs: C 0.28, B 0.34. Net: no gain on new regions.
7. **Window size** (Figure 6): chr19 r rises with window (200 bp 0.656, 500 bp 0.716, 1 kb 0.748, 2 kb 0.749). The
   parent signal is flat from 500 bp to 2 kb (C 0.36, 0.38, 0.36) and lower at 200 bp (0.22).
8. **Effect size**: r = 0.38 explains about 14% of the variance of the mother–father difference, and the predicted
   difference is about 30% the size of the observed one. A real signal, not yet an accurate predictor.

## Figures

PNG (300 dpi) and PDF (vector) of each are in [`figures/`](figures/). No titles are baked in.

| File | Suggested title | Caption |
|---|---|---|
| `fig1_heldout_parent_signal` | The parent label lets the model predict imprinting at unseen regions | Correlation between predicted and observed mother-minus-father methylation (diff r) at the imprinted regions held out from training (5 folds, 54 regions). Bars: mean over folds; dots: individual folds. p: one-sided sign-flip permutation test pooling all 54 regions (10,000 permutations, regions as units). A sees only DNA, so it cannot tell the two parental copies apart; B and C also get the parent label. Shuffling the parent labels during training removes the signal. |
| `fig2_every_heldout_region` | It learned the maternal imprint | Each dot is one held-out imprinted region (average over its CpGs and both reciprocal crosses). Shaded quadrants: predicted difference has the observed sign. Model C (average of 3 seeds) gets 29 of 40 regions where the mother's copy is methylated right, but only 5 of 14 where the father's copy is; there it predicts maternal methylation, most strongly in the Dlk1–Gtl2 cluster. |
| `fig3_identical_dna_control` | No SNPs needed | The same models trained and tested with identical mm9 reference DNA for both copies, so the two copies differ only in the parent label. The signal is unchanged (C 0.37 vs 0.38): the model does not rely on strain SNPs. |
| `fig4_overall_accuracy` | Pretraining improves methylation prediction | Pearson r between predicted and observed per-allele methylation on chromosome 19, held out from all training (39,358 allele records). Dot: mean over 5 folds; line: range over folds. |
| `fig5_more_training` | More training fits known regions, not new ones | diff r on imprinted regions seen in training (orange) and held out (blue) as training grows. chr19 r under each group. |
| `fig6_window_size` | Longer windows help accuracy, not the parent signal | Overall accuracy (chr19 r) and parent signal (held-out diff r) for 200 bp to 2 kb windows. Error bars: sd over 5 folds. |
| `fig7_seeds_by_fold` | Consistent across seeds; one fold fails | Held-out diff r per fold for 4 training seeds (gray) and the average prediction of seeds 0–2 (blue). Fold 1 is negative for every seed: 82% of its CpG measurements are in the paternally methylated Dlk1–Gtl2 cluster. |

## What we did (methods box)

- **Data**: allele-resolved bisulfite sequencing from reciprocal F1 crosses of 129S1/SvImJ and CAST/EiJ mice
  (Xie et al., Cell 2012), mm9, autosomes. One record = one CpG × cross × parental copy; label = methylated fraction
  (coverage ≥ 5).
- **Input**: 1 kb of that copy's own strain sequence (strain pseudo-genome on mm9 coordinates) centred on the CpG.
- **Splits**: chromosome 19 is held out entirely (overall accuracy). The 54 imprinted DMRs with data are split into
  5 folds (DMRs within 1 Mb stay together); each model trains without one fold's DMRs and is scored on them. Training
  uses 5% of genomic bins (about 150,000 allele records), sampled evenly from imprinted, strain-biased and background
  regions.
- **Models**: DNABERT-2 (117M parameters) encoder, mean-pooled, then
  A: one head, sequence only;
  B: plus a learned mother/father embedding;
  C: a shared baseline head b and an imprinting head p, with mother = sigmoid(b + p), father = sigmoid(b − p).
- **Training**: MSE loss, AdamW (encoder lr 3e-5, heads 1e-3, weight decay 0.01), one-cycle schedule, batch 64,
  1 epoch, about 14 min per model on one A100/A40 (NCSA Delta, bf16). Controls and replicates also ran on CMU ECE T4
  GPUs (fp16).
- **Evaluation**: chr19 Pearson r; held-out diff r; direction per region vs the published methylated parent;
  permutation p (signs of each region's predictions flipped at random, 10,000 times).
- **Controls**: shuffled parent labels; identical DNA for both copies; frozen encoder; random initialisation; ridge
  regression on CpG/GC and 4-mer features; 4 seeds; 3-seed ensemble.

## Limitations (put these on the poster)

- Moderate effect: r = 0.38 (about 14% of variance); predicted differences are about 30% of the observed size.
- Maternal only: paternally methylated regions are a minority (14 of 54) and are mispredicted.
- Only 54 held-out regions; fold-to-fold sd is 0.2–0.3, so compare means, not single folds.
- Reruns vary: 23 settings run on both Delta and ECE differ by median 0.04 in held-out diff r (C at most 0.17;
  B with 3 epochs up to 0.56).
- A's direction counts are not meaningful: without the parent label, its predictions for the two reciprocal crosses
  cancel by construction. The 2 kb window's A collapsed to a constant on fold 1 (chr19 r 0), which lowers its mean.
- One dataset, one pair of strains.

## Poster text you can paste

**Title options**
- A DNA language model learns the maternal imprint
- Predicting parent-of-origin DNA methylation with DNABERT-2

**Takeaways**
1. Given the parent label, DNABERT-2 predicts mother-vs-father methylation at imprinted regions it never saw
   (r = 0.38, p = 0.01); sequence-only and shuffled-label models score r ≈ 0.
2. It does not need SNPs: identical DNA for both copies gives the same result (r = 0.37).
3. It learned the maternal imprint: 29 of 40 maternally methylated regions right, 5 of 14 paternally methylated.
4. Pretraining improves overall methylation prediction (r 0.75 vs 0.69 from scratch, 0.71 for a k-mer model);
   more training data improves fit on known regions but not on new ones.

## Files

| Path | Contents |
|---|---|
| `figures/` | 7 figures, PNG (300 dpi) and PDF |
| `tables/tables.md` | all tables in readable form |
| `tables/experiment_summary.csv` | one row per experiment × seed × model: fold means, sd, per-fold values, direction counts |
| `tables/significance.csv` | pooled held-out diff r, permutation p, region-level r, direction |
| `tables/parent_breakdown.csv` | the same split into maternally vs paternally methylated regions |
| `tables/heldout_dmr_regions.csv` | one row per held-out region: observed and predicted mother − father difference |
| `tables/seeds.csv` | held-out diff r per fold for each seed and the ensemble |
| `tables/replicates.csv` | identical settings run on Delta and ECE |
| `tables/all_runs.csv` | every run × model with every metric (`primary` = 1 marks the copy used in summaries) |
| `scripts/` | `collect_results.py` (raw runs → tables), `make_figures.py` (tables → figures) |
| `code/` | the code version the runs used: a patch against commit `789e08f`, plus `baselines.py` |

## Reproducing

```
python scripts/collect_results.py <results_dir> tables      # <results_dir>/delta/<run>/..., <results_dir>/ece/**/<run>/...
python scripts/make_figures.py tables figures
```

The runs used `models/dnabert2/finetune.py` at commit `789e08f` plus [`code/runs_patch_789e08f.diff`](code/runs_patch_789e08f.diff)
(adds `AMP`, `CONDS`, `SEED`, `SHUFFLE_PARENT`, `PRETRAINED`, `FREEZE`, `MICRO`, `EVAL_BATCH` and prediction files).
`main` has since been refactored (`models/common`, `backend.py`), so these settings refer to that older version.
Every run sets `DMR_FOLD=0..4`.

| Experiment | Settings |
|---|---|
| Main | defaults: `WIN=1000 TRAIN_PCT=5 EPOCHS=1 BATCH=64 SEED=0` |
| Seeds | `SEED=1`, `2`, `3` |
| Shuffled parent labels | `SHUFFLE_PARENT=1 CONDS=B,C` (labels permuted within each training batch) |
| Identical DNA | `FASTA_129` and `FASTA_CAST` both set to the mm9 reference |
| Frozen encoder / from scratch | `FREEZE=1 CONDS=A` / `PRETRAINED=0 CONDS=A` |
| Window size | `WIN=200`, `500`, `2000` (2 kb on 16 GB GPUs: `MICRO=4 EVAL_BATCH=32`) |
| 3 epochs | `EPOCHS=3 CONDS=B,C` |
| 4× data | `TRAIN_PCT=20 EPOCHS=2 MAXTRAIN=2000000` |
| Ridge baselines | `code/baselines.py` (CPU, same splits) |
