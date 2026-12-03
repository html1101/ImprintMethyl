# DNABERT-2 pipeline

Fine-tunes [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2) (`zhihan1996/DNABERT-2-117M`) to predict per-allele CpG methylation from DNA sequence. It compares three conditions:

- **A: sequence only.** Input is a 1 kb strain-specific window centred on the CpG.
- **B: sequence + parent of origin.** Same input plus a learned maternal/paternal embedding.
- **C: baseline + imprinting.** Same sequence embedding feeds independent baseline and signed imprinting heads, combined into maternal and paternal predictions.

The gain of B over A is the predictive information carried by parent of origin beyond sequence. With pooled samples and one cross per direction, this is a predictive result, not a causal parental effect.

## Files

| File | What it does |
|---|---|
| `setup.sh` | Clones the `progen` conda env into `dnabert2`, installs `transformers==4.29.2`, `einops` and friends, and downloads the model weights into `$IMPRINT_BASE/hf_cache`. |
| `pilot.py`, `pilot.slurm` | Throughput test on random 1 kb sequences (no real data). |
| `setup_delta.sh`, `finetune_delta.slurm` | Delta module-based private Conda setup and A/B/C job. |
| `backend.py` | DNABERT-specific BPE tokenization and pretrained encoder loading, with comments on masks and the attention fallback. |
| `../common/` | Shared data preparation, G/P heads, DMR batches, training loop, and evaluation for DNABERT and CNN. |
| `finetune.py`, `finetune.slurm` | Builds the dataset from the processed methylation table, trains A, B, and C, and writes `metrics.json`. |

All paths default to `/ocean/projects/cis260266p/rpandit1/imprintmethyl` and can be changed with `IMPRINT_BASE`. That folder is expected to contain:

- `processed/processed.zip`: Sarah's processed table. The script reads `methylation_cpg_counts_mm9.tsv.gz` from inside the zip. The uncompressed `.tsv` in the zip has only the crick strand.
- `ref/mm9_129S1_SvImJ.fa` and `ref/mm9_CAST_EiJ.fa`: SNP-only strain genomes in mm9 coordinates. FASTA indices are created by pyfaidx if missing; the reference directory must then be writable.
- `ref/xie2012_imprinted_dmrs_mm9.csv`: a copy of `resources/xie2012_imprinted_dmrs_mm9.csv`.
- `models/`: deploy this directory with `dnabert2/`, `cnn/`, and `common/` intact, or point `IMPRINT_CODE_DIR` to the `models/dnabert2` directory of a separate checkout.

`resources/download_refs.sh` downloads the UCSC mm9 and mm10 references, an
mm10-to-mm9 chain, and strain SNP VCFs. It lifts the SNPs from mm10 to mm9 and
builds `ref/mm9_CAST_EiJ.fa` and `ref/mm9_129S1_SvImJ.fa` against the mm9
reference, retaining PASS variants. The latter is a proxy for the experiment's
129X1/SvJ strain. The resulting FASTAs use mm9 coordinates and chromosome names,
so they align to the methylation table. `finetune.py` selects the appropriate strain window for each cross and parent.
Override the paths with `FASTA_129` and `FASTA_CAST`. Use SNP-only consensus
references: indels would invalidate direct mm9-coordinate indexing.

## Run on Bridges-2

```bash
bash setup.sh            # once
sbatch pilot.slurm       # optional speed check
sbatch finetune.slurm    # A/B/C fine-tune; output in $IMPRINT_BASE/runs/run_<jobid>/metrics.json
```

Knobs, set as environment variables: `WIN` (window length, default 1000), `TRAIN_PCT` (percent of non-DMR training bins sampled, default 5), `MAXTRAIN` (default 400000), `MAXTEST` (default 40000), `MINCOV` (minimum reads per allele, default 5), `EPOCHS` (default 1), `BATCH` (default 64).

## Run on NCSA Delta

`finetune_delta.slurm` runs A/B/C sequentially on one NVIDIA A100 in
`gpuA100x4`, requesting 8 CPU cores, 64 GB host memory, and four hours. This is
for **Delta**, not DeltaAI. Four hours is an initial budget, not a measured Delta
runtime. Existing training environment variables still apply.

Load `pytorch-conda/2.8` to obtain Conda. `setup_delta.sh` creates a **private**
Conda environment under `$IMPRINT_BASE/conda/dnabert2`, with Python 3.11,
PyTorch 2.8.0/CUDA 12.6, `transformers==4.29.2`, and `pyfaidx`. It does not modify
the shared module environment. A separate Python version keeps the legacy
DNABERT-2 tokenizer dependencies independent of the module's Python version.
This setup has not yet been exercised on Delta.

From the repository root on Delta:

```bash
module load pytorch-conda/2.8
export IMPRINT_BASE=/absolute/path/to/imprintmethyl
bash models/dnabert2/setup_delta.sh  # once; downloads packages and model weights
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$IMPRINT_BASE/conda/dnabert2"
accounts  # use your GPU allocation's Project value below
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/dnabert2/finetune_delta.slurm
```

Export `IMPRINT_CONDA_ENV` before setup and submission to choose another private
environment path, and activate that path instead. The job inherits the submitted
environment without running `conda activate` again, and invokes the private
Python directly. `PYTHON_BIN` can override that executable. `HF_HOME` defaults
to `$IMPRINT_BASE/hf_cache`; the batch job uses cached model files offline.
The previous `IMPRINT_VENV` setting is no longer used. The Bridges-2 `setup.sh`
is separate and unchanged apart from adding the `pyfaidx` dependency.

Stage the same `processed/processed.zip` and strain FASTAs and DMR CSV described above
under `IMPRINT_BASE`. Code defaults to `$SLURM_SUBMIT_DIR/models/dnabert2`; set
`IMPRINT_CODE_DIR` before submission if the scripts live elsewhere. Deploy the complete `models/` tree, including the sibling `common/` directory. The job checks these inputs and CUDA/bf16 availability,
and uses the cached model offline.

Logs are `imprint-abc-<jobid>.out` and `.err` in the submission directory.
Metrics default to `$IMPRINT_BASE/runs/delta_<jobid>/metrics.json`; export `OUT`
to override. To change the initial budget or training sample:

```bash
MAXTRAIN=150000 MAXTEST=20000 sbatch --account=YOUR_DELTA_GPU_ACCOUNT --time=02:00:00 models/dnabert2/finetune_delta.slurm
```

The training script does not save resumable checkpoints, so use the regular
partition and allow enough time for all three conditions.

Delta references: [job submission and partitions](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html)
and [Python modules and virtual environments](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/software.html).
The CUDA wheel command follows the [PyTorch version archive](https://pytorch.org/get-started/previous-versions/).

## Implementation guide

`finetune.py` is an import-safe entrypoint into `models/common/training.py`.
`backend.py` contains the DNABERT-specific adapter: it loads fresh pretrained
weights per condition, caches BPE token IDs, passes masks into attention, and
selects the standard attention fallback for this model's remote code. Comments
in the common library explain strand merging, train/evaluation boundaries,
reciprocal strain mapping, quartet sampling, masking, and signed logit heads.

The [CNN pipeline](../cnn/README.md) calls the same runner. With the same input
files and environment settings, both encoders use identical regions and batches.
Their input representation and encoder learning rates differ. `DEVICE=cpu`
allows local tests; otherwise CUDA is selected if available. CUDA bf16 is used
when supported, with float32 as the fallback. DNABERT still writes `metrics.json`
and `regions.json`; the CNN additionally saves final-weight checkpoints.

## Region-balanced data and batches

The pipeline keeps autosomes, merges Watson/Crick counts at 1-based mm9 CpGs
(`crick_pos - 1`), and requires `MINCOV` reads per parent. Each training unit is
a **quartet**: maternal and paternal methylation for the same CpG in both F1i
and F1r. Every batch allocates approximately one third of its quartets to each
of three categories (remainder rotates across batches):

| Category | Selection |
|---|---|
| Imprinted | CpGs in the supplied Xie DMR annotations, excluding held-out DMR groups. |
| Strain-associated candidates | Non-DMR bins with opposite maternal-minus-paternal mean differences in F1i/F1r, each with magnitude at least `ASM_DELTA` (0.2). |
| Background | Non-DMR bins with mean absolute per-CpG parental differences at most `BACKGROUND_DELTA` (0.1) in both crosses. |

Candidate/background bins are `REGION_SIZE=1000` bp and require
`REGION_MIN_CPGS=3` matched, covered CpGs in both crosses. Differences are
unweighted means over those same CpGs. Ambiguous bins are excluded. These are
exploratory strain-associated and low-difference categories, not demonstrated
sequence causality or proof of absence of imprinting.

Within each category the sampler chooses a region uniformly, then a CpG quartet
uniformly, with replacement. This prevents long DMRs from dominating and
oversamples scarce categories deliberately. `BATCH` counts allele examples,
must be divisible by four, and must be at least 12. `MAXTRAIN` caps the unique
training pool in complete quartets, with equal category budgets and a
round-robin region selection. An epoch draws `ceil(pool_size/BATCH)` full batches;
it is a sampling budget, not a pass over every unique example. All A/B/C models
receive the same seeded sampling stream. Empty categories raise a diagnostic
error rather than silently training on fewer strata; increase `TRAIN_PCT` or
inspect coverage and thresholds.

### Held-out evaluation

- All chr19 records stay out of training. Its annotated DMRs go to `dmr`; other
  chr19 CpGs go to `test_chr19`. `MAXTEST` preserves maternal/paternal pairs.
- Nearby DMR annotations within `DMR_GROUP_GAP=1000000` bp are grouped transitively.
  Groups are deterministically assigned to `DMR_FOLDS=5` folds;
  `DMR_FOLD=0` is held out by default. Other folds supply training DMRs.
- Non-DMR bins overlapping a DMR or its `WIN`-base buffer are excluded. Training
  CpGs also cannot enter held-out groups or their buffers. Both crosses and all
  parental alleles share the same split.
- `TRAIN_PCT` now samples whole non-DMR bins by a stable hash, before inspecting
  methylation targets. Category discovery uses only training chromosomes outside
  held-out DMR groups. Known training DMRs bypass this bin subsampling.

Run other folds with, for example, `DMR_FOLD=1 sbatch ...`. This is a grouped
holdout experiment; the script does not automatically launch all folds.
`regions.json` records DMR folds, candidate-bin differences, retained training
regions, pool counts, and sequence-filter QC. `metrics.json` records the settings,
per-allele errors, paired difference metrics, published DMR direction agreement,
and region-by-cross mean predictions plus equally weighted region-difference MSE.
Evaluation is not oversampled. Historical results below used a different split
and should not be compared directly to these runs.

### Strain-specific inputs

F1i uses maternal=129 and paternal=CAST; F1r reverses that mapping. Window
selection uses the strain FASTA without adding cross/strain identity as a model
feature. Both strain windows must have a central `CG`, valid bounds, and fewer
than 10% `N` bases; otherwise the whole CpG is dropped from all records.
Consequently A can now predict allelic differences from sequence, and the same
strain sequence can be evaluated under either parent of origin in B/C.
The 129S1 reference remains a proxy for the experiment's 129X1 strain.

## Baseline/imprinting condition C

`models/common/imprinting.py` exposes `BaselineImprintingModel(encoder)`;
`models/dnabert2/imprinting.py` re-exports it for compatibility. It reads the encoder's
configured hidden size and mean-pools token states using the attention mask.
Two independent MLPs (`hidden_size → 256 → GELU → 1`) produce baseline `b(S)`
and signed imprinting `p(S)` logits:

```text
maternal = sigmoid(b(S) + p(S))
paternal = sigmoid(b(S) - p(S))
```

Positive `p(S)` predicts higher maternal methylation; negative values predict
higher paternal methylation. `p(S)` is half the maternal-minus-paternal logit
difference, not a methylation fraction. Setting it to zero gives identical
parental predictions. The baseline is the midpoint in logit space, not the
arithmetic mean of the two methylation probabilities.

`model.predict_both(input_ids, attention_mask)` returns a dictionary with
batch-shaped `baseline`, `imprinting`, `maternal`, and `paternal` tensors.
`model(input_ids, attention_mask, parent)` selects the corresponding probability
for each example (`0 = maternal`, `1 = paternal`). The encoder is injected, so
unit tests can run without Transformers or downloaded weights.

Condition C uses the same per-allele MSE, data, splits, optimizer settings, and
step budget as A/B. It has no parent embedding or auxiliary loss. Results appear
under `C_baseline_imprinting` in `metrics.json`, with architecture and sign
metadata under `config.C_baseline_imprinting`. All conditions use the shared
`models/common/evaluation.py` metrics implementation.

The existing Slurm entrypoint now runs all three conditions. Allow approximately
50% more training time than the previous two-condition run; adjust the Slurm time
limit for your dataset and GPU. Deploy the repository `models/` directory with its structure intact when
copying code to the cluster; flat copies of individual scripts are no longer sufficient.

Training now includes annotated DMRs outside the held-out fold, with balanced
region sampling and strain-specific windows. This provides an imprinting signal
without treating CpGs from evaluation DMR groups as training examples. The
historical A/B results below do not include this training design or condition C.

Offline CPU validation from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Pilot throughput

Measured on Bridges-2 with bf16, batch 32 and 1 kb windows (222 tokens, about 4.5 bases per token):

| GPU | Step time | Examples/s | Peak memory |
|---|---|---|---|
| H100 80 GB | 50 ms | about 640 | 7.1 GB |
| L40S 48 GB | 116 ms | about 277 | 7.0 GB |

DNABERT-2's Triton flash-attention kernel fails to compile on this stack (torch 2.7, CUDA 12.8). The scripts set `sys.modules["triton"] = None` so the model falls back to standard PyTorch attention. At about 640 examples/s this sustains roughly 1e14 FLOP/s on an H100, about 10% of peak.

## Results

First-pass fine-tune (job 50307501, one L40S, about 32 min of training per condition): 5% CpG sample, 1 epoch, 400k train examples, 40k chr19 test examples, 12,470 DMR examples from 55 loci.

| | chr19 MSE | chr19 r | DMR MSE | DMR r | DMR direction matches published |
|---|---|---|---|---|---|
| Baseline (train mean) | 0.089 | | 0.147 | | |
| A: sequence only | 0.035 | 0.78 | 0.138 | 0.38 | 0 / 55 (diff is 0 by construction) |
| B: + parent of origin | 0.035 | 0.78 | 0.138 | 0.37 | 25 / 55 |

Sequence alone predicts per-allele methylation well on the held-out chromosome. B is no better than A: its predicted maternal-minus-paternal difference is about 0.0015, against 0.44 observed at the DMRs, and 25/55 is chance. The DMRs are held out of training and the rest of the genome has almost no parent effect, so B never sees a parent signal to learn. The current pipeline addresses that training design with strain-specific windows and DMR-group folds; new results have not yet been collected.

## Known limitations

- Strain-associated region labels are heuristic; biological replication and variant-level validation are still needed. The 129 reference is a strain proxy.
- The samples are pooled frontal cortex, one cross per direction, so there are no biological replicates.
- Bisulfite sequencing does not separate 5mC from 5hmC.
- Only one held-out test chromosome is used for now.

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

## Negative controls and class-imbalance metrics

The shared runner also supports held-out empirical chr19 negative controls in
`imprinting_detection`, methylation/imprinting F1, macro-F1, precision, recall,
MCC and false-positive rate. `LOW_METHYLATION_WEIGHT=2` enables a normalized
weighted MSE that emphasizes observed methylation below 0.5; the default 1
preserves unweighted MSE. Evaluation remains unweighted. See the
[shared definitions, selection rules and experimental limitations](../common/README.md#held-out-negative-controls-and-imbalance-experiments).

## Inner validation and performance controls

New runs enable group-held-out inner validation and direction-balanced
imprinted sampling. The same shared implementation as the CNN supports best
checkpoint restoration/early stopping, configurable head width/dropout and
weight decay, same-strain reciprocal contrast loss, validation-only threshold
selection, and methylation error strata. See the complete
[selection protocol and defaults](../common/README.md#validation-and-performance-experiments).
For example, `HEAD_WIDTH=64 HEAD_DROPOUT=.2 CONTRAST_WEIGHT=.25` enables a
smaller regularized head and contrast penalty; test these changes separately
before combining them. `VALIDATION=0 BALANCE_DIRECTION=0` restores the previous
training protocol. Neither setting changes which outer DMR fold is tested.

These are shared training changes, not the CNN-specific pooling experiment.
DNABERT continues to use attention-mask-weighted mean token embeddings. Its
existing Slurm entrypoint still runs A/B/C, now with validation inference and
CPU snapshots of the selected model, increasing runtime and host memory use.
No new full DNABERT training results are claimed.
