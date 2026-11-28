# DNABERT-2 pipeline

Fine-tunes [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2) (`zhihan1996/DNABERT-2-117M`) to predict per-allele CpG methylation from DNA sequence. It compares three conditions:

- **A: sequence only.** Input is a 1 kb window centred on the CpG.
- **B: sequence + parent of origin.** Same input plus a learned maternal/paternal embedding.
- **C: baseline + imprinting.** Same sequence embedding feeds independent baseline and signed imprinting heads, combined into maternal and paternal predictions.

The gain of B over A is the predictive information carried by parent of origin beyond sequence. With pooled samples and one cross per direction, this is a predictive result, not a causal parental effect.

## Files

| File | What it does |
|---|---|
| `setup.sh` | Clones the `progen` conda env into `dnabert2`, installs `transformers==4.29.2`, `einops` and friends, and downloads the model weights into `$IMPRINT_BASE/hf_cache`. |
| `pilot.py`, `pilot.slurm` | Throughput test on random 1 kb sequences (no real data). |
| `finetune.py`, `finetune.slurm` | Builds the dataset from the processed methylation table, trains A, B, and C, and writes `metrics.json`. |

All paths default to `/ocean/projects/cis260266p/rpandit1/imprintmethyl` and can be changed with `IMPRINT_BASE`. That folder is expected to contain:

- `processed/processed.zip`: Sarah's processed table. The script reads `methylation_cpg_counts_mm9.tsv.gz` from inside the zip. The uncompressed `.tsv` in the zip has only the crick strand.
- `ref/chromFa.tar.gz`: the UCSC mm9 genome.
- `ref/xie2012_imprinted_dmrs_mm9.csv`: a copy of `resources/xie2012_imprinted_dmrs_mm9.csv`.
- `dnabert2/`: these scripts.

`resources/download_refs.sh` downloads the UCSC mm9 and mm10 references, an
mm10-to-mm9 chain, and strain SNP VCFs. It lifts the SNPs from mm10 to mm9 and
builds `ref/mm9_CAST_EiJ.fa` and `ref/mm9_129S1_SvImJ.fa` against the mm9
reference, retaining PASS variants. The latter is a proxy for the experiment's
129X1/SvJ strain. The resulting FASTAs use mm9 coordinates and chromosome names,
so they align to the methylation table. `finetune.py` still uses the generic
mm9 reference for both alleles; changing it to select strain-specific sequence
is a separate step.

## Run on Bridges-2

```bash
bash setup.sh            # once
sbatch pilot.slurm       # optional speed check
sbatch finetune.slurm    # A/B/C fine-tune; output in $IMPRINT_BASE/runs/run_<jobid>/metrics.json
```

Knobs, set as environment variables: `WIN` (window length, default 1000), `TRAIN_PCT` (percent of non-test CpGs sampled, default 5), `MAXTRAIN` (default 400000), `MAXTEST` (default 40000), `MINCOV` (minimum reads per allele, default 5), `EPOCHS` (default 1), `BATCH` (default 64).

## Run on NCSA Delta

`finetune_delta.slurm` runs A/B/C sequentially on one NVIDIA A100 in
`gpuA100x4`, requesting 8 CPU cores, 64 GB host memory, and four hours. This is
for **Delta**, not DeltaAI. Four hours is an initial budget, not a measured Delta
runtime. Existing training environment variables still apply.

Use an existing CUDA-enabled `dnabert2` Conda environment with
`transformers==4.29.2`, `einops`, `sentencepiece`, `huggingface_hub`, and
`accelerate`. The Bridges-2 `setup.sh` assumes a `progen` environment and is not
a Delta installer. Activate your prepared environment **before** calling `sbatch`;
the job inherits it and does not load modules or activate Conda again.

From the repository root on Delta, replace the example data path and account:

```bash
conda activate dnabert2
export IMPRINT_BASE=/absolute/path/to/imprintmethyl
export HF_HOME="$IMPRINT_BASE/hf_cache"
# One-time download before the offline job (or transfer an existing complete cache).
python -c 'from huggingface_hub import snapshot_download; snapshot_download("zhihan1996/DNABERT-2-117M")'
accounts  # use your GPU allocation's Project value below
sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/dnabert2/finetune_delta.slurm
```

Stage the same `processed/processed.zip` and two `ref/` inputs described above
under `IMPRINT_BASE`. Code defaults to `$SLURM_SUBMIT_DIR/models/dnabert2`; set
`IMPRINT_CODE_DIR` before submission if the scripts live elsewhere. Keep all three
Python modules together. The job checks these inputs and CUDA/bf16 availability,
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
and [custom Conda environments](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/software.html).

## Data handling in `finetune.py`

- Uses autosomes only (chr1 to chr19), so chrX, chrY, chrM and the lambda spike-in are excluded.
- Merges strands per CpG. Coordinates are 1-based mm9: watson positions are the C of the CpG and crick positions are the G, so `crick_pos - 1` is the same CpG.
- Keeps CpG x cross pairs with at least `MINCOV` reads on both the maternal and the paternal allele. Each pair gives two examples (maternal, paternal).
- Splits:
  - **test:** all of chr19.
  - **dmr:** CpGs inside the 55 imprinted DMRs of Xie et al. 2012 (Table S2). These are held out of training.
  - **train:** a deterministic `TRAIN_PCT` sample of the remaining autosomes.
- Uses the mm9 reference sequence for both alleles. The strain-specific (129 / CAST) FASTAs described above are not wired into `finetune.py` yet.

## Metrics

- MSE and Pearson r on chr19 and on the DMR set, against a predict-the-training-mean baseline.
- Correlation between predicted and observed maternal-minus-paternal differences. A predicts identical values for both alleles, so its difference is 0 by construction.
- At the DMR level: how many DMRs show the published methylated parent in the data, and how many in each condition's predictions.

## Baseline/imprinting condition C

`imprinting.py` exposes `BaselineImprintingModel(encoder)`. It reads the encoder's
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
`evaluation.py` metrics implementation.

The existing Slurm entrypoint now runs all three conditions. Allow approximately
50% more training time than the previous two-condition run; adjust the Slurm time
limit for your dataset and GPU. Copy `imprinting.py` and `evaluation.py` alongside
`finetune.py` when deploying the scripts to the cluster.

Known DMRs remain entirely held out, and both alleles still use shared mm9
windows. Thus the new head still sees little imprinting signal during training;
this architecture alone does not resolve that limitation or establish causality.
The historical A/B results below do not include a condition C training run.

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

Sequence alone predicts per-allele methylation well on the held-out chromosome. B is no better than A: its predicted maternal-minus-paternal difference is about 0.0015, against 0.44 observed at the DMRs, and 25/55 is chance. The DMRs are held out of training and the rest of the genome has almost no parent effect, so B never sees a parent signal to learn. Next run: strain-specific windows, and hold out DMRs by fold so some imprinted loci are in training.

## Known limitations

- Both alleles use the mm9 reference sequence, so sequence-dependent allelic effects are invisible to the model.
- The samples are pooled frontal cortex, one cross per direction, so there are no biological replicates.
- Bisulfite sequencing does not separate 5mC from 5hmC.
- Only one held-out test chromosome is used for now.
