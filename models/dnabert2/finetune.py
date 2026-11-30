# DNABERT-2 fine-tune: sequence-only (A), parent embedding (B), baseline/imprinting (C).
# Input: strain-specific 1 kb mm9-coordinate windows; region-balanced reciprocal-cross batches.
import os, sys, io, csv, gzip, json, math, random, time, zipfile
sys.modules["triton"] = None  # DNABERT-2's Triton attention does not compile here; use plain attention
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from imprinting import ARCHITECTURE, CONDITION, BaselineImprintingModel
from evaluation import evaluate
from regions import (RegionLayout, RegionBatchSampler, keep_site, build_records,
                     cap_training, cap_evaluation, extract_strain_windows, strain_for)

BASE = os.environ.get("IMPRINT_BASE", "/ocean/projects/cis260266p/rpandit1/imprintmethyl")
OUT = os.environ.get("OUT", BASE + "/runs/run_" + os.environ.get("SLURM_JOB_ID", "local"))
os.makedirs(OUT, exist_ok=True)
WIN = int(os.environ.get("WIN", "1000"))
TRAIN_PCT = int(os.environ.get("TRAIN_PCT", "5"))
MAXTRAIN = int(os.environ.get("MAXTRAIN", "400000"))
MAXTEST = int(os.environ.get("MAXTEST", "40000"))
MINCOV = int(os.environ.get("MINCOV", "5"))
EPOCHS = float(os.environ.get("EPOCHS", "1"))
BATCH = int(os.environ.get("BATCH", "64"))
TEST_CHROM = "chr19"
AUTOS = {"chr%d" % i for i in range(1, 20)}
random.seed(0); torch.manual_seed(0)

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---- DMR-group holdout and region selection (before reading targets) ----
REGION_SIZE = int(os.environ.get("REGION_SIZE", "1000"))
DMR_FOLDS = int(os.environ.get("DMR_FOLDS", "5"))
DMR_FOLD = int(os.environ.get("DMR_FOLD", "0"))
DMR_GROUP_GAP = int(os.environ.get("DMR_GROUP_GAP", "1000000"))
REGION_MIN_CPGS = int(os.environ.get("REGION_MIN_CPGS", "3"))
ASM_DELTA = float(os.environ.get("ASM_DELTA", "0.2"))
BACKGROUND_DELTA = float(os.environ.get("BACKGROUND_DELTA", "0.1"))
if not 0 < TRAIN_PCT <= 100 or REGION_SIZE < 1 or EPOCHS <= 0:
    raise ValueError("Require 0<TRAIN_PCT<=100, REGION_SIZE>=1, EPOCHS>0")
if BATCH < 12 or BATCH % 4:
    raise ValueError("BATCH must be >=12 and divisible by four")
with open(BASE + "/ref/xie2012_imprinted_dmrs_mm9.csv") as f:
    layout = RegionLayout(list(csv.DictReader(f)), WIN, DMR_FOLDS, DMR_FOLD, DMR_GROUP_GAP)

# ---- stream Sarah's table, merge strands per CpG (watson pos = C; crick pos - 1 = same CpG) ----
log("reading methylation table")
with zipfile.ZipFile(BASE + "/processed/processed.zip") as zf, \
     zf.open("processed/methylation_cpg_counts_mm9.tsv.gz") as compressed, \
     gzip.GzipFile(fileobj=compressed) as gz, io.TextIOWrapper(gz) as fh:
    next(fh)
    agg = {}
    n = 0
    for line in fh:
        n += 1
        f = line.split("\t")
        c = f[2]
        if c not in AUTOS:
            continue
        pos = int(f[3])
        cpg = pos if f[1] == "watson" else pos - 1
        keep = keep_site(layout, c, cpg, TRAIN_PCT, REGION_SIZE)
        if not keep:
            continue
        k = (f[0], c, cpg)
        v = agg.get(k)
        if v is None:
            v = agg[k] = [0, 0, 0, 0]
        v[0] += int(f[13]); v[1] += int(f[14]); v[2] += int(f[17]); v[3] += int(f[18])
log("rows read", n, "CpG x cross kept", len(agg))

# ---- classify matched reciprocal CpGs and cap complete sampling units ----
rec, cpgs, region_manifest = build_records(
    agg, layout, MINCOV, REGION_SIZE, REGION_MIN_CPGS, ASM_DELTA, BACKGROUND_DELTA)
del agg
train = cap_training([r for r in rec if r[4] == "train"], MAXTRAIN)
test = cap_evaluation([r for r in rec if r[4] == "test"], MAXTEST)
dmr = [r for r in rec if r[4] == "dmr"]
used_cpgs = {r[0] for r in train + test + dmr}
fasta_paths = {
    "129": os.environ.get("FASTA_129", BASE + "/ref/mm9_129S1_SvImJ.fa"),
    "CAST": os.environ.get("FASTA_CAST", BASE + "/ref/mm9_CAST_EiJ.fa"),
}
log("extracting strain-specific windows", fasta_paths)
windows, window_qc = extract_strain_windows(
    {k: v for k, v in cpgs.items() if v in used_cpgs}, fasta_paths, WIN)
train, test, dmr = [[r for r in rs if (r[0], "129") in windows] for rs in (train, test, dmr)]
# Validate after sequence filtering; never silently drop a category from balanced batches.
sampler = RegionBatchSampler(train, BATCH)
if not test or not dmr:
    raise ValueError("Empty chr19 or held-out DMR evaluation set after coverage/sequence filtering")
log("window QC", window_qc)
log("train %d  test(chr19) %d  held-out dmr %d" % (len(train), len(test), len(dmr)))
log("training pools", sampler.summary())
selected_regions = {r[8] for r in train}
for region in region_manifest:
    region["selected_for_training"] = f"{region['chrom']}:{region['start']}-{region['end']}" in selected_regions
with open(OUT + "/regions.json", "w") as f:
    json.dump({"dmrs": layout.manifest, "candidate_regions": region_manifest,
               "training_pools": sampler.summary(), "window_qc": window_qc}, f, indent=2)
del rec, cpgs

# ---- tokenize each strain-specific window once ----
name = "zhihan1996/DNABERT-2-117M"
tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
used = sorted({(r[0], strain_for(r[1], r[2])) for r in train + test + dmr})
pos_of = {j: k for k, j in enumerate(used)}
enc = tok([windows[j] for j in used], padding="longest", truncation=True, max_length=512, return_tensors="pt")
IDS, AM = enc["input_ids"], enc["attention_mask"]
del windows
log("tokenized", IDS.shape)

def batches(rs, bs, shuffle):
    if shuffle:
        if rs is not train or bs != BATCH:
            raise ValueError("Balanced sampling is only valid for the configured training set")
        record_batches = sampler.batches()
    else:
        record_batches = (rs[i:i + bs] for i in range(0, len(rs), bs))
    for b in record_batches:
        k = torch.tensor([pos_of[(r[0], strain_for(r[1], r[2]))] for r in b])
        yield (IDS[k].cuda(non_blocking=True), AM[k].cuda(non_blocking=True),
               torch.tensor([r[2] for r in b]).cuda(), torch.tensor([r[3] for r in b], dtype=torch.float32).cuda(), b)

class Net(nn.Module):
    def __init__(self, use_parent):
        super().__init__()
        self.b = AutoModel.from_pretrained(name, trust_remote_code=True)
        self.use = use_parent
        self.pe = nn.Embedding(2, 32)
        self.head = nn.Sequential(nn.Linear(768 + (32 if use_parent else 0), 256), nn.GELU(), nn.Linear(256, 1))
    def forward(self, ids, am, parent):
        h = self.b(ids, attention_mask=am)[0]
        x = ((h * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True)).float()
        if self.use:
            x = torch.cat([x, self.pe(parent)], -1)
        return torch.sigmoid(self.head(x)).squeeze(-1)


ymean = sum(r[3] for r in train) / len(train)
results = {"config": dict(win=WIN, train_pct=TRAIN_PCT, mincov=MINCOV, epochs=EPOCHS, batch=BATCH, n_train=len(train), n_test=len(test), n_dmr=len(dmr)),
           "baseline_predict_train_mean": {"test_mse": sum((ymean - r[3]) ** 2 for r in test) / len(test), "dmr_mse": sum((ymean - r[3]) ** 2 for r in dmr) / max(len(dmr), 1)}}
log("baseline", results["baseline_predict_train_mean"])

results["config"][CONDITION] = ARCHITECTURE
results["config"]["region_sampling"] = dict(
    region_size=REGION_SIZE, min_cpgs=REGION_MIN_CPGS, asm_delta=ASM_DELTA,
    background_delta=BACKGROUND_DELTA, dmr_folds=DMR_FOLDS, dmr_fold=DMR_FOLD,
    dmr_group_gap=DMR_GROUP_GAP, train_pct_unit="genomic_bins", seed=0,
    categories="equal quartet allocation with rotating remainder",
    training_pools=sampler.summary(), window_qc=window_qc)
results["config"]["sequence"] = dict(mode="strain_specific", fasta_paths=fasta_paths,
    cross_mapping={"F1i": ["129", "CAST"], "F1r": ["CAST", "129"]})

for cond, use_parent in (("A_sequence_only", False), ("B_sequence_plus_parent", True), (CONDITION, None)):
    torch.manual_seed(0); random.seed(0)
    sampler = RegionBatchSampler(train, BATCH, seed=0)
    if cond == CONDITION:
        model = BaselineImprintingModel(AutoModel.from_pretrained(name, trust_remote_code=True)).cuda()
        head_params = list(model.head_parameters())
    else:
        model = Net(use_parent).cuda()
        head_params = list(model.head.parameters()) + list(model.pe.parameters())
    opt = torch.optim.AdamW([{"params": model.b.parameters(), "lr": 3e-5},
                             {"params": head_params, "lr": 1e-3}], weight_decay=0.01)
    steps = max(1, math.ceil(sampler.steps_per_epoch * EPOCHS))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-5, 1e-3], total_steps=steps, pct_start=0.05)
    log(cond, "training", steps, "steps")
    t0 = time.time(); step = 0; run = 0.0
    while step < steps:
        for ids, am, par, y, _ in batches(train, BATCH, True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.mse_loss(model(ids, am, par), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            run = 0.98 * run + 0.02 * loss.item(); step += 1
            if step % 500 == 0:
                log(cond, "step", step, "loss(ema) %.4f" % run, "%.1f ex/s" % (step * BATCH / (time.time() - t0)))
            if step >= steps:
                break
    res = {"train_minutes": (time.time() - t0) / 60}
    res["test_chr19"], _ = evaluate(model, test, batches)
    res["dmr"], _ = evaluate(model, dmr, batches)
    results[cond] = res
    log(cond, json.dumps(res))
    del model, opt, sched, head_params; torch.cuda.empty_cache()

with open(OUT + "/metrics.json", "w") as f:
    json.dump(results, f, indent=2)
log("RESULTS", json.dumps(results, indent=2))
print("FINETUNE_OK")
