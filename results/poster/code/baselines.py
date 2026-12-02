# Sequence-feature baselines on the same splits and metrics as finetune.py (CPU only).
#   cpg_gc: CpG density, GC fraction and CpG observed/expected per allele window, plus their squares.
#   kmer4:  the cpg_gc features plus normalised 4-mer counts.
# Both are ridge regressions fit on finetune.py's training records (lambda picked on 10% of training CpGs).
# The data preparation below mirrors finetune.py; keep the two in sync.
import os, io, csv, gzip, json, time, zipfile
import numpy as np, torch
from evaluation import evaluate
from regions import (RegionLayout, keep_site, build_records, cap_training, cap_evaluation,
                     extract_strain_windows, strain_for)

BASE = os.environ.get("IMPRINT_BASE", "/ocean/projects/cis260266p/rpandit1/imprintmethyl")
WIN = int(os.environ.get("WIN", "1000"))
TRAIN_PCT = int(os.environ.get("TRAIN_PCT", "5"))
MAXTRAIN = int(os.environ.get("MAXTRAIN", "400000"))
MAXTEST = int(os.environ.get("MAXTEST", "40000"))
MINCOV = int(os.environ.get("MINCOV", "5"))
REGION_SIZE = int(os.environ.get("REGION_SIZE", "1000"))
DMR_FOLDS = int(os.environ.get("DMR_FOLDS", "5"))
DMR_FOLD = int(os.environ.get("DMR_FOLD", "0"))
DMR_GROUP_GAP = int(os.environ.get("DMR_GROUP_GAP", "1000000"))
REGION_MIN_CPGS = int(os.environ.get("REGION_MIN_CPGS", "3"))
ASM_DELTA = float(os.environ.get("ASM_DELTA", "0.2"))
BACKGROUND_DELTA = float(os.environ.get("BACKGROUND_DELTA", "0.1"))
OUT = os.environ.get("OUT", BASE + "/runs/baselines_f%d" % DMR_FOLD)
os.makedirs(OUT, exist_ok=True)
AUTOS = {"chr%d" % i for i in range(1, 20)}

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---- same data preparation as finetune.py ----
with open(BASE + "/ref/xie2012_imprinted_dmrs_mm9.csv") as f:
    layout = RegionLayout(list(csv.DictReader(f)), WIN, DMR_FOLDS, DMR_FOLD, DMR_GROUP_GAP)
log("reading methylation table")
with zipfile.ZipFile(BASE + "/processed/processed.zip") as zf, \
     zf.open("processed/methylation_cpg_counts_mm9.tsv.gz") as compressed, \
     gzip.GzipFile(fileobj=compressed) as gz, io.TextIOWrapper(gz) as fh:
    next(fh)
    agg = {}
    for line in fh:
        f = line.split("\t")
        c = f[2]
        if c not in AUTOS:
            continue
        pos = int(f[3])
        cpg = pos if f[1] == "watson" else pos - 1
        if not keep_site(layout, c, cpg, TRAIN_PCT, REGION_SIZE):
            continue
        v = agg.setdefault((f[0], c, cpg), [0, 0, 0, 0])
        v[0] += int(f[13]); v[1] += int(f[14]); v[2] += int(f[17]); v[3] += int(f[18])
rec, cpgs, _ = build_records(agg, layout, MINCOV, REGION_SIZE, REGION_MIN_CPGS, ASM_DELTA, BACKGROUND_DELTA)
del agg
train = cap_training([r for r in rec if r[4] == "train"], MAXTRAIN)
test = cap_evaluation([r for r in rec if r[4] == "test"], MAXTEST)
dmr = [r for r in rec if r[4] == "dmr"]
used_cpgs = {r[0] for r in train + test + dmr}
fasta_paths = {"129": os.environ.get("FASTA_129", BASE + "/ref/mm9_129S1_SvImJ.fa"),
               "CAST": os.environ.get("FASTA_CAST", BASE + "/ref/mm9_CAST_EiJ.fa")}
windows, window_qc = extract_strain_windows({k: v for k, v in cpgs.items() if v in used_cpgs}, fasta_paths, WIN)
train, test, dmr = [[r for r in rs if (r[0], "129") in windows] for rs in (train, test, dmr)]
train_imp = [r for r in train if r[7] == "imprinted"]
pos_of_cpg = {i: cp for cp, i in cpgs.items() if i in used_cpgs}
snp_n = {i: sum(a != b for a, b in zip(s, windows[(i, "CAST")]))
         for (i, strain), s in windows.items() if strain == "129" and (i, "CAST") in windows}
del rec, cpgs
log("train %d  test(chr19) %d  held-out dmr %d  train-imprinted %d" % (len(train), len(test), len(dmr), len(train_imp)))

# ---- window features ----
LUT = np.full(256, 4, dtype=np.int64)
for i, ch in enumerate(b"ACGT"):
    LUT[ch] = i

def features(s):
    a = LUT[np.frombuffer(s.encode(), dtype=np.uint8)]
    n = len(a)
    c, g = int(np.sum(a == 1)), int(np.sum(a == 2))
    cg = int(np.sum((a[:-1] == 1) & (a[1:] == 2)))
    basic = np.array([100.0 * cg / n, (c + g) / n, cg * n / max(c * g, 1)])
    valid = (a[:-3] < 4) & (a[1:-2] < 4) & (a[2:-1] < 4) & (a[3:] < 4)
    code = a[:-3] * 64 + a[1:-2] * 16 + a[2:-1] * 4 + a[3:]
    kmer = np.bincount(code[valid], minlength=256)[:256] / max(int(valid.sum()), 1)
    return np.concatenate([basic, basic ** 2, kmer])

keys = sorted({(r[0], strain_for(r[1], r[2])) for r in train + test + dmr})
F = {k: features(windows[k]) for k in keys}
del windows
log("features", len(F))
COLS = {"cpg_gc": slice(0, 6), "kmer4": slice(0, 6 + 256)}

def matrix(rs, cols):
    return np.stack([F[(r[0], strain_for(r[1], r[2]))][cols] for r in rs])

def fit_ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: np.clip(((Xn - mu) / sd) @ beta + y.mean(), 0.0, 1.0)

class Fixed(torch.nn.Module):
    """Wrap a fitted predictor so evaluation.evaluate can score it."""
    def __init__(self, predict, cols):
        super().__init__()
        self.predict, self.cols = predict, cols
    def forward(self, rs, am, parent):
        return torch.tensor(self.predict(matrix(rs, self.cols)), dtype=torch.float32)

def batches(rs, bs, shuffle):
    for i in range(0, len(rs), bs):
        b = rs[i:i + bs]
        yield b, None, None, None, b

def save_predictions(tag, sets):
    with gzip.open(f"{OUT}/predictions_{tag}.tsv.gz", "wt") as f:
        f.write("set\tcpg\tchrom\tpos\tcross\tparent\ty\tpred\tcategory\tdmr_parent\tlocus\tregion\tn_snp_window\n")
        for name, rs, preds in sets:
            for r, p in zip(rs, preds):
                chrom, pos = pos_of_cpg.get(r[0], ("", -1))
                f.write(f"{name}\t{r[0]}\t{chrom}\t{pos}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\t{p:.4f}\t"
                        f"{r[7]}\t{r[5]}\t{r[6]}\t{r[8]}\t{snp_n.get(r[0], -1)}\n")

y_train = np.array([r[3] for r in train])
fit_part = [r for r in train if r[0] % 10]
val_part = [r for r in train if r[0] % 10 == 0]
results = {"config": dict(win=WIN, train_pct=TRAIN_PCT, dmr_fold=DMR_FOLD, n_train=len(train), n_test=len(test),
                          n_dmr=len(dmr), fasta_paths=fasta_paths, window_qc=window_qc)}
for tag, cols in COLS.items():
    Xf, yf = matrix(fit_part, cols), np.array([r[3] for r in fit_part])
    Xv, yv = matrix(val_part, cols), np.array([r[3] for r in val_part])
    val_mse = {lam: float(np.mean((fit_ridge(Xf, yf, lam)(Xv) - yv) ** 2)) for lam in (0.1, 1, 10, 100, 1000, 10000)}
    lam = min(val_mse, key=val_mse.get)
    model = Fixed(fit_ridge(matrix(train, cols), y_train, lam), cols)
    res = {"lambda": lam, "val_mse": val_mse}
    res["test_chr19"], p_test = evaluate(model, test, batches, device_type="cpu", amp_dtype=None)
    res["dmr"], p_dmr = evaluate(model, dmr, batches, device_type="cpu", amp_dtype=None)
    res["train_imprinted"], p_timp = evaluate(model, train_imp, batches, device_type="cpu", amp_dtype=None)
    save_predictions(tag, (("test_chr19", test, p_test), ("dmr", dmr, p_dmr), ("train_imprinted", train_imp, p_timp)))
    results[tag] = res
    log(tag, "lambda", lam, json.dumps({s: {k: res[s][k] for k in ("mse", "pearson", "diff_pearson") if k in res[s]}
                                         for s in ("test_chr19", "dmr", "train_imprinted")}))

with open(OUT + "/metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print("BASELINES_OK")
