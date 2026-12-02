"""Collect every finished ImprintMethyl DNABERT-2 run into tidy tables for the poster.

Usage: python collect_results.py <results_dir> <out_dir>

<results_dir> holds local copies of the run folders:
  delta/<run>/metrics.json (+ predictions_*.tsv.gz)    NCSA Delta (A100/A40, bf16)
  ece/**/<run>/metrics.json (+ predictions_*.tsv.gz)   CMU ECE machines (T4, fp16)
Placeholder folders (metrics.json without model results) and stopped runs (no metrics.json) are skipped.
When the same experiment exists on both systems, the system that has all 5 folds is used (Delta on a tie);
the other copy is reported in replicates.csv as a run-to-run noise estimate.

Outputs in <out_dir>:
  all_runs.csv             one row per run x model condition (scalar metrics only)
  experiment_summary.csv   mean / sd over the 5 DMR folds per experiment x seed x condition
  significance.csv         pooled held-out diff r over all held-out DMRs + locus-level sign-flip permutation p
  heldout_dmr_regions.csv  one row per held-out imprinted region: observed vs predicted maternal-paternal difference
  seeds.csv                held-out diff r per fold for each seed and for the 3-seed ensemble
  replicates.csv           identical settings run on both Delta and ECE
  tables.md                the main numbers as Markdown tables

Metric definitions (same as evaluation.py):
  r        Pearson r between predicted and observed methylation level (per allele record)
  diff r   Pearson r between predicted and observed maternal-minus-paternal difference, per CpG x cross
  dir      regions whose mean predicted difference has the published sign (maternal DMR -> positive)
"""
import sys, os, json, glob, gzip, csv
from collections import defaultdict
import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
NPERM = 10000
COND = {"A_sequence_only": "A", "B_sequence_plus_parent": "B", "C_baseline_imprinting": "C"}
BASELINES = {"cpg_gc": "ridge_cpg_gc", "kmer4": "ridge_kmer4_cpg_gc"}
ORDER = ["main", "shuffled", "ref", "frozen", "random_init", "baseline", "train_mean",
         "win200", "win500", "win2000", "ep3", "big"]
LABEL = {
    "main": "Main setting (1 kb window, 5% of genome, 1 epoch)",
    "shuffled": "Parent labels shuffled during training",
    "ref": "Identical DNA for both alleles (mm9 reference, no SNPs)",
    "frozen": "Pretrained DNABERT-2 encoder frozen (heads only)",
    "random_init": "DNABERT-2 architecture trained from random init",
    "baseline": "Ridge regression on sequence features (CPU)",
    "train_mean": "Predict the training-set mean",
    "win200": "200 bp window", "win500": "500 bp window", "win2000": "2 kb window",
    "ep3": "3 epochs (otherwise main setting)",
    "big": "4x training data (20% of genome), 2 epochs",
}
SET_KEYS = ("n", "mse", "pearson", "diff_pearson", "dmr_loci", "dmr_pred_direction_matches_published",
            "mean_abs_obs_diff", "mean_abs_pred_diff")


def classify(c):
    seq = c.get("sequence")
    fp = seq.get("fasta_paths") if isinstance(seq, dict) else c.get("fasta_paths")
    if fp and len(set(fp.values())) == 1:
        return "ref"
    if c.get("shuffle_parent"):
        return "shuffled"
    if c.get("freeze"):
        return "frozen"
    if c.get("pretrained") is False:
        return "random_init"
    if c.get("train_pct", 5) != 5:
        return "big"
    if float(c.get("epochs") or 1) != 1:
        return "ep%g" % float(c["epochs"])
    if c.get("win", 1000) != 1000:
        return "win%d" % c["win"]
    return "main"


def slim(m):
    """Keep config and scalar metrics; drop the large per-region lists."""
    out = {"config": m.get("config", {})}
    for k, v in m.items():
        if k in COND or k in BASELINES:
            out[k] = {"train_minutes": v.get("train_minutes")}
            for s in ("test_chr19", "dmr", "train_imprinted"):
                if s in v:
                    out[k][s] = {x: v[s].get(x) for x in SET_KEYS}
        elif k == "baseline_predict_train_mean":
            out[k] = v
    return out


# ---------------------------------------------------------------- discover runs
cands = defaultdict(list)
for p in glob.glob(os.path.join(RES, "delta", "*", "metrics.json")):
    cands[("Delta", os.path.basename(os.path.dirname(p)))].append(p)
for p in glob.glob(os.path.join(RES, "ece", "**", "metrics.json"), recursive=True):
    cands[("ECE", os.path.basename(os.path.dirname(p)))].append(p)

rows, pred_file = [], {}
for (system, name), paths in sorted(cands.items()):
    p = max(paths, key=os.path.getsize)  # several copies of one run: keep the complete one
    with open(p) as fh:
        m = slim(json.load(fh))
    if not any(k in COND or k in BASELINES for k in m):
        continue  # placeholder written to skip a queue entry
    c = m["config"]
    fold = c.get("region_sampling", {}).get("dmr_fold", c.get("dmr_fold"))
    for k in m:
        if k in COND:
            exp, cond, seed = classify(c), COND[k], c.get("seed") or 0
        elif k in BASELINES:
            exp, cond, seed = "baseline", BASELINES[k], ""
        else:
            continue
        r = dict(system=system, run=name, experiment=exp, seed=seed, fold=fold, condition=cond,
                 amp=c.get("amp") or "", win=c.get("win"), train_pct=c.get("train_pct"),
                 epochs=c.get("epochs") or "", n_train=c.get("n_train"), train_minutes=m[k].get("train_minutes"))
        for s, pre in (("test_chr19", "chr19"), ("dmr", "heldout"), ("train_imprinted", "train_dmr")):
            e = m[k].get(s, {})
            r[pre + "_n"], r[pre + "_mse"], r[pre + "_r"] = e.get("n"), e.get("mse"), e.get("pearson")
            if s != "test_chr19":
                r[pre + "_diff_r"], r[pre + "_loci"] = e.get("diff_pearson"), e.get("dmr_loci")
                r[pre + "_dir_ok"] = e.get("dmr_pred_direction_matches_published")
                r[pre + "_obs_gap"], r[pre + "_pred_gap"] = e.get("mean_abs_obs_diff"), e.get("mean_abs_pred_diff")
        rows.append(r)
        pf = os.path.join(os.path.dirname(p), "predictions_%s.tsv.gz" % k)
        if os.path.exists(pf):
            pred_file[id(r)] = pf
    # trivial baseline stored in every run: keep it once per fold (main seed-0 C runs on Delta)
    if system == "Delta" and classify(c) == "main" and (c.get("seed") or 0) == 0 and "C_baseline_imprinting" in m:
        b = m.get("baseline_predict_train_mean", {})
        rows.append(dict(system=system, run=name, experiment="train_mean", seed="", fold=fold, condition="train_mean",
                         chr19_mse=b.get("test_mse"), heldout_mse=b.get("dmr_mse")))
print("runs:", len(cands), "rows:", len(rows))

# ---------------------------------------------------------------- primary system per experiment
group = defaultdict(lambda: defaultdict(dict))  # (exp, seed, cond) -> system -> fold -> row
for r in rows:
    g = group[(r["experiment"], r["seed"], r["condition"])][r["system"]]
    if r["fold"] in g:
        print("WARNING duplicate", r["experiment"], r["seed"], r["condition"], r["system"], r["fold"], r["run"])
        continue
    g[r["fold"]] = r
primary = {}
for key, bysys in group.items():
    best = max(bysys, key=lambda s: (len(bysys[s]), s == "Delta"))
    primary[key] = [bysys[best][f] for f in sorted(bysys[best])]
    for s, folds in bysys.items():
        for r in folds.values():
            r["primary"] = int(s == best)


def exp_rank(key):
    e, s, c = key
    return (ORDER.index(e) if e in ORDER else 99, str(s), c)


def fmt(x, nd=4):
    if x is None or x == "":
        return ""
    if isinstance(x, (float, np.floating)):
        return "" if np.isnan(x) else ("%.*f" % (nd, x))
    return x


def write_csv(name, recs, cols):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for rec in recs:
            w.writerow([fmt(rec.get(c)) for c in cols])


RUN_COLS = ["system", "run", "primary", "experiment", "seed", "fold", "condition", "amp", "win", "train_pct", "epochs",
            "n_train", "train_minutes", "chr19_n", "chr19_mse", "chr19_r",
            "heldout_n", "heldout_mse", "heldout_r", "heldout_diff_r", "heldout_loci", "heldout_dir_ok",
            "heldout_obs_gap", "heldout_pred_gap",
            "train_dmr_n", "train_dmr_mse", "train_dmr_r", "train_dmr_diff_r", "train_dmr_loci", "train_dmr_dir_ok",
            "train_dmr_obs_gap", "train_dmr_pred_gap"]
write_csv("all_runs.csv", sorted(rows, key=lambda r: (exp_rank((r["experiment"], r["seed"], r["condition"])),
                                                      r["system"], r["fold"])), RUN_COLS)


# ---------------------------------------------------------------- fold summaries
def vals(rs, k):
    return [r.get(k) for r in rs if r.get(k) is not None]


def mean(x):
    return float(np.mean(x)) if len(x) else None


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else None


def tot(rs, k):
    x = vals(rs, k)
    return int(sum(x)) if x else None


summary = []
for key in sorted(primary, key=exp_rank):
    rs = primary[key]
    e, s, c = key
    d = dict(experiment=e, description=LABEL.get(e, e), seed=s, condition=c, system=rs[0]["system"],
             n_folds=len(rs), folds=" ".join(str(r["fold"]) for r in rs))
    for k in ("chr19_r", "chr19_mse", "heldout_r", "heldout_diff_r", "train_dmr_diff_r"):
        x = vals(rs, k)
        d[k + "_mean"], d[k + "_sd"] = mean(x), sd(x)
    d["heldout_diff_r_by_fold"] = " ".join("%.2f" % r["heldout_diff_r"] for r in rs if r.get("heldout_diff_r") is not None)
    d["heldout_dir_ok"], d["heldout_loci"] = tot(rs, "heldout_dir_ok"), tot(rs, "heldout_loci")
    d["train_dmr_dir_ok"], d["train_dmr_loci"] = tot(rs, "train_dmr_dir_ok"), tot(rs, "train_dmr_loci")
    gaps = [r["heldout_pred_gap"] / r["heldout_obs_gap"] for r in rs if r.get("heldout_obs_gap")]
    d["heldout_pred_to_obs_gap"] = mean(gaps)
    summary.append(d)
SUM_COLS = ["experiment", "description", "seed", "condition", "system", "n_folds", "folds",
            "chr19_r_mean", "chr19_r_sd", "chr19_mse_mean", "chr19_mse_sd", "heldout_r_mean",
            "heldout_diff_r_mean", "heldout_diff_r_sd", "heldout_diff_r_by_fold", "heldout_dir_ok", "heldout_loci",
            "heldout_pred_to_obs_gap", "train_dmr_diff_r_mean", "train_dmr_dir_ok", "train_dmr_loci"]
write_csv("experiment_summary.csv", summary, SUM_COLS)

# ---------------------------------------------------------------- prediction-based statistics
_cache = {}


def load_dmr(path):
    """Held-out DMR rows: {(chrom, pos, cross): {parent: (observed, predicted)}}, {key: (locus, published parent)}."""
    if path not in _cache:
        v, meta = defaultdict(dict), {}
        with gzip.open(path, "rt") as fh:
            next(fh)
            for line in fh:
                if not line.startswith("dmr\t"):
                    continue
                s = line.rstrip("\n").split("\t")
                k = (s[2], int(s[3]), s[4])
                v[k][int(s[5])] = (float(s[6]), float(s[7]))  # parent 0 = maternal, 1 = paternal
                meta[k] = (s[10], s[9])
        _cache[path] = (v, meta)
    return _cache[path]


def fold_part(paths):
    """Average the predictions of several runs of one fold (ensemble when len(paths) > 1)."""
    loaded = [load_dmr(p) for p in paths]
    v0, meta = loaded[0]
    keys = sorted(k for k in v0 if all(k in v and 0 in v[k] and 1 in v[k] for v, _ in loaded))
    od = np.array([v0[k][0][0] - v0[k][1][0] for k in keys])
    pd = np.array([np.mean([v[k][0][1] - v[k][1][1] for v, _ in loaded]) for k in keys])
    return keys, od, pd, meta


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 1e-9 and np.std(b) > 1e-9 else float("nan")


def pooled(parts, seed=0):
    """parts: {fold: (keys, od, pd, meta)}. Pooled diff r over all CpG x cross pairs and a sign-flip test:
    under 'no parent-of-origin information' the sign of each region's predicted difference is arbitrary,
    so each region's predictions are multiplied by a random +-1 (regions, not CpGs, are the units)."""
    folds = sorted(parts)
    od = np.concatenate([parts[f][1] for f in folds])
    pd = np.concatenate([parts[f][2] for f in folds])
    labels = [(f,) + parts[f][3][k] for f in folds for k in parts[f][0]]  # (fold, locus, published parent)
    uniq = {l: j for j, l in enumerate(dict.fromkeys(labels))}
    idx = np.array([uniq[l] for l in labels])
    L, n = len(uniq), len(od)
    cnt = np.bincount(idx, minlength=L)
    obs_mean = np.bincount(idx, weights=od, minlength=L) / cnt
    sum_pd = np.bincount(idx, weights=pd, minlength=L)
    pred_mean = sum_pd / cnt
    ok = int(sum((pm > 0) == (l[2] == "maternal") for pm, l in zip(pred_mean, uniq)))
    res = dict(n_pairs=n, n_loci=L, dir_ok=ok, loci=list(uniq), obs_mean=obs_mean, pred_mean=pred_mean, counts=cnt,
               fold_r={f: corr(parts[f][1], parts[f][2]) for f in folds}, od=od, pd=pd, idx=idx)
    if np.std(pd) < 1e-9:
        return dict(res, pooled_r=float("nan"), p=float("nan"), region_r=float("nan"))
    sum_odpd = np.bincount(idx, weights=od * pd, minlength=L)
    m_od, sd_od, m2 = od.mean(), od.std(), (pd ** 2).mean()

    def r_of(S):
        sb = S @ sum_pd / n
        return (S @ sum_odpd / n - m_od * sb) / (sd_od * np.sqrt(np.maximum(m2 - sb ** 2, 1e-300)))

    obs = float(r_of(np.ones((1, L)))[0])
    null = r_of(np.random.default_rng(seed).choice([-1.0, 1.0], size=(NPERM, L)))
    p = float((1 + np.sum(null >= obs - 1e-12)) / (NPERM + 1))
    return dict(res, pooled_r=obs, p=p, region_r=corr(obs_mean, pred_mean))


sig, stats, check = [], {}, []
for key in sorted(primary, key=exp_rank):
    e, s, c = key
    rs = primary[key]
    if c not in ("A", "B", "C") or not all(id(r) in pred_file for r in rs):
        continue
    parts = {r["fold"]: fold_part([pred_file[id(r)]]) for r in rs}
    st = pooled(parts)
    stats[(e, s, c)] = st
    for r in rs:  # predictions must reproduce the logged metric
        check.append(abs(st["fold_r"][r["fold"]] - r["heldout_diff_r"]) if r.get("heldout_diff_r") else 0.0)
    sig.append(dict(experiment=e, seed=s, condition=c, system=rs[0]["system"], n_folds=len(rs), key=(e, s, c), **st))
# 3-seed ensemble of the main setting (seeds 0, 1, 2; seed 3 has no saved predictions)
for c in ("A", "B", "C"):
    seeds = [primary.get(("main", s, c), []) for s in (0, 1, 2)]
    byfold = defaultdict(list)
    for rs in seeds:
        for r in rs:
            if id(r) in pred_file:
                byfold[r["fold"]].append(pred_file[id(r)])
    if len(byfold) == 5 and all(len(v) == 3 for v in byfold.values()):
        st = pooled({f: fold_part(v) for f, v in byfold.items()})
        stats[("main", "ens012", c)] = st
        sig.append(dict(experiment="main", seed="ensemble 0-2", condition=c, system="Delta", n_folds=5,
                        key=("main", "ens012", c), **st))
print("max |diff r from predictions - logged diff r| = %.2e over %d folds" % (max(check), len(check)))

for d in sig:
    fr = [x for x in d["fold_r"].values() if not np.isnan(x)]
    d["fold_mean_diff_r"] = float(np.mean(fr)) if fr else float("nan")
    d["diff_r_by_fold"] = " ".join("%.2f" % d["fold_r"][f] for f in sorted(d["fold_r"]))

# split by which parent's allele the published DMR methylates
breakdown = []
for d in sig:
    st = stats[d["key"]]
    for parent in ("maternal", "paternal"):
        li = [j for j, l in enumerate(st["loci"]) if l[2] == parent]
        mask = np.isin(st["idx"], li)
        pm = st["pred_mean"][li]
        ok = int(sum((x > 0) == (parent == "maternal") for x in pm))
        breakdown.append(dict(experiment=d["experiment"], seed=d["seed"], condition=d["condition"],
                              methylated_parent=parent, n_loci=len(li), n_pairs=int(mask.sum()), dir_ok=ok,
                              mean_observed_diff=float(np.mean(st["obs_mean"][li])), mean_predicted_diff=float(np.mean(pm)),
                              diff_r_within=corr(st["od"][mask], st["pd"][mask]),
                              region_r_within=corr(st["obs_mean"][li], pm)))
write_csv("parent_breakdown.csv", breakdown, ["experiment", "seed", "condition", "methylated_parent", "n_loci", "n_pairs",
                                              "dir_ok", "mean_observed_diff", "mean_predicted_diff", "diff_r_within",
                                              "region_r_within"])
SIG_COLS = ["experiment", "seed", "condition", "system", "n_folds", "fold_mean_diff_r", "diff_r_by_fold",
            "pooled_r", "p", "region_r", "dir_ok", "n_loci", "n_pairs"]
write_csv("significance.csv", sig, SIG_COLS)

# ---------------------------------------------------------------- per-region table
REGION_RUNS = [("A_seed0", ("main", 0, "A")), ("B_seed0", ("main", 0, "B")), ("C_seed0", ("main", 0, "C")),
               ("B_ensemble", ("main", "ens012", "B")), ("C_ensemble", ("main", "ens012", "C")),
               ("B_shuffled", ("shuffled", 0, "B")), ("C_shuffled", ("shuffled", 0, "C")),
               ("B_identical_dna", ("ref", 0, "B")), ("C_identical_dna", ("ref", 0, "C")),
               ("B_4x_data", ("big", 0, "B")), ("C_4x_data", ("big", 0, "C"))]
base = stats[("main", 0, "C")]
regions = []
for j, (f, locus, parent) in enumerate(base["loci"]):
    d = dict(fold=f, locus=locus, published_methylated_parent=parent, n_cpg_cross_pairs=int(base["counts"][j]),
             observed_mat_minus_pat=float(base["obs_mean"][j]))
    for name, key in REGION_RUNS:
        st = stats.get(key)
        if st and (f, locus, parent) in st["loci"]:
            d["pred_" + name] = float(st["pred_mean"][st["loci"].index((f, locus, parent))])
    d["C_ensemble_direction_ok"] = int((d.get("pred_C_ensemble", 0) > 0) == (parent == "maternal"))
    regions.append(d)
write_csv("heldout_dmr_regions.csv", regions,
          ["fold", "locus", "published_methylated_parent", "n_cpg_cross_pairs", "observed_mat_minus_pat"]
          + ["pred_" + n for n, _ in REGION_RUNS] + ["C_ensemble_direction_ok"])

# ---------------------------------------------------------------- seeds and replicates
seed_rows = []
for c in ("A", "B", "C"):
    for f in range(5):
        d = dict(condition=c, fold=f)
        for s in (0, 1, 2, 3):
            for r in primary.get(("main", s, c), []):
                if r["fold"] == f:
                    d["seed%d" % s] = r.get("heldout_diff_r")
                    d["loci"] = r.get("heldout_loci")
        st = stats.get(("main", "ens012", c))
        if st:
            d["ensemble_0_2"] = st["fold_r"].get(f)
        seed_rows.append(d)
write_csv("seeds.csv", seed_rows, ["condition", "fold", "loci", "seed0", "seed1", "seed2", "seed3", "ensemble_0_2"])

reps = []
for (e, s, c), bysys in group.items():
    if "Delta" in bysys and "ECE" in bysys:
        for f in sorted(set(bysys["Delta"]) & set(bysys["ECE"])):
            a, b = bysys["Delta"][f], bysys["ECE"][f]
            d = dict(experiment=e, seed=s, condition=c, fold=f, delta_run=a["run"], ece_run=b["run"],
                     chr19_r_delta=a.get("chr19_r"), chr19_r_ece=b.get("chr19_r"),
                     heldout_diff_r_delta=a.get("heldout_diff_r"), heldout_diff_r_ece=b.get("heldout_diff_r"))
            if a.get("heldout_diff_r") is not None and b.get("heldout_diff_r") is not None:
                d["abs_diff_heldout_diff_r"] = abs(a["heldout_diff_r"] - b["heldout_diff_r"])
            reps.append(d)
reps.sort(key=lambda d: (exp_rank((d["experiment"], d["seed"], d["condition"])), d["fold"]))
write_csv("replicates.csv", reps, ["experiment", "seed", "condition", "fold", "delta_run", "ece_run", "chr19_r_delta",
                                   "chr19_r_ece", "heldout_diff_r_delta", "heldout_diff_r_ece", "abs_diff_heldout_diff_r"])


# ---------------------------------------------------------------- Markdown tables
def f2(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else "%.*f" % (nd, x)


md = ["# ImprintMethyl results tables (generated by collect_results.py)", "",
      "diff r = correlation of predicted vs observed maternal-minus-paternal methylation (per CpG x cross).",
      "Held-out = the DMR fold's imprinted regions, never seen in training (5 folds, 54 regions in total).",
      "Values are means over the 5 folds (sd over folds in brackets) unless stated otherwise.", "",
      "## Experiment summary", "",
      "| Experiment | Seed | Model | System | chr19 r | Held-out diff r | Per fold | Held-out direction | "
      "Pred/obs gap | Training-DMR diff r | Training-DMR direction |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in summary:
    if d["condition"] == "train_mean":
        continue
    md.append("| %s | %s | %s | %s | %s (%s) | %s (%s) | %s | %s | %s | %s | %s |" % (
        d["experiment"], d["seed"], d["condition"], d["system"], f2(d["chr19_r_mean"], 3), f2(d["chr19_r_sd"], 3),
        f2(d["heldout_diff_r_mean"]), f2(d["heldout_diff_r_sd"]), d["heldout_diff_r_by_fold"],
        "%s/%s" % (d["heldout_dir_ok"], d["heldout_loci"]) if d["heldout_loci"] else "",
        f2(d["heldout_pred_to_obs_gap"]), f2(d["train_dmr_diff_r_mean"]),
        "%s/%s" % (d["train_dmr_dir_ok"], d["train_dmr_loci"]) if d["train_dmr_loci"] else ""))
md += ["", "Train-mean predictor (MSE floor): chr19 MSE %s, held-out DMR MSE %s." % (
    f2(next((d["chr19_mse_mean"] for d in summary if d["experiment"] == "train_mean"), None), 4),
    f2(mean(vals(primary.get(("train_mean", "", "train_mean"), []), "heldout_mse")), 4)), "",
       "## Significance (all held-out regions pooled)", "",
       "Pooled r is computed over all CpG x cross pairs of the held-out regions; p is a one-sided sign-flip "
       "permutation test with regions as units (%d permutations)." % NPERM, "",
       "| Experiment | Seed | Model | Fold-mean diff r | Pooled diff r | p | Region-level r | Direction |",
       "|---|---|---|---|---|---|---|---|"]
for d in sig:
    md.append("| %s | %s | %s | %s | %s | %s | %s | %d/%d |" % (
        d["experiment"], d["seed"], d["condition"], f2(d["fold_mean_diff_r"]), f2(d["pooled_r"]),
        f2(d["p"], 4), f2(d["region_r"]), d["dir_ok"], d["n_loci"]))
md += ["", "## By methylated parent (held-out regions)", "",
       "Mean observed / predicted = average over regions of the maternal-minus-paternal difference "
       "(positive = mother's copy more methylated). Within-group r = diff r over that group's CpG x cross pairs.", "",
       "| Experiment | Seed | Model | Methylated parent | Regions | Direction | Mean observed | Mean predicted | "
       "Within-group diff r |", "|---|---|---|---|---|---|---|---|---|"]
for d in breakdown:
    md.append("| %s | %s | %s | %s | %d | %d/%d | %s | %s | %s |" % (
        d["experiment"], d["seed"], d["condition"], d["methylated_parent"], d["n_loci"], d["dir_ok"], d["n_loci"],
        f2(d["mean_observed_diff"]), f2(d["mean_predicted_diff"]), f2(d["diff_r_within"])))
md += ["", "## Seeds (held-out diff r per fold)", "", "| Model | Fold (regions) | Seed 0 | Seed 1 | Seed 2 | Seed 3 (ECE) | "
       "3-seed ensemble |", "|---|---|---|---|---|---|---|"]
for d in seed_rows:
    md.append("| %s | %d (%s) | %s | %s | %s | %s | %s |" % (d["condition"], d["fold"], d.get("loci", ""),
              f2(d.get("seed0")), f2(d.get("seed1")), f2(d.get("seed2")), f2(d.get("seed3")), f2(d.get("ensemble_0_2"))))
ad = [d["abs_diff_heldout_diff_r"] for d in reps if d.get("abs_diff_heldout_diff_r") is not None]
md += ["", "## Run-to-run noise", "",
       "%d identical (experiment, seed, fold, model) settings were run on both Delta (bf16) and ECE (fp16). "
       "Held-out diff r differed by median %.2f, max %.2f; see replicates.csv." % (len(ad), np.median(ad), max(ad)), ""]
with open(os.path.join(OUT, "tables.md"), "w") as fh:
    fh.write("\n".join(md) + "\n")
print("wrote", sorted(os.listdir(OUT)))
