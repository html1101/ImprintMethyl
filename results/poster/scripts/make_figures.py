"""Poster figures for ImprintMethyl (reads the CSVs written by collect_results.py).

Usage: python make_figures.py <data_dir> <figure_dir>
Writes a PNG (300 dpi) and a PDF (vector) of each figure. No titles are baked in, so the poster can set its own;
suggested titles and captions are in results/poster/README.md.
Colors: blue / orange / aqua are categorical slots validated together for color-vision deficiency;
gray marks controls and baselines. Every colored series is also labeled in text.
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DATA, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE, TINT = "#e1e0d9", "#c3c2b7", "#ffffff", "#f3f2ee"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CONTROL = AXIS
plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 9.5, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False, "legend.fontsize": 9.5, "xtick.major.size": 0, "ytick.major.size": 0,
    "pdf.fonttype": 42, "axes.unicode_minus": True,
})
MAIN_NAMES = {"A": "A: sequence only", "B": "B: + parent embedding", "C": "C: + imprinting heads"}


def rows(name):
    with open(os.path.join(DATA, name), newline="") as fh:
        return list(csv.DictReader(fh))


SUM, SIG, REG, SEEDS, RUNS, PAR = (rows(n) for n in ("experiment_summary.csv", "significance.csv",
                                                     "heldout_dmr_regions.csv", "seeds.csv", "all_runs.csv",
                                                     "parent_breakdown.csv"))


def num(x):
    return float(x) if x not in ("", None) else np.nan


def summary(exp, cond, seed="0"):
    return next(r for r in SUM if r["experiment"] == exp and r["condition"] == cond and r["seed"] == seed)


def significance(exp, cond, seed="0"):
    return next(r for r in SIG if r["experiment"] == exp and r["condition"] == cond and r["seed"] == seed)


def fold_values(exp, cond, key="heldout_diff_r", seed="0"):
    rs = [r for r in RUNS if r["experiment"] == exp and r["condition"] == cond and r["seed"] == seed
          and r["primary"] == "1"]
    return [num(r[key]) for r in sorted(rs, key=lambda r: int(r["fold"]))]


def ptext(p):
    p = float(p)
    return "p < 0.001" if p < 0.001 else ("p = %.3f" % p if p < 0.095 else "p = %.2f" % p)


def frame(ax, grid="y"):
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.6)
    ax.spines["bottom"].set_color(AXIS)


def bars(ax, xs, means, folds, colors, width=0.62, labels=None, label_size=9.5):
    """Bars = mean over folds; small dots = individual folds (fold 0..4 left to right)."""
    ax.bar(xs, means, width=width, color=colors, edgecolor=SURFACE, linewidth=1.5, zorder=2)
    for x, fv in zip(xs, folds):
        fv = [v for v in fv if not np.isnan(v)]
        if fv:
            jit = np.linspace(-width * 0.27, width * 0.27, len(fv)) if len(fv) > 1 else np.zeros(1)
            ax.scatter(x + jit, fv, s=18, color=INK2, edgecolor=SURFACE, linewidth=0.7, zorder=3)
    if labels:
        for x, m, fv, lab in zip(xs, means, folds, labels):
            top = max([m] + [v for v in fv if not np.isnan(v)])
            ax.text(x, top + 0.025, lab, ha="center", va="bottom", fontsize=label_size, color=INK, linespacing=1.1)
    ax.axhline(0, color=AXIS, linewidth=0.9, zorder=1)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


FOLD_KEY = [Patch(color=BLUE, label="Mean of 5 folds"),
            Line2D([], [], marker="o", linestyle="", color=INK2, markeredgecolor=SURFACE, markersize=5,
                   label="One fold")]
DIFF_LABEL = "Held-out regions: diff r\n(predicted vs observed mother − father)"


# 1 ------------------------------------------------------------------ headline
def fig1():
    items = [("main", "A", "A\nsequence only"), ("main", "B", "B\n+ parent\nembedding"),
             ("main", "C", "C\n+ imprinting\nheads"), ("shuffled", "B", "B, parent\nlabels\nshuffled"),
             ("shuffled", "C", "C, parent\nlabels\nshuffled")]
    xs = [0, 1, 2, 3.4, 4.4]
    means = [num(summary(e, c)["heldout_diff_r_mean"]) for e, c, _ in items]
    folds = [fold_values(e, c) for e, c, _ in items]
    labels = ["%.2f\n%s" % (m, ptext(significance(e, c)["p"])) for (e, c, _), m in zip(items, means)]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    frame(ax)
    bars(ax, xs, means, folds, [CONTROL, BLUE, BLUE, CONTROL, CONTROL], labels=labels)
    ax.axvline(2.7, color=GRID, linewidth=0.9, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([t for *_, t in items])
    ax.set_ylabel(DIFF_LABEL)
    ax.set_ylim(-0.25, 0.95)
    ax.text(0.995, 0.985, "Bars: mean of 5 folds\nDots: individual folds", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=INK2, linespacing=1.3)
    save(fig, "fig1_heldout_parent_signal")


# 2 ------------------------------------------------------------------ every held-out region
def fig2():
    x = np.array([num(r["observed_mat_minus_pat"]) for r in REG])
    y = np.array([num(r["pred_C_ensemble"]) for r in REG])
    par = [r["published_methylated_parent"] for r in REG]
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    frame(ax, grid=None)
    xl, yl = (-0.95, 1.0), (-0.22, 0.78)
    ax.fill_between([0, xl[1]], 0, yl[1], color=TINT, zorder=0, linewidth=0)
    ax.fill_between([xl[0], 0], yl[0], 0, color=TINT, zorder=0, linewidth=0)
    ax.text(xl[1] - 0.02, yl[1] - 0.02, "right direction", ha="right", va="top", fontsize=9, color=MUTED)
    ax.text(xl[0] + 0.02, yl[0] + 0.02, "right direction", ha="left", va="bottom", fontsize=9, color=MUTED)
    ax.axhline(0, color=AXIS, linewidth=0.9, zorder=1)
    ax.axvline(0, color=AXIS, linewidth=0.9, zorder=1)
    br = {r["methylated_parent"]: r for r in PAR
          if r["experiment"] == "main" and r["seed"] == "ensemble 0-2" and r["condition"] == "C"}
    for p, col, who in (("maternal", BLUE, "Mother's copy methylated"), ("paternal", ORANGE, "Father's copy methylated")):
        i = [k for k, q in enumerate(par) if q == p]
        ax.scatter(x[i], y[i], s=34, color=col, edgecolor=SURFACE, linewidth=1.0, zorder=3,
                   label="%s: %s of %s predicted right" % (who, br[p]["dir_ok"], br[p]["n_loci"]))
    notes = {"Impact": (-0.03, 0.0, "right"), "Snurf/Snrpn": (-0.03, 0.0, "right"),
             "Airn/Igf2r": (-0.03, 0.012, "right"), "Dlk1-Gtl2 IG": (0.03, 0.0, "left"),
             "Gtl2": (0.03, 0.0, "left"), "H19 ICR": (0.0, -0.04, "center")}
    for r in REG:
        if r["locus"] in notes:
            dx, dy, ha = notes[r["locus"]]
            ax.text(num(r["observed_mat_minus_pat"]) + dx, num(r["pred_C_ensemble"]) + dy,
                    r["locus"].replace("-", "–"), ha=ha, va="center", fontsize=8.5, color=INK2, zorder=4)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel("Observed mother − father methylation (average over the region)")
    ax.set_ylabel("Predicted mother − father methylation\n(model C, average of 3 seeds)")
    ax.legend(loc="upper left", handletextpad=0.3)
    save(fig, "fig2_every_heldout_region")


# 3 ------------------------------------------------------------------ identical DNA (no SNPs)
def fig3():
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    frame(ax)
    w = 0.36
    for gi, c in enumerate(("B", "C")):
        for k, (exp, col) in enumerate((("main", BLUE), ("ref", ORANGE))):
            x = gi + (k - 0.5) * (w + 0.05)
            m = num(summary(exp, c)["heldout_diff_r_mean"])
            bars(ax, [x], [m], [fold_values(exp, c)], [col], width=w,
                 labels=["%.2f\n%s" % (m, ptext(significance(exp, c)["p"]))])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([MAIN_NAMES["B"], MAIN_NAMES["C"]])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.25, 1.0)
    ax.set_ylabel(DIFF_LABEL)
    ax.legend(handles=[Patch(color=BLUE, label="Real strain DNA for each copy (129 vs CAST, with SNPs)"),
                       Patch(color=ORANGE, label="Identical DNA for both copies (mm9 reference, no SNPs)"),
                       FOLD_KEY[1]], loc="upper left")
    save(fig, "fig3_identical_dna_control")


# 4 ------------------------------------------------------------------ overall accuracy vs baselines
def fig4():
    items = [("baseline", "ridge_cpg_gc", "", "Ridge regression: CpG / GC content", MUTED),
             ("random_init", "A", "0", "DNABERT-2 trained from scratch (A)", MUTED),
             ("baseline", "ridge_kmer4_cpg_gc", "", "Ridge regression: 4-mers + CpG / GC", MUTED),
             ("frozen", "A", "0", "DNABERT-2 pretrained, frozen (A)", MUTED),
             ("main", "A", "0", "DNABERT-2 fine-tuned: A", BLUE),
             ("main", "B", "0", "DNABERT-2 fine-tuned: B", BLUE),
             ("main", "C", "0", "DNABERT-2 fine-tuned: C", BLUE)]
    vals = [(num(summary(e, c, s)["chr19_r_mean"]), fold_values(e, c, "chr19_r", s), lab, col)
            for e, c, s, lab, col in items]
    vals.sort(key=lambda v: v[0])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    frame(ax, grid="x")
    ax.spines["bottom"].set_visible(False)
    for i, (m, fv, lab, col) in enumerate(vals):
        ax.hlines(i, min(fv), max(fv), color=col, linewidth=2, zorder=2)
        ax.scatter([m], [i], s=60, color=col, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.text(max(fv) + 0.003, i, "%.3f" % m, va="center", ha="left", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([v[2] for v in vals], fontsize=10)
    ax.set_xlim(0.665, 0.775)
    ax.set_xlabel("Held-out chromosome 19: Pearson r (predicted vs observed methylation)")
    save(fig, "fig4_overall_accuracy")


# 5 ------------------------------------------------------------------ more training: seen vs unseen regions
def fig5():
    groups = [("main", "Main\n5% of genome\n1 epoch"), ("ep3", "Longer\n5% of genome\n3 epochs"),
              ("big", "4× data\n20% of genome\n2 epochs")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    w = 0.36
    for ax, c in zip(axes, ("B", "C")):
        frame(ax)
        ticks = []
        for gi, (exp, glab) in enumerate(groups):
            s = summary(exp, c)
            tr, ho = num(s["train_dmr_diff_r_mean"]), num(s["heldout_diff_r_mean"])
            bars(ax, [gi - (w + 0.05) / 2], [tr], [[]], [ORANGE], width=w, labels=["%.2f" % tr])
            bars(ax, [gi + (w + 0.05) / 2], [ho], [fold_values(exp, c)], [BLUE], width=w, labels=["%.2f" % ho])
            ticks.append("%s\nchr19 r %.3f" % (glab, num(s["chr19_r_mean"])))
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks, fontsize=9.5)
        ax.set_title(MAIN_NAMES[c], loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(-0.3, 1.12)
    axes[0].set_ylabel("diff r (predicted vs observed mother − father)")
    fig.legend(handles=[Patch(color=ORANGE, label="Training regions (seen in training)"),
                        Patch(color=BLUE, label="Held-out regions (never seen)"), FOLD_KEY[1]],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    save(fig, "fig5_more_training")


# 6 ------------------------------------------------------------------ window size
def fig6():
    wins = [("win200", "200 bp"), ("win500", "500 bp"), ("main", "1 kb\n(main)"), ("win2000", "2 kb")]
    x = np.arange(len(wins))
    acc = [num(summary(e, "C")["chr19_r_mean"]) for e, _ in wins]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    frame(ax)
    ax.plot(x, acc, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
            zorder=3, label="Overall accuracy: chr19 r (model C)")
    ends = [(acc[-1], "chr19 r (C)")]
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                      label="Overall accuracy: chr19 r (model C)")]
    for c, col, off in (("B", ORANGE, -0.06), ("C", AQUA, 0.06)):
        m = [num(summary(e, c)["heldout_diff_r_mean"]) for e, _ in wins]
        sd = [num(summary(e, c)["heldout_diff_r_sd"]) for e, _ in wins]
        ax.errorbar(x + off, m, yerr=sd, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, elinewidth=1, capsize=0, zorder=3)
        handles.append(Line2D([], [], color=col, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                              label="Parent signal: held-out diff r (model %s); bars = ± sd over 5 folds" % c))
        ends.append((m[-1], "diff r (%s)" % c))
    placed = []  # spread end labels that would overlap
    for yv, lab in sorted(ends):
        if placed and yv - placed[-1][0] < 0.045:
            yv = placed[-1][0] + 0.045
        placed.append((yv, lab))
    for yv, lab in placed:
        ax.text(x[-1] + 0.16, yv, lab, va="center", ha="left", fontsize=9.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in wins])
    ax.set_xlim(-0.3, 3.75)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Pearson r")
    ax.set_xlabel("DNA window around each CpG")
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    save(fig, "fig6_window_size")


# 7 ------------------------------------------------------------------ seeds by fold
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    for ax, c in zip(axes, ("B", "C")):
        frame(ax)
        rs = sorted([r for r in SEEDS if r["condition"] == c], key=lambda r: int(r["fold"]))
        for i, r in enumerate(rs):
            sv = [num(r["seed%d" % s]) for s in range(4)]
            ax.scatter(i - 0.2 + np.linspace(0, 0.24, 4), sv, s=20, color=MUTED, edgecolor=SURFACE, linewidth=0.7,
                       zorder=3)
            ax.scatter([i + 0.2], [num(r["ensemble_0_2"])], marker="D", s=40, color=BLUE, edgecolor=SURFACE,
                       linewidth=1.0, zorder=4)
        ax.axhline(0, color=AXIS, linewidth=0.9, zorder=1)
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels(["Fold %s\n%s regions" % (r["fold"], r["loci"]) for r in rs], fontsize=9.5)
        ax.set_title(MAIN_NAMES[c], loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylabel("Held-out diff r")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color=MUTED, markeredgecolor=SURFACE, markersize=6,
                               label="Single training seed (seeds 0–3)"),
                        Line2D([], [], marker="D", linestyle="", color=BLUE, markeredgecolor=SURFACE, markersize=6,
                               label="Average of seeds 0–2 (ensemble)")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, "fig7_seeds_by_fold")


for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
    f()
