"""Regenerate three CNN summary figures for the contrast-weighted fold run.

The parent-signal and identical-DNA panels use held-out DMR annotations from
one fold. Accuracy compares matched fold-0 A/B checkpoints to the new C model.
This is an exploratory single-fold comparison, not a cross-validation summary.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/imprint-matplotlib")
import torch

from models.cnn.model import CNNEncoder, encode_sequences, restore_imprinting_model
from models.common.imprinting import SequenceMethylationModel
from models.common.regions import RegionLayout, build_records, extract_strain_windows, strain_for
from models.cnn.plot_heldout_regions import locus_contrasts

CONDITIONS = ("A_sequence_only", "B_sequence_plus_parent", "C_baseline_imprinting")


def load_counts(path):
    return {(cross, chrom, pos): tuple(value)
            for cross, chrom, pos, value in json.loads(path.read_text())}


def restore(checkpoint_path, condition):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if condition == CONDITIONS[2]:
        model = restore_imprinting_model(ckpt)
    else:
        enc, head = cfg["encoder_config"], cfg.get("head_config", {})
        model = SequenceMethylationModel(
            CNNEncoder(enc["hidden_size"], enc.get("pooling", "global_max"), enc.get("central_bases", 101)),
            condition == CONDITIONS[1], head.get("width", 256), head.get("dropout", 0.0))
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def predict_records(model, records, windows, identical=False, batch_size=128):
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            sequences = []
            for row in batch:
                if identical:
                    sequences.append(windows[(row[0], "129")])
                else:
                    sequences.append(windows[(row[0], strain_for(row[1], row[2]))])
            ids, mask = encode_sequences(sequences)
            parents = torch.tensor([row[2] for row in batch])
            predictions.extend(model(ids, mask, parents).tolist())
    return predictions


def correlation(rows):
    observed = [row["observed_difference"] for row in rows]
    predicted = [row["predicted_difference"] for row in rows]
    if len(rows) < 3 or len(set(predicted)) < 2 or len(set(observed)) < 2:
        return {"n_loci": len(rows), "pearson_r": None}
    mean_x, mean_y = sum(observed) / len(rows), sum(predicted) / len(rows)
    cov = sum((x-mean_x)*(y-mean_y) for x,y in zip(observed,predicted))
    xx = sum((x-mean_x)**2 for x in observed)
    yy = sum((y-mean_y)**2 for y in predicted)
    return {"n_loci": len(rows), "pearson_r": cov / (xx*yy)**.5}


def heldout_data(current_root, matched_root, counts_path, reference_fasta, fold):
    current_folder, matched_folder = current_root / f"fold_{fold}", matched_root / f"fold_{fold}"
    current_metrics = json.loads((current_folder / "metrics.json").read_text())
    current_cfg = current_metrics["config"]
    annotations = json.loads((current_folder / "regions.json").read_text())["dmrs"]
    sampling = current_cfg["region_sampling"]
    counts = load_counts(counts_path)
    layout = RegionLayout(annotations, current_cfg["win"], sampling["dmr_folds"], fold,
                          sampling["dmr_group_gap"])
    records, cpgs, _ = build_records(counts, layout, current_cfg["mincov"], sampling["region_size"],
        sampling["min_cpgs"], sampling["asm_delta"], sampling["background_delta"])
    records = [row for row in records if row[4] == "dmr"]
    used = {row[0] for row in records}
    actual_windows, _ = extract_strain_windows({key: idx for key, idx in cpgs.items() if idx in used},
        current_cfg["sequence"]["fasta_paths"], current_cfg["win"])
    ref_windows, _ = extract_strain_windows({key: idx for key, idx in cpgs.items() if idx in used},
        {"129": str(reference_fasta), "CAST": str(reference_fasta)}, current_cfg["win"])
    records = [row for row in records if (row[0], "129") in actual_windows and (row[0], "129") in ref_windows]
    models = {}
    for condition in CONDITIONS[:2]:
        models[condition], _ = restore(matched_folder / f"{condition}.pt", condition)
    models[CONDITIONS[2]], _ = restore(current_folder / f"{CONDITIONS[2]}.pt", CONDITIONS[2])

    real_rows, identical_rows = {}, {}
    for condition, model in models.items():
        real = predict_records(model, records, actual_windows)
        identical = predict_records(model, records, ref_windows, identical=True)
        real_rows[condition] = locus_contrasts(records, real, fold)
        if condition != CONDITIONS[0]:
            identical_rows[condition] = locus_contrasts(records, identical, fold)
    return real_rows, identical_rows, current_metrics, json.loads((matched_folder / "metrics.json").read_text())


def plot_parent_signal(rows_by_condition, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["A · sequence only", "B · parent embedding", "C · G/P heads"]
    conditions = list(CONDITIONS)
    values = [correlation(rows_by_condition[c]) for c in conditions]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    x = range(len(conditions))
    rvals = [v["pearson_r"] for v in values]
    ax.bar(x, rvals, color=["#bdbbb4", "#287cdf", "#287cdf"], width=.58)
    ax.scatter(x, rvals, s=60, color="#55534f", zorder=3)
    for i, stat in enumerate(values):
        label = "n/a" if stat["pearson_r"] is None else f"r={stat['pearson_r']:.2f}"
        ax.annotate(label, (i, rvals[i] if rvals[i] is not None else 0), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.axhline(0, color="#aaa", linewidth=1)
    ax.set_xticks(list(x), names)
    ax.set_ylabel("Pearson r: predicted vs observed mother − father")
    ax.set_ylim(min(-.25, min(v for v in rvals if v is not None)-.15),
                max(.75, max(v for v in rvals if v is not None)+.2))
    ax.set_title("Held-out parental signal · fold 0 · one point per model")
    ax.text(.99, .98, "13 held-out DMR annotations\nNo shuffled-label retraining control in this run",
            transform=ax.transAxes, va="top", ha="right", color="#555")
    ax.spines[["top", "right"]].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return values


def plot_identical_control(real_rows, identical_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions = [CONDITIONS[1], CONDITIONS[2]]
    names = ["B · parent embedding", "C · G/P heads"]
    real = [correlation(real_rows[c])["pearson_r"] for c in conditions]
    same = [correlation(identical_rows[c])["pearson_r"] for c in conditions]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    positions = [0, 1]
    width = .34
    ax.bar([p-width/2 for p in positions], real, width, label="129 vs CAST sequence", color="#287cdf")
    ax.bar([p+width/2 for p in positions], same, width, label="Identical mm9 DNA for both copies", color="#f26531")
    ax.scatter([p-width/2 for p in positions], real, s=55, color="#55534f", zorder=3)
    ax.scatter([p+width/2 for p in positions], same, s=55, color="#55534f", zorder=3)
    for xs, vals in (([p-width/2 for p in positions], real), ([p+width/2 for p in positions], same)):
        for x, value in zip(xs, vals):
            ax.annotate("n/a" if value is None else f"r={value:.2f}", (x, value or 0),
                        xytext=(0, 8), textcoords="offset points", ha="center")
    ax.axhline(0, color="#aaa", linewidth=1)
    ax.set_xticks(positions, names)
    ax.set_ylabel("Pearson r: predicted vs observed mother − father")
    finite = [v for v in real+same if v is not None]
    ax.set_ylim(min(-.25, min(finite)-.15), max(.75, max(finite)+.2))
    ax.set_title("Identical-DNA control · held-out fold 0")
    ax.text(.99, .98, "Same sequence is supplied to both parental copies;\nobserved targets are unchanged",
            transform=ax.transAxes, va="top", ha="right", color="#555")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"real_strain_sequence_r": real, "identical_mm9_sequence_r": same}


def plot_accuracy(current_metrics, matched_metrics, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = {**matched_metrics, "C_baseline_imprinting": current_metrics["C_baseline_imprinting"]}
    conditions = list(CONDITIONS)
    labels = ["A · sequence only", "B · parent embedding", "C · G/P heads"]
    sets = [("DMR loci", "dmr"), ("Chr19", "test_chr19")]
    colors = ["#bdbbb4", "#287cdf", "#f26531"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained", sharey=True)
    output = {}
    for ax, (set_label, key) in zip(axes, sets):
        vals = []
        majority = None
        for condition in conditions:
            result = metrics[condition][key]["diagnostics"]
            vals.append(result["methylation_accuracy"])
            majority = result["methylation_majority_class_accuracy"]
        xs = list(range(len(conditions)))
        ax.bar(xs, vals, color=colors, width=.62)
        ax.scatter(xs, vals, color="#55534f", zorder=3, s=45)
        ax.axhline(majority, color="#666", linestyle="--", linewidth=1,
                   label=f"majority-class baseline ({majority:.2f})")
        for x, value in zip(xs, vals):
            ax.annotate(f"{value:.3f}", (x, value), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(xs, labels, rotation=18, ha="right")
        ax.set_title(set_label)
        ax.set_ylim(.35, 1.02)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        output[key] = {c: v for c, v in zip(conditions, vals)}
    axes[0].set_ylabel("Per-allele methylation accuracy (fraction ≥0.5 classified high)")
    fig.suptitle("Overall methylation accuracy · fold 0 · single matched split")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-run", type=Path, default=Path("genetic_data/runs/cnn_contrast_repair_02"))
    parser.add_argument("--matched-run", type=Path, default=Path("genetic_data/runs/cnn_selection_repair_01"))
    parser.add_argument("--counts", type=Path, default=Path("analyses/cnn_01/dmr_counts.json"))
    parser.add_argument("--reference-fasta", type=Path, default=Path("genetic_data/ref/mm9.fa"))
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    real_rows, identical_rows, current_metrics, matched_metrics = heldout_data(
        args.current_run, args.matched_run, args.counts, args.reference_fasta, args.fold)
    paths = {
        "heldout_parent_signal": args.out_dir / "fig1_heldout_parent_signal_new_data.png",
        "identical_dna_control": args.out_dir / "fig3_identical_dna_control_new_data.png",
        "overall_accuracy": args.out_dir / "fig4_overall_accuracy_new_data.png",
    }
    results = {
        "fold": args.fold,
        "heldout_loci": len(real_rows[CONDITIONS[2]]),
        "heldout_locus_contrasts": real_rows,
        "identical_dna_locus_contrasts": identical_rows,
        "parent_signal": plot_parent_signal(real_rows, paths["heldout_parent_signal"]),
        "identical_dna": plot_identical_control(real_rows, identical_rows, paths["identical_dna_control"]),
        "accuracy": plot_accuracy(current_metrics, matched_metrics, paths["overall_accuracy"]),
        "provenance": {"current_run": str(args.current_run), "matched_run_for_A_B": str(args.matched_run),
                       "counts": str(args.counts), "reference_fasta": str(args.reference_fasta),
                       "note": "One fold only; A/B come from the matched no-contrast run, C from the contrast-weighted run."},
    }
    for name, path in paths.items():
        results[name + "_path"] = str(path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sidecar = args.out_dir / "new_run_summary_plots.json"
    sidecar.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("Wrote", *paths.values(), sidecar)


if __name__ == "__main__":
    main()
