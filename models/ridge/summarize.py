"""Summarize completed conventional-feature folds without selecting on test scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from .compare import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', required=True)
    args = p.parse_args()
    root = Path(args.runs)
    folders = [root/f'fold_{i}' for i in range(5)]
    results = [json.loads((f/'metrics.json').read_text()) for f in folders]
    summary = {}
    for model in results[0]:
        rows = [r[model] for r in results]
        metrics = dict(
            dmr_allele_mse=[r['dmr']['mse'] for r in rows],
            dmr_locus_mae=[r['dmr']['diagnostics']['dmr_mae'] for r in rows],
            dmr_direction_accuracy=[r['dmr']['dmr_pred_direction_matches_published']/r['dmr']['dmr_loci'] for r in rows],
            detection_auroc=[r['imprinting_detection']['region_detection']['fixed_0.1']['all']['auroc'] for r in rows],
            detection_ap=[r['imprinting_detection']['region_detection']['fixed_0.1']['all']['average_precision'] for r in rows])
        summary[model] = {k:dict(mean=float(np.mean(v)), per_fold=v) for k,v in metrics.items()}
        summary[model]['alphas'] = [r['alpha'] for r in rows]
    comparisons = {mode:compare(root, 'conventional__'+mode, 'conventional__interaction')
                   for mode in ('sequence', 'parent')}
    payload = dict(fold_means=summary, comparisons=comparisons,
                   conclusion='Conventional baseline measured; pretrained transfer remains untested without matched frozen pretrained/random probes.')
    (root/'analysis.json').write_text(json.dumps(payload, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['Sequence', '+ parent', '+ interactions']
    names = ['conventional__'+s for s in ('sequence','parent','interaction')]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    for ax, metric, title in zip(axes, ('dmr_locus_mae','detection_auroc'),
                               ('Held-out DMR locus MAE ↓', 'Imprinting detection AUROC ↑')):
        for i, name in enumerate(names):
            values = summary[name][metric]['per_fold']
            ax.scatter([i]*5, values, s=28, color='#356b91', alpha=.75)
            ax.plot([i-.22,i+.22], [np.mean(values)]*2, color='#152c40', linewidth=3)
        ax.set_xticks(range(3), labels)
        ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[1].axhline(.5, color='gray', linestyle='--', linewidth=1)
    fig.suptitle('Conventional-feature ridge: five outer DMR folds\nDots = folds; bars = equal-fold means (not confidence intervals)', fontsize=11)
    fig.savefig(root/'baseline_results.png', dpi=180)
    print(json.dumps({k:{m:v['mean'] for m,v in vals.items() if m!='alphas'} for k,vals in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
