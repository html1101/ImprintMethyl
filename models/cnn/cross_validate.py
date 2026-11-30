"""Run isolated CNN fold jobs and summarize variation across complete runs."""
import argparse
import json
import os
from pathlib import Path
import statistics

CONDITIONS = ('A_sequence_only', 'B_sequence_plus_parent', 'C_baseline_imprinting')
METRICS = ('mse', 'methylation_accuracy', 'methylation_balanced_accuracy',
           'methylation_majority_class_accuracy', 'dmr_mae',
           'imprinting_direction_accuracy', 'g_spearman', 'p_spearman',
           'methylation_false_positive_rate', 'methylation_sensitivity')


def run_fold(root, architecture, fold, folds):
    from models.common.training import run
    from models.cnn.model import CNNBackend
    if folds < 2 or not 0 <= fold < folds:
        raise ValueError('Invalid fold configuration')
    destination = Path(root) / architecture / f'fold_{fold}'
    # Never mix checkpoints/logs from different experiments or overwrite a run.
    destination.mkdir(parents=True, exist_ok=False)
    settings = dict(OUT=str(destination), DMR_FOLDS=str(folds), DMR_FOLD=str(fold))
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        return run(CNNBackend(architecture))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summarize(root, folds=5, architectures=('legacy', 'context')):
    """Equal-fold means and sample SD, not pooled independent-test estimates.

    Chr19 is the same test chromosome across folds, and any chr19 DMRs are
    always held out. Do not pool these repeated predictions as independent data.
    """
    summary = {'folds': folds, 'aggregation': 'equal-fold mean and sample standard deviation',
               'caution': 'Chr19 and any chr19 DMRs are repeated across folds; fold SD is not a confidence interval.',
               'architectures': {}}
    reference = None
    for architecture in architectures:
        runs = []
        for fold in range(folds):
            path = Path(root) / architecture / f'fold_{fold}' / 'metrics.json'
            run = json.loads(path.read_text())  # Missing jobs must not silently disappear.
            config = run['config']
            sampling = config['region_sampling']
            if sampling['dmr_fold'] != fold or sampling['dmr_folds'] != folds:
                raise ValueError(f'Fold metadata mismatch: {path}')
            if config['encoder_config']['architecture'] != architecture:
                raise ValueError(f'Architecture mismatch: {path}')
            # Compare training settings, allowing only fold-dependent counts/pools
            # and the architecture to change. Device does not define the split.
            comparable = {k: config[k] for k in ('win', 'train_pct', 'mincov', 'epochs', 'batch',
                                                'encoder_lr', 'head_lr', 'sequence')}
            comparable['width'] = config['encoder_config']['hidden_size']
            comparable['region_sampling'] = {k: v for k, v in sampling.items()
                                             if k not in ('dmr_fold', 'training_pools', 'window_qc')}
            if reference is None:
                reference = comparable
            elif comparable != reference:
                raise ValueError(f'Inconsistent experiment settings: {path}')
            runs.append(run)
        results = {}
        for condition in CONDITIONS:
            results[condition] = {}
            for split in ('test_chr19', 'dmr'):
                rows = [dict(r[condition][split], **r[condition][split]['diagnostics']) for r in runs]
                for row in rows:
                    fp, tn = row.get('methylation_fp', 0), row.get('methylation_tn', 0)
                    tp, fn = row.get('methylation_tp', 0), row.get('methylation_fn', 0)
                    row['methylation_false_positive_rate'] = fp / (fp + tn) if fp + tn else None
                    row['methylation_sensitivity'] = tp / (tp + fn) if tp + fn else None
                values = {}
                for metric in METRICS:
                    observed = [row.get(metric) for row in rows]
                    valid = [v for v in observed if v is not None]
                    values[metric] = dict(per_fold=observed, n_folds=len(valid),
                                          mean=statistics.mean(valid) if valid else None,
                                          std=statistics.stdev(valid) if len(valid) > 1 else None)
                # Confusion counts allow inspecting specificity without losing
                # the denominators; report separately for each fold.
                values['confusion_per_fold'] = [{k: row.get(k) for k in
                    ('methylation_tp', 'methylation_tn', 'methylation_fp', 'methylation_fn', 'dmr_n_loci')}
                    for row in rows]
                results[condition][split] = values
        summary['architectures'][architecture] = results
    target = Path(root) / 'cross_validation.json'
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'summarize'))
    parser.add_argument('--out', required=True, help='New experiment root, containing architecture/fold_N subdirectories')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--architecture', choices=('legacy', 'context'))
    args = parser.parse_args()
    if args.action == 'run':
        if args.fold is None or args.architecture is None:
            parser.error('run requires --fold and --architecture')
        run_fold(args.out, args.architecture, args.fold, args.folds)
    else:
        summarize(args.out, args.folds, (args.architecture,) if args.architecture else ('legacy', 'context'))
        print(Path(args.out) / 'cross_validation.json')


if __name__ == '__main__':
    main()
