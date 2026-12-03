"""Run isolated CNN fold jobs and summarize variation across complete runs."""
import argparse
import json
import os
from pathlib import Path
import statistics

CONDITIONS = ('A_sequence_only', 'B_sequence_plus_parent', 'C_baseline_imprinting')
METRICS = ('mse', 'methylation_accuracy', 'methylation_balanced_accuracy',
           'methylation_majority_class_accuracy', 'dmr_mae',
           'imprinting_direction_accuracy', 'imprinting_direction_balanced_accuracy', 'g_spearman', 'p_spearman',
           'methylation_false_positive_rate', 'methylation_sensitivity',
           'methylation_precision', 'methylation_recall', 'methylation_f1',
           'methylation_f1_low', 'methylation_macro_f1', 'methylation_mcc', 'methylation_specificity',
           'imprinting_auroc', 'imprinting_auprc', 'imprinting_precision',
           'imprinting_recall', 'imprinting_f1', 'imprinting_f1_low', 'imprinting_macro_f1',
           'imprinting_specificity',
           'imprinting_false_positive_rate', 'imprinting_mcc',
           'classification_n_positive', 'classification_n_negative',
           'classification_positive_fraction')


def run_fold(root, fold, folds=5):
    from models.common.training import run
    from models.cnn.model import CNNBackend
    if folds < 2 or not 0 <= fold < folds:
        raise ValueError('Invalid fold configuration')
    destination = Path(root) / f'fold_{fold}'
    # Never mix checkpoints/logs from different experiments or overwrite a run.
    destination.mkdir(parents=True, exist_ok=False)
    settings = dict(OUT=str(destination), DMR_FOLDS=str(folds), DMR_FOLD=str(fold))
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        return run(CNNBackend())
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summarize(root, folds=5):
    """Equal-fold means and sample SD, not pooled independent-test estimates.

    Chr19 is the same test chromosome across folds, and any chr19 DMRs are
    always held out. Do not pool these repeated predictions as independent data.
    """
    summary = {'folds': folds, 'aggregation': 'equal-fold mean and sample standard deviation',
               'caution': 'Chr19 and any chr19 DMRs are repeated across folds; fold SD is not a confidence interval.',
               'architectures': {}}
    reference = None
    if folds < 2:
        raise ValueError('Require at least two folds')
    source = Path(root)
    # Read old nested legacy runs without changing their saved layout. Never
    # combine a partial new flat run with folds from the historical directory.
    if not any(source.glob('fold_*')) and (source / 'legacy').is_dir():
        source = source / 'legacy'
    architecture = None
    runs = []
    for fold in range(folds):
        path = source / f'fold_{fold}' / 'metrics.json'
        run = json.loads(path.read_text())  # Missing jobs must not silently disappear.
        config = run['config']
        sampling = config['region_sampling']
        if sampling['dmr_fold'] != fold or sampling['dmr_folds'] != folds:
            raise ValueError(f'Fold metadata mismatch: {path}')
        if architecture is None:
            architecture = config['encoder_config']['architecture']
        if config['encoder_config']['architecture'] != architecture:
            raise ValueError(f'Architecture mismatch: {path}')
        # Compare training settings, allowing fold-dependent counts/pools
        # to change. Device does not define the split.
        comparable = {k: config[k] for k in ('win', 'train_pct', 'mincov', 'epochs', 'batch',
                                            'encoder_lr', 'head_lr', 'sequence')}
        comparable['loss_config'] = config.get('loss_config')
        comparable['imprinting_detection'] = {k: v for k, v in config.get('imprinting_detection', {}).items()
                                              if k != 'n_negative_regions'}
        comparable['monitoring'] = {k: config.get('monitoring', {}).get(k)
                                   for k in ('methylation_threshold', 'imprinting_threshold', 'logit_clip')}
        comparable['width'] = config['encoder_config']['hidden_size']
        comparable['encoder_config'] = config['encoder_config']
        for key in ('head_config', 'weight_decay', 'seed', 'maxtrain', 'maxtest'):
            comparable[key] = config.get(key)
        comparable['validation'] = {k:v for k,v in config.get('validation', {}).items()
                                     if k not in ('dmr_fold', 'n_records')}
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
        splits = ['test_chr19', 'dmr']
        has_detection = ['imprinting_detection' in r[condition] for r in runs]
        if any(has_detection) and not all(has_detection):
            raise ValueError('Cannot mix old and new imprinting detection evaluations')
        if all(has_detection):
            splits.append('imprinting_detection')
        for split in splits:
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
                ('methylation_tp', 'methylation_tn', 'methylation_fp', 'methylation_fn', 'dmr_n_loci',
                 'imprinting_tp', 'imprinting_tn', 'imprinting_fp', 'imprinting_fn')}
                for row in rows]
            # Preserve all operating-point and target-stratum reports per fold;
            # they have different denominators and must not be pooled as counts.
            values['operating_points_per_fold'] = [r[condition][split].get('operating_points') for r in runs]
            values['methylation_strata_per_fold'] = [r[condition][split].get('methylation_strata') for r in runs]
            results[condition][split] = values
    summary['architectures'][architecture] = results
    target = Path(root) / 'cross_validation.json'
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'summarize'))
    parser.add_argument('--out', required=True, help='Experiment root containing fold_N subdirectories')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--fold', type=int)
    args = parser.parse_args()
    if args.action == 'run':
        if args.fold is None:
            parser.error('run requires --fold')
        run_fold(args.out, args.fold, args.folds)
    else:
        summarize(args.out, args.folds)
        print(Path(args.out) / 'cross_validation.json')


if __name__ == '__main__':
    main()
