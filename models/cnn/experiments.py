"""Matched, single-factor CNN experiments. One invocation trains one fold/seed."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics

from .cross_validate import run_fold, summarize, CONDITIONS

# All variants share inner validation and threshold selection. Only the listed
# factors change relative to reference; combined is deliberately not an ablation.
BASE = dict(VALIDATION='1', BALANCE_DIRECTION='0', HEAD_WIDTH='256', HEAD_DROPOUT='0',
            WEIGHT_DECAY='.01', CONTRAST_WEIGHT='0', LOW_METHYLATION_WEIGHT='1',
            CNN_POOLING='global_max', CENTRAL_BASES='101', VALIDATION_PCT='20',
            VALIDATION_BLOCK='1000000', VAL_EVERY='100', PATIENCE='5', MIN_DELTA='0',
            MIN_RECALL='.8', MIN_PRECISION='.5', VAL_SCORE='balanced', SELECT_AFTER='.1', STOP_AFTER='.5')
VARIANTS = {
    'reference': {},
    'direction': dict(BALANCE_DIRECTION='1'),
    'small_head': dict(HEAD_WIDTH='64'),
    'dropout': dict(HEAD_DROPOUT='.2'),
    'weight_decay': dict(WEIGHT_DECAY='.05'),
    'contrast': dict(CONTRAST_WEIGHT='.25'),
    'weight2': dict(LOW_METHYLATION_WEIGHT='2'),
    'pooling': dict(CNN_POOLING='central_global'),
    'combined': dict(BALANCE_DIRECTION='1', HEAD_WIDTH='64', HEAD_DROPOUT='.2',
                     WEIGHT_DECAY='.05', CONTRAST_WEIGHT='.25', CNN_POOLING='central_global'),
}


@contextmanager
def environment(settings):
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_experiment(out, variant, seed, fold, folds=5, width=64, epochs=1.0):
    settings = dict(BASE, **VARIANTS[variant])
    settings.update(SEED=str(seed), HIDDEN_SIZE=str(width), EPOCHS=str(epochs))
    with environment(settings):
        return run_fold(Path(out) / variant / f'seed_{seed}', fold, folds)


def summarize_experiments(out, variants, seeds, folds=5):
    """Report paired differences without treating repeated chr19 as independent."""
    out = Path(out)
    summaries, runs = {}, {}
    reference_config = None
    for variant in variants:
        summaries[variant] = {}
        runs[variant] = []
        for seed in seeds:
            root = out / variant / f'seed_{seed}'
            summaries[variant][str(seed)] = summarize(root, folds)
            for fold in range(folds):
                run = json.loads((root / f'fold_{fold}' / 'metrics.json').read_text())
                cfg = run['config']
                if cfg.get('seed') != seed:
                    raise ValueError('Seed metadata mismatch')
                # Match data, budgets and model width across variants. Variant
                # factors are intentionally excluded; each seed root is checked
                # more strictly by cross_validate.summarize.
                comparable = {k: cfg[k] for k in ('win', 'train_pct', 'mincov', 'epochs', 'batch',
                              'encoder_lr', 'head_lr', 'sequence', 'maxtrain', 'maxtest')}
                comparable['width'] = cfg['encoder_config']['hidden_size']
                comparable['validation'] = {k:v for k,v in cfg['validation'].items() if k not in ('dmr_fold','n_records')}
                comparable['sampling'] = {k:v for k,v in cfg['region_sampling'].items()
                    if k not in ('dmr_fold','seed','training_pools','window_qc','balance_direction','imprinted_sampling')}
                comparable['detection'] = {k:v for k,v in cfg['imprinting_detection'].items() if k != 'n_negative_regions'}
                if reference_config is None:
                    reference_config = comparable
                elif comparable != reference_config:
                    raise ValueError('Unmatched data/training budget/validation configuration')
                runs[variant].append(run)
    deltas = {}
    if 'reference' in runs:
        for variant in variants:
            if variant == 'reference':
                continue
            deltas[variant] = {}
            for condition in CONDITIONS:
                values = {}
                for split, metric in [('dmr', 'dmr_mae'), ('dmr', 'imprinting_direction_accuracy'),
                                      ('test_chr19', 'methylation_macro_f1'), ('test_chr19', 'methylation_false_positive_rate'),
                                      ('imprinting_detection', 'imprinting_auprc'), ('imprinting_detection', 'imprinting_f1')]:
                    differences = []
                    for a,b in zip(runs[variant], runs['reference']):
                        x,y = a[condition][split]['diagnostics'][metric], b[condition][split]['diagnostics'][metric]
                        differences.append(x-y if x is not None and y is not None else None)
                    valid = [x for x in differences if x is not None]
                    values[f'{split}.{metric}'] = dict(per_seed_fold=differences,
                        mean=statistics.mean(valid) if valid else None, n=len(valid))
                deltas[variant][condition] = values
    result = dict(variants=variants, seeds=seeds, folds=folds, summaries=summaries,
                  paired_difference_from_reference=deltas,
                  caution='Descriptive paired comparisons only; repeated chr19 and overlapping training sets are not independent. Select settings with inner validation, not outer results.')
    (out / 'experiments.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'summarize'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--variant', choices=VARIANTS, default='reference')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--epochs', type=float, default=1)
    args = parser.parse_args()
    if args.action == 'run':
        run_experiment(args.out, args.variant, args.seed, args.fold, args.folds, args.width, args.epochs)
    else:
        summarize_experiments(args.out, args.variants, args.seeds, args.folds)


if __name__ == '__main__':
    main()
