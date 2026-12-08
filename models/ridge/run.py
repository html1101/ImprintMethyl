"""Five-fold conventional-feature probe using the shared genomic split/QC code."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path
import time
import zipfile
import numpy as np
import torch
from models.common.regions import (RegionLayout, keep_site, build_records, cap_training,
    cap_evaluation, extract_strain_windows, strain_for, detection_negatives)
from models.common.selection import (cap_validation, balanced_validation_score,
    region_scores, select_thresholds, detection_report)
from models.common.evaluation import evaluate
from .model import LogitRidge, sequence_features, training_weights, FEATURE_NAMES


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def read_counts(archive, layout, train_pct):
    agg = {}
    autosomes = {f'chr{i}' for i in range(1, 20)}
    with zipfile.ZipFile(archive) as z, z.open('processed/methylation_cpg_counts_mm9.tsv.gz') as raw, \
            gzip.GzipFile(fileobj=raw) as gz, io.TextIOWrapper(gz) as fh:
        next(fh)
        for n, line in enumerate(fh, 1):
            f = line.split('\t')
            if f[2] not in autosomes:
                continue
            pos = int(f[3]) - (f[1] != 'watson')
            if keep_site(layout, f[2], pos, train_pct, 1000):
                v = agg.setdefault((f[0], f[2], pos), [0, 0, 0, 0])
                for j, col in enumerate((13, 14, 17, 18)):
                    v[j] += int(f[col])
            if n % 5_000_000 == 0:
                log('archive rows', n)
    log('retained CpG/cross counts', len(agg))
    return agg


def score(records, predictions):
    class Predictions(torch.nn.Module):
        def forward(self, ids, mask, parent):
            return torch.as_tensor(predictions[ids.numpy()], dtype=torch.float64)
    def batches(rs, bs, shuffle):
        for start in range(0, len(rs), bs):
            batch = rs[start:start+bs]
            yield (torch.arange(start, start+len(batch)), None,
                   torch.tensor([r[2] for r in batch]), None, batch)
    metrics, _ = evaluate(Predictions(), records, batches, device_type='cpu')
    metrics['mae'] = float(np.mean(np.abs(predictions - np.array([r[3] for r in records]))))
    return metrics


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config['feature_names'] = FEATURE_NAMES
    config['software'] = dict(numpy=np.__version__, torch=torch.__version__)
    config['implementation_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob('*.py')}
    config['input_files'] = {str(p):dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
        for p in [Path(args.base)/'processed/processed.zip',
                  *sorted((Path(args.base)/'ref').glob('*.fa')),
                  Path(args.base)/'ref/xie2012_imprinted_dmrs_mm9.csv']}
    config['objective'] = 'weighted clipped-logit ridge; weights sum to 1; beta0 unpenalized'
    config['sampling'] = 'equal category then region; no direction balancing or low-methylation weighting'
    config['validation'] = 'next DMR fold and 20% 1Mb background blocks; balanced shared score'
    config['foundation_question_status'] = 'requires pretrained AND random frozen embeddings'
    (out/'config.json').write_text(json.dumps(config, indent=2))
    base = Path(args.base)
    with (base/'ref/xie2012_imprinted_dmrs_mm9.csv').open() as f:
        dmrs = list(csv.DictReader(f))
    layouts = [RegionLayout(dmrs, args.win, 5, fold, validation=True) for fold in args.folds]
    # keep_site depends only on annotations and bin hash, not the selected fold.
    agg = read_counts(base/'processed/processed.zip', layouts[0], args.train_pct)
    feature_cache = {}
    embedding = {}
    embedding_provenance = {}
    for spec in args.embeddings:
        name, path = spec.split('=', 1)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in embedding or name == 'conventional':
            raise ValueError('Embedding names must be unique and not conventional')
        with np.load(path, allow_pickle=False) as f:
            hashes, values = f['sequence_sha256'].astype(str), f['embeddings']
            if len(set(hashes)) != len(hashes) or len(hashes) != len(values) or values.ndim != 2 or not np.isfinite(values).all():
                raise ValueError('Invalid embedding archive')
            embedding[name] = dict(zip(hashes, values))
            embedding_provenance[name] = dict(path=str(Path(path).resolve()),
                metadata=json.loads(str(f['metadata'])) if 'metadata' in f else None,
                shape=list(values.shape))
    (out/'embedding_provenance.json').write_text(json.dumps(embedding_provenance, indent=2))
    summaries = []
    for fold, layout in zip(args.folds, layouts):
        log('preparing fold', fold)
        records, cpgs, manifest = build_records(agg, layout)
        sets = dict(train=cap_training([r for r in records if r[4]=='train'], args.maxtrain),
                    validation=cap_validation([r for r in records if r[4]=='validation']),
                    test_chr19=cap_evaluation([r for r in records if r[4]=='test'], args.maxtest),
                    dmr=[r for r in records if r[4]=='dmr'],
                    negatives=detection_negatives(records))
        used = {r[0] for rs in sets.values() for r in rs}
        windows, qc = extract_strain_windows({k:v for k,v in cpgs.items() if v in used},
            {'129': str(base/'ref/mm9_129S1_SvImJ.fa'), 'CAST': str(base/'ref/mm9_CAST_EiJ.fa')}, args.win)
        sets = {k:[r for r in rs if (r[0], '129') in windows] for k,rs in sets.items()}
        sets['validation'] = cap_validation(sets['validation'])
        sets['negatives'] = detection_negatives(sets['negatives'])
        sets['imprinting_detection'] = sets['dmr'] + sets.pop('negatives')
        if any(not rs for rs in sets.values()):
            raise ValueError('Empty split after QC')
        folder = out/f'fold_{fold}'
        folder.mkdir()
        (folder/'regions.json').write_text(json.dumps(dict(dmrs=layout.manifest, window_qc=qc,
            regions={k:sorted({r[8] for r in rs}) for k,rs in sets.items()}), indent=2))
        log('fold sizes', {k:len(rs) for k,rs in sets.items()})
        keys = sorted(windows)
        index = {k:i for i,k in enumerate(keys)}
        hashes = [hashlib.sha256(windows[k].encode()).hexdigest() for k in keys]
        for k, h in zip(keys, hashes):
            if h not in feature_cache:
                feature_cache[h] = sequence_features(windows[k])
        conventional = np.stack([feature_cache[h] for h in hashes])
        # Export exact sequence inputs for subsequent frozen pretrained/random probes.
        np.savez_compressed(folder/'sequences.npz', sequence_sha256=np.array(hashes),
                            sequences=np.array([windows[k] for k in keys]))
        matrices = {'conventional': conventional}
        for name, lookup in embedding.items():
            missing = set(hashes)-lookup.keys()
            if missing:
                raise ValueError(f'{name}: missing {len(missing)} exact sequence embeddings')
            vectors = np.stack([lookup[h] for h in hashes])
            matrices[name] = vectors
            matrices['conventional+'+name] = np.column_stack((conventional, vectors))
        row_indices = {k:np.array([index[r[0], strain_for(r[1], r[2])] for r in rs]) for k,rs in sets.items()}
        parents = {k:np.array([r[2] for r in rs]) for k,rs in sets.items()}
        weights = training_weights(sets['train'])
        y = np.array([r[3] for r in sets['train']])
        results = {}
        positions = {v:k for k,v in cpgs.items()}
        for features, matrix in matrices.items():
            xs = {k:matrix[idx] for k,idx in row_indices.items()}
            for mode in ('sequence', 'parent', 'interaction'):
                name = features+'__'+mode
                log('fitting', fold, name)
                candidates, best = [], None
                fitted = LogitRidge(mode, args.alphas[0], args.eps).fit(xs['train'], parents['train'], y, weights)
                for alpha in args.alphas:
                    model = fitted.with_alpha(alpha)
                    pred = model.predict(xs['validation'], parents['validation'])
                    val = balanced_validation_score(sets['validation'], pred)['score']
                    candidates.append(dict(alpha=alpha, validation_score=val))
                    if best is None or val < best[0]:
                        best = val, model
                model = best[1]
                model.save(folder/(name+'.npz'))
                # Compute each sequence once per origin. This makes the exact
                # sequence-only reciprocal null immune to floating-point ranking noise.
                predictions_by_parent = np.stack([model.predict(matrix, np.full(len(matrix), p))
                                                  for p in (0, 1)])
                if mode == 'sequence':
                    predictions_by_parent[1] = predictions_by_parent[0]
                valpred = predictions_by_parent[parents['validation'], row_indices['validation']]
                thresholds = select_thresholds(region_scores(sets['validation'], valpred))
                result = dict(alpha=model.alpha, selection=candidates, thresholds=thresholds)
                with gzip.open(folder/(name+'.predictions.tsv.gz'), 'wt') as f:
                    writer = csv.writer(f, delimiter='\t')
                    writer.writerow(['split','chrom','pos','cross','parent','category','region','observed','predicted'])
                    for split in ('test_chr19', 'dmr', 'imprinting_detection'):
                        pred = predictions_by_parent[parents[split], row_indices[split]]
                        result[split] = score(sets[split], pred)
                        if mode != 'interaction':
                            # P is mathematically constant; inverse-sigmoid roundoff
                            # must not manufacture a correlation with the P target.
                            result[split]['diagnostics']['p_spearman'] = None
                            result[split]['diagnostics']['p_spearman_status'] = 'undefined_constant_imprinting_logit'
                        if split == 'imprinting_detection':
                            result[split]['region_detection'] = detection_report(sets[split], pred, thresholds)
                        for r,p in zip(sets[split], pred):
                            writer.writerow([split,*positions[r[0]],r[1],r[2],r[7],r[8],r[3],float(p)])
                results[name] = result
        (folder/'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False))
        summaries.append(dict(fold=fold, models={k:dict(alpha=v['alpha'],
            dmr_mse=v['dmr']['mse'], dmr_mae=v['dmr']['mae'],
            region_difference_mse=v['dmr']['region_difference_mse'],
            direction_correct=v['dmr'].get('dmr_pred_direction_matches_published'),
            loci=v['dmr'].get('dmr_loci'),
            detection=v['imprinting_detection']['region_detection']['fixed_0.1']['all']) for k,v in results.items()}))
        (out/'summary.json').write_text(json.dumps(summaries, indent=2))
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='genetic_data')
    p.add_argument('--out', required=True)
    p.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--win', type=int, default=1000)
    p.add_argument('--train-pct', type=int, default=5)
    p.add_argument('--maxtrain', type=int, default=400000)
    p.add_argument('--maxtest', type=int, default=40000)
    p.add_argument('--alphas', nargs='+', type=float, default=[1e-4, .001, .01, .1, 1, 10, 100, 1000, 10000, 1000000])
    p.add_argument('--eps', type=float, default=1e-4)
    p.add_argument('--embeddings', nargs='*', default=[], help='NAME=NPZ, keyed by exact sequence SHA256')
    args = p.parse_args()
    if not args.folds or len(set(args.folds)) != len(args.folds) or not 0 < args.train_pct <= 100:
        p.error('Require unique folds and 0 < train-pct <= 100')
    for alpha in args.alphas:
        LogitRidge(alpha=alpha, eps=args.eps)
    run(args)


if __name__ == '__main__':
    main()
