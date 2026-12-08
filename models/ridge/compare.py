"""Paired out-of-fold DMR group bootstrap; chr19 excluded because it repeats."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from models.common.regions import strain_for


def group_errors(root, model):
    """Same-strain maternal-minus-paternal fraction errors, equal group weight."""
    errors, seen = {}, set()
    for folder in sorted(Path(root).glob('fold_*')):
        manifest = json.loads((folder/'regions.json').read_text())['dmrs']
        groups = {r['group'] for r in manifest if r['split']=='dmr' and r['chrom']!='chr19'}
        cells = defaultdict(dict)
        with gzip.open(folder/(model+'.predictions.tsv.gz'), 'rt') as f:
            for r in csv.DictReader(f, delimiter='\t'):
                if r['split'] != 'dmr' or r['chrom'] == 'chr19':
                    continue
                key = (r['region'], r['chrom'], int(r['pos']), strain_for(r['cross'], int(r['parent'])))
                parent = int(r['parent'])
                if parent in cells[key]:
                    raise ValueError('Duplicated prediction')
                cells[key][parent] = (float(r['observed']), float(r['predicted']))
        per_group = defaultdict(list)
        for (group, chrom, pos, strain), pair in cells.items():
            if group not in groups:
                raise ValueError('Unrecognized DMR group')
            if set(pair) != {0, 1}:
                continue  # Outer DMR evaluation can contain single-cross sites.
            key = chrom, pos, strain
            if key in seen:
                raise ValueError('Outer-test observation repeated across folds')
            seen.add(key)
            m, p = pair[0], pair[1]
            per_group[group].append(((m[1]-p[1])-(m[0]-p[0]))**2)
        for group, values in per_group.items():
            if group in errors:
                raise ValueError('DMR group repeated across outer folds')
            errors[group] = dict(mse=float(np.mean(values)), n=len(values))
    return errors, seen


def compare(root, reference, candidate, repeats=10000, seed=0):
    a, akeys = group_errors(root, reference)
    b, bkeys = group_errors(root, candidate)
    if akeys != bkeys or set(a) != set(b) or not a:
        raise ValueError('Comparisons require identical nonempty held-out observations/groups')
    groups = sorted(a)
    delta = np.array([b[g]['mse']-a[g]['mse'] for g in groups])
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(len(delta), size=(repeats, len(delta)))].mean(1)
    return dict(reference=reference, candidate=candidate, metric='same_strain_reciprocal_fraction_contrast_MSE',
                weighting='equal DMR group; equal CpG/strain within group', n_groups=len(groups),
                n_cpg_strains=len(akeys), excluded='all chr19 observations (repeated holdout)',
                reference_mse=float(np.mean([a[g]['mse'] for g in groups])),
                candidate_mse=float(np.mean([b[g]['mse'] for g in groups])),
                candidate_minus_reference=float(delta.mean()),
                bootstrap_95_interval=np.quantile(boot, [.025, .975]).tolist(),
                bootstrap_repeats=repeats, seed=seed,
                caution='Descriptive group bootstrap; overlapping training folds and single biological dataset limit inference',
                groups={g:dict(reference=a[g], candidate=b[g]) for g in groups})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', required=True)
    p.add_argument('--reference', default='conventional__parent')
    p.add_argument('--candidate', default='conventional__interaction')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    result = compare(args.runs, args.reference, args.candidate)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='groups'}, indent=2))


if __name__ == '__main__':
    main()
