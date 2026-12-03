"""Reproduce observed-versus-predicted DMR contrasts from held-out checkpoints.

One point per published locus, with equal reciprocal-cross weight. Each input
root must contain every fold. Repeated chr19 evaluations are averaged within a
seed before averaging seeds; they are not independent loci. No training occurs.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics as st

os.environ.setdefault('MPLCONFIGDIR', '/tmp/imprint-matplotlib')
import torch
from models.cnn.interpret import read_dmrs, sha
from models.cnn.model import CNNEncoder, encode_sequences, restore_imprinting_model
from models.common.imprinting import SequenceMethylationModel
from models.common.monitoring import diagnostics
from models.common.regions import RegionLayout, build_records, extract_strain_windows, strain_for

CONDITIONS = ('A_sequence_only', 'B_sequence_plus_parent', 'C_baseline_imprinting')


def locus_contrasts(records, predictions, fold, split_by_locus=None):
    cells, metadata = defaultdict(lambda: defaultdict(list)), {}
    for r, prediction in zip(records, predictions):
        cells[r[6]][r[1],r[2]].append((r[3],float(prediction)))
        metadata[r[6]] = dict(locus=r[6], published_parent=r[5], region=r[8], fold=fold,
                              split=(split_by_locus or {}).get(r[6], r[4]))
    result = []
    for locus, values in cells.items():
        means = {k: (st.mean(x[0] for x in v), st.mean(x[1] for x in v)) for k,v in values.items()}
        crosses = [c for c in ('F1i','F1r') if (c,0) in means and (c,1) in means]
        if not crosses:
            raise ValueError(f'No parental pairs for {locus}')
        result.append(dict(metadata[locus],
            observed_difference=st.mean(means[c,0][0]-means[c,1][0] for c in crosses),
            predicted_difference=st.mean(means[c,0][1]-means[c,1][1] for c in crosses),
            mae=st.mean(abs(a-p) for a,p in means.values())))
    return result


def aggregate_loci(seed_rows):
    """Equal seed weight; reject differing loci or observed targets across seeds."""
    collapsed = []
    for rows in seed_rows:
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['locus']].append(row)
        collapsed.append({key: dict(values[0],
            observed_difference=st.mean(v['observed_difference'] for v in values),
            predicted_difference=st.mean(v['predicted_difference'] for v in values),
            mae=st.mean(v['mae'] for v in values), folds=sorted({v['fold'] for v in values}))
            for key,values in grouped.items()})
    if any(set(s) != set(collapsed[0]) for s in collapsed):
        raise ValueError('Seed runs do not cover identical loci')
    result = []
    for locus in sorted(collapsed[0]):
        values = [s[locus] for s in collapsed]
        if max(v['observed_difference'] for v in values)-min(v['observed_difference'] for v in values)>1e-6:
            raise ValueError(f'Observed targets differ across seeds: {locus}')
        result.append(dict(values[0], predicted_difference=st.mean(v['predicted_difference'] for v in values),
                           n_seeds=len(values)))
    return result


def replay(roots, condition, counts=None, archive=None, folds=5, batch=128, fold_indices=None,
           all_annotations=False):
    first_manifest = json.loads((roots[0]/'fold_0/regions.json').read_text())
    annotations = first_manifest['dmrs']
    if counts:
        agg = {(c,chrom,pos):value for c,chrom,pos,value in json.loads(counts.read_text())}
    else:
        if not archive:
            raise ValueError('Supply --counts or --archive')
        agg = read_dmrs(archive,annotations)
    provenance, seeds = [], []
    fold_indices = list(range(folds)) if fold_indices is None else list(fold_indices)
    if not fold_indices or any(f < 0 or f >= folds for f in fold_indices):
        raise ValueError(f'Fold indices must be a nonempty subset of [0, {folds})')
    for root in roots:
        rows = []
        for fold in fold_indices:
            folder = root/f'fold_{fold}'
            saved = json.loads((folder/'metrics.json').read_text())
            fold_annotations = json.loads((folder/'regions.json').read_text())['dmrs']
            split_by_locus = {row['locus']: row.get('split', 'unknown') for row in fold_annotations}
            cfg = saved['config']; sampling = cfg['region_sampling']
            if sampling['dmr_fold'] != fold or sampling['dmr_folds'] != folds:
                raise ValueError('Fold metadata mismatch')
            checkpoint_path = folder/f'{condition}.pt'
            checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
            if checkpoint['config'] != cfg or checkpoint['condition'] != condition:
                raise ValueError('Checkpoint/metrics mismatch')
            if condition == CONDITIONS[2]:
                model = restore_imprinting_model(checkpoint)
            else:
                enc, head = cfg['encoder_config'],cfg.get('head_config',{})
                if enc.get('architecture') != 'legacy':
                    raise ValueError('This replay supports the retained CNN architecture only')
                model = SequenceMethylationModel(CNNEncoder(enc['hidden_size'],enc.get('pooling','global_max'),enc.get('central_bases',101)),
                    condition==CONDITIONS[1],head.get('width',256),head.get('dropout',0))
                model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            layout = RegionLayout(annotations,cfg['win'],folds,fold,sampling['dmr_group_gap'])
            records, cpgs, _ = build_records(agg,layout,cfg['mincov'],sampling['region_size'],sampling['min_cpgs'],sampling['asm_delta'],sampling['background_delta'])
            if all_annotations:
                # Include every annotated locus, including training annotations.
                # Such points are descriptive and are not a held-out evaluation.
                records = [r for r in records if r[7] == 'imprinted' and r[6]]
            else:
                records = [r for r in records if r[4]=='dmr']
            used = {r[0] for r in records}
            windows, _ = extract_strain_windows({k:v for k,v in cpgs.items() if v in used},cfg['sequence']['fasta_paths'],cfg['win'])
            records = [r for r in records if (r[0],'129') in windows]
            predictions = []
            with torch.inference_mode():
                for start in range(0,len(records),batch):
                    rs = records[start:start+batch]
                    ids, mask = encode_sequences([windows[r[0],strain_for(r[1],r[2])] for r in rs])
                    predictions.extend(model(ids,mask,torch.tensor([r[2] for r in rs])).tolist())
            expected = saved[condition]['dmr']
            mse = st.mean((r[3]-p)**2 for r,p in zip(records,predictions))
            diag = diagnostics(records,predictions)
            if not all_annotations and (len(records)!=expected['n'] or abs(mse-expected['mse'])>1e-5 or abs(diag['dmr_mae']-expected['diagnostics']['dmr_mae'])>1e-5):
                raise ValueError(f'Replay mismatch in {folder}: {mse} vs {expected["mse"]}')
            rows.extend(locus_contrasts(records,predictions,fold,split_by_locus))
            provenance.append(dict(root=str(root),fold=fold,checkpoint=str(checkpoint_path),checkpoint_sha256=sha(checkpoint_path),
                metrics_sha256=sha(folder/'metrics.json'),mse=mse,saved_mse=expected['mse'],dmr_mae=diag['dmr_mae'],n=len(records),seed=cfg.get('seed',0)))
            print(f'{root} fold {fold}: replay verified',flush=True)
        seeds.append(rows)
    seed_ids = [p['seed'] for p in provenance if p['fold']==fold_indices[0]]
    if len(seed_ids)!=len(set(seed_ids)):
        raise ValueError('Duplicate seed IDs: do not present distinct experiments as independent seeds')
    return aggregate_loci(seeds),provenance


def draw(rows, out, condition, n_seeds, fold_indices=None, all_annotations=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,ax = plt.subplots(figsize=(12,8),layout='constrained')
    lo = min(-.22,min(r['predicted_difference'] for r in rows)-.08)
    hi = max(.65,max(r['predicted_difference'] for r in rows)+.12)
    ax.add_patch(Rectangle((0,0),1,hi,facecolor='#f3f2ee',zorder=0))
    ax.add_patch(Rectangle((-1,lo),1,-lo,facecolor='#f3f2ee',zorder=0))
    for parent,color,name in [('maternal','#287cdf',"Mother's copy methylated"),('paternal','#f26531',"Father's copy methylated")]:
        subset = [r for r in rows if r['published_parent']==parent]
        correct = sum(r['predicted_difference']>0 if parent=='maternal' else r['predicted_difference']<0 for r in subset)
        ax.scatter([r['observed_difference'] for r in subset],[r['predicted_difference'] for r in subset],
            s=70,c=color,edgecolors='white',linewidth=1.5,label=f'{name}: {correct} of {len(subset)} predicted right',zorder=3)
    labels = {'Impact','Snurf/Snrpn','Airn/Igf2r','H19 ICR','Gtl2','Dlk1–Gtl2 IG','Dlk1-Gtl2 IG'}
    for row in rows:
        if row['locus'] in labels:
            right = row['observed_difference']>0
            ax.annotate(row['locus'],(row['observed_difference'],row['predicted_difference']),
                xytext=(-7,8) if right else (7,-14),textcoords='offset points',ha='right' if right else 'left',fontsize=10)
    ax.axhline(0,color='#c3c2ba');ax.axvline(0,color='#c3c2ba')
    ax.set(xlim=(-1,1),ylim=(lo,hi),xlabel='Observed mother − father methylation (region mean)',
           ylabel=f'Predicted mother − father methylation\n(model {condition[0]}, {n_seeds} seed'+('s)' if n_seeds!=1 else ')'))
    ax.text(.98,hi-.04,'same observed/predicted direction',ha='right',color='#888880',fontsize=10)
    ax.legend(loc='upper left',frameon=False,fontsize=10)
    ax.spines[['top','right']].set_visible(False)
    title = 'Held-out DMR loci · one point per locus'
    if all_annotations:
        title = 'All annotated DMR loci · one point per locus (includes train/validation data)'
    elif fold_indices is not None and len(fold_indices) == 1:
        title = f'Held-out DMR loci · fold {fold_indices[0]} · one point per locus'
    fig.suptitle(title,fontsize=14)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--condition',choices=CONDITIONS,default=CONDITIONS[2])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--counts',type=Path,help='Previously extracted dmr_counts.json; replay is checked against every saved fold')
    source.add_argument('--archive',type=Path)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--fold-indices',type=int,nargs='+',help='Optional subset of folds, e.g. 0 for a one-fold diagnostic run')
    parser.add_argument('--all-annotations',action='store_true',help='Plot all annotated DMR loci, including training and validation annotations; descriptive, not held-out performance')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    rows, provenance = replay(args.runs,args.condition,args.counts,args.archive,args.folds,
                              fold_indices=args.fold_indices,all_annotations=args.all_annotations)
    draw(rows,args.out,args.condition,len(args.runs),args.fold_indices,args.all_annotations)
    artifact = dict(condition=args.condition,roots=list(map(str,args.runs)),n_seeds=len(args.runs),folds=args.folds,
        fold_indices=args.fold_indices or list(range(args.folds)),
        all_annotations=args.all_annotations,
        source=str(args.counts or args.archive),counts_sha256=sha(args.counts) if args.counts else None,
        script_sha256=sha(Path(__file__)),loci=rows,replay_checks=provenance,
        caution=('All-annotation plots include training/validation data and are descriptive, not held-out estimates.'
                 if args.all_annotations else 'Descriptive model comparison; selection on historical test scores is not an unbiased final evaluation.'))
    args.out.with_suffix('.json').write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')
    print(args.out)


if __name__=='__main__':
    main()
