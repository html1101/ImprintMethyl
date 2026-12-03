"""Offline out-of-fold CNN interpretation; no training or threshold selection.

Replays DMR measurements from the original archive, validates predictions against
saved metrics, performs same-sequence origin swaps and exhaustive single-base
mutagenesis, and screens strand-collapsed hexamers against matched controls.
"""
import argparse
from collections import defaultdict, Counter
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import zipfile

os.environ.setdefault('MPLCONFIGDIR', '/tmp/imprint-matplotlib')
import numpy as np
import torch
from pyfaidx import Fasta
from models.cnn.model import CNNImprintingModel, encode_sequences, restore_imprinting_model
from models.common.regions import RegionLayout, build_records, extract_strain_windows, strain_for
from models.common.monitoring import diagnostics

CONDITION = 'C_baseline_imprinting'
SELECTED = ('H19 ICR', 'Kcnq1ot1', 'Airn/Igf2r', 'Snurf/Snrpn', 'Plagl1', 'Impact')
BASES = 'ACGT'


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def predict(model, sequences, batch=128):
    outputs = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, len(sequences), batch):
            ids, mask = encode_sequences(sequences[start:start+batch])
            for k, values in model.predict_both(ids, mask).items():
                outputs[k].extend(values.tolist())
    return {k: np.array(v) for k, v in outputs.items()}


def mutagenesis(model, sequence, batch=128):
    """Delta outputs [alternate base, position]; omit target-CpG destruction.

    Reference alleles have zero effect. Central C and G alternate calls are NaN
    because methylation of a destroyed target CpG is not a defined outcome.
    """
    if sequence[len(sequence)//2:len(sequence)//2+2] != 'CG':
        raise ValueError('Mutagenesis requires a centered intact target CpG')
    reference = predict(model, [sequence], batch)
    maps = {k: np.full((4, len(sequence)), np.nan) for k in reference}
    pending, locations = [], []
    def flush():
        if not pending:
            return
        result = predict(model, pending, batch)
        for k in maps:
            for j, (alt, pos) in enumerate(locations):
                maps[k][alt, pos] = result[k][j] - reference[k][0]
        pending.clear(); locations.clear()
    for pos, base in enumerate(sequence):
        for alt, nucleotide in enumerate(BASES):
            if nucleotide == base:
                maps['baseline'][alt, pos] = maps['imprinting'][alt, pos] = 0
                maps['maternal'][alt, pos] = maps['paternal'][alt, pos] = 0
            elif pos not in (len(sequence)//2, len(sequence)//2+1):
                pending.append(sequence[:pos] + nucleotide + sequence[pos+1:])
                locations.append((alt, pos))
                if len(pending) == batch:
                    flush()
    flush()
    maps['parental_contrast'] = maps['maternal'] - maps['paternal']
    return {k: float(v[0]) for k, v in reference.items()}, maps


def reverse_complement(s):
    return s.translate(str.maketrans('ACGT', 'TGCA'))[::-1]


def canonical(s):
    return min(s, reverse_complement(s))


def hexamers(sequence):
    return {canonical(sequence[i:i+6]) for i in range(len(sequence)-5)
            if set(sequence[i:i+6]) <= set(BASES)}


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact probability for enrichment in foreground."""
    n, successes, draws = a+b+c+d, a+c, a+b
    return min(1., sum(math.comb(successes, x)*math.comb(n-successes, draws-x)
                       for x in range(a, min(successes, draws)+1)
                       if 0 <= draws-x <= n-successes) / math.comb(n, draws))


def bh(pvalues):
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [1.] * len(order)
    previous = 1.
    for rank in range(len(order), 0, -1):
        i = order[rank-1]
        previous = min(previous, pvalues[i] * len(order) / rank)
        adjusted[i] = previous
    return adjusted


def read_dmrs(archive, annotations):
    """Stream only annotated positions; merge strands exactly as training did."""
    intervals = defaultdict(list)
    for row in annotations:
        intervals[row['chrom']].append((int(row['start_mm9']), int(row['end_mm9'])))
    agg = {}
    with zipfile.ZipFile(archive) as z, z.open('processed/methylation_cpg_counts_mm9.tsv.gz') as member, gzip.GzipFile(fileobj=member) as f:
        next(f)
        for number, line in enumerate(f, 1):
            fields = line.decode().split('\t')
            chrom = fields[2]
            pos = int(fields[3]) - (fields[1] != 'watson')
            if any(start <= pos <= end for start, end in intervals.get(chrom, ())):
                value = agg.setdefault((fields[0], chrom, pos), [0,0,0,0])
                for i, col in enumerate((13,14,17,18)):
                    value[i] += int(fields[col])
            if number % 2_000_000 == 0:
                print('Read', number, 'rows; retained', len(agg), 'CpG/cross entries', flush=True)
    return agg


def plot_mutations(out, name, sequence, maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), layout='constrained')
    for ax, key in zip(axes, ('maternal', 'paternal', 'parental_contrast')):
        v = maps[key]; limit = max(float(np.nanmax(np.abs(v))), 1e-5)
        im = ax.imshow(v, aspect='auto', interpolation='nearest', cmap='RdBu_r', vmin=-limit, vmax=limit,
                       extent=(-len(sequence)//2, len(sequence)//2, 3.5, -.5))
        ax.set_yticks(range(4), list(BASES)); ax.set_ylabel('Alternate base')
        ax.set_title(f'{key.replace("_", " ")}: mutation minus reference')
        ax.axvline(0, color='black', lw=.6)
        fig.colorbar(im, ax=ax, label='Δ fraction' if key != 'parental_contrast' else 'Δ parental contrast')
    axes[-1].set_xlabel('Base offset from target cytosine (0); target CpG changes excluded')
    fig.suptitle(name)
    fig.savefig(out / f'{name}.png', dpi=150); plt.close(fig)


def run(root, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads((root/f'fold_{f}/metrics.json').read_text()) for f in range(5)]
    manifests = [json.loads((root/f'fold_{f}/regions.json').read_text()) for f in range(5)]
    annotations = manifests[0]['dmrs']
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo('processed/methylation_cpg_counts_mm9.tsv.gz')
    dump(out/'analysis_config.json', dict(runs=str(root), archive=str(archive),
        archive_member=info.filename, member_size=info.file_size, member_crc32=info.CRC,
        selected_loci=list(SELECTED), selection='median retained CpG per named locus; both strains',
        source_hashes={str(p):sha(p) for p in (Path(__file__),Path('models/cnn/model.py'),Path('models/common/imprinting.py'))}))
    # Reading the exact archive avoids interpreting an older similarly named TSV.
    agg = read_dmrs(archive, annotations)
    dump(out/'dmr_counts.json', [[*key, value] for key, value in agg.items()])
    locus_rows, all_samples, mutation_rows, replays, provenance = [], [], [], [], []
    groups, controls, all_matrices = {}, {}, {}
    selected_windows = []
    for fold, saved in enumerate(runs):
        cfg = saved['config']; sampling = cfg['region_sampling']; win = cfg['win']
        checkpoint_path = root/f'fold_{fold}'/f'{CONDITION}.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if checkpoint['config'] != cfg or checkpoint['condition'] != CONDITION:
            raise ValueError('Checkpoint/metrics configuration mismatch')
        model = restore_imprinting_model(checkpoint)
        model.eval()
        provenance.append(dict(fold=fold, checkpoint=str(checkpoint_path), sha256=sha(checkpoint_path),
                               metrics_sha256=sha(root/f'fold_{fold}/metrics.json'), config=cfg))
        layout = RegionLayout(annotations, win, sampling['dmr_folds'], fold, sampling['dmr_group_gap'])
        records, cpgs, _ = build_records(agg, layout, cfg['mincov'], sampling['region_size'],
                                        sampling['min_cpgs'], sampling['asm_delta'], sampling['background_delta'])
        records = [r for r in records if r[4] == 'dmr']
        ids = {r[0] for r in records}
        windows, qc = extract_strain_windows({k:v for k,v in cpgs.items() if v in ids}, cfg['sequence']['fasta_paths'], win)
        records = [r for r in records if (r[0], '129') in windows]
        keys = sorted(windows); output = predict(model, [windows[k] for k in keys]); lookup = {k:i for i,k in enumerate(keys)}
        predictions, heads = [], dict(baseline=[], imprinting=[])
        for r in records:
            i = lookup[r[0], strain_for(r[1], r[2])]
            predictions.append(float(output['maternal' if r[2] == 0 else 'paternal'][i]))
            for key in heads:
                heads[key].append(float(output[key][i]))
        diag = diagnostics(records, predictions, heads)
        mse = statistics.mean((p-r[3])**2 for p,r in zip(predictions,records))
        expected = saved[CONDITION]['dmr']
        if len(records) != expected['n'] or abs(mse-expected['mse']) > 1e-5 or abs(diag['dmr_mae']-expected['diagnostics']['dmr_mae']) > 1e-5:
            raise ValueError(f'Fold {fold}: replay differs from saved results: n={len(records)}, MSE={mse}')
        replays.append(dict(fold=fold, n=len(records), mse=mse, saved_mse=expected['mse'], dmr_mae=diag['dmr_mae']))
        coordinates = {idx: coord for coord, idx in cpgs.items()}
        by_locus = defaultdict(list)
        for r in records:
            by_locus[r[6]].append(r)
        for locus, rs in by_locus.items():
            by_cell = defaultdict(list)
            for r in rs:
                strain = strain_for(r[1],r[2]); i = lookup[r[0],strain]
                by_cell[r[1],r[2]].append((r[3], output['maternal' if r[2]==0 else 'paternal'][i]))
            cells = {f'{cross}_{parent}': dict(observed=float(np.mean([x[0] for x in vals])), predicted=float(np.mean([x[1] for x in vals])))
                     for (cross,parent), vals in by_cell.items()}
            observed_diff = statistics.mean(cells[f'{c}_0']['observed']-cells[f'{c}_1']['observed'] for c in ('F1i','F1r') if f'{c}_0' in cells and f'{c}_1' in cells)
            predicted_diff = statistics.mean(cells[f'{c}_0']['predicted']-cells[f'{c}_1']['predicted'] for c in ('F1i','F1r') if f'{c}_0' in cells and f'{c}_1' in cells)
            cf = {}
            for strain in ('129','CAST'):
                ix = [lookup[idx,strain] for idx in sorted({r[0] for r in rs})]
                cf[strain] = {k:float(np.mean(v[ix])) for k,v in output.items()}
                cf[strain]['switch_maternal_to_paternal'] = cf[strain]['paternal']-cf[strain]['maternal']
            locus_rows.append(dict(locus=locus, fold=fold, region=rs[0][8], published_parent=rs[0][5],
                                   n_cpgs=len({r[0] for r in rs}), cells=cells, observed_difference=observed_diff,
                                   predicted_difference=predicted_diff, counterfactual=cf,
                                   mae=statistics.mean(abs(v['observed']-v['predicted']) for v in cells.values())))
            # Choose median coordinate before examining mutation effects or predictions.
            indices = sorted({r[0] for r in rs}, key=lambda idx: coordinates[idx][1])
            median = indices[len(indices)//2]
            if locus in SELECTED:
                selected_windows.append(dict(locus=locus, fold=fold, pos=coordinates[median][1], chrom=coordinates[median][0]))
                for strain in ('129','CAST'):
                    sequence = windows[median,strain]
                    name = ''.join(c if c.isalnum() else '_' for c in locus)+f'_{strain}'
                    ref, maps = mutagenesis(model, sequence)
                    np.savez_compressed(out/f'{name}.npz', sequence=np.array(sequence), **maps)
                    plot_mutations(out, name, sequence, maps)
                    importance = np.nanmax(np.abs(maps['parental_contrast']),axis=0)
                    top = np.argsort(importance)[-10:][::-1]
                    row = dict(name=name, locus=locus, fold=fold, strain=strain, chrom=coordinates[median][0], pos=coordinates[median][1],
                               reference=ref, max_abs_contrast_change=float(importance.max()),
                               max_abs_maternal_change=float(np.nanmax(np.abs(maps['maternal']))),
                               max_abs_paternal_change=float(np.nanmax(np.abs(maps['paternal']))),
                               fraction_positions_effect_gt_001=float(np.mean(importance > .01)),
                               top_sites=[dict(offset=int(pos-win//2), genomic_pos=int(coordinates[median][1]+pos-win//2),
                                              ref=sequence[pos], alt=BASES[int(np.nanargmax(np.abs(maps['parental_contrast'][:,pos])))],
                                              delta_contrast=float(maps['parental_contrast'][np.nanargmax(np.abs(maps['parental_contrast'][:,pos])),pos]),
                                              context=sequence[max(0,pos-5):min(win,pos+6)]) for pos in top])
                    # Attribute max-pooling priorities: positions winning most channels.
                    ids_tensor, mask = encode_sequences([sequence])
                    with torch.no_grad():
                        features = model.b(ids_tensor,mask)[0][0]
                        winners = features.argmax(0)[features.amax(0) > 0].tolist()
                    row['max_pool_winners'] = [{'offset':pos-win//2,'channels':count} for pos,count in Counter(winners).most_common(10)]
                    mutation_rows.append(row)
                    all_matrices[name] = maps
                    print('Mutagenesis complete:', name, flush=True)
            group = rs[0][8]
            # One window per non-chr19 group for motif testing; select lowest
            # genomic median among its annotated loci, not highest model score.
            if not group.startswith('chr19:') and (group not in groups or coordinates[median][1] < groups[group]['pos']):
                groups[group] = dict(group=group, fold=fold, locus=locus, pos=coordinates[median][1], sequence=windows[median,'129'])
        fastas = {k:Fasta(p, as_raw=True, sequence_always_upper=True) for k,p in cfg['sequence']['fasta_paths'].items()}
        try:
            for region in manifests[fold]['imprinting_detection_negatives']:
                positions = region['cpg_positions_mm9']; pos = positions[len(positions)//2]
                sequence = str(fastas['129']['chr19'][pos-1-win//2:pos-1-win//2+win])
                if len(sequence)==win and 'N' not in sequence:
                    controls[region['region']] = dict(group=region['region'], pos=pos, sequence=sequence, category=region['category'])
        finally:
            for f in fastas.values(): f.close()
    dump(out/'provenance.json', provenance); dump(out/'replay_checks.json', replays)
    dump(out/'locus_results.json', locus_rows); dump(out/'mutagenesis_summary.json', mutation_rows)
    dump(out/'selected_windows.json', selected_windows)
    motif_analysis(out, list(groups.values()), list(controls.values()))
    plot_results(out, runs, locus_rows)
    dump(out/'metrics_overview.json', {condition:{split:{key:dict(per_fold=[r[condition][split]['diagnostics'].get(key) for r in runs],
         mean=statistics.mean(r[condition][split]['diagnostics'][key] for r in runs) if all(r[condition][split]['diagnostics'].get(key) is not None for r in runs) else None)
         for key in ('dmr_mae','methylation_accuracy','methylation_macro_f1','imprinting_direction_accuracy','p_spearman','imprinting_auroc','imprinting_auprc','imprinting_precision','imprinting_recall','imprinting_f1','classification_positive_fraction')}
         for split in ('dmr','test_chr19','imprinting_detection')} for condition in ('A_sequence_only','B_sequence_plus_parent',CONDITION)})


def motif_analysis(out, foreground, controls):
    """Exploratory 6-mer presence, one window/group, unique composition controls."""
    def composition(row):
        s = row['sequence']; return (sum(s.count(b) for b in 'GC')/len(s), s.count('CG'))
    used, pairs = set(), []
    # Greedy fixed ordering; no looking at motif counts when choosing controls.
    for row in sorted(foreground,key=lambda r:r['group']):
        gc,cpg = composition(row)
        candidates = []
        for control in controls:
            cg, cp = composition(control)
            if control['group'] not in used and abs(gc-cg)<=.05 and abs(cpg-cp)<=5 and all(abs(control['pos']-p['control']['pos']) >= len(row['sequence']) for p in pairs):
                candidates.append((abs(gc-cg)+abs(cpg-cp)/100,control['group'],control))
        if candidates:
            control = min(candidates,key=lambda x:x[:2])[2];used.add(control['group'])
            pairs.append(dict(foreground=row,control=control, gc_difference=gc-composition(control)[0],cpg_difference=cpg-composition(control)[1]))
    universe=sorted({canonical(''.join(b)) for b in itertools.product(BASES,repeat=6)})
    foreground_sets=[hexamers(p['foreground']['sequence']) for p in pairs]
    control_sets=[hexamers(p['control']['sequence']) for p in pairs]
    rows=[]
    for motif in universe:
        a=sum(motif in motifs for motifs in foreground_sets)
        c=sum(motif in motifs for motifs in control_sets)
        n=len(pairs)
        rows.append(dict(motif=motif, reverse_complement=reverse_complement(motif), foreground_present=a,
                         controls_present=c,n_foreground=n,n_controls=n,p=fisher_greater(a,n-a,c,n-c) if n else 1.,
                         odds_ratio_corrected=(a+.5)*(n-c+.5)/((n-a+.5)*(c+.5))))
    for row,q in zip(rows,bh([r['p'] for r in rows])):row['q']=q
    rows.sort(key=lambda r:(r['q'],r['p'],r['motif']))
    dump(out/'motif_enrichment.json', dict(method='one-sided Fisher; BH across all strand-collapsed 6-mers; exploratory matched windows',
         n_candidates=len(foreground),n_matched=len(pairs),n_tested=len(rows),n_q05=sum(r['q']<.05 for r in rows),
         zfp57=next(r for r in rows if r['motif']==canonical('TGCCGC')),results=rows))
    dump(out/'motif_matched_windows.json',pairs)


def plot_results(out, runs, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Each locus appears once unless chr19 annotations exist. Retain provenance.
    ordered=sorted(rows,key=lambda r:(r['observed_difference'],r['locus']))
    fig,ax=plt.subplots(figsize=(12,max(7,len(ordered)*.21)),layout='constrained')
    y=np.arange(len(ordered))
    ax.scatter([r['observed_difference'] for r in ordered],y,label='Observed',s=18)
    ax.scatter([r['predicted_difference'] for r in ordered],y,label='Out-of-fold CNN',s=18)
    for i,r in enumerate(ordered):ax.plot([r['observed_difference'],r['predicted_difference']],[i,i],color='gray',lw=.6)
    ax.set_yticks(y,[f"{r['locus']} (fold {r['fold']})" for r in ordered],fontsize=7)
    ax.axvline(0,color='black',lw=.5);ax.set_xlim(-1,1);ax.legend();ax.set_xlabel('Mean maternal minus paternal methylation across reciprocal crosses')
    ax.set_title('Held-out DMR loci: observed and predicted parental contrast')
    fig.savefig(out/'dmr_parental_contrasts.png',dpi=160);fig.savefig(out/'dmr_parental_contrasts.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    chosen=[r for r in rows if r['locus'] in SELECTED]
    for ax,strain in zip(axes,('129','CAST')):
        for i,row in enumerate(chosen):
            cf=row['counterfactual'][strain]
            ax.plot([cf['maternal'],cf['paternal']],[i,i],c='gray')
            ax.scatter(cf['maternal'],i,c='tab:red',label='Maternal label' if i==0 else None)
            ax.scatter(cf['paternal'],i,c='tab:blue',label='Paternal label' if i==0 else None)
        ax.set_yticks(range(len(chosen)),[r['locus'] for r in chosen]);ax.set_xlim(0,1);ax.set_title(f'{strain}: same sequence, different parental label');ax.set_xlabel('Mean predicted methylation');ax.legend()
    fig.suptitle('Parent-of-origin counterfactuals — model sensitivity, not an intervention estimate')
    fig.savefig(out/'parent_counterfactuals.png',dpi=160);fig.savefig(out/'parent_counterfactuals.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for c,label in [('A_sequence_only','A'),('B_sequence_plus_parent','B'),(CONDITION,'C')]:
        for ax,key in zip(axes,('imprinting_auroc','imprinting_auprc')):
            ax.plot(range(5),[r[c]['imprinting_detection']['diagnostics'][key] for r in runs],'-o',label=label)
            ax.set_title(key.replace('_',' '));ax.set_xticks(range(5));ax.set_xlabel('DMR fold');ax.set_ylim(0,1);ax.legend()
    axes[0].axhline(.5,color='gray',ls='--');axes[1].plot(range(5),[r[CONDITION]['imprinting_detection']['diagnostics']['classification_positive_fraction'] for r in runs],'--',color='gray',label='Positive prevalence');axes[1].legend()
    fig.savefig(out/'fold_detection.png',dpi=160);fig.savefig(out/'fold_detection.pdf');plt.close(fig)


def sensitivity_summary(out):
    """Summarize saved maps without interpreting max-pool dead channels as hits."""
    rows = json.loads((out/'mutagenesis_summary.json').read_text())
    provenance = json.loads((out/'provenance.json').read_text())
    models = {}
    for row in rows:
        fold = row['fold']
        if fold not in models:
            checkpoint = torch.load(provenance[fold]['checkpoint'], map_location='cpu', weights_only=True)
            model = restore_imprinting_model(checkpoint)
            model.eval(); models[fold] = model
        data = np.load(out/f"{row['name']}.npz")
        sequence = str(data['sequence']); length = len(sequence)
        valid = np.isfinite(data['maternal'])
        for i,base in enumerate(sequence):
            if base in BASES: valid[BASES.index(base),i] = False
        delta = data['parental_contrast']; importance = np.nanmax(np.abs(delta),axis=0)
        total = importance.sum()
        top_count = max(1,length//100)
        hits = [i for i in range(length-5) if sequence[i:i+6] in ('TGCCGC', reverse_complement('TGCCGC'))]
        hit_mask = np.zeros(length,dtype=bool)
        for i in hits: hit_mask[i:i+6] = True
        ids,mask = encode_sequences([sequence])
        with torch.no_grad():
            features = models[fold].b(ids,mask)[0][0]
            active = features.amax(0)>0
            winners = features.argmax(0)[active].tolist()
        row['max_pool_winners'] = [dict(offset=pos-length//2,channels=count) for pos,count in Counter(winners).most_common(10)]
        row['sensitivity'] = dict(
            n_valid_mutations=int(valid.sum()), active_channels=int(active.sum()),
            fraction_mutations_negligible=float(np.mean(np.abs(delta[valid])<1e-6)),
            fraction_contrast_sensitivity_top_1pct_positions=float(np.sort(importance)[-top_count:].sum()/total) if total else None,
            fraction_sensitivity_outside_central_101bp=float(importance[np.abs(np.arange(length)-length//2)>50].sum()/total) if total else None,
            baseline_logit_rms_change=float(np.sqrt(np.mean(data['baseline'][valid]**2))),
            imprinting_logit_rms_change=float(np.sqrt(np.mean(data['imprinting'][valid]**2))),
            zfp57_exact_hit_offsets=[i-length//2 for i in hits],
            zfp57_max_abs_contrast_change=float(importance[hit_mask].max()) if hits else None,
            zfp57_mean_position_sensitivity=float(importance[hit_mask].mean()) if hits else None,
            non_zfp57_mean_position_sensitivity=float(importance[~hit_mask].mean()),
            gc_fraction=sum(sequence.count(b) for b in 'GC')/length, cpg_count=sequence.count('CG'))
    dump(out/'mutagenesis_summary.json', rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads)
    run(args.runs,args.archive,args.out)
    sensitivity_summary(args.out)
