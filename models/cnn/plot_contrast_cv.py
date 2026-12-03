"""Make cross-validation plots for the contrast-weighted CNN G/P run.

Only the new C/G-P model is summarized. Each annotated DMR is scored once
from its held-out fold; matched A/B runs are not available for every fold.
"""
import argparse
import json
import os
from pathlib import Path
import statistics as st

os.environ.setdefault("MPLCONFIGDIR", "/tmp/imprint-matplotlib")
import torch

from models.cnn.model import encode_sequences, restore_imprinting_model
from models.cnn.plot_heldout_regions import locus_contrasts
from models.common.regions import RegionLayout, build_records, extract_strain_windows, strain_for


def corr(rows, key_x="observed_difference", key_y="predicted_difference"):
    xs = [r[key_x] for r in rows]
    ys = [r[key_y] for r in rows]
    if len(rows) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / ((sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))**.5)


def predict(model, records, windows, identical=False, batch_size=128):
    out = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start+batch_size]
            seqs = [windows[(r[0], "129")] if identical else windows[(r[0], strain_for(r[1],r[2]))] for r in batch]
            ids, mask = encode_sequences(seqs)
            out.extend(model(ids, mask, torch.tensor([r[2] for r in batch])).tolist())
    return out


def replay_fold(root, fold, counts, ref_fasta, batch_size=128):
    folder = root / f"fold_{fold}"
    saved = json.loads((folder/"metrics.json").read_text())
    cfg = saved["config"]
    sampling = cfg["region_sampling"]
    annotations = json.loads((folder/"regions.json").read_text())["dmrs"]
    agg = {(c,ch,pos): tuple(v) for c,ch,pos,v in json.loads(counts.read_text())}
    layout = RegionLayout(annotations,cfg["win"],sampling["dmr_folds"],fold,sampling["dmr_group_gap"])
    records,cpgs,_ = build_records(agg,layout,cfg["mincov"],sampling["region_size"],sampling["min_cpgs"],sampling["asm_delta"],sampling["background_delta"])
    records = [r for r in records if r[4]=="dmr"]
    used={r[0] for r in records}
    relevant={k:v for k,v in cpgs.items() if v in used}
    actual,_=extract_strain_windows(relevant,cfg["sequence"]["fasta_paths"],cfg["win"])
    reference,_=extract_strain_windows(relevant,{"129":str(ref_fasta),"CAST":str(ref_fasta)},cfg["win"])
    records=[r for r in records if (r[0],"129") in actual and (r[0],"129") in reference]
    ckpt=torch.load(folder/"C_baseline_imprinting.pt",map_location="cpu",weights_only=True)
    model=restore_imprinting_model(ckpt); model.eval()
    real=locus_contrasts(records,predict(model,records,actual,batch_size=batch_size),fold)
    same=locus_contrasts(records,predict(model,records,reference,identical=True,batch_size=batch_size),fold)
    return real,same,saved["C_baseline_imprinting"]


def plot_signal(by_fold, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5.5),layout="constrained")
    vals=[]
    for f,rows in by_fold.items():
        r=corr(rows); vals.append(r)
        ax.scatter([f],[r],s=65,color="#287cdf",zorder=3)
        ax.annotate("n/a" if r is None else f"{r:.2f}",(f,r or 0),xytext=(0,8),textcoords="offset points",ha="center")
    finite=[v for v in vals if v is not None]
    mean=st.mean(finite) if finite else 0
    ax.axhline(mean,color="#f26531",lw=1.5,label=f"fold mean r={mean:.2f}")
    ax.axhline(0,color="#aaa",lw=1)
    ax.set(xticks=list(by_fold),xlabel="Held-out DMR fold",ylabel="Pearson r: predicted vs observed mother − father",title="Held-out parental signal · contrast-weighted CNN")
    ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=180); plt.close(fig)
    return {str(f):{"n_loci":len(rows),"pearson_r":corr(rows)} for f,rows in by_fold.items()}


def plot_identical(real_by_fold, same_by_fold, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs=list(real_by_fold); real=[corr(real_by_fold[f]) for f in fs]; same=[corr(same_by_fold[f]) for f in fs]
    fig,ax=plt.subplots(figsize=(8,5.5),layout="constrained")
    w=.34
    for xs,ys,label,color in [( [f-w/2 for f in fs],real,"Strain-specific sequence","#287cdf"),([f+w/2 for f in fs],same,"Identical DNA supplied to both copies","#f26531") ]:
        ax.bar(xs,ys,width=w,color=color,label=label)
        ax.scatter(xs,ys,s=35,color="#55534f",zorder=3)
        for x,y in zip(xs,ys):
            ax.annotate(f"{y:.2f}",(x,y),xytext=(0,5 if y>=0 else -13),textcoords="offset points",ha="center",fontsize=8)
    ax.axhline(0,color="#aaa",lw=1)
    ax.set(xticks=fs,xlabel="Held-out DMR fold",ylabel="Pearson r: predicted vs observed mother − father",title="Identical-DNA control · held-out DMRs\nSame targets; identical input sequence for both parents")
    ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=180); plt.close(fig)
    return {str(f):{"real_sequence_r":real[i],"identical_dna_r":same[i],"n_loci":len(real_by_fold[f])} for i,f in enumerate(fs)}


def plot_accuracy(metrics_by_fold,out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs=list(metrics_by_fold); fig,axs=plt.subplots(1,2,figsize=(10,5.3),layout="constrained")
    outputs={}
    for ax,(label,key) in zip(axs,[("Held-out DMR CpGs","dmr"),("Chr19 test CpGs","test_chr19")]):
        vals=[]; bases=[]
        for f in fs:
            block=metrics_by_fold[f][key]["diagnostics"]
            vals.append(block["methylation_accuracy"]); bases.append(block["methylation_majority_class_accuracy"])
        ax.scatter(fs,vals,color="#287cdf",s=55,label="Model",zorder=3)
        ax.plot(fs,vals,color="#287cdf",alpha=.4,lw=1)
        mean=st.mean(vals); ax.axhline(mean,color="#287cdf",ls="-",lw=1.5,label=f"Model mean={mean:.3f}")
        base=st.mean(bases); ax.axhline(base,color="#777",ls="--",lw=1.2,label=f"Majority baseline mean={base:.3f}")
        for f,v in zip(fs,vals): ax.annotate(f"{v:.2f}",(f,v),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
        ax.set(xticks=fs,xlabel="Held-out DMR fold",ylabel="Per-allele accuracy",ylim=(.35,1.02),title=label)
        ax.legend(frameon=False,fontsize=8); ax.spines[["top","right"]].set_visible(False)
        outputs[key]={str(f):{"accuracy":vals[i],"majority_baseline":bases[i]} for i,f in enumerate(fs)}
        outputs[key]["mean_accuracy"]=mean; outputs[key]["mean_majority_baseline"]=base
    fig.suptitle("Overall methylation accuracy · five-fold evaluation")
    fig.savefig(out,dpi=180); plt.close(fig)
    return outputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("genetic_data/runs/cnn_contrast_repair_cv_01"))
    p.add_argument("--counts",type=Path,default=Path("analyses/cnn_01/dmr_counts.json"))
    p.add_argument("--reference-fasta",type=Path,default=Path("genetic_data/ref/mm9.fa"))
    p.add_argument("--out-dir",type=Path,default=Path("plots"))
    p.add_argument("--folds",type=int,default=5)
    args=p.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    real={}; same={}; metrics={}
    for fold in range(args.folds):
        real[fold],same[fold],metrics[fold]=replay_fold(args.run,fold,args.counts,args.reference_fasta)
        print(f"fold {fold}: replayed {len(real[fold])} held-out DMR loci",flush=True)
    paths={"heldout_parent_signal":args.out_dir/"fig1_heldout_parent_signal_contrast_cv.png","identical_dna_control":args.out_dir/"fig3_identical_dna_control_contrast_cv.png","overall_accuracy":args.out_dir/"fig4_overall_accuracy_contrast_cv.png"}
    result={"condition":"C_baseline_imprinting","run":str(args.run),"folds":args.folds,"heldout_parent_signal":plot_signal(real,paths["heldout_parent_signal"]),"identical_dna_control":plot_identical(real,same,paths["identical_dna_control"]),"overall_accuracy":plot_accuracy(metrics,paths["overall_accuracy"]),"paths":{k:str(v) for k,v in paths.items()},"caution":"C-only across folds; no matched A/B run or shuffled-parent retraining was available across all five folds. Per-fold loci are held out from that fold; chr19 is the fixed test set reused across folds."}
    (args.out_dir/"contrast_cv_plots.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Wrote",*paths.values(),args.out_dir/"contrast_cv_plots.json")

if __name__=="__main__": main()
