"""Shared experiment runner for DNABERT-2 and CNN A/B/C comparisons.

A backend supplies only sequence encoding, a fresh encoder, and its learning
rate. Data selection, parental/strain mapping, the loss, region batches, and
metrics are identical. Environment options are read when run() is called,
so importing this module has no data-loading or training side effects.
"""
import os, io, csv, gzip, json, math, random, time, zipfile
import torch
from torch import nn

from .imprinting import ARCHITECTURE, CONDITION, BaselineImprintingModel, SequenceMethylationModel
from .evaluation import evaluate
from .monitoring import diagnostics, predict_with_components, detach_components, LOGIT_EPS, METHYLATION_THRESHOLD
from .regions import (RegionLayout, RegionBatchSampler, keep_site, build_records,
                      cap_training, cap_evaluation, extract_strain_windows, strain_for)


def run(backend):
    """Train and evaluate A/B/C, writing metrics and region-selection provenance."""
    BASE = os.environ.get("IMPRINT_BASE", "/ocean/projects/cis260266p/rpandit1/imprintmethyl")
    run_prefix = "run_" if backend.name == "dnabert2" else "cnn_run_"
    OUT = os.environ.get("OUT", BASE + "/runs/" + run_prefix + os.environ.get("SLURM_JOB_ID", "local"))
    # DEVICE=cpu makes the same pipeline usable for local CNN runs and smoke tests.
    device = torch.device(os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("DEVICE requests CUDA but no CUDA device is available")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    os.makedirs(OUT, exist_ok=True)
    WIN = int(os.environ.get("WIN", "1000"))
    # % of non-DMR genomic bins selected for training candidate pool
    TRAIN_PCT = int(os.environ.get("TRAIN_PCT", "5"))
    MAXTRAIN = int(os.environ.get("MAXTRAIN", "400000"))
    MAXTEST = int(os.environ.get("MAXTEST", "40000"))
    MINCOV = int(os.environ.get("MINCOV", "5"))
    EPOCHS = float(os.environ.get("EPOCHS", "1"))
    BATCH = int(os.environ.get("BATCH", "64"))
    LOG_EVERY = int(os.environ.get("LOG_EVERY", "100"))
    if LOG_EVERY < 1:
        raise ValueError("LOG_EVERY must be a positive number of training steps")
    AUTOS = {"chr%d" % i for i in range(1, 20)}
    random.seed(0); torch.manual_seed(0)

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    # ---- DMR-group holdout and region selection (before reading targets) ----
    REGION_SIZE = int(os.environ.get("REGION_SIZE", "1000"))
    DMR_FOLDS = int(os.environ.get("DMR_FOLDS", "5"))
    DMR_FOLD = int(os.environ.get("DMR_FOLD", "0"))
    DMR_GROUP_GAP = int(os.environ.get("DMR_GROUP_GAP", "1000000"))
    REGION_MIN_CPGS = int(os.environ.get("REGION_MIN_CPGS", "3"))
    ASM_DELTA = float(os.environ.get("ASM_DELTA", "0.2"))
    BACKGROUND_DELTA = float(os.environ.get("BACKGROUND_DELTA", "0.1"))
    if not 0 < TRAIN_PCT <= 100 or REGION_SIZE < 1 or EPOCHS <= 0:
        raise ValueError("Require 0<TRAIN_PCT<=100, REGION_SIZE>=1, EPOCHS>0")
    if BATCH < 12 or BATCH % 4:
        raise ValueError("BATCH must be >=12 and divisible by four")
    with open(BASE + "/ref/xie2012_imprinted_dmrs_mm9.csv") as f:
        layout = RegionLayout(list(csv.DictReader(f)), WIN, DMR_FOLDS, DMR_FOLD, DMR_GROUP_GAP)

    # ---- stream Sarah's table, merge strands per CpG (watson pos = C; crick pos - 1 = same CpG) ----
    log("reading methylation table")
    with zipfile.ZipFile(BASE + "/processed/processed.zip") as zf, \
         zf.open("processed/methylation_cpg_counts_mm9.tsv.gz") as compressed, \
         gzip.GzipFile(fileobj=compressed) as gz, io.TextIOWrapper(gz) as fh:
        next(fh)
        agg = {}
        n = 0
        for line in fh:
            n += 1
            f = line.split("\t")
            c = f[2]
            if c not in AUTOS:
                continue
            pos = int(f[3])
            cpg = pos if f[1] == "watson" else pos - 1
            keep = keep_site(layout, c, cpg, TRAIN_PCT, REGION_SIZE)
            if not keep:
                continue
            k = (f[0], c, cpg)
            v = agg.get(k)
            if v is None:
                v = agg[k] = [0, 0, 0, 0]
            # Fixed columns in the processed table: maternal methylated /
            # unmethylated, then paternal methylated / unmethylated. Aggregate
            # counts before taking fractions so strands are read-weighted.
            v[0] += int(f[13]); v[1] += int(f[14]); v[2] += int(f[17]); v[3] += int(f[18])
    log("rows read", n, "CpG x cross kept", len(agg))

    # ---- classify matched reciprocal CpGs and cap complete sampling units ----
    rec, cpgs, region_manifest = build_records(
        agg, layout, MINCOV, REGION_SIZE, REGION_MIN_CPGS, ASM_DELTA, BACKGROUND_DELTA)
    del agg
    train = cap_training([r for r in rec if r[4] == "train"], MAXTRAIN)
    test = cap_evaluation([r for r in rec if r[4] == "test"], MAXTEST)
    dmr = [r for r in rec if r[4] == "dmr"]
    used_cpgs = {r[0] for r in train + test + dmr}
    fasta_paths = {
        "129": os.environ.get("FASTA_129", BASE + "/ref/mm9_129S1_SvImJ.fa"),
        "CAST": os.environ.get("FASTA_CAST", BASE + "/ref/mm9_CAST_EiJ.fa"),
    }
    log("extracting strain-specific windows", fasta_paths)
    windows, window_qc = extract_strain_windows(
        {k: v for k, v in cpgs.items() if v in used_cpgs}, fasta_paths, WIN)
    # extract_strain_windows keeps both strains or neither, preserving all
    # four observations when a training CpG passes the sequence checks.
    train, test, dmr = [[r for r in rs if (r[0], "129") in windows] for rs in (train, test, dmr)]
    # Validate after sequence filtering; never silently drop a category from balanced batches.
    sampler = RegionBatchSampler(train, BATCH)
    if not test or not dmr:
        raise ValueError("Empty chr19 or held-out DMR evaluation set after coverage/sequence filtering")
    log("window QC", window_qc)
    log("train %d  test(chr19) %d  held-out dmr %d" % (len(train), len(test), len(dmr)))
    log("training pools", sampler.summary())
    selected_regions = {r[8] for r in train}
    for region in region_manifest:
        region["selected_for_training"] = f"{region['chrom']}:{region['start']}-{region['end']}" in selected_regions
    with open(OUT + "/regions.json", "w") as f:
        json.dump({"dmrs": layout.manifest, "candidate_regions": region_manifest,
                   "training_pools": sampler.summary(), "window_qc": window_qc}, f, indent=2)
    del rec, cpgs

    # Encode each (CpG, strain) once. Reusing its input across reciprocal crosses
    # is intentional: the same strain is maternal in one cross and paternal in the other.
    used = sorted({(r[0], strain_for(r[1], r[2])) for r in train + test + dmr})
    pos_of = {j: k for k, j in enumerate(used)}
    IDS, AM = backend.encode([windows[j] for j in used])
    del windows
    log(backend.name, "encoded", IDS.shape, "device", str(device))

    def batches(rs, bs, shuffle):
        if shuffle:
            if rs is not train or bs != BATCH:
                raise ValueError("Balanced sampling is only valid for the configured training set")
            record_batches = sampler.batches()
        else:
            # Evaluation visits each retained record once; oversampling is a
            # training choice and must not inflate the reported metrics.
            record_batches = (rs[i:i + bs] for i in range(0, len(rs), bs))
        for b in record_batches:
            k = torch.tensor([pos_of[(r[0], strain_for(r[1], r[2]))] for r in b])
            yield (IDS[k].to(device, non_blocking=True), AM[k].to(device, non_blocking=True),
                   torch.tensor([r[2] for r in b]).to(device), torch.tensor([r[3] for r in b], dtype=torch.float32).to(device), b)

    ymean = sum(r[3] for r in train) / len(train)
    results = {"config": dict(win=WIN, train_pct=TRAIN_PCT, mincov=MINCOV, epochs=EPOCHS, batch=BATCH, n_train=len(train), n_test=len(test), n_dmr=len(dmr)),
               "baseline_predict_train_mean": {"test_mse": sum((ymean - r[3]) ** 2 for r in test) / len(test), "dmr_mse": sum((ymean - r[3]) ** 2 for r in dmr) / max(len(dmr), 1)}}
    log("baseline", results["baseline_predict_train_mean"])

    results["config"]["backend"] = backend.name
    if hasattr(backend, "metadata"):
        results["config"]["encoder_config"] = backend.metadata
    results["config"]["device"] = str(device)
    results["config"]["loss"] = "per_allele_mse"
    results["config"]["monitoring"] = dict(
        log_every=LOG_EVERY, logit_clip=LOGIT_EPS, scope="train_batch_pre_update",
        methylation_threshold=METHYLATION_THRESHOLD,
        methylation_positive_class="observed fraction >= threshold; predictions use the same threshold",
        methylation_balanced_accuracy="mean sensitivity and specificity; null without both observed classes",
        g_target="same-strain reciprocal mean logit", p_target="same-strain reciprocal half logit difference",
        direction_target="published methylated parent per locus", dmr_mae="mean parental fraction per locus/cross",
        positive_class="annotated imprinted region", negative_classes=["strain_associated", "background"],
        classification_score="mean over CpGs of abs(mean reciprocal parental fraction differences)",
        auprc_method="non-interpolated average precision", duplicate_policy="average predictions per unique observation")
    results["config"]["encoder_lr"] = backend.encoder_lr
    results["config"]["head_lr"] = 1e-3
    results["config"][CONDITION] = dict(ARCHITECTURE, encoder=backend.encoder_name, pooling=backend.pooling)
    results["config"]["region_sampling"] = dict(
        region_size=REGION_SIZE, min_cpgs=REGION_MIN_CPGS, asm_delta=ASM_DELTA,
        background_delta=BACKGROUND_DELTA, dmr_folds=DMR_FOLDS, dmr_fold=DMR_FOLD,
        dmr_group_gap=DMR_GROUP_GAP, train_pct_unit="genomic_bins", seed=0,
        categories="equal quartet allocation with rotating remainder",
        training_pools=sampler.summary(), window_qc=window_qc)
    results["config"]["sequence"] = dict(mode="strain_specific", fasta_paths=fasta_paths,
        cross_mapping={"F1i": ["129", "CAST"], "F1r": ["CAST", "129"]})

    for cond, use_parent in (("A_sequence_only", False), ("B_sequence_plus_parent", True), (CONDITION, None)):
        torch.manual_seed(0); random.seed(0)
        sampler = RegionBatchSampler(train, BATCH, seed=0)
        # Reset the RNG and sampler for fair conditions; only the head design changes.
        # A/B use scalar regression (optionally a parent embedding); C uses b +/- p.
        encoder = backend.make_encoder()
        model = (BaselineImprintingModel(encoder) if cond == CONDITION
                 else SequenceMethylationModel(encoder, use_parent)).to(device)
        del encoder
        head_params = list(model.head_parameters())
        opt = torch.optim.AdamW([{"params": model.b.parameters(), "lr": backend.encoder_lr},
                                 {"params": head_params, "lr": 1e-3}], weight_decay=0.01)
        steps = max(1, math.ceil(sampler.steps_per_epoch * EPOCHS))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[backend.encoder_lr, 1e-3], total_steps=steps, pct_start=0.05)
        log(cond, "training", steps, "steps")
        t0 = time.time(); step = 0; run = 0.0
        # Write and flush each logged batch so progress survives interruption.
        # These use the training forward (before the optimizer update), not
        # a second pass on held-out regions; dropout remains in training mode.
        with open(OUT + "/" + cond + ".steps.jsonl", "w") as step_log:
            while step < steps:
                for ids, am, par, y, records in batches(train, BATCH, True):
                    # Each batch includes complete parental/cross quartets. Use the same
                    # per-allele regression objective for both encoders and all heads.
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        prediction, heads = predict_with_components(model, ids, am, par)
                        loss = nn.functional.mse_loss(prediction, y)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                    run = 0.98 * run + 0.02 * loss.item(); step += 1
                    if step % LOG_EVERY == 0 or step == steps:
                        metrics = diagnostics(records, prediction.detach().float().cpu().tolist(), detach_components(heads))
                        progress = dict(condition=cond, backend=backend.name, split="train_batch", step=step,
                                        total_steps=steps, loss=loss.item(), loss_ema=run,
                                        examples_per_second=step * BATCH / (time.time() - t0), **metrics)
                        line = json.dumps(progress, allow_nan=False)
                        step_log.write(line + "\n")
                        step_log.flush()
                        log("STEP", line)
                    if step >= steps:
                        break
        res = {"train_minutes": (time.time() - t0) / 60}
        res["test_chr19"], _ = evaluate(model, test, batches, device_type=device.type)
        res["dmr"], _ = evaluate(model, dmr, batches, device_type=device.type)
        results[cond] = res
        # Keep detailed region predictions in JSON rather than flooding Slurm logs.
        log(cond, json.dumps({k: ({a: b for a, b in v.items() if a != "region_cross_metrics"}
                                 if isinstance(v, dict) else v) for k, v in res.items()}))
        if backend.save_checkpoints:
            torch.save({"model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "config": results["config"], "condition": cond}, OUT + "/" + cond + ".pt")
        del model, opt, sched, head_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(OUT + "/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    log("RESULTS", OUT + "/metrics.json")
    print("FINETUNE_OK")
    return results
