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
from .monitoring import diagnostics, predict_with_components, detach_components, LOGIT_EPS, METHYLATION_THRESHOLD, IMPRINTING_THRESHOLD
from .regions import (RegionLayout, RegionBatchSampler, keep_site, build_records,
                      cap_training, cap_evaluation, extract_strain_windows, strain_for, detection_negatives)
from .losses import methylation_mse, reciprocal_contrast_mse
from .selection import (BestCheckpoint, cap_validation, direction_audit, region_scores,
                        select_thresholds, detection_report, methylation_strata, balanced_validation_score)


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
    LOW_WEIGHT = float(os.environ.get("LOW_METHYLATION_WEIGHT", "1"))
    if not math.isfinite(LOW_WEIGHT) or LOW_WEIGHT <= 0:
        raise ValueError("LOW_METHYLATION_WEIGHT must be finite and positive")
    MAX_NEGATIVE_REGIONS = int(os.environ.get("MAX_NEGATIVE_REGIONS", "200"))
    MAX_NEGATIVE_CPGS = int(os.environ.get("MAX_NEGATIVE_CPGS", "32"))
    VALIDATION = os.environ.get("VALIDATION", "1") == "1"
    BALANCE_DIRECTION = os.environ.get("BALANCE_DIRECTION", "1") == "1"
    SEED = int(os.environ.get("SEED", "0"))
    HEAD_WIDTH = int(os.environ.get("HEAD_WIDTH", "256"))
    HEAD_DROPOUT = float(os.environ.get("HEAD_DROPOUT", "0"))
    WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", ".01"))
    CONTRAST_WEIGHT = float(os.environ.get("CONTRAST_WEIGHT", "0"))
    VAL_EVERY = int(os.environ.get("VAL_EVERY", "100"))
    PATIENCE = int(os.environ.get("PATIENCE", "5"))
    VAL_SCORE = os.environ.get("VAL_SCORE", "balanced")
    SELECT_AFTER = float(os.environ.get("SELECT_AFTER", ".1"))
    STOP_AFTER = float(os.environ.get("STOP_AFTER", ".5"))
    if VAL_SCORE not in ('balanced','dmr_mae') or not 0 <= SELECT_AFTER <= STOP_AFTER <= 1:
        raise ValueError('Require VAL_SCORE=balanced|dmr_mae and 0<=SELECT_AFTER<=STOP_AFTER<=1')
    MIN_DELTA = float(os.environ.get("MIN_DELTA", "0"))
    MIN_RECALL = float(os.environ.get("MIN_RECALL", ".8"))
    MIN_PRECISION = float(os.environ.get("MIN_PRECISION", ".5"))
    VALIDATION_PCT = int(os.environ.get("VALIDATION_PCT", "20"))
    VALIDATION_BLOCK = int(os.environ.get("VALIDATION_BLOCK", "1000000"))
    if VAL_EVERY < 1 or any(not math.isfinite(v) or v < 0 for v in (CONTRAST_WEIGHT, WEIGHT_DECAY)):
        raise ValueError("Invalid validation interval, contrast weight or weight decay")
    # Validate selection settings before loading the large methylation archive.
    BestCheckpoint(PATIENCE, MIN_DELTA)
    select_thresholds([], MIN_RECALL, MIN_PRECISION)
    CONDITIONS = tuple(x for x in os.environ.get("TRAIN_CONDITIONS", ",".join(("A_sequence_only", "B_sequence_plus_parent", CONDITION))).split(",") if x)
    allowed_conditions = {"A_sequence_only", "B_sequence_plus_parent", CONDITION}
    if not CONDITIONS or len(set(CONDITIONS)) != len(CONDITIONS) or not set(CONDITIONS) <= allowed_conditions:
        raise ValueError(f"TRAIN_CONDITIONS must be a comma-separated subset of {sorted(allowed_conditions)}")
    AUTOS = {"chr%d" % i for i in range(1, 20)}
    random.seed(SEED); torch.manual_seed(SEED)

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
    if MAX_NEGATIVE_REGIONS < 1 or MAX_NEGATIVE_CPGS < REGION_MIN_CPGS:
        raise ValueError("Require MAX_NEGATIVE_REGIONS>=1 and MAX_NEGATIVE_CPGS>=REGION_MIN_CPGS")
    with open(BASE + "/ref/xie2012_imprinted_dmrs_mm9.csv") as f:
        layout = RegionLayout(list(csv.DictReader(f)), WIN, DMR_FOLDS, DMR_FOLD, DMR_GROUP_GAP,
                              VALIDATION, VALIDATION_PCT, VALIDATION_BLOCK)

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
    validation = cap_validation([r for r in rec if r[4] == 'validation'], MAX_NEGATIVE_REGIONS, MAX_NEGATIVE_CPGS, REGION_MIN_CPGS, BACKGROUND_DELTA)
    train = cap_training([r for r in rec if r[4] == "train"], MAXTRAIN)
    test = cap_evaluation([r for r in rec if r[4] == "test"], MAXTEST)
    dmr = [r for r in rec if r[4] == "dmr"]
    # Select empirical negatives from the uncapped chr19 pool: MAXTEST samples
    # pairs and can otherwise destroy the reciprocal quartets needed for AUROC.
    negatives = detection_negatives(rec, MAX_NEGATIVE_REGIONS, MAX_NEGATIVE_CPGS, REGION_MIN_CPGS)
    used_cpgs = {r[0] for r in train + test + dmr + negatives + validation}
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
    validation = cap_validation([r for r in validation if (r[0], "129") in windows], MAX_NEGATIVE_REGIONS, MAX_NEGATIVE_CPGS, REGION_MIN_CPGS, BACKGROUND_DELTA)
    if VALIDATION and {r[7] for r in validation} != {'imprinted', 'background', 'strain_associated'}:
        raise ValueError("Inner validation needs DMRs and both control categories after QC. Increase TRAIN_PCT/VALIDATION_PCT; do not substitute outer test data.")
    negatives = detection_negatives([r for r in negatives if (r[0], "129") in windows],
                                    MAX_NEGATIVE_REGIONS, MAX_NEGATIVE_CPGS, REGION_MIN_CPGS)
    detection = dmr + negatives
    negative_ids = {r[0] for r in negatives}
    negative_positions = {idx: pos for (chrom, pos), idx in cpgs.items() if idx in negative_ids}
    negative_manifest = [dict(region=region, category=next(r[7] for r in negatives if r[8] == region),
                              n_cpgs=len({r[0] for r in negatives if r[8] == region}),
                              cpg_positions_mm9=sorted({negative_positions[r[0]] for r in negatives if r[8] == region}))
                         for region in sorted({r[8] for r in negatives})]
    log("held-out imprinting negatives", len(negative_manifest), "regions", len(negatives), "alleles")
    if not negatives:
        log("WARNING: no eligible chr19 negatives; imprinting detection AUROC/AP will remain null")
    # Validate after sequence filtering; never silently drop a category from balanced batches.
    sampler = RegionBatchSampler(train, BATCH, seed=SEED, balance_direction=BALANCE_DIRECTION)
    if not test or not dmr:
        raise ValueError("Empty chr19 or held-out DMR evaluation set after coverage/sequence filtering")
    log("window QC", window_qc)
    log("train %d  test(chr19) %d  held-out dmr %d" % (len(train), len(test), len(dmr)))
    log("training pools", sampler.summary())
    log("inner validation", len(validation), "alleles", "direction pools", {k: len(v) for k, v in sampler.directions.items()})
    if BALANCE_DIRECTION and len(sampler.directions) < 2:
        log("WARNING: only one published direction remains in training; cannot balance absent direction")
    audit = direction_audit(train + validation + dmr)
    selected_regions = {r[8] for r in train}
    for region in region_manifest:
        region["selected_for_training"] = f"{region['chrom']}:{region['start']}-{region['end']}" in selected_regions
    with open(OUT + "/regions.json", "w") as f:
        json.dump({"dmrs": layout.manifest, "candidate_regions": region_manifest,
                   "training_pools": sampler.summary(), "window_qc": window_qc,
                   "imprinting_detection_negatives": negative_manifest,
                   "direction_audit": audit,
                   "validation_regions": sorted({r[8] for r in validation}),
                   "training_regions": sorted({r[8] for r in train}),
                   "direction_training_groups": {k: sorted(v) for k, v in sampler.directions.items()}}, f, indent=2)
    del rec, cpgs

    # Encode each (CpG, strain) once. Reusing its input across reciprocal crosses
    # is intentional: the same strain is maternal in one cross and paternal in the other.
    used = sorted({(r[0], strain_for(r[1], r[2])) for r in train + test + dmr + negatives + validation})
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
    results = {"config": dict(win=WIN, train_pct=TRAIN_PCT, mincov=MINCOV, epochs=EPOCHS, batch=BATCH, maxtrain=MAXTRAIN, maxtest=MAXTEST, n_train=len(train), n_test=len(test), n_dmr=len(dmr), conditions=list(CONDITIONS)),
               "baseline_predict_train_mean": {"test_mse": sum((ymean - r[3]) ** 2 for r in test) / len(test), "dmr_mse": sum((ymean - r[3]) ** 2 for r in dmr) / max(len(dmr), 1)}}
    log("baseline", results["baseline_predict_train_mean"])

    results["config"]["seed"] = SEED
    results["config"]["head_config"] = dict(width=HEAD_WIDTH, dropout=HEAD_DROPOUT)
    results["config"]["weight_decay"] = WEIGHT_DECAY
    results["config"]["validation"] = dict(enabled=VALIDATION, dmr_fold=(DMR_FOLD + 1) % DMR_FOLDS,
        background_pct=VALIDATION_PCT, background_block=VALIDATION_BLOCK, every=VAL_EVERY,
        patience=PATIENCE, min_delta=MIN_DELTA, selection_metric=VAL_SCORE, select_after=SELECT_AFTER, stop_after=STOP_AFTER,
        n_records=len(validation), min_recall=MIN_RECALL, min_precision=MIN_PRECISION,
        selection_scope="inner validation only; outer folds and chr19 never used for selection")
    results["config"]["backend"] = backend.name
    if hasattr(backend, "metadata"):
        results["config"]["encoder_config"] = backend.metadata
    results["config"]["device"] = str(device)
    results["config"]["loss"] = "per_allele_mse" if LOW_WEIGHT == 1 else "weighted_per_allele_mse"
    results["config"]["loss_config"] = dict(low_methylation_weight=LOW_WEIGHT, threshold=.5,
        normalization="sum(weight * squared_error) / sum(weight)", evaluation="unweighted",
        contrast_weight=CONTRAST_WEIGHT, contrast="same-strain reciprocal fraction difference MSE")
    results["config"]["imprinting_detection"] = dict(
        negatives="chr19 reciprocal-methylation-rule controls, outside annotated DMR buffers",
        label_status="empirical, not independently validated non-imprinting",
        max_negative_regions=MAX_NEGATIVE_REGIONS, max_negative_cpgs=MAX_NEGATIVE_CPGS,
        min_cpgs=REGION_MIN_CPGS, n_negative_regions=len(negative_manifest),
        selection="deterministic alternating strain/background regions; complete quartets",
        caution="chr19 controls repeat across folds; AP depends on selected class prevalence")
    results["config"]["monitoring"] = dict(
        log_every=LOG_EVERY, logit_clip=LOGIT_EPS, scope="train_batch_pre_update",
        methylation_threshold=METHYLATION_THRESHOLD, imprinting_threshold=IMPRINTING_THRESHOLD,
        methylation_positive_class="observed fraction >= threshold; predictions use the same threshold",
        methylation_macro_f1="equal mean high/low F1; null without both observed classes",
        methylation_mcc="Matthews correlation; null if denominator is zero",
        methylation_balanced_accuracy="mean sensitivity and specificity; null without both observed classes",
        g_target="same-strain reciprocal mean logit", p_target="same-strain reciprocal half logit difference",
        direction_target="published methylated parent per locus", dmr_mae="mean parental fraction per locus/cross",
        positive_class="annotated imprinted region", negative_classes=["strain_associated", "background"],
        classification_score="mean over CpGs of abs(mean reciprocal parental fraction differences)",
        auprc_method="non-interpolated average precision", duplicate_policy="average predictions per unique observation")
    results["config"]["encoder_lr"] = backend.encoder_lr
    results["config"]["head_lr"] = 1e-3
    results["config"][CONDITION] = dict(ARCHITECTURE, encoder=backend.encoder_name, pooling=backend.pooling,
        heads=f"hidden_size -> {HEAD_WIDTH} -> GELU -> dropout({HEAD_DROPOUT}) -> 1 (independent)")
    results["config"]["region_sampling"] = dict(
        region_size=REGION_SIZE, min_cpgs=REGION_MIN_CPGS, asm_delta=ASM_DELTA,
        background_delta=BACKGROUND_DELTA, dmr_folds=DMR_FOLDS, dmr_fold=DMR_FOLD,
        dmr_group_gap=DMR_GROUP_GAP, train_pct_unit="genomic_bins", seed=SEED,
        balance_direction=BALANCE_DIRECTION, direction_source="published annotation; observed audit does not alter targets",
        categories="equal quartet allocation with rotating remainder",
        imprinted_sampling="direction -> group -> locus -> quartet" if BALANCE_DIRECTION else "group -> quartet",
        training_pools=sampler.summary(), window_qc=window_qc)
    results["config"]["sequence"] = dict(mode="strain_specific", fasta_paths=fasta_paths,
        cross_mapping={"F1i": ["129", "CAST"], "F1r": ["CAST", "129"]})

    for cond, use_parent in (("A_sequence_only", False), ("B_sequence_plus_parent", True), (CONDITION, None)):
        if cond not in CONDITIONS:
            continue
        torch.manual_seed(SEED); random.seed(SEED)
        sampler = RegionBatchSampler(train, BATCH, seed=SEED, balance_direction=BALANCE_DIRECTION)
        # Reset the RNG and sampler for fair conditions; only the head design changes.
        # A/B use scalar regression (optionally a parent embedding); C uses b +/- p.
        encoder = backend.make_encoder()
        model = (BaselineImprintingModel(encoder, HEAD_WIDTH, HEAD_DROPOUT) if cond == CONDITION
                 else SequenceMethylationModel(encoder, use_parent, HEAD_WIDTH, HEAD_DROPOUT)).to(device)
        del encoder
        head_params = list(model.head_parameters())
        opt = torch.optim.AdamW([{"params": model.b.parameters(), "lr": backend.encoder_lr},
                                 {"params": head_params, "lr": 1e-3}], weight_decay=WEIGHT_DECAY)
        steps = max(1, math.ceil(sampler.steps_per_epoch * EPOCHS))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[backend.encoder_lr, 1e-3], total_steps=steps, pct_start=(0.05 if steps > 40 else 0.3 if steps > 3 else 0.5 / steps))
        log(cond, "training", steps, "steps")
        t0 = time.time(); step = 0; run = 0.0
        best = BestCheckpoint(PATIENCE, MIN_DELTA, max(1, math.ceil(steps*SELECT_AFTER)), math.ceil(steps*STOP_AFTER))
        validation_history = []
        stopped = False
        # Write and flush each logged batch so progress survives interruption.
        # These use the training forward (before the optimizer update), not
        # a second pass on held-out regions; dropout remains in training mode.
        with open(OUT + "/" + cond + ".steps.jsonl", "w") as step_log, \
             open(OUT + "/" + cond + ".validation.jsonl", "w") as val_log:
            while step < steps and not stopped:
                for ids, am, par, y, records in batches(train, BATCH, True):
                    # Each batch includes complete parental/cross quartets. Use the same
                    # per-allele regression objective for both encoders and all heads.
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        prediction, heads = predict_with_components(model, ids, am, par)
                        allele_loss = methylation_mse(prediction, y, LOW_WEIGHT)
                        contrast_loss = reciprocal_contrast_mse(prediction, y, records)
                        loss = allele_loss + CONTRAST_WEIGHT * contrast_loss
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                    run = 0.98 * run + 0.02 * loss.item(); step += 1
                    if VALIDATION and (step % VAL_EVERY == 0 or step == steps):
                        val_metrics, val_predictions = evaluate(model, validation, batches, device_type=device.type)
                        balanced = balanced_validation_score(validation, val_predictions)
                        score = balanced['score'] if VAL_SCORE == 'balanced' else val_metrics['diagnostics']['dmr_mae']
                        stopped = best.update(model, score, step)
                        entry = dict(step=step, score=score, balanced_score=balanced,
                                     dmr_mae=val_metrics['diagnostics']['dmr_mae'], mse=val_metrics['mse'],
                                     eligible=step >= best.eligible_step,
                                     selected_step=best.step, stop=stopped)
                        validation_history.append(entry)
                        val_log.write(json.dumps(entry, allow_nan=False) + '\n')
                        val_log.flush()
                        log('VALIDATION', cond, entry)
                    if step % LOG_EVERY == 0 or step == steps or stopped:
                        metrics = diagnostics(records, prediction.detach().float().cpu().tolist(), detach_components(heads))
                        progress = dict(condition=cond, backend=backend.name, split="train_batch", step=step,
                                        total_steps=steps, loss=loss.item(), loss_ema=run,
                                        allele_loss=allele_loss.item(), contrast_loss=contrast_loss.item(),
                                        mse=nn.functional.mse_loss(prediction.float(), y).item(),
                                        examples_per_second=step * BATCH / (time.time() - t0), **metrics)
                        line = json.dumps(progress, allow_nan=False)
                        step_log.write(line + "\n")
                        step_log.flush()
                        log("STEP", line)
                    if step >= steps or stopped:
                        break
        selection = None
        res = {"train_minutes": (time.time() - t0) / 60, "steps_trained": step,
               "selected_step": best.step if VALIDATION else step, "early_stopped": stopped}
        if backend.save_checkpoints:
            # Preserve the last state for diagnosis; it is never selected using test scores.
            torch.save({'model_state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'config': results['config'], 'condition': cond, 'selected_step': step,
                        'checkpoint_role': 'last'}, OUT + '/' + cond + '.last.pt')
        if VALIDATION:
            model.load_state_dict(best.state)
            res['validation'], val_predictions = evaluate(model, validation, batches, device_type=device.type)
            selection = select_thresholds(region_scores(validation, val_predictions), MIN_RECALL, MIN_PRECISION)
            res['threshold_selection'] = selection
            res['validation_history'] = validation_history
        for split, records in [('test_chr19', test), ('dmr', dmr), ('imprinting_detection', detection)]:
            res[split], predictions = evaluate(model, records, batches, device_type=device.type)
            res[split]['operating_points'] = detection_report(records, predictions, selection)
            res[split]['methylation_strata'] = methylation_strata(records, predictions)
        results[cond] = res
        # Keep detailed region predictions in JSON rather than flooding Slurm logs.
        log(cond, json.dumps({k: ({a: b for a, b in v.items() if a not in ("region_cross_metrics", "operating_points", "methylation_strata")}
                                 if isinstance(v, dict) else v) for k, v in res.items()}))
        if backend.save_checkpoints:
            torch.save({"model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "config": results["config"], "condition": cond, "selected_step": res["selected_step"]}, OUT + "/" + cond + ".pt")
        del model, opt, sched, head_params, best
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(OUT + "/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    log("RESULTS", OUT + "/metrics.json")
    print("FINETUNE_OK")
    return results
