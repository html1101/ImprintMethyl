"""Shared per-allele and paired methylation evaluation for all conditions."""

import torch

from .monitoring import diagnostics, predict_with_components, detach_components


def pearson(a, b):
    a = torch.tensor(a); b = torch.tensor(b)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))

def evaluate(model, rs, batches, device_type="cuda"):
    if not rs:
        raise ValueError("Cannot evaluate an empty dataset")
    was_training = model.training
    model.eval(); preds = []
    components = None
    with torch.no_grad():
        for ids, am, par, y, b in batches(rs, 256, False):
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda" and torch.cuda.is_bf16_supported()):
                p, heads = predict_with_components(model, ids, am, par)
            preds += p.float().cpu().tolist()
            if heads is not None:
                if components is None:
                    components = {"baseline": [], "imprinting": []}
                for key, values in detach_components(heads).items():
                    components[key].extend(values)
    model.train(was_training)
    ys = [r[3] for r in rs]
    out = {"n": len(rs), "mse": sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(rs), "pearson": pearson(preds, ys)}
    # Pair by genomic CpG and cross, not by encoded sequence: each parent can
    # use a different strain window, while its label still refers to this CpG.
    # Compare maternal - paternal difference per CpG x cross.
    pair = {}
    for r, p in zip(rs, preds):
        pair.setdefault((r[0], r[1]), {})[r[2]] = (p, r[3], r[5], r[6])
    pd_, od_, loci = [], [], {}
    for k, v in pair.items():
        if 0 in v and 1 in v:
            pdiff = v[0][0] - v[1][0]; odiff = v[0][1] - v[1][1]
            pd_.append(pdiff); od_.append(odiff)
            if v[0][2]:
                loci.setdefault(v[0][3], [v[0][2], [], []])
                loci[v[0][3]][1].append(odiff); loci[v[0][3]][2].append(pdiff)
    out["diff_pearson"] = pearson(pd_, od_) if len(pd_) > 2 and torch.tensor(pd_).std() > 1e-6 else 0.0
    out["mean_abs_obs_diff"] = sum(abs(x) for x in od_) / max(len(od_), 1)
    out["mean_abs_pred_diff"] = sum(abs(x) for x in pd_) / max(len(pd_), 1)
    if loci:
        def sign_ok(par, m):
            return (m > 0) if par == "maternal" else (m < 0)
        obs_ok = sum(sign_ok(par, sum(o) / len(o)) for par, o, p in loci.values())
        pred_ok = sum(sign_ok(par, sum(p) / len(p)) for par, o, p in loci.values())
        out["dmr_loci"] = len(loci); out["dmr_obs_direction_matches_published"] = obs_ok; out["dmr_pred_direction_matches_published"] = pred_ok
    if all(len(r) >= 9 for r in rs):
        # Equal weight per region x reciprocal cross, after averaging its CpGs.
        region_values = {}
        for r, prediction in zip(rs, preds):
            key = (r[8], r[1])
            entry = region_values.setdefault(key, {"region": r[8], "cross": r[1],
                "category": r[7], "observed": [[], []], "predicted": [[], []]})
            entry["observed"][r[2]].append(r[3])
            entry["predicted"][r[2]].append(prediction)
        rows = []
        for entry in region_values.values():
            if not all(entry["observed"]):
                continue
            observed = [sum(v) / len(v) for v in entry.pop("observed")]
            predicted = [sum(v) / len(v) for v in entry.pop("predicted")]
            rows.append(dict(entry, observed_maternal=observed[0], observed_paternal=observed[1],
                predicted_maternal=predicted[0], predicted_paternal=predicted[1],
                observed_difference=observed[0]-observed[1], predicted_difference=predicted[0]-predicted[1]))
        out["region_cross_metrics"] = rows
        out["region_difference_mse"] = (sum((r["observed_difference"]-r["predicted_difference"])**2
                                               for r in rows) / len(rows)) if rows else None
    out["diagnostics"] = diagnostics(rs, preds, components)
    return out, preds
