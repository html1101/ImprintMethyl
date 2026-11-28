"""Shared per-allele and paired methylation evaluation for all conditions."""

import torch


def pearson(a, b):
    a = torch.tensor(a); b = torch.tensor(b)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))

def evaluate(model, rs, batches, device_type="cuda"):
    model.eval(); preds = []
    with torch.no_grad():
        for ids, am, par, y, b in batches(rs, 256, False):
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                p = model(ids, am, par)
            preds += p.float().cpu().tolist()
    model.train()
    ys = [r[3] for r in rs]
    out = {"n": len(rs), "mse": sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(rs), "pearson": pearson(preds, ys)}
    # maternal - paternal difference per CpG x cross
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
    return out, preds
