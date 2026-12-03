"""Step and held-out diagnostics for reciprocal-cross methylation predictions.

G means the baseline b(S) logit, not a demonstrated genetic/causal effect.
Targets for one strain compare that strain under maternal and paternal origin
in opposite crosses: G=(logit(y_m)+logit(y_p))/2, P=(logit(y_m)-logit(y_p))/2.
Fractions are clipped only for these logit transforms. Small/constant samples
return None rather than reporting a spurious zero correlation or perfect AUC.
"""
from collections import defaultdict
import math

from .regions import CROSSES, strain_for

LOGIT_EPS = 1e-4
METHYLATION_THRESHOLD = 0.5
IMPRINTING_THRESHOLD = 0.1  # Absolute reciprocal parental fraction contrast; fixed before evaluation.


def mean(values):
    return sum(values) / len(values)


def average_ranks(values):
    """One-based ranks with average rank for tied values."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            ranks[i] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman(actual, predicted):
    if len(actual) != len(predicted):
        raise ValueError('Correlation arrays must have equal lengths')
    if len(actual) < 2:
        return None
    a, b = average_ranks(actual), average_ranks(predicted)
    am, bm = mean(a), mean(b)
    a = [x - am for x in a]
    b = [x - bm for x in b]
    denominator = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / denominator if denominator else None


def binary_ranking(labels, scores):
    """AUROC and non-interpolated average precision (reported as AUPRC).

    ROC uses average ranks, giving tied positive/negative pairs half credit.
    AP groups tied scores at the same threshold, making it order-independent.
    Both are undefined here when either class is absent.
    """
    if len(labels) != len(scores):
        raise ValueError('Labels and scores must have equal lengths')
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None, None
    ranks = average_ranks(scores)
    auc = (sum(rank for rank, label in zip(ranks, labels) if label)
           - positives * (positives + 1) / 2) / (positives * negatives)
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    start, tp, ap = 0, 0, 0.
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        added = sum(labels[i] for i in order[start:end])
        tp += added
        ap += (added / positives) * (tp / end)
        start = end
    return auc, ap


def logit(fraction):
    fraction = min(1 - LOGIT_EPS, max(LOGIT_EPS, fraction))
    return math.log(fraction / (1 - fraction))


def methylation_accuracy(actual, predicted):
    """Threshold fractions, not imprinting scores; 0.5 belongs to the high class.

    Balanced accuracy averages sensitivity and specificity. Require both
    observed classes so a one-class batch cannot look perfectly balanced.
    Counts describe unique CpG/cross/parent observations when used below.
    """
    if len(actual) != len(predicted):
        raise ValueError('Targets and predictions must have equal lengths')
    tp = tn = fp = fn = 0
    for target, prediction in zip(actual, predicted):
        high = target >= METHYLATION_THRESHOLD
        called = prediction >= METHYLATION_THRESHOLD
        tp += int(high and called)
        tn += int(not high and not called)
        fp += int(not high and called)
        fn += int(high and not called)
    n = len(actual)
    positives, negatives = tp + fn, tn + fp
    f1_high = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
    f1_low = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.
    mcc_denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(
        methylation_precision=tp / (tp + fp) if tp + fp else None,
        methylation_recall=tp / positives if positives else None,
        methylation_specificity=tn / negatives if negatives else None,
        methylation_false_positive_rate=fp / negatives if negatives else None,
        methylation_f1=f1_high if n else None,
        methylation_f1_low=f1_low if n else None,
        methylation_macro_f1=(f1_high + f1_low) / 2 if positives and negatives else None,
        methylation_mcc=(tp * tn - fp * fn) / mcc_denominator if mcc_denominator else None,
        methylation_accuracy=(tp + tn) / n if n else None,
        methylation_balanced_accuracy=(tp / positives + tn / negatives) / 2
        if positives and negatives else None,
        methylation_majority_class_accuracy=max(positives, negatives) / n if n else None,
        methylation_n_positive=positives, methylation_n_negative=negatives,
        methylation_tp=tp, methylation_tn=tn, methylation_fp=fp, methylation_fn=fn)


def diagnostics(records, predictions, components=None):
    """Compute metrics on unique sampled observations without an extra forward.

    components optionally holds raw baseline/imprinting outputs from condition
    C. For A/B, implied G/P are reconstructed from predicted allele logits.
    Repeated sampling of the same observation is averaged before scoring, so
    an oversampled CpG does not inflate support counts or dominate a DMR mean.
    """
    if len(records) != len(predictions):
        raise ValueError('Records and predictions must have equal lengths')
    if components is not None and any(len(components[k]) != len(records) for k in ('baseline', 'imprinting')):
        raise ValueError('Head outputs must align with records')
    obs = {}
    for i, (r, pred) in enumerate(zip(records, predictions)):
        key = r[0], r[1], r[2]
        entry = obs.setdefault(key, dict(record=r, predicted=[], baseline=[], imprinting=[]))
        entry['predicted'].append(float(pred))
        if components is not None:
            for name in ('baseline', 'imprinting'):
                entry[name].append(float(components[name][i]))
    for entry in obs.values():
        entry['predicted'] = mean(entry['predicted'])

    # Same strain across reciprocal crosses is essential: pairing different
    # strain sequences within one cross would confound the G and P targets.
    strains, pairs = defaultdict(dict), defaultdict(dict)
    for (cpg, cross, parent), entry in obs.items():
        pairs[(cpg, cross)][parent] = entry
        if cross in CROSSES:
            strains[(cpg, strain_for(cross, parent))][parent] = entry
    actual_g, actual_p, predicted_g, predicted_p = [], [], [], []
    for entries in strains.values():
        if set(entries) != {0, 1}:
            continue
        maternal, paternal = entries[0], entries[1]
        lm, lp = logit(maternal['record'][3]), logit(paternal['record'][3])
        actual_g.append((lm + lp) / 2)
        actual_p.append((lm - lp) / 2)
        if components is not None:
            predicted_g.append(mean(maternal['baseline'] + paternal['baseline']))
            predicted_p.append(mean(maternal['imprinting'] + paternal['imprinting']))
        else:
            pm, pp = logit(maternal['predicted']), logit(paternal['predicted'])
            predicted_g.append((pm + pp) / 2)
            predicted_p.append((pm - pp) / 2)

    # Published locus (not the larger fold group) is the unit for DMR errors.
    # First average CpGs within cross/parent; then weight each locus equally.
    loci, reciprocal = {}, defaultdict(dict)
    for (cpg, cross), entries in pairs.items():
        if set(entries) != {0, 1}:
            continue
        r = entries[0]['record']
        predicted = [entries[p]['predicted'] for p in (0, 1)]
        observed = [entries[p]['record'][3] for p in (0, 1)]
        reciprocal[cpg][cross] = (predicted[0] - predicted[1], r)
        if r[5] in ('maternal', 'paternal'):
            locus = loci.setdefault(r[6], dict(parent=r[5], cells=defaultdict(list)))
            for parent in (0, 1):
                locus['cells'][(cross, parent)].append((observed[parent], predicted[parent]))
    maes, difference_maes, directions = [], [], []
    direction_by_parent = defaultdict(list)
    for locus in loci.values():
        cells = {k: (mean([v[0] for v in values]), mean([v[1] for v in values]))
                 for k, values in locus['cells'].items()}
        maes.append(mean([abs(actual - pred) for actual, pred in cells.values()]))
        od, pd = [], []
        for cross, parent in cells:
            if parent == 0 and (cross, 1) in cells:
                od.append(cells[(cross, 0)][0] - cells[(cross, 1)][0])
                pd.append(cells[(cross, 0)][1] - cells[(cross, 1)][1])
        difference_maes.append(mean([abs(a - p) for a, p in zip(od, pd)]))
        # A zero predicted difference is not credited as a correct direction.
        directions.append(mean(pd) > 0 if locus['parent'] == 'maternal' else mean(pd) < 0)
        direction_by_parent[locus['parent']].append(directions[-1])

    # Region classification uses only explicit imprinted/strain/background
    # labels, not unannotated chr19 CpGs assumed to be negative. Averaging the
    # reciprocal contrasts cancels a pure strain effect before taking abs().
    from .selection import region_scores
    regions = region_scores(records, predictions)
    labels = [r['label'] for r in regions]
    scores = [r['score'] for r in regions]
    auc, ap = binary_ranking(labels, scores)
    classification = {key.replace('methylation_', 'imprinting_'): value
                      for key, value in methylation_accuracy(
                          labels, [int(score >= IMPRINTING_THRESHOLD) for score in scores]).items()}
    return dict(
        **methylation_accuracy([e['record'][3] for e in obs.values()],
                               [e['predicted'] for e in obs.values()]),
        **classification,
        g_spearman=spearman(actual_g, predicted_g), p_spearman=spearman(actual_p, predicted_p),
        gp_n_strains=len(actual_g), gp_prediction_source='heads' if components is not None else 'implied_logits',
        imprinting_direction_accuracy=mean(directions) if directions else None,
        imprinting_direction_by_parent={p: dict(n=len(v), accuracy=mean(v)) for p,v in direction_by_parent.items()},
        imprinting_direction_balanced_accuracy=mean([mean(v) for v in direction_by_parent.values()]) if len(direction_by_parent)==2 else None,
        dmr_mae=mean(maes) if maes else None,
        dmr_difference_mae=mean(difference_maes) if difference_maes else None,
        dmr_n_loci=len(loci), imprinting_auroc=auc, imprinting_auprc=ap,
        classification_positive_fraction=mean(labels) if labels else None,
        classification_n_regions=len(labels), classification_n_positive=sum(labels),
        classification_n_negative=len(labels)-sum(labels), n_unique_examples=len(obs))


def predict_with_components(model, ids, mask, parent):
    """Use one encoder pass for both the loss and optional raw G/P diagnostics."""
    import torch
    from .imprinting import BaselineImprintingModel

    if isinstance(model, BaselineImprintingModel):
        outputs = model.predict_both(ids, mask)
        prediction = torch.stack((outputs['maternal'], outputs['paternal']), -1).gather(
            1, parent.unsqueeze(-1)).squeeze(-1)
        return prediction, {key: outputs[key] for key in ('baseline', 'imprinting')}
    return model(ids, mask, parent), None


def detach_components(components):
    if components is None:
        return None
    return {key: value.detach().float().cpu().tolist() for key, value in components.items()}
