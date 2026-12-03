"""Inner-validation selection and complementary reports; never fit on outer tests."""
from collections import defaultdict
import math

from .monitoring import mean, methylation_accuracy, binary_ranking
from .regions import CROSSES, stable_int


def region_scores(records, predictions):
    """Equal CpG weight after collapsing repeated observations, then equal regions."""
    observations = defaultdict(list)
    rows = {}
    for row, pred in zip(records, predictions):
        key = row[0], row[1], row[2]
        observations[key].append(float(pred))
        rows[row[0]] = row
    regions = {}
    for cpg, row in rows.items():
        if len(row) < 9 or row[7] not in ('imprinted', 'background', 'strain_associated'):
            continue
        keys = [(cpg, c, p) for c in CROSSES for p in (0, 1)]
        if not all(k in observations for k in keys):
            continue
        contrast = mean([mean(observations[cpg, c, 0]) - mean(observations[cpg, c, 1]) for c in CROSSES])
        entry = regions.setdefault(row[8], dict(region=row[8], category=row[7], label=int(row[7] == 'imprinted'), values=[]))
        entry['values'].append(abs(contrast))
    return [dict(region=r['region'], category=r['category'], label=r['label'], score=mean(r['values']))
            for r in regions.values()]


def operating_metrics(rows, threshold):
    labels, scores = [r['label'] for r in rows], [r['score'] for r in rows]
    metrics = {k.replace('methylation_', ''): v for k, v in
               methylation_accuracy(labels, [int(s >= threshold) for s in scores]).items()}
    auc, ap = binary_ranking(labels, scores)
    prevalence = mean(labels) if labels else None
    return dict(threshold=threshold, **metrics, auroc=auc, average_precision=ap,
                prevalence=prevalence, ap_over_prevalence=ap / prevalence if ap is not None and prevalence else None)


def select_thresholds(rows, min_recall=.8, min_precision=.5):
    """Return two frozen operating points or explicit unattainable/null results.

    Ties use the larger threshold. No synthetic all-negative point is allowed
    to satisfy a precision requirement. Both classes must be present.
    """
    if not 0 < min_recall <= 1 or not 0 < min_precision <= 1:
        raise ValueError('Operating-point requirements must be in (0,1]')
    result = dict(source='inner_validation', min_recall=min_recall, min_precision=min_precision,
                  precision_at_recall=None, recall_at_precision=None)
    if {r['label'] for r in rows} != {0, 1}:
        result['status'] = 'requires_both_classes'
        return result
    candidates = [operating_metrics(rows, t) for t in sorted({r['score'] for r in rows})]
    recall_ok = [r for r in candidates if r['recall'] >= min_recall]
    precision_ok = [r for r in candidates if r['precision'] is not None and r['precision'] >= min_precision]
    if recall_ok:
        result['precision_at_recall'] = max(recall_ok, key=lambda r: (r['precision'], r['threshold']))
    if precision_ok:
        result['recall_at_precision'] = max(precision_ok, key=lambda r: (r['recall'], r['threshold']))
    result['status'] = 'selected' if precision_ok else 'precision_requirement_unattainable'
    return result


def detection_report(records, predictions, selection=None):
    rows = region_scores(records, predictions)
    points = {'fixed_0.1': .1}
    if selection:
        for key in ('precision_at_recall', 'recall_at_precision'):
            if selection.get(key) is not None:
                points[key] = selection[key]['threshold']
    return {name: dict(all=operating_metrics(rows, threshold),
                      by_negative_category={category: operating_metrics(
                          [r for r in rows if r['label'] or r['category'] == category], threshold)
                          for category in ('background', 'strain_associated')})
            for name, threshold in points.items()}


def methylation_strata(records, predictions):
    """Unweighted errors by observed methylation; .5 belongs to the high class."""
    result = {}
    for name, lo, hi in [('near_zero', 0, .1), ('low_middle', .1, .4),
                         ('low_near_boundary', .4, .5), ('high_near_boundary', .5, .6), ('high', .6, 1.000001)]:
        pairs = [(r[3], p) for r, p in zip(records, predictions) if lo <= r[3] < hi]
        ys, ps = [a for a, p in pairs], [p for a, p in pairs]
        result[name] = dict(n=len(pairs), mae=mean([abs(a-p) for a,p in pairs]) if pairs else None,
                            **methylation_accuracy(ys, ps))
    return result


def cap_validation(records, max_negative_regions=200, max_cpgs=32, min_cpgs=3, background_delta=.1):
    """Retain all DMR loci and a fixed hash-ordered control panel, whole quartets.

    Unlike training, validation never oversamples. Control counts affect precision
    and AP, so the selected regions and prevalence are written to disk.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        groups[(r[7], r[8])][r[0]].append(r)
    negatives = {c: sorted([k for k in groups if k[0] == c], key=stable_int)
                 for c in ('background', 'strain_associated')}
    selected = [k for k in groups if k[0] == 'imprinted']
    controls = []
    for i in range(max(map(len, negatives.values()), default=0)):
        for category in negatives:
            if i < len(negatives[category]) and len(controls) < max_negative_regions:
                controls.append(negatives[category][i])
    selected += controls
    result = []
    expected = {(c, p) for c in CROSSES for p in (0, 1)}
    for key in selected:
        units = groups[key]
        complete = [idx for idx in units if len(units[idx]) == 4 and {(r[1], r[2]) for r in units[idx]} == expected]
        if key[0] != 'imprinted' and len(complete) < min_cpgs:
            continue
        if key[0] == 'strain_associated':
            residuals = []
            for idx in complete:
                values = {(r[1],r[2]):r[3] for r in units[idx]}
                residuals.append(abs(mean([values[c,0]-values[c,1] for c in CROSSES])))
            if mean(residuals) > background_delta:
                continue
        keys = sorted(complete, key=lambda idx: stable_int((key, idx)))
        if key[0] != 'imprinted':
            keys = keys[:max_cpgs]
        result.extend(r for idx in keys for r in units[idx])
    return result


def direction_audit(records, weak_delta=.1):
    loci = defaultdict(lambda: defaultdict(list))
    parents = {}
    for r in records:
        if r[7] == 'imprinted':
            loci[(r[4], r[6])][(r[1], r[2])].append(r[3])
            parents[(r[4], r[6])] = r[5]
    result = []
    for (split, locus), cells in sorted(loci.items()):
        deltas = [mean(cells[c, 0]) - mean(cells[c, 1]) for c in CROSSES if cells[c, 0] and cells[c, 1]]
        sign = 1 if parents[split, locus] == 'maternal' else -1
        status = ('incomplete' if len(deltas) != 2 else 'weak' if min(map(abs, deltas)) < weak_delta
                  else 'consistent' if all(d * sign > 0 for d in deltas) else 'conflicting')
        result.append(dict(split=split, locus=locus, published_parent=parents[split, locus],
                           observed_cross_differences=deltas, status=status))
    return result


class BestCheckpoint:
    """CPU snapshots avoid an extra model on GPU. Patience counts validation checks."""
    def __init__(self, patience=5, min_delta=0.0, eligible_step=0, stop_after=0):
        if patience < 0 or min_delta < 0 or not math.isfinite(min_delta):
            raise ValueError('Invalid early-stopping configuration')
        self.eligible_step, self.stop_after = eligible_step, stop_after
        self.patience, self.min_delta = patience, min_delta
        self.best, self.step, self.bad, self.state = math.inf, None, 0, None

    def update(self, model, score, step):
        if not math.isfinite(score):
            raise ValueError('Non-finite validation selection score')
        if step < self.eligible_step:
            return False
        if score < self.best - self.min_delta:
            self.best, self.step, self.bad = score, step, 0
            self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.bad += 1
        return bool(step >= self.stop_after and self.patience and self.bad >= self.patience)


def balanced_validation_score(records, predictions):
    """Four equally weighted fraction-space errors, computed on inner data only.

    Allele MSE for imprinted, strain-associated and background regions, plus
    same-strain reciprocal contrast MSE. Average sites within locus/region;
    imprinted loci additionally receive equal maternal/paternal direction weight.
    This prevents a near-constant predictor from winning on DMR mean MAE alone.
    """
    from .regions import strain_for
    cells = defaultdict(dict)
    allele = defaultdict(list)
    metadata = {}
    for r, pred in zip(records, predictions):
        unit = (r[7], r[6] if r[7] == 'imprinted' else r[8])
        allele[unit].append((float(pred)-r[3])**2)
        metadata[unit] = r[5]
        cells[(unit, r[0], strain_for(r[1], r[2]))][r[2]] = (float(pred),r[3])
    contrast = defaultdict(list)
    for (unit, _, _), parents in cells.items():
        if set(parents) == {0,1}:
            m,p = parents[0],parents[1]
            contrast[unit].append(((m[0]-p[0])-(m[1]-p[1]))**2)

    def category_means(values):
        categories = defaultdict(list)
        directions = defaultdict(list)
        for unit, errors in values.items():
            if unit[0] == 'imprinted':
                directions[metadata[unit]].append(mean(errors))
            else:
                categories[unit[0]].append(mean(errors))
        if directions:
            categories['imprinted'] = [mean(errors) for errors in directions.values()]
        return {key: mean(errors) for key,errors in categories.items()}
    errors = category_means(allele)
    contrasts = category_means(contrast)
    required = {'imprinted','strain_associated','background'}
    if set(errors) != required or set(contrasts) != required:
        raise ValueError('Balanced validation requires all categories and reciprocal pairs')
    # Contrast errors range up to four, so divide by four to match allele MSE's
    # [0,1] range. Categories and published directions have equal influence.
    terms = dict(errors, reciprocal_contrast=mean(list(contrasts.values()))/4)
    return dict(score=mean(list(terms.values())), components=terms,
                contrast_mse_by_category=contrasts)
