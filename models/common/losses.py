"""Configurable regression objective; held-out metrics remain unweighted."""
import math
import torch


def methylation_mse(prediction, target, low_weight=1.0):
    """Weight observations with measured methylation <0.5 more heavily.

    Normalization by total weight preserves the average loss scale. Weighting
    changes the fitted conditional mean and may trade recall/calibration for
    specificity; it is an experiment, not a guaranteed false-positive fix.
    """
    if not math.isfinite(low_weight) or low_weight <= 0:
        raise ValueError('LOW_METHYLATION_WEIGHT must be finite and positive')
    weights = torch.where(target < .5, low_weight, 1.0)
    return (weights * (prediction.float() - target.float()).square()).sum() / weights.sum()


def reciprocal_contrast_mse(prediction, target, records):
    """Same genomic site AND strain, opposite origins in reciprocal crosses.

    Average duplicate observations before contrasting. This changes the weight
    of an already supervised quantity; it does not create a new biological label.
    """
    from .regions import strain_for
    cells = {}
    for i, row in enumerate(records):
        key = (row[0], strain_for(row[1], row[2]))
        cells.setdefault(key, {}).setdefault(row[2], []).append(i)
    errors = []
    for parents in cells.values():
        if set(parents) == {0, 1}:
            m, p = parents[0], parents[1]
            delta = prediction[m].mean() - prediction[p].mean()
            observed = target[m].mean() - target[p].mean()
            errors.append((delta - observed).square())
    return torch.stack(errors).mean() if errors else prediction.sum() * 0
