"""Compatibility imports; implementation is shared with the CNN in models.common.regions."""

from models.common.regions import (
    CATEGORIES,
    CROSSES,
    stable_int,
    strain_for,
    region_bin,
    RegionLayout,
    keep_site,
    build_records,
    training_pools,
    cap_training,
    cap_evaluation,
    RegionBatchSampler,
    extract_strain_windows,
)
