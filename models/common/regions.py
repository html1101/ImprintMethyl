"""Region-held-out splits, reciprocal-cross strata, and balanced CpG quartets.

Coordinates are 1-based inclusive. Records retain the original seven fields,
then append category and region ID:
    (cpg_index, cross, parent_index, fraction, split, published_parent,
     published_locus, category, region_id).
The cpg_index identifies the genomic site, not the strain-specific input window. Every training unit has both parental
alleles in F1i and F1r; thresholds are exploratory, not causal classifications.
"""
from collections import defaultdict
import hashlib
import math
import random

CATEGORIES = ('imprinted', 'strain_associated', 'background')
CROSSES = ('F1i', 'F1r')


def stable_int(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8], 'big')


def strain_for(cross, parent):
    """Resolve the allele sequence; parent identity must not be confused with strain."""
    if cross not in CROSSES or parent not in (0, 1):
        raise ValueError(f'Unknown cross/parent: {cross}/{parent}')
    return ('129', 'CAST')[parent if cross == 'F1i' else 1 - parent]


def region_bin(chrom, pos, size):
    start = ((pos - 1) // size) * size + 1
    return chrom, start, start + size - 1


class RegionLayout:
    def __init__(self, dmrs, win=1000, folds=5, fold=0, group_gap=1_000_000, validation=False, validation_pct=20, validation_block=1_000_000):
        if win < 2 or folds < 2 or not 0 <= fold < folds or group_gap < win:
            raise ValueError('Require WIN>=2, DMR_FOLDS>=2, valid DMR_FOLD, DMR_GROUP_GAP>=WIN')
        if validation and (folds < 3 or not 0 < validation_pct < 100 or validation_block <= 2 * win):
            raise ValueError('Validation requires >=3 folds, 0<VALIDATION_PCT<100, VALIDATION_BLOCK>2*WIN')
        self.validation = validation
        self.validation_pct, self.validation_block = validation_pct, validation_block
        self.win = win
        self.by_chr = defaultdict(list)
        groups = []
        # Nearby/overlapping DMR annotations share a fold, avoiding locus fragmentation.
        for row in sorted(dmrs, key=lambda r: (r['chrom'], int(r['start_mm9']))):
            c, s, e = row['chrom'], int(row['start_mm9']), int(row['end_mm9'])
            if s < 1 or e < s:
                raise ValueError('Invalid DMR interval')
            if not groups or groups[-1]['chrom'] != c or s - groups[-1]['end'] > group_gap:
                groups.append(dict(chrom=c, start=s, end=e, rows=[]))
            group = groups[-1]
            group['end'] = max(e, group['end'])
            group['rows'].append(row)
        eligible = [g for g in groups if g['chrom'] != 'chr19']
        eligible.sort(key=lambda g: stable_int((g['chrom'], g['start'], g['end'])))
        for i, group in enumerate(eligible):
            group['fold'] = i % folds
        self.manifest = []
        self.heldout = defaultdict(list)
        for group in groups:
            split = 'dmr' if group['chrom'] == 'chr19' or group['fold'] == fold else 'train'
            if validation and split == 'train' and group['fold'] == (fold + 1) % folds:
                split = 'validation'
            gid = f"{group['chrom']}:{group['start']}-{group['end']}"
            if split in ('dmr', 'validation'):
                self.heldout[group['chrom']].append((group['start'], group['end']))
            for row in group['rows']:
                s, e = int(row['start_mm9']), int(row['end_mm9'])
                self.by_chr[row['chrom']].append((s, e, row['methylated_parent'], row['locus'], split, gid))
                self.manifest.append(dict(row, split=split, group=gid, fold=group.get('fold')))

    def background_split(self, chrom, start, end):
        if chrom == 'chr19':
            return 'test'
        if not self.validation:
            return 'train'
        block = (start - 1) // self.validation_block
        # Drop boundary bins on both sides, even if neighboring blocks happen
        # to share a split, so the partition is independent of measured targets.
        lo, hi = block * self.validation_block + 1, (block + 1) * self.validation_block
        if start - self.win < lo or end + self.win > hi:
            return None
        return 'validation' if stable_int(('validation', chrom, block)) % 100 < self.validation_pct else 'train'

    def annotation(self, chrom, pos):
        return next((r for r in self.by_chr.get(chrom, ()) if r[0] <= pos <= r[1]), None)

    def excluded_background_bin(self, chrom, start, end):
        # Entire bins near any annotated DMR are excluded from background/strain pools.
        return any(start <= e + self.win and end >= s - self.win
                   for s, e, *_ in self.by_chr.get(chrom, ()))

    def heldout_buffer(self, chrom, pos):
        return any(s - self.win <= pos <= e + self.win for s, e in self.heldout.get(chrom, ()))


def keep_site(layout, chrom, pos, train_pct, region_size):
    """Subsample whole training bins before reading their methylation targets."""
    if chrom == 'chr19' or layout.annotation(chrom, pos):
        return True
    c, start, end = region_bin(chrom, pos, region_size)
    return (not layout.excluded_background_bin(c, start, end)
            and stable_int((c, start)) % 100 < train_pct)


def build_records(agg, layout, mincov=5, region_size=1000, min_cpgs=3,
                  asm_delta=.2, background_delta=.1):
    # All observed differences below use the same covered CpGs in both crosses.
    # Opposite parent signs suggest strain association; they do not establish
    # that a local sequence variant is causal (the animals are pooled samples).
    if mincov < 1 or region_size < 1 or min_cpgs < 1 or not 0 <= background_delta < asm_delta <= 1:
        raise ValueError('Invalid coverage, region size, CpG count, or methylation thresholds')
    sites = defaultdict(dict)
    for (cross, chrom, pos), (mm, mu, pm, pu) in agg.items():
        if cross not in CROSSES:
            raise ValueError(f'Unknown cross {cross!r}; expected F1i/F1r')
        if mm + mu >= mincov and pm + pu >= mincov:
            sites[(chrom, pos)][cross] = (mm / (mm + mu), pm / (pm + pu))
    bins = defaultdict(list)
    for (chrom, pos), values in sites.items():
        if layout.annotation(chrom, pos) or len(values) != 2:
            continue
        key = region_bin(chrom, pos, region_size)
        if not layout.excluded_background_bin(*key) and not layout.heldout_buffer(chrom, pos):
            bins[key].append((pos, values))
    classes, manifest = {}, []
    for key, entries in sorted(bins.items()):
        if len(entries) < min_cpgs:
            continue
        diffs = [sum(v[c][0] - v[c][1] for _, v in entries) / len(entries) for c in CROSSES]
        # Both crosses are evaluated at exactly the same covered CpGs.
        if diffs[0] * diffs[1] < 0 and min(map(abs, diffs)) >= asm_delta:
            category = 'strain_associated'
        elif max(map(abs, diffs)) <= background_delta:
            category = 'background'
        else:
            continue
        # Avoid cancellation within regions passing the background mean criterion.
        if category == 'background' and any(
            sum(abs(v[c][0] - v[c][1]) for _, v in entries) / len(entries) > background_delta
            for c in CROSSES
        ):
            continue
        # A held-out strain control must also have little origin-consistent
        # residual at matched CpGs; opposite signs alone can hide imprinting.
        if key[0] == 'chr19' and category == 'strain_associated' and (
            sum(abs(sum(v[c][0] - v[c][1] for c in CROSSES) / 2)
                for _, v in entries) / len(entries) > background_delta
        ):
            continue
        split = layout.background_split(*key)
        if split is None:
            continue
        classes[key] = category
        manifest.append(dict(chrom=key[0], start=key[1], end=key[2], category=category,
                             n_cpgs=len(entries), f1i_diff=diffs[0], f1r_diff=diffs[1],
                             split=split,
                             label_source='reciprocal_methylation_rule'))
    records, cpgs = [], {}
    for (chrom, pos), values in sorted(sites.items()):
        ann = layout.annotation(chrom, pos)
        if ann:
            _, _, parent, locus, split, region = ann
            category = 'imprinted'
        elif chrom == 'chr19':
            key = region_bin(chrom, pos, region_size)
            parent, locus, split, category = '', '', 'test', classes.get(key, 'unclassified')
            region = f'{chrom}:{key[1]}-{key[2]}'
        else:
            key = region_bin(chrom, pos, region_size)
            if key not in classes:
                continue
            parent, locus, split, category = '', '', layout.background_split(*key), classes[key]
            region = f'{chrom}:{key[1]}-{key[2]}'
        if (split in ('train', 'validation') and len(values) != 2) or (split == 'train' and layout.heldout_buffer(chrom, pos)):
            continue
        idx = cpgs.setdefault((chrom, pos), len(cpgs))
        for cross in CROSSES:
            if cross in values:
                for parent_idx, fraction in enumerate(values[cross]):
                    records.append((idx, cross, parent_idx, fraction, split, parent, locus, category, region))
    return records, cpgs, manifest


def training_pools(records):
    units = defaultdict(list)
    for r in records:
        if r[4] != 'train':
            raise ValueError('Evaluation records cannot enter the training sampler')
        units[(r[7], r[8], r[0])].append(r)
    pools = {c: defaultdict(list) for c in CATEGORIES}
    for (category, region, _), unit in sorted(units.items()):
        if len(unit) != 4 or {(r[1], r[2]) for r in unit} != {(c, p) for c in CROSSES for p in (0, 1)}:
            raise ValueError('Training requires complete reciprocal-cross CpG quartets')
        pools[category][region].append(unit)
    missing = [c for c, regions in pools.items() if not regions]
    if missing:
        raise ValueError(f'Empty training strata: {missing}. Increase TRAIN_PCT or review coverage/thresholds.')
    return pools


def cap_training(records, maximum, seed=0):
    """Limit unique quartets, keeping an equal budget for each stratum."""
    if maximum < 12:
        raise ValueError('MAXTRAIN must be at least 12 for three complete quartets')
    pools = training_pools(records)
    rng, selected = random.Random(seed), []
    for i, category in enumerate(CATEGORIES):
        budget = maximum // 4 // 3 + (i < (maximum // 4) % 3)
        regions = list(pools[category].values())
        rng.shuffle(regions)
        for units in regions:
            rng.shuffle(units)
        # Round-robin regions before returning to a region with many CpGs.
        while regions and budget:
            next_round = []
            for units in regions:
                if budget:
                    selected.extend(units.pop())
                    budget -= 1
                if units:
                    next_round.append(units)
            regions = next_round
    return selected


def cap_evaluation(records, maximum, seed=0):
    if maximum < 2:
        raise ValueError('MAXTEST must be at least two')
    pairs = defaultdict(list)
    for r in records:
        pairs[(r[0], r[1])].append(r)
    keys = sorted(pairs)
    random.Random(seed).shuffle(keys)
    return [r for key in keys[:maximum // 2] for r in pairs[key]]


class RegionBatchSampler:
    def __init__(self, records, batch_size, seed=0, balance_direction=False):
        if batch_size < 12 or batch_size % 4:
            raise ValueError('BATCH must be >=12 and divisible by four')
        self.pools = training_pools(records)
        self.regions = {c: sorted(p) for c, p in self.pools.items()}
        self.balance_direction = balance_direction
        self.directions = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for region, units in self.pools['imprinted'].items():
            for unit in units:
                self.directions[unit[0][5]][region][unit[0][6]].append(unit)
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.step = 0
        self.steps_per_epoch = math.ceil(len(records) / batch_size)

    def batches(self):
        """Yield full batches; oversampling scarce strata is intentional.

        A unit contains four rows, so the remainder rotates by quartet rather
        than splitting maternal/paternal or reciprocal-cross observations.
        """
        for _ in range(self.steps_per_epoch):
            batch = []
            for j in range(self.batch_size // 4):
                category = CATEGORIES[(j + self.step) % 3]
                pool = self.pools[category]
                if category == 'imprinted' and self.balance_direction:
                    direction = self.rng.choice(sorted(self.directions))
                    groups = self.directions[direction]
                    region = self.rng.choice(sorted(groups))
                    locus = self.rng.choice(sorted(groups[region]))
                    batch.extend(self.rng.choice(groups[region][locus]))
                else:
                    region = self.rng.choice(sorted(pool))
                    batch.extend(self.rng.choice(pool[region]))
            self.rng.shuffle(batch)
            self.step += 1
            yield batch

    def summary(self):
        return {c: dict(regions=len(p), quartets=sum(len(v) for v in p.values()))
                for c, p in self.pools.items()}


def extract_strain_windows(cpgs, fasta_paths, win):
    """Return both strain windows or neither; SNP-only FASTAs must use mm9 coordinates."""
    from pyfaidx import Fasta
    sequences, qc = {}, dict(total_cpgs=len(cpgs), kept_cpgs=0, non_cpg=0, invalid_window=0)
    fastas = {s: Fasta(path, as_raw=True, sequence_always_upper=True) for s, path in fasta_paths.items()}
    try:
        for (chrom, pos), idx in cpgs.items():
            start, end = pos - 1 - win // 2, pos - 1 - win // 2 + win
            windows = {}
            for strain, fasta in fastas.items():
                if chrom not in fasta:
                    raise ValueError(f'{strain} FASTA lacks {chrom}; use mm9 chromosome names')
                if start < 0 or end > len(fasta[chrom]):
                    break
                windows[strain] = str(fasta[chrom][start:end])
            if len(windows) != 2 or any(len(s) != win or s.count('N') >= win / 10 for s in windows.values()):
                qc['invalid_window'] += 1
                continue
            # Remove SNP-destroyed CpGs instead of fitting a CpG label to a non-CpG allele.
            if any(s[win // 2:win // 2 + 2] != 'CG' for s in windows.values()):
                qc['non_cpg'] += 1
                continue
            sequences.update({(idx, strain): s for strain, s in windows.items()})
            qc['kept_cpgs'] += 1
    finally:
        for fasta in fastas.values():
            fasta.close()
    return sequences, qc


def detection_negatives(records, max_regions=200, max_cpgs=32, min_cpgs=3):
    """Deterministic chr19 empirical controls, never training observations.

    Alternate background/strain bins, hash-order regions and complete quartets,
    and cap at whole quartet boundaries. These labels are assay-defined controls,
    not proof of absence of imprinting in other tissues or conditions.
    """
    if max_regions < 1 or min_cpgs < 1 or max_cpgs < min_cpgs:
        raise ValueError('Require positive negative-region cap and MAX_NEGATIVE_CPGS >= REGION_MIN_CPGS')
    bins = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r[4] == 'test' and r[8].startswith('chr19:') and r[7] in CATEGORIES[1:]:
            bins[(r[7], r[8])][r[0]].append(r)
    pools = {c: [] for c in CATEGORIES[1:]}
    expected = {(c, p) for c in CROSSES for p in (0, 1)}
    for (category, region), units in bins.items():
        complete = {idx: sorted(unit, key=lambda r: (r[1], r[2])) for idx, unit in units.items()
                    if len(unit) == 4 and {(r[1], r[2]) for r in unit} == expected}
        if len(complete) >= min_cpgs:
            keys = sorted(complete)
            random.Random(stable_int(region)).shuffle(keys)
            keys = keys[:max_cpgs]
            pools[category].append((region, [r for idx in keys for r in complete[idx]]))
    for pool in pools.values():
        pool.sort(key=lambda entry: stable_int(entry[0]))
    selected = []
    for i in range(max(map(len, pools.values()), default=0)):
        for category in CATEGORIES[1:]:
            if i < len(pools[category]) and len(selected) < max_regions:
                selected.append(pools[category][i])
        if len(selected) == max_regions:
            break
    return [r for _, rows in selected for r in rows]
