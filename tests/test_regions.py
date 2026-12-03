"""Synthetic region splitting/sampling and strain-window checks, without model downloads."""
import tempfile
import unittest
from pathlib import Path

from models.dnabert2.regions import (
    RegionLayout, RegionBatchSampler, build_records, cap_training, cap_evaluation,
    extract_strain_windows, keep_site, strain_for, CATEGORIES,
)


def dmr(chrom, start, name):
    return dict(chrom=chrom, start_mm9=start, end_mm9=start+100,
                methylated_parent='maternal', locus=name)


def add_site(agg, chrom, pos, fractions):
    for cross, (m, p) in zip(('F1i', 'F1r'), fractions):
        agg[(cross, chrom, pos)] = [round(m*100), 100-round(m*100), round(p*100), 100-round(p*100)]


class RegionTests(unittest.TestCase):
    def test_chr19_empirical_negatives_exclude_dmrs_and_ambiguity(self):
        from models.common.regions import detection_negatives
        layout = RegionLayout([dmr('chr19', 10000, 'heldout')], win=100)
        agg = {}
        patterns = {1001: ((.9,.1),(.1,.9)), 3001: ((.2,.2),(.2,.2)),
                    5001: ((.9,.1),(.8,.2)), 7001: ((.9,.1),(.3,.7)),
                    10011: ((.2,.2),(.2,.2))}
        for start, pattern in patterns.items():
            for offset in (0, 10, 20, 30):
                add_site(agg, 'chr19', start + offset, pattern)
        records, _, manifest = build_records(agg, layout)
        negatives = detection_negatives(records, max_regions=2, max_cpgs=3)
        self.assertEqual(len(negatives), 24)
        self.assertEqual({r[7] for r in negatives}, {'background', 'strain_associated'})
        self.assertEqual({r[8] for r in negatives}, {'chr19:1001-2000', 'chr19:3001-4000'})
        self.assertTrue(all(r[4] == 'test' for r in negatives))
        self.assertEqual(detection_negatives(list(reversed(records)), 2, 3), negatives)
        # ID offsets from differing training-fold membership must not alter selection.
        shifted = [(r[0] + 100,) + r[1:] for r in records]
        self.assertEqual([(r[0] - 100,) + r[1:] for r in detection_negatives(shifted, 2, 3)], negatives)
        self.assertEqual({m['split'] for m in manifest}, {'test'})
        incomplete = [r for r in negatives if not (r[0] == negatives[0][0] and r[1] == 'F1r')]
        self.assertEqual(len(detection_negatives(incomplete, 2, 3)), 12)
        with self.assertRaises(ValueError):
            detection_negatives(records, max_cpgs=2)


    def fixture(self):
        layout = RegionLayout([dmr('chr1', 10000+i*2000000, f'dmr{i}') for i in range(6)], folds=3)
        agg = {}
        for i in range(6):
            add_site(agg, 'chr1', 10010+i*2000000, ((.9, .1), (.8, .2)))
        for p in (2001, 2011, 2021):
            add_site(agg, 'chr2', p, ((.9, .1), (.1, .9)))
        for p in (4001, 4011, 4021):
            add_site(agg, 'chr2', p, ((.5, .5), (.5, .5)))
        add_site(agg, 'chr19', 5001, ((.9, .1), (.1, .9)))
        records, cpgs, manifest = build_records(agg, layout)
        return layout, agg, records, cpgs, manifest

    def test_reciprocal_categories_and_holdout(self):
        layout, agg, records, cpgs, manifest = self.fixture()
        self.assertEqual({m['category'] for m in manifest}, {'strain_associated', 'background'})
        self.assertEqual({r[7] for r in records if r[4]=='train'}, set(CATEGORIES))
        train_ids = {r[0] for r in records if r[4]=='train'}
        eval_ids = {r[0] for r in records if r[4]!='train'}
        self.assertFalse(train_ids & eval_ids)
        self.assertNotIn(cpgs[('chr19', 5001)], train_ids)
        # Changing evaluation targets must not change training membership or strata.
        for row in layout.manifest:
            if row['split']=='dmr':
                add_site(agg, row['chrom'], row['start_mm9']+10, ((.2,.8),(.3,.7)))
        add_site(agg, 'chr19', 5001, ((.5,.5),(.5,.5)))
        changed, _, new_manifest = build_records(agg, layout)
        self.assertEqual([r for r in records if r[4]=='train'], [r for r in changed if r[4]=='train'])
        self.assertEqual(manifest, new_manifest)

    def test_nearby_dmrs_share_fold_and_background_buffer(self):
        layout = RegionLayout([dmr('chr1', 10000, 'one'), dmr('chr1', 10500, 'two'),
                               dmr('chr1', 3000000, 'three'), dmr('chr19',10000,'test')], folds=2)
        rows = layout.manifest
        self.assertEqual(rows[0]['group'], rows[1]['group'])
        self.assertEqual(rows[0]['split'], rows[1]['split'])
        self.assertEqual(rows[-1]['split'], 'dmr')
        self.assertFalse(keep_site(layout, 'chr1', 9500, 100, 1000))
        self.assertTrue(keep_site(layout, 'chr1', 10010, 1, 1000))
        self.assertTrue(keep_site(layout, 'chr19', 100000, 1, 1000))

    def test_same_sites_and_low_difference_background(self):
        layout = RegionLayout([])
        agg = {}
        # Same-sign differences are not strain-associated or random background.
        for p in (1001,1011,1021):
            add_site(agg, 'chr2', p, ((.8,.2),(.8,.2)))
        # Opposite strong signs within one bin must not cancel into background.
        for p, x in ((3001,.8),(3011,.2),(3021,.5)):
            add_site(agg, 'chr2', p, ((x,1-x),(x,1-x)))
        # Missing reciprocal coverage leaves fewer than three matched CpGs.
        for p in (5001,5011,5021):
            add_site(agg, 'chr2', p, ((.9,.1),(.1,.9)))
        del agg[('F1r','chr2',5021)]
        records, _, manifest = build_records(agg,layout)
        self.assertEqual(records, [])
        self.assertEqual(manifest, [])

    def test_balanced_batches_complete_and_repeatable(self):
        _, _, records, _, _ = self.fixture()
        train = cap_training([r for r in records if r[4]=='train'], 28)
        self.assertLessEqual(len(train),28)
        samplers = [RegionBatchSampler(train,64,seed=7) for _ in range(2)]
        batches = [list(s.batches()) for s in samplers]
        self.assertEqual(batches[0],batches[1])
        for batch in batches[0]:
            self.assertEqual(len(batch),64)
            counts = [sum(r[7]==c for r in batch) for c in CATEGORIES]
            self.assertLessEqual(max(counts)-min(counts),4)
            for cpg in {r[0] for r in batch}:
                entries = [r for r in batch if r[0]==cpg]
                counts_by_parent = [sum(r[1]==c and r[2]==p for r in entries)
                                    for c in ('F1i','F1r') for p in (0,1)]
                self.assertEqual(len(set(counts_by_parent)),1)
        with self.assertRaisesRegex(ValueError,'Evaluation'):
            RegionBatchSampler(records,64)
        with self.assertRaisesRegex(ValueError,'Empty training strata'):
            RegionBatchSampler([r for r in train if r[7]!='imprinted'],64)
        with self.assertRaises(ValueError):
            RegionBatchSampler(train,10)
        pairs = cap_evaluation([r for r in records if r[4]=='test'],3)
        self.assertEqual(len(pairs),2)
        self.assertEqual({r[2] for r in pairs},{0,1})

    def test_strain_mapping_and_windows(self):
        self.assertEqual([strain_for(c,p) for c in ('F1i','F1r') for p in (0,1)],
                         ['129','CAST','CAST','129'])
        with self.assertRaises(ValueError):
            strain_for('unknown',0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for strain, seq in (('129','AAAACGAAAACGAAAA'),('CAST','ATAACGAAAATGAAAA')):
                path = Path(tmp)/f'{strain}.fa'
                path.write_text('>chr1\n'+seq+'\n')
                paths[strain] = str(path)
            windows, qc = extract_strain_windows({('chr1',5):0, ('chr1',11):1, ('chr1',1):2},paths,8)
            self.assertEqual(set(windows),{(0,'129'),(0,'CAST')})
            self.assertNotEqual(windows[(0,'129')],windows[(0,'CAST')])
            self.assertEqual(qc['non_cpg'],1)
            self.assertEqual(qc['invalid_window'],1)
            self.assertEqual(qc['kept_cpgs'],1)


if __name__ == '__main__':
    unittest.main()
