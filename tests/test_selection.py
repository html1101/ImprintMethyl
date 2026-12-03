"""Selection, leakage, reciprocal pairing and direction balance regression tests."""
import unittest
from collections import Counter
import torch
from torch import nn

from models.common.regions import RegionLayout, RegionBatchSampler, build_records
from models.common.selection import (BestCheckpoint, region_scores, select_thresholds,
    detection_report, methylation_strata, direction_audit)
from models.common.losses import reciprocal_contrast_mse
from models.cnn.model import CNNEncoder, CNNImprintingModel, restore_imprinting_model
from models.common.imprinting import pooled_embedding


def quartet(idx, category='imprinted', parent='maternal', region=None, split='train', values=(.9,.1,.8,.2)):
    return [(idx, cross, p, y, split, parent if category == 'imprinted' else '', str(idx), category, region or str(idx))
            for (cross,p), y in zip([(c,p) for c in ('F1i','F1r') for p in (0,1)], values)]


class SelectionTests(unittest.TestCase):
    def test_reciprocal_loss_pairs_strain_not_cross_and_gradients(self):
        rows = quartet(0, values=(.9,.1,.2,.8))
        y = torch.tensor([r[3] for r in rows])
        # Predicted strain contrast preserved, origin contrast zero: target
        # same-strain differences are +.1 and +.1, not within-cross +.8/- .6.
        prediction = torch.tensor([.85,.15,.15,.85], requires_grad=True)
        loss = reciprocal_contrast_mse(prediction, y, rows)
        self.assertAlmostEqual(loss.item(), .01, places=6)
        loss.backward()
        self.assertTrue(torch.all(prediction.grad != 0))
        doubled = reciprocal_contrast_mse(torch.cat([prediction,prediction]), torch.cat([y,y]), rows+rows)
        self.assertAlmostEqual(loss.item(), doubled.item())

    def test_group_validation_and_buffer_no_window_overlap(self):
        dmrs = [dict(chrom='chr1', start_mm9=1000+i*2000, end_mm9=1100+i*2000,
                     methylated_parent='maternal', locus=str(i)) for i in range(9)]
        layout = RegionLayout(dmrs, win=100, folds=3, group_gap=100, validation=True,
                              validation_block=10000, validation_pct=50)
        self.assertEqual({r['split'] for r in layout.manifest}, {'train','validation','dmr'})
        old = RegionLayout(dmrs, win=100, folds=3, group_gap=100)
        self.assertEqual({r['group'] for r in old.manifest if r['split']=='dmr'},
                         {r['group'] for r in layout.manifest if r['split']=='dmr'})
        agg = {}
        for chrom, positions in [('chr1',[1010+i*2000 for i in range(9)]), ('chr2',range(101,100000,100))]:
            for pos in positions:
                for cross in ('F1i','F1r'):
                    agg[cross,chrom,pos] = [50,50,50,50]
        records, cpgs, _ = build_records(agg, layout, region_size=100, min_cpgs=1)
        positions = {v:k for k,v in cpgs.items()}
        train = {positions[r[0]] for r in records if r[4]=='train'}
        val = {positions[r[0]] for r in records if r[4]=='validation'}
        self.assertTrue(train and val)
        for c,p in train:
            self.assertFalse(any(c==cv and abs(p-pv)<layout.win for cv,pv in val))
        self.assertIsNone(layout.background_split('chr2',9901,10000))
        self.assertIsNone(layout.background_split('chr2',10001,10100))
        self.assertEqual(layout.background_split('chr19',10001,10100), 'test')

    def test_direction_sampling_balances_groups_not_number_of_loci(self):
        records = []
        for i in range(9):
            records += quartet(i, parent='maternal', region='large_maternal_group')
        records += quartet(10, parent='paternal')
        records += quartet(11, 'strain_associated') + quartet(12, 'background')
        sampler = RegionBatchSampler(records, 120, seed=7, balance_direction=True)
        counts = Counter()
        for _ in range(300):
            for batch in sampler.batches():
                counts.update(r[5] for r in batch if r[7]=='imprinted')
                self.assertEqual({r[7] for r in batch}, {'imprinted','strain_associated','background'})
        fraction = counts['paternal']/sum(counts.values())
        self.assertTrue(.47 < fraction < .53)
        audit = direction_audit(records)
        self.assertEqual(next(r for r in audit if r['locus']=='10')['status'], 'conflicting')

    def test_thresholds_are_selected_only_from_validation(self):
        rows = [dict(label=y, score=s, category='imprinted' if y else 'background')
                for y,s in [(1,.9),(0,.8),(1,.7),(0,.1)]]
        selection = select_thresholds(rows, min_recall=1, min_precision=1)
        self.assertEqual(selection['precision_at_recall']['threshold'], .7)
        self.assertEqual(selection['recall_at_precision']['threshold'], .9)
        impossible = select_thresholds([dict(label=1,score=.1),dict(label=0,score=.2)],min_precision=1)
        self.assertIsNone(impossible['recall_at_precision'])
        self.assertEqual(select_thresholds([dict(label=1,score=.1)])['status'],'requires_both_classes')
        records = quartet(0) + quartet(1, 'background', values=(.1,.1,.1,.1))
        before = repr(selection)
        report = detection_report(records,[r[3] for r in records],selection)
        self.assertEqual(report['recall_at_precision']['all']['threshold'], .9)
        self.assertEqual(repr(selection),before)
        scores = region_scores(records, [r[3] for r in records])
        self.assertAlmostEqual(scores[0]['score'], .7)
        self.assertEqual(scores, region_scores(records+records,[r[3] for r in records]*2))

    def test_checkpoint_restores_best_and_stops(self):
        model = nn.Linear(1,1)
        best = BestCheckpoint(patience=2, min_delta=.01)
        self.assertFalse(best.update(model,.4,1))
        state = {k:v.clone() for k,v in model.state_dict().items()}
        with torch.no_grad():
            model.weight.add_(10)
        self.assertFalse(best.update(model,.395,2))
        self.assertTrue(best.update(model,.5,3))
        self.assertEqual(best.step,1)
        model.load_state_dict(best.state)
        self.assertTrue(torch.equal(model.weight,state['weight']))

    def test_central_pooling_excludes_padding_and_preserves_position(self):
        torch.manual_seed(7)
        original = CNNEncoder(4)
        torch.manual_seed(7)
        encoder = CNNEncoder(4, 'central_global', central_bases=3)
        self.assertTrue(torch.equal(original.features[0].weight, encoder.features[0].weight))
        h = torch.zeros(1,9,64)
        h[:,0] = 5; h[:,4] = 2; h[:,8] = 100
        mask = torch.ones(1,9,dtype=torch.bool); mask[:,8] = False
        with torch.no_grad():
            encoder.projection.weight.zero_(); encoder.projection.bias.zero_()
            encoder.projection.weight[:,64:] = torch.eye(64)
        self.assertTrue(torch.equal(encoder.pool_features(h,mask),torch.full((1,64),2.)))
        h[:,4] = 0; h[:,1] = 2
        self.assertEqual(encoder.pool_features(h,mask).abs().sum().item(),0)
        ids = torch.randint(0,4,(2,15)); mask = torch.ones_like(ids,dtype=torch.bool)
        model = CNNImprintingModel(4, 'central_global', 5, 8, .2)
        model(ids,mask,torch.tensor([0,1])).sum().backward()
        self.assertIsNotNone(model.b.projection.weight.grad)
        self.assertIsNotNone(model.b.features[0].weight.grad)
        self.assertIsNotNone(model.imprinting_head[0].weight.grad)
        checkpoint = dict(config=dict(encoder_config=dict(hidden_size=4,pooling='central_global',central_bases=5),
                                      head_config=dict(width=8,dropout=.2)),model_state_dict=model.state_dict())
        restored = restore_imprinting_model(checkpoint)
        model.eval();restored.eval()
        self.assertTrue(torch.equal(model(ids,mask,torch.tensor([0,1])), restored(ids,mask,torch.tensor([0,1]))))

    def test_balanced_score_penalizes_constant_and_wrong_parent_predictions(self):
        from models.common.selection import balanced_validation_score
        rows = (quartet(0) + quartet(1,parent='paternal',values=(.1,.9,.2,.8))
                + quartet(2,'strain_associated',values=(.9,.1,.1,.9))
                + quartet(3,'background',values=(.9,.9,.9,.9)))
        perfect = [r[3] for r in rows]
        self.assertEqual(balanced_validation_score(rows,perfect)['score'],0)
        constant = balanced_validation_score(rows,[.45]*len(rows))
        swapped = [r[3] for r in rows]
        swapped[4:8] = [.9,.1,.8,.2]
        self.assertGreater(balanced_validation_score(rows,swapped)['score'],0)
        self.assertGreater(constant['components']['background'],.19)
        # More CpGs in a locus do not change its influence on selection.
        duplicate = rows + [(r[0]+100,)+r[1:] for r in rows[:4]]
        self.assertAlmostEqual(constant['score'],balanced_validation_score(duplicate,[.45]*len(duplicate))['score'])

    def test_warmup_cannot_be_selected_or_exhaust_patience(self):
        model = nn.Linear(1,1)
        best = BestCheckpoint(1,0,eligible_step=3,stop_after=6)
        self.assertFalse(best.update(model,0,1))
        self.assertIsNone(best.state)
        self.assertFalse(best.update(model,.2,3))
        self.assertEqual(best.step,3)
        self.assertFalse(best.update(model,.3,4))
        self.assertTrue(best.update(model,.3,6))

    def test_target_strata_split_the_boundary_and_low_f1(self):
        rows = quartet(0, values=(.01,.45,.5,.9))
        report = methylation_strata(rows, [.6,.6,.6,.9])
        self.assertEqual(report['near_zero']['methylation_fp'],1)
        self.assertEqual(report['low_near_boundary']['methylation_f1_low'],0)
        self.assertEqual(report['high_near_boundary']['methylation_tp'],1)


if __name__ == '__main__':
    unittest.main()
