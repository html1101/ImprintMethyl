import tempfile
import unittest
from pathlib import Path
import numpy as np
from models.ridge.model import LogitRidge, sequence_features, FEATURE_NAMES, training_weights


class RidgeTests(unittest.TestCase):
    def test_features_and_ambiguity(self):
        x = sequence_features('ACGTACGT')
        self.assertEqual(len(x), 259)
        np.testing.assert_allclose(x[:3], [.5, 2/7, 4])
        self.assertEqual(x[FEATURE_NAMES.index('ACGT')], 2/5)
        self.assertAlmostEqual(x[3:].sum(), 1)
        self.assertEqual(sequence_features('ACNGT')[3:].sum(), 0)
        np.testing.assert_array_equal(sequence_features('NNNN'), np.zeros(259))

    def test_vectorized_features_match_literal_counts(self):
        from collections import Counter
        from models.ridge.model import KMERS
        rng = np.random.default_rng(7)
        for length in (0, 1, 3, 4, 20, 1000):
            sequence = ''.join(rng.choice(list('ACGTN'), length))
            counts = Counter(sequence)
            valid = sum(counts[b] for b in 'ACGT')
            pairs = sum(all(b in 'ACGT' for b in sequence[i:i+2]) for i in range(length-1))
            cg = sequence.count('CG')
            words = Counter(sequence[i:i+4] for i in range(length-3)
                            if all(b in 'ACGT' for b in sequence[i:i+4]))
            expected = [(counts['G']+counts['C'])/max(valid,1), cg/max(pairs,1),
                        cg*valid/(counts['C']*counts['G']) if counts['C']*counts['G'] else 0,
                        *(words[k]/max(sum(words.values()),1) for k in KMERS)]
            np.testing.assert_allclose(sequence_features(sequence), expected, rtol=0, atol=0)

    def test_interactions_recover_opposite_parent_effects(self):
        x = np.repeat(np.linspace(-2, 2, 80), 2)[:, None]
        parent = np.tile([0, 1], 80)
        logits = .2 + .4*x[:, 0] + (1-2*parent)*(.1+1.2*x[:, 0])
        y = 1/(1+np.exp(-logits))
        full = LogitRidge('interaction', 1e-8).fit(x, parent, y)
        additive = LogitRidge('parent', 1e-8).fit(x, parent, y)
        self.assertLess(np.mean((full.predict(x, parent)-y)**2), 1e-12)
        heads = full.predict_both(x)
        np.testing.assert_allclose(heads['maternal'], full.predict(x, np.zeros(len(x))))
        np.testing.assert_allclose(heads['paternal'], full.predict(x, np.ones(len(x))))
        self.assertGreater(np.mean((additive.predict(x, parent)-y)**2), .01)
        self.assertGreater(full.predict([[2]], [0])[0], full.predict([[2]], [1])[0])
        self.assertLess(full.predict([[-2]], [0])[0], full.predict([[-2]], [1])[0])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'model.npz'
            full.save(path)
            np.testing.assert_array_equal(full.predict(x, parent), LogitRidge.load(path).predict(x, parent))

    def test_weighted_ridge_normal_equations_and_train_scaling(self):
        x = np.array([[0., 1], [1, 1], [4, 1], [6, 1]])
        y = np.array([0, .4, .7, 1])
        w = np.array([1, 2, 3, 4])/10
        model = LogitRidge('sequence', .1).fit(x, [0]*4, y, w)
        d = np.column_stack((np.ones(4), (x-model.mean)/model.scale))
        target = np.log(np.clip(y, 1e-4, 1-1e-4)/(1-np.clip(y, 1e-4, 1-1e-4)))
        grad = d.T @ (w*(d@model.coef-target)) + .1*np.r_[0, model.coef[1:]]
        np.testing.assert_allclose(grad, 0, atol=1e-12)
        alternate = model.with_alpha(10)
        direct = LogitRidge('sequence', 10).fit(x, [0]*4, y, w)
        np.testing.assert_allclose(alternate.coef, direct.coef, rtol=0, atol=0)
        before = model.mean.copy()
        self.assertTrue(np.isfinite(model.predict([[1e9, 1]], [1])).all())
        np.testing.assert_array_equal(before, model.mean)

    def test_group_comparison_excludes_repeated_chr19(self):
        import csv
        import gzip
        import json
        from models.ridge.compare import compare
        with tempfile.TemporaryDirectory() as tmp:
            for fold in range(2):
                folder = Path(tmp)/f'fold_{fold}'
                folder.mkdir()
                group = f'chr{fold+1}:1-100'
                (folder/'regions.json').write_text(json.dumps({'dmrs': [
                    dict(group=group, chrom=f'chr{fold+1}', split='dmr')]}))
                for model in ('a', 'b'):
                    with gzip.open(folder/(model+'.predictions.tsv.gz'), 'wt') as f:
                        writer = csv.writer(f, delimiter='\t')
                        writer.writerow(['split','chrom','pos','cross','parent','category','region','observed','predicted'])
                        for chrom, region in ((f'chr{fold+1}', group), ('chr19', 'repeat')):
                            for cross in ('F1i', 'F1r'):
                                for parent in (0,1):
                                    y = .8 if parent == 0 else .2
                                    writer.writerow(['dmr',chrom,10,cross,parent,'imprinted',region,y,
                                                     y if model == 'b' else .5])
            result = compare(tmp, 'a', 'b', repeats=100)
            self.assertEqual(result['n_groups'], 2)
            self.assertEqual(result['n_cpg_strains'], 4)
            self.assertAlmostEqual(result['candidate_minus_reference'], -.36)
            np.testing.assert_allclose(result['bootstrap_95_interval'], [-.36,-.36])

    def test_offline_runner_and_exact_sequence_only_null(self):
        import contextlib
        import csv
        import gzip
        import io
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import zipfile
        from models.ridge.run import run
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/'ref').mkdir()
            (base/'processed').mkdir()
            dmrs = [dict(chrom='chr1', start_mm9=10000+i*2000000,
                         end_mm9=10100+i*2000000, methylated_parent='maternal',
                         locus=f'locus{i}') for i in range(10)]
            with (base/'ref/xie2012_imprinted_dmrs_mm9.csv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=list(dmrs[0]))
                writer.writeheader()
                writer.writerows(dmrs)
            sites = [('chr1', r['start_mm9']+10, ((.8,.2),(.8,.2))) for r in dmrs]
            for block in range(30):
                for offset in (0,10,20):
                    sites += [('chr2',block*1000000+1001+offset,((.9,.1),(.1,.9))),
                              ('chr2',block*1000000+5001+offset,((.2,.2),(.2,.2)))]
            for offset in (0,10,20):
                sites += [('chr19',1001+offset,((.2,.2),(.2,.2)))]
            lines = ['\t'.join(['header']*21)]
            for chrom,pos,values in sites:
                for cross,(m,p) in zip(('F1i','F1r'),values):
                    fields = ['0']*21
                    fields[:4] = [cross,'watson',chrom,str(pos)]
                    fields[13:15] = [str(round(m*100)),str(100-round(m*100))]
                    fields[17:19] = [str(round(p*100)),str(100-round(p*100))]
                    lines.append('\t'.join(fields))
            with zipfile.ZipFile(base/'processed/processed.zip','w') as z:
                z.writestr('processed/methylation_cpg_counts_mm9.tsv.gz',
                           gzip.compress(('\n'.join(lines)+'\n').encode()))
            def windows(cpgs, paths, win):
                return ({(idx,strain):('AACGCGAA' if strain=='129' else 'TACGCGAA')
                         for idx in cpgs.values() for strain in ('129','CAST')}, {})
            args = SimpleNamespace(base=str(base),out=str(base/'out'),folds=[0],win=8,
                                   train_pct=100,maxtrain=1000,maxtest=1000,
                                   alphas=[.01,10],eps=1e-4,embeddings=[])
            with patch('models.ridge.run.extract_strain_windows',windows), contextlib.redirect_stdout(io.StringIO()):
                run(args)
            metrics = json.loads((base/'out/fold_0/metrics.json').read_text())
            self.assertEqual(len(metrics),3)
            null = metrics['conventional__sequence']['imprinting_detection']['region_detection']['fixed_0.1']['all']
            self.assertEqual(null['auroc'], .5)
            for mode in ('sequence','parent'):
                self.assertIsNone(metrics['conventional__'+mode]['dmr']['diagnostics']['p_spearman'])
            for result in metrics.values():
                best = min(result['selection'], key=lambda row:row['validation_score'])
                self.assertEqual(result['alpha'],best['alpha'])

    def test_category_region_weights(self):
        rows = [(0, 'F1i', 0, .5, 'train', '', '', c, region)
                for c, region, n in [('imprinted','a',2),('imprinted','b',4),
                                     ('background','c',6),('strain_associated','d',3)]
                for _ in range(n)]
        w = training_weights(rows)
        for category in ('imprinted','background','strain_associated'):
            self.assertAlmostEqual(sum(v for r,v in zip(rows,w) if r[7]==category), 1/3)
        self.assertAlmostEqual(w[:2].sum(), w[2:6].sum())


if __name__ == '__main__':
    unittest.main()
