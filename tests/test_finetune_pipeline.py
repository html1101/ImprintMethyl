"""Exercise the actual training entrypoint with synthetic files and an offline encoder."""
import contextlib
import csv
import gzip
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768)
        self.embedding = nn.Embedding(5, 768)

    def forward(self, ids, attention_mask):
        return (self.embedding(ids),)


class Tokenizer:
    def __call__(self, sequences, **kwargs):
        ids = torch.tensor([['ACGTN'.index(b) for b in seq] for seq in sequences])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


@contextlib.contextmanager
def fake_transformers(module):
    # Restore only these entries. Restoring all sys.modules can unload PyTorch
    # modules whose native operator registrations remain alive in the process.
    sentinel = object()
    saved = {name: sys.modules.get(name, sentinel) for name in ('transformers', 'triton')}
    sys.modules['transformers'] = module
    try:
        yield
    finally:
        for name, old in saved.items():
            if old is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class PipelineTests(unittest.TestCase):
    def test_offline_abc_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/'processed').mkdir()
            (base/'ref').mkdir()
            dmrs = [dict(chrom='chr1', start_mm9=1000+i*2000, end_mm9=1100+i*2000,
                         methylated_parent='maternal', locus=f'dmr{i}') for i in range(6)]
            with (base/'ref/xie2012_imprinted_dmrs_mm9.csv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=list(dmrs[0]))
                writer.writeheader()
                writer.writerows(dmrs)
            sites = [('chr1', 1010+i*2000, ((.9,.1),(.8,.2))) for i in range(6)]
            sites += [('chr2',p,((.9,.1),(.1,.9))) for p in (2001,2011,2021)]
            sites += [('chr2',p,((.5,.5),(.5,.5))) for p in (4001,4011,4021)]
            sites += [('chr19',p,((.7,.2),(.2,.7))) for p in (5001,5011,5021)]
            sites += [('chr19',p,((.1,.1),(.1,.1))) for p in (7001,7011,7021)]
            # Extra independent blocks exercise the inner validation path below.
            for block in range(6):
                sites += [('chr3', block*2000+p, ((.9,.1),(.1,.9))) for p in (301,311,321)]
                sites += [('chr3', block*2000+p, ((.2,.2),(.2,.2))) for p in (601,611,621)]
            lines = ['\t'.join(['header']*21)]
            for chrom,pos,values in sites:
                for cross,(m,p) in zip(('F1i','F1r'),values):
                    fields = ['0']*21
                    fields[:5] = [cross,'watson',chrom,str(pos),'CG']
                    fields[13:15] = [str(round(m*100)),str(100-round(m*100))]
                    fields[17:19] = [str(round(p*100)),str(100-round(p*100))]
                    lines.append('\t'.join(fields))
            with zipfile.ZipFile(base/'processed/processed.zip','w') as z:
                z.writestr('processed/methylation_cpg_counts_mm9.tsv.gz',gzip.compress(('\n'.join(lines)+'\n').encode()))
            for strain, filename in [('129','mm9_129S1_SvImJ.fa'),('CAST','mm9_CAST_EiJ.fa')]:
                with (base/'ref'/filename).open('w') as f:
                    for chrom in ('chr1','chr2','chr3','chr19'):
                        seq = list('A'*14000)
                        for c,pos,_ in sites:
                            if c==chrom:
                                seq[pos-1:pos+1] = 'CG'
                                seq[pos-3] = 'T' if strain=='CAST' else 'A'
                        f.write('>'+chrom+'\n'+''.join(seq)+'\n')
            transformers = ModuleType('transformers')
            transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a,**k: Tokenizer())
            transformers.AutoModel = SimpleNamespace(from_pretrained=lambda *a,**k: Encoder())
            code_dir = Path(__file__).resolve().parents[1]/'models/dnabert2'
            env = dict(IMPRINT_BASE=tmp, OUT=str(base/'out'), WIN='8', TRAIN_PCT='100',
                       BATCH='12', MAXTRAIN='48', MAXTEST='10', MINCOV='5', EPOCHS='1',
                       DEVICE='cpu', VALIDATION='0', LOG_EVERY='1', LOW_METHYLATION_WEIGHT='2',
                       MAX_NEGATIVE_REGIONS='200', MAX_NEGATIVE_CPGS='32', REGION_SIZE='1000', REGION_MIN_CPGS='3', DMR_FOLDS='3', DMR_FOLD='0',
                       DMR_GROUP_GAP='100', ASM_DELTA='.2', BACKGROUND_DELTA='.1',
                       FASTA_129=str(base/'ref/mm9_129S1_SvImJ.fa'), FASTA_CAST=str(base/'ref/mm9_CAST_EiJ.fa'))
            with patch.dict(os.environ,env), fake_transformers(transformers), \
                 patch.object(sys,'path',[str(code_dir)]+sys.path), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(code_dir/'finetune.py'),run_name='__main__')
            metrics = json.loads((base/'out/metrics.json').read_text())
            manifest = json.loads((base/'out/regions.json').read_text())
            for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                self.assertGreater(metrics[condition]['dmr']['n'],0)
                self.assertGreater(metrics[condition]['test_chr19']['n'],0)
                self.assertIn('region_difference_mse',metrics[condition]['dmr'])
                detection = metrics[condition]['imprinting_detection']['diagnostics']
                self.assertEqual(detection['classification_n_negative'], 2)
                self.assertGreater(detection['classification_n_positive'], 0)
                self.assertTrue(0 <= detection['imprinting_auroc'] <= 1)
                self.assertTrue(0 <= detection['imprinting_auprc'] <= 1)
                self.assertTrue(0 <= detection['imprinting_f1'] <= 1)
                for split in ('dmr', 'test_chr19', 'imprinting_detection'):
                    diagnostic = metrics[condition][split]['diagnostics']
                    self.assertTrue(0 <= diagnostic['methylation_accuracy'] <= 1)
                    self.assertEqual(diagnostic['methylation_n_positive'] + diagnostic['methylation_n_negative'],
                                     metrics[condition][split]['n'])
            self.assertEqual(set(metrics['config']['region_sampling']['training_pools']),
                             {'imprinted','strain_associated','background'})
            self.assertEqual(metrics['config']['sequence']['mode'],'strain_specific')
            self.assertEqual(metrics['config']['loss_config']['low_methylation_weight'], 2)
            self.assertEqual(len(manifest['imprinting_detection_negatives']), 2)
            self.assertEqual({r['split'] for r in manifest['dmrs']},{'train','dmr'})
            self.assertEqual(manifest['window_qc']['non_cpg'],0)
            for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                rows = [json.loads(line) for line in (base/'out'/f'{condition}.steps.jsonl').read_text().splitlines()]
                self.assertEqual([row['step'] for row in rows], list(range(1,rows[-1]['total_steps']+1)))
                self.assertTrue(all(row['split']=='train_batch' for row in rows))
                self.assertTrue(all('mse' in row and 'methylation_macro_f1' in row for row in rows))
                self.assertTrue(all(0 <= row['methylation_accuracy'] <= 1 for row in rows))
                self.assertTrue(all(row['classification_n_positive']>0 and row['classification_n_negative']>0 for row in rows))
                self.assertEqual(rows[0]['gp_prediction_source'], 'heads' if condition=='C_baseline_imprinting' else 'implied_logits')
                self.assertIn('dmr_mae',metrics[condition]['dmr']['diagnostics'])
                self.assertIsNone(metrics[condition]['dmr']['diagnostics']['imprinting_auroc'])
            # The real CNN goes through the same entrypoint workflow without a
            # Transformers stub, and must choose exactly the same data/regions.
            cnn_dir = code_dir.parent/'cnn'
            env['OUT'] = str(base/'cnn_out')
            env['LOG_EVERY'] = '2'
            with patch.dict(os.environ,env), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(cnn_dir/'finetune.py'),run_name='__main__')
            cnn_metrics = json.loads((base/'cnn_out/metrics.json').read_text())
            cnn_manifest = json.loads((base/'cnn_out/regions.json').read_text())
            self.assertEqual(manifest, cnn_manifest)
            self.assertEqual(cnn_metrics['config']['backend'],'cnn')
            self.assertEqual(metrics['config']['backend'],'dnabert2')
            self.assertEqual(cnn_metrics['config']['C_baseline_imprinting']['encoder'],'CNN_legacy')
            for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                self.assertEqual(cnn_metrics[condition]['dmr']['n'],metrics[condition]['dmr']['n'])
                self.assertTrue((base/'cnn_out'/f'{condition}.pt').is_file())
                rows = [json.loads(line) for line in (base/'cnn_out'/f'{condition}.steps.jsonl').read_text().splitlines()]
                self.assertEqual(rows[-1]['step'],rows[-1]['total_steps'])
                self.assertTrue(all(row['step']%2==0 or row['step']==row['total_steps'] for row in rows))
                self.assertTrue(all('g_spearman' in row and 'imprinting_auprc' in row for row in rows))
                self.assertTrue(all(0 <= row['methylation_accuracy'] <= 1 for row in rows))
                self.assertTrue(0 <= cnn_metrics[condition]['dmr']['diagnostics']['methylation_accuracy'] <= 1)
            # Saved G/P parameters load into the public CNN inference class.
            from models.cnn.model import CNNImprintingModel, encode_sequences
            checkpoint = torch.load(base/'cnn_out/C_baseline_imprinting.pt', weights_only=True)
            restored = CNNImprintingModel()
            restored.load_state_dict(checkpoint['model_state_dict'])
            ids, mask = encode_sequences(['AAACGAAA'])
            prediction = restored.predict_both(ids,mask)
            self.assertTrue(torch.isfinite(prediction['maternal']).all())
            # Run an actual isolated legacy fold with the same synthetic data.
            from models.cnn.cross_validate import run_fold
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                fold_metrics = run_fold(base/'cv', 0, 3)
            self.assertEqual(fold_metrics['config']['encoder_config']['receptive_field'], 11)
            self.assertEqual(fold_metrics['config']['region_sampling']['dmr_fold'], 0)
            for condition in ('A_sequence_only', 'B_sequence_plus_parent', 'C_baseline_imprinting'):
                self.assertGreater(fold_metrics[condition]['dmr']['n'], 0)
            with self.assertRaises(FileExistsError):
                run_fold(base/'cv', 0, 3)
            checkpoint = torch.load(base/'cv/fold_0/C_baseline_imprinting.pt', weights_only=True)
            restored = CNNImprintingModel(hidden_size=checkpoint['config']['encoder_config']['hidden_size'])
            restored.load_state_dict(checkpoint['model_state_dict'])
            # Complete every fold of the legacy architecture and aggregate actual
            # synthetic training results, not only hand-constructed JSON.
            from models.cnn.cross_validate import summarize
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                for fold in range(1, 3):
                    run_fold(base/'cv', fold, 3)
            summary = summarize(base/'cv', 3)
            self.assertEqual(summary['architectures']['legacy']['C_baseline_imprinting']
                             ['dmr']['methylation_accuracy']['n_folds'], 3)
            self.assertEqual(summary['architectures']['legacy']['C_baseline_imprinting']
                             ['imprinting_detection']['imprinting_auroc']['n_folds'], 3)


            # Exercise all new training paths with genuine validation data, an
            # intentionally unattainable improvement margin, and restored heads.
            env.update(VALIDATION='1', VALIDATION_BLOCK='2000', VALIDATION_PCT='50',
                       REGION_SIZE='100', VAL_EVERY='1', PATIENCE='1', MIN_DELTA='1',
                       VAL_SCORE='balanced', SELECT_AFTER='0', STOP_AFTER='0', TRAIN_CONDITIONS='A_sequence_only,B_sequence_plus_parent,C_baseline_imprinting',
                       BALANCE_DIRECTION='1', HEAD_WIDTH='8', HEAD_DROPOUT='.2',
                       CONTRAST_WEIGHT='.25', CNN_POOLING='central_global', CENTRAL_BASES='5')
            from models.cnn.model import restore_imprinting_model
            for backend_dir in (cnn_dir, code_dir):
                destination = base / ('validation_' + backend_dir.name)
                env['OUT'] = str(destination)
                with patch.dict(os.environ,env), fake_transformers(transformers), \
                     contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_path(str(backend_dir/'finetune.py'),run_name='__main__')
                selected = json.loads((destination/'metrics.json').read_text())
                manifest = json.loads((destination/'regions.json').read_text())
                self.assertFalse(set(manifest['training_regions']) & set(manifest['validation_regions']))
                self.assertEqual({r['split'] for r in manifest['dmrs']}, {'train','validation','dmr'})
                for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                    result = selected[condition]
                    self.assertTrue(result['early_stopped'])
                    self.assertEqual(result['selected_step'], 1)
                    self.assertEqual(result['steps_trained'], 2)
                    self.assertAlmostEqual(result['validation']['diagnostics']['dmr_mae'],
                                           result['validation_history'][0]['dmr_mae'])
                    self.assertEqual(result['threshold_selection']['source'], 'inner_validation')
                    self.assertIsNotNone(result['threshold_selection']['precision_at_recall'])
                    self.assertIn('precision_at_recall',result['imprinting_detection']['operating_points'])
                    self.assertIn('low_near_boundary',result['test_chr19']['methylation_strata'])
                if backend_dir == cnn_dir:
                    checkpoint = torch.load(destination/'C_baseline_imprinting.pt',weights_only=True)
                    restored = restore_imprinting_model(checkpoint)
                    self.assertEqual(restored.baseline_head[0].out_features,8)
                    last = torch.load(destination/'C_baseline_imprinting.last.pt',weights_only=True)
                    self.assertEqual(last['selected_step'],2)
                    self.assertEqual(last['checkpoint_role'],'last')
                    self.assertIsNotNone(restored.b.projection)


if __name__ == '__main__':
    unittest.main()
