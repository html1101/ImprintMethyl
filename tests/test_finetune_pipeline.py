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
            sites += [('chr19',5001,((.7,.2),(.2,.7)))]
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
                    for chrom in ('chr1','chr2','chr19'):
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
                       DEVICE='cpu', LOG_EVERY='1', REGION_SIZE='1000', REGION_MIN_CPGS='3', DMR_FOLDS='3', DMR_FOLD='0',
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
                for split in ('dmr', 'test_chr19'):
                    diagnostic = metrics[condition][split]['diagnostics']
                    self.assertTrue(0 <= diagnostic['methylation_accuracy'] <= 1)
                    self.assertEqual(diagnostic['methylation_n_positive'] + diagnostic['methylation_n_negative'],
                                     metrics[condition][split]['n'])
            self.assertEqual(set(metrics['config']['region_sampling']['training_pools']),
                             {'imprinted','strain_associated','background'})
            self.assertEqual(metrics['config']['sequence']['mode'],'strain_specific')
            self.assertEqual({r['split'] for r in manifest['dmrs']},{'train','dmr'})
            self.assertEqual(manifest['window_qc']['non_cpg'],0)
            for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                rows = [json.loads(line) for line in (base/'out'/f'{condition}.steps.jsonl').read_text().splitlines()]
                self.assertEqual([row['step'] for row in rows], list(range(1,rows[-1]['total_steps']+1)))
                self.assertTrue(all(row['split']=='train_batch' for row in rows))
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
            # Run an actual isolated context fold with the same synthetic data.
            from models.cnn.cross_validate import run_fold
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                context_metrics = run_fold(base/'cv', 'context', 0, 3)
            self.assertEqual(context_metrics['config']['encoder_config']['receptive_field'], 261)
            self.assertEqual(context_metrics['config']['region_sampling']['dmr_fold'], 0)
            for condition in ('A_sequence_only', 'B_sequence_plus_parent', 'C_baseline_imprinting'):
                self.assertGreater(context_metrics[condition]['dmr']['n'], 0)
            with self.assertRaises(FileExistsError):
                run_fold(base/'cv', 'context', 0, 3)
            checkpoint = torch.load(base/'cv/context/fold_0/C_baseline_imprinting.pt', weights_only=True)
            restored = CNNImprintingModel(**{k: v for k, v in checkpoint['config']['encoder_config'].items()
                                           if k in ('architecture', 'hidden_size')})
            restored.load_state_dict(checkpoint['model_state_dict'])
            # Complete every fold of both architectures and aggregate actual
            # synthetic training results, not only hand-constructed JSON.
            from models.cnn.cross_validate import summarize
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                for architecture in ('legacy', 'context'):
                    for fold in range(3):
                        if architecture == 'context' and fold == 0:
                            continue
                        run_fold(base/'cv', architecture, fold, 3)
            summary = summarize(base/'cv', 3)
            self.assertEqual(summary['architectures']['context']['C_baseline_imprinting']
                             ['dmr']['methylation_accuracy']['n_folds'], 3)


if __name__ == '__main__':
    unittest.main()
