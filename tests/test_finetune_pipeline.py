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
                       REGION_SIZE='1000', REGION_MIN_CPGS='3', DMR_FOLDS='3', DMR_FOLD='0',
                       DMR_GROUP_GAP='100', ASM_DELTA='.2', BACKGROUND_DELTA='.1',
                       FASTA_129=str(base/'ref/mm9_129S1_SvImJ.fa'), FASTA_CAST=str(base/'ref/mm9_CAST_EiJ.fa'))
            with patch.dict(os.environ,env), fake_transformers(transformers), \
                 patch.object(sys,'path',[str(code_dir)]+sys.path), \
                 patch.object(nn.Module,'cuda',lambda self,*a,**k:self), \
                 patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self), \
                 patch.object(torch,'autocast',lambda *a,**k:contextlib.nullcontext()), \
                 patch.object(torch.cuda,'empty_cache',lambda:None), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(code_dir/'finetune.py'),run_name='__main__')
            metrics = json.loads((base/'out/metrics.json').read_text())
            manifest = json.loads((base/'out/regions.json').read_text())
            for condition in ('A_sequence_only','B_sequence_plus_parent','C_baseline_imprinting'):
                self.assertGreater(metrics[condition]['dmr']['n'],0)
                self.assertGreater(metrics[condition]['test_chr19']['n'],0)
                self.assertIn('region_difference_mse',metrics[condition]['dmr'])
            self.assertEqual(set(metrics['config']['region_sampling']['training_pools']),
                             {'imprinted','strain_associated','background'})
            self.assertEqual(metrics['config']['sequence']['mode'],'strain_specific')
            self.assertEqual({r['split'] for r in manifest['dmrs']},{'train','dmr'})
            self.assertEqual(manifest['window_qc']['non_cpg'],0)


if __name__ == '__main__':
    unittest.main()
