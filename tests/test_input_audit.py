import gzip
import tempfile
from pathlib import Path
import unittest
import zipfile
from models.cnn.audit_inputs import audit


class InputAuditTests(unittest.TestCase):
    def test_detects_inverted_mapping_in_either_cross(self):
        header = ['unused']*23
        for i,name in {0:'cross',5:'129_methylated',9:'Cast_methylated',13:'maternal_methylated',17:'paternal_methylated'}.items():
            header[i] = name
        def row(cross, swap=False):
            r = ['0']*23;r[0] = cross
            r[5:7],r[9:11] = ['9','1'],['2','8']
            maternal,paternal = (r[5:7],r[9:11]) if cross=='F1i' else (r[9:11],r[5:7])
            r[13:15],r[17:19] = (paternal,maternal) if swap else (maternal,paternal)
            return '\t'.join(r)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('processed/methylation_cpg_counts_mm9.tsv.gz',gzip.compress(
                    ('\t'.join(header)+'\n'+'\n'.join([row('F1i'),row('F1r'),row('F1r',True)])+'\n').encode()))
            result = audit(path)
            self.assertEqual(result['rows'],{'F1i':1,'F1r':2})
            self.assertEqual(result['mapping_mismatches'],{'F1r':1})
