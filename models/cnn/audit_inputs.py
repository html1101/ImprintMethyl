"""Verify raw strain/parent count mappings independently of model predictions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import zipfile


def audit(archive):
    counts, mismatches = Counter(), Counter()
    examples = []
    with zipfile.ZipFile(archive) as z, gzip.GzipFile(fileobj=z.open('processed/methylation_cpg_counts_mm9.tsv.gz')) as f:
        header = next(f).decode().strip().split('\t')
        expected = {0:'cross',5:'129_methylated',9:'Cast_methylated',13:'maternal_methylated',17:'paternal_methylated'}
        if any(header[i] != name for i,name in expected.items()):
            raise ValueError('Unexpected raw table schema')
        for line in f:
            row = line.decode().split('\t')
            cross = row[0]
            if cross not in ('F1i','F1r'):
                raise ValueError(f'Unknown cross {cross}')
            maternal,paternal = (row[5:7],row[9:11]) if cross == 'F1i' else (row[9:11],row[5:7])
            counts[cross] += 1
            if maternal != row[13:15] or paternal != row[17:19]:
                mismatches[cross] += 1
                if len(examples)<10:
                    examples.append(row[:4])
    return dict(archive=str(archive), rows=dict(counts), mapping_mismatches=dict(mismatches),
                examples=examples, mapping={'F1i':['129','CAST'],'F1r':['CAST','129']},
                caution='Checks internal processed-table consistency, not independent wet-lab sample identity.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.archive)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if result['mapping_mismatches']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
