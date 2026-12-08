"""Export matched frozen pretrained/random DNABERT-2 sequence representations.

Run in the existing DNABERT environment. --model must be a local pretrained
snapshot (including tokenizer and remote code); no weights are downloaded here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequences', nargs='+', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--random', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if not Path(args.model).is_dir() or Path(args.out).exists() or args.batch < 1:
        p.error('Require a local model directory, new output path, and positive batch')
    sys.modules['triton'] = None  # Same attention fallback as the shared backend.
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = (AutoModel.from_config(config, trust_remote_code=True) if args.random else
             AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True))
    model.requires_grad_(False).eval().to(args.device)
    sequences = {}
    for path in args.sequences:
        with np.load(path, allow_pickle=False) as f:
            for h, s in zip(f['sequence_sha256'].astype(str), f['sequences'].astype(str)):
                if hashlib.sha256(s.encode()).hexdigest() != h:
                    raise ValueError('Sequence hash mismatch')
                sequences[h] = s
    hashes = sorted(sequences)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(hashes), args.batch):
            encoded = tokenizer([sequences[h] for h in hashes[start:start+args.batch]],
                                padding=True, truncation=True, max_length=512, return_tensors='pt')
            encoded = {k:v.to(args.device) for k,v in encoded.items()}
            output = model(**encoded)
            hidden = output[0]
            mask = encoded['attention_mask'].unsqueeze(-1)
            vectors = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
            embeddings.append(vectors.float().cpu().numpy())
            print(f'{min(start+args.batch,len(hashes))}/{len(hashes)}', flush=True)
    metadata = dict(vars(args), initialization='random' if args.random else 'pretrained',
                    frozen=True, pooling='attention_mask_weighted_mean_including_special_tokens',
                    max_tokens=512, n_sequences=len(hashes),
                    model_config=config.to_dict())
    np.savez_compressed(args.out, sequence_sha256=np.array(hashes),
                        embeddings=np.concatenate(embeddings), metadata=json.dumps(metadata))
    Path(str(args.out)+'.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
