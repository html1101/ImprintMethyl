"""DNABERT-2-specific tokenization and pretrained encoder construction.

The shared runner handles labels/splits/loss; this adapter only knows how to
turn a DNA window into token states. Transformers is imported lazily so CNN
runs and unit tests do not require it or contact Hugging Face.
"""
import sys


class DNABERTBackend:
    name = 'dnabert2'
    encoder_name = 'DNABERT-2'
    pooling = 'attention_mask_weighted_mean'
    encoder_lr = 3e-5  # Fine-tune pretrained weights more slowly than new heads.
    save_checkpoints = False
    model_name = 'zhihan1996/DNABERT-2-117M'

    def _transformers(self):
        # DNABERT-2's custom Triton kernel fails on the cluster stack. Set this
        # before loading its remote code to select its standard attention path.
        sys.modules['triton'] = None
        from transformers import AutoTokenizer, AutoModel
        return AutoTokenizer, AutoModel

    def encode(self, sequences):
        """Cache token IDs once for every distinct (CpG, strain) window."""
        tokenizer_class, _ = self._transformers()
        tokenizer = tokenizer_class.from_pretrained(self.model_name, trust_remote_code=True)
        encoded = tokenizer(sequences, padding='longest', truncation=True,
                            max_length=512, return_tensors='pt')
        # BPE produces variable-length token streams; the mask keeps padded
        # positions out of both attention and the pooled sequence embedding.
        return encoded['input_ids'], encoded['attention_mask']

    def make_encoder(self):
        """Load fresh pretrained weights for each A/B/C condition."""
        _, model_class = self._transformers()
        return model_class.from_pretrained(self.model_name, trust_remote_code=True)
