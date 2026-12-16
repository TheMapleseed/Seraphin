"""Data package. Nav: ``seraphin/data/README.rst`` · root ``README.rst`` · ``architecture.md``."""

from seraphin.data.mix import iter_pretrain_texts, iter_synthetic_texts
from seraphin.data.packing import PackedTextDataset

__all__ = ["iter_pretrain_texts", "iter_synthetic_texts", "PackedTextDataset"]
