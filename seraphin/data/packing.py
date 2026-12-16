"""Pack tokenized documents into fixed-length training sequences.

Nav: ``README.rst`` · ``architecture.md``.
"""

from __future__ import annotations

from typing import Callable, Iterator, Union

import torch
from transformers import PreTrainedTokenizerBase

TextSource = Union[Iterator[str], Callable[[], Iterator[str]]]


def pack_texts(
    texts: Iterator[str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: int,
    eos_id: int,
) -> Iterator[dict[str, torch.Tensor]]:
    """Concatenate tokenized docs with EOS separators into `seq_len` blocks."""
    buffer: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buffer.extend(ids)
        buffer.append(eos_id)
        while len(buffer) >= seq_len:
            chunk = buffer[:seq_len]
            buffer = buffer[seq_len:]
            input_ids = torch.tensor(chunk, dtype=torch.long)
            yield {
                "input_ids": input_ids,
                "labels": input_ids.clone(),
                "attention_mask": torch.ones(seq_len, dtype=torch.long),
            }


class PackedTextDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        texts: TextSource,
        tokenizer: PreTrainedTokenizerBase,
        seq_len: int,
    ):
        super().__init__()
        self._texts_factory = texts
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_id = tokenizer.eos_token_id
        if self.eos_id is None:
            raise ValueError("tokenizer must define eos_token_id")

    def __iter__(self):
        texts = self._texts_factory() if callable(self._texts_factory) else self._texts_factory
        return pack_texts(texts, self.tokenizer, self.seq_len, self.eos_id)
