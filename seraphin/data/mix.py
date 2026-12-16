"""Streaming pretrain mix: FineWeb-Edu 60% / Cosmopedia 30% / FineMath 10%.

Nav: ``README.rst`` · ``architecture.md`` · ``JOURNAL.md``.
"""

from __future__ import annotations

import random
from typing import Iterator

from datasets import load_dataset


def _stream(repo: str, name: str | None, split: str = "train"):
    if name is None:
        return load_dataset(repo, split=split, streaming=True)
    return load_dataset(repo, name, split=split, streaming=True)


def iter_pretrain_texts(
    fineweb_config: str = "sample-10BT",
    seed: int = 42,
    include_python_edu: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Iterator[str]:
    """Yield plain-text documents with approximate 60/30/10 mixture via weighted choice.

    When ``world_size > 1``, documents are sharded by index so each rank trains on a
    disjoint subset (``doc_i % world_size == rank``).

    ``include_python_edu`` is rejected: python-edu needs Software Heritage fetches.
    """
    if include_python_edu:
        raise NotImplementedError(
            "python-edu needs Software Heritage S3 content fetch; omit for local pretrain "
            "(use cosmopedia-v2 only for the code/synthetic third)."
        )
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must be in [0, {world_size})")

    streams = {
        "fineweb": iter(_stream("HuggingFaceFW/fineweb-edu", fineweb_config)),
        "cosmo": iter(_stream("HuggingFaceTB/smollm-corpus", "cosmopedia-v2")),
        "math": iter(_stream("HuggingFaceTB/finemath", "finemath-3plus")),
    }
    weights = [("fineweb", 0.60), ("cosmo", 0.30), ("math", 0.10)]
    rng = random.Random(seed)
    doc_i = 0

    while True:
        name = rng.choices([n for n, _ in weights], weights=[w for _, w in weights], k=1)[0]
        try:
            row = next(streams[name])
        except StopIteration:
            if name == "fineweb":
                streams[name] = iter(_stream("HuggingFaceFW/fineweb-edu", fineweb_config))
            elif name == "cosmo":
                streams[name] = iter(_stream("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"))
            else:
                streams[name] = iter(_stream("HuggingFaceTB/finemath", "finemath-3plus"))
            row = next(streams[name])
        text = row.get("text") or ""
        if not text.strip():
            continue
        if doc_i % world_size == rank:
            yield text
        doc_i += 1


def iter_synthetic_texts(rank: int = 0, world_size: int = 1) -> Iterator[str]:
    """Endless short docs for offline smoke; sharded like the Hub mix."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must be in [0, {world_size})")
    n = 0
    while True:
        n += 1
        if (n - 1) % world_size != rank:
            continue
        yield (
            f"Seraphin synthetic document {n}. "
            "English code and math pretrain placeholder text. "
            "def add(a, b): return a + b\n"
        ) * 20
