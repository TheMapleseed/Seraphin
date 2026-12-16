================
seraphin.data
================

**Nav:** `../../README.rst <../../README.rst>`_ ·
`../../architecture.md <../../architecture.md>`_ ·
`../../JOURNAL.md <../../JOURNAL.md>`_ ·
`../model/README.rst <../model/README.rst>`_ ·
`../tokenizer/README.rst <../tokenizer/README.rst>`_

Streaming pretrain corpus mix and sequence packing for Seraphin.

Modules
-------

* `mix.py <mix.py>`_ — Hub streams + synthetic offline iterator + rank sharding
* `packing.py <packing.py>`_ — document concat → fixed ``seq_len`` blocks
* `__init__.py <__init__.py>`_ — package exports

Pretrain mix (60 / 30 / 10)
---------------------------

============================== ======================== =====
Dataset                        Config                   Share
============================== ======================== =====
``HuggingFaceFW/fineweb-edu``  ``sample-10BT`` (or larger)  ~60%
``HuggingFaceTB/smollm-corpus`` ``cosmopedia-v2``         ~30%
``HuggingFaceTB/finemath``     ``finemath-3plus``        ~10%
============================== ======================== =====

* Weighted random choice per document (seeded).
* ``python-edu`` is **not** wired (SWH body fetch); Cosmopedia covers that slot.
* Validation notes: `../../JOURNAL.md <../../JOURNAL.md>`_.

Sharding (multi-GPU)
--------------------

Seraphin **owns** sharding: only documents with
``doc_i % world_size == rank`` are yielded.

* Do **not** ``accelerator.prepare(loader)`` for this iterable — that would
  dispatch from rank 0 or double-shard.
* Pretrain sets ``DataLoaderConfiguration(dispatch_batches=False)`` and moves
  batches with ``_to_device``.

Offline smoke
-------------

``iter_synthetic_texts`` yields endless short English/code placeholders when
``data { synthetic true }`` is set (see
`../../configs/pretrain_smoke.kdl <../../configs/pretrain_smoke.kdl>`_).
Same rank-sharding rule applies.

Packing
-------

``PackedTextDataset`` / ``pack_texts``:

1. Encode each document with the HF fast tokenizer (no extra specials).
2. Append ``eos_token_id`` between documents.
3. Emit contiguous blocks of length ``seq_len`` as
   ``input_ids`` / ``labels`` / ``attention_mask`` (all ones for packed LM).

Context length starts at 4096 for production configs; smoke/local may use shorter
``seq_len`` in KDL.

See also
--------

* Train loop: `../train/pretrain.py <../train/pretrain.py>`_
* Tokenizer: `../tokenizer/README.rst <../tokenizer/README.rst>`_
