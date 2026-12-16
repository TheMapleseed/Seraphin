====================
seraphin.tokenizer
====================

**Nav:** `../../README.rst <../../README.rst>`_ ·
`../../architecture.md <../../architecture.md>`_ ·
`../../JOURNAL.md <../../JOURNAL.md>`_ ·
`../model/README.rst <../model/README.rst>`_ ·
`../data/README.rst <../data/README.rst>`_

Hugging Face **open-source** ``tokenizers`` **byte-level BPE** for Seraphin
(not SentencePiece; not tiktoken-as-source-of-truth).

Modules
-------

* `train_tokenizer.py <train_tokenizer.py>`_ — train + save HF fast tokenizer
* `chat_template.jinja <chat_template.jinja>`_ — roles for post-train chat
* `__init__.py <__init__.py>`_ — package marker

Defaults
--------

============= ==================================================
Knob          Value
============= ==================================================
Vocab size    **128000** (capable English / code / JSON)
Library       ``tokenizers`` BPE + ByteLevel pre/decoder
Train text    FineWeb-Edu sample + Cosmopedia-v2 (char budget)
Export        ``tokenizer.json``, ``tokenizer_config.json``, …
============= ==================================================

CLI::

   seraphin-train-tokenizer --vocab-size 128000 \
     --output-dir artifacts/tokenizer --max-chars 2000000000

Use ~2GB+ ``--max-chars`` so 128K merges are well estimated.

Reserved specials
-----------------

Non-splittable tokens registered for the **released post-train spec**
(pretrain itself is plain LM text; specials avoid later embedding resize):

================== ================================
Token              Role
================== ================================
``<pad>``          padding
``<bos>`` / ``<eos>`` / ``<unk>``  sequence markers
``<think>`` / ``</think>``         ephemeral CoT
``<tool_call>`` / ``</tool_call>`` tool JSON array
``<tool_result>`` / ``</tool_result>`` tool results
``<|system|>`` / ``<|user|>`` / ``<|assistant|>``  chat roles
================== ================================

Parallel tools (spec): one ``<tool_call>`` wraps a **JSON array** of
``{name, arguments}``; ``<tool_result>`` is a same-order JSON array.
Details: `../../architecture.md <../../architecture.md>`_.

Chat template
-------------

``chat_template.jinja`` is shipped in the tokenizer config for downstream SFT.
Seraphin pretrain does not render chat turns.

See also
--------

* Model embeds this vocab: `../model/README.rst <../model/README.rst>`_
* Data packing uses the fast tokenizer: `../data/README.rst <../data/README.rst>`_
