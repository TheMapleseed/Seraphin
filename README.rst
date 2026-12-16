========
Seraphin
========

Qwen-style **looped dense** base LM: local **BF16 pretrain**, public **Apache-2.0**
release (safetensors + modeling + HF BPE). Magnitude users convert to GGUF themselves.

**Scope:** pretrain + publish the architecture / post-train **spec**.
No mid-train / SFT / RLVR in this repo's jobs.

Navigation
----------

**Docs**

* `architecture.md <architecture.md>`_ — frozen model card, formats, pretrain mix, post-train recipe
* `JOURNAL.md <JOURNAL.md>`_ — dataset validation, decisions, checkpoint log
* `LICENSE <LICENSE>`_ — Apache-2.0

**Package**

* `seraphin/__init__.py <seraphin/__init__.py>`_ — public exports
* `seraphin/model/configuration_seraphin.py <seraphin/model/configuration_seraphin.py>`_ — ``SeraphinConfig``
* `seraphin/model/modeling_seraphin.py <seraphin/model/modeling_seraphin.py>`_ — ``SeraphinForCausalLM`` (GQA, RoPE/NoPE, loop ``K``, MTP)
* `seraphin/data/mix.py <seraphin/data/mix.py>`_ — FineWeb / Cosmopedia / FineMath streaming mix + rank shard
* `seraphin/data/packing.py <seraphin/data/packing.py>`_ — sequence packing
* `seraphin/tokenizer/train_tokenizer.py <seraphin/tokenizer/train_tokenizer.py>`_ — 128K HF byte-level BPE
* `seraphin/tokenizer/chat_template.jinja <seraphin/tokenizer/chat_template.jinja>`_ — chat template for post-train
* `seraphin/train/pretrain.py <seraphin/train/pretrain.py>`_ — Accelerate BF16 pretrain → safetensors
* `seraphin/kdl_config.py <seraphin/kdl_config.py>`_ — KDL config loader

**Configs**

* `configs/model_3b.kdl <configs/model_3b.kdl>`_ — ~3B production shape
* `configs/model_debug.kdl <configs/model_debug.kdl>`_ — tiny smoke model
* `configs/pretrain_3b.kdl <configs/pretrain_3b.kdl>`_ — ~3B train recipe
* `configs/pretrain_local.kdl <configs/pretrain_local.kdl>`_ — local Hub debug pretrain
* `configs/pretrain_smoke.kdl <configs/pretrain_smoke.kdl>`_ — offline synthetic smoke

**Build**

* `pyproject.toml <pyproject.toml>`_ — package metadata and console scripts

Layout
------

================ ================================================
Path             Role
================ ================================================
``seraphin/model/``     ``SeraphinConfig`` + ``SeraphinForCausalLM``
``seraphin/data/``      Streaming 60/30/10 mix + sequence packing
``seraphin/tokenizer/`` Byte-level BPE train + chat template
``seraphin/train/``    Accelerate BF16 pretrain → safetensors
``configs/*.kdl``      Model + train configs
================ ================================================

Setup
-----

::

   cd /path/to/Seraphin
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .

Hugging Face Hub access is required for streaming FineWeb-Edu / Cosmopedia /
FineMath. For gated datasets later (post-train), run ``huggingface-cli login``.

1. Train tokenizer (128K HF BPE)
--------------------------------

::

   seraphin-train-tokenizer --vocab-size 128000 --output-dir artifacts/tokenizer --max-chars 2000000000

Still **Hugging Face** ``tokenizers`` **byte-level BPE** (open source).
**128K** is the capable default for English/code/JSON; use ~2GB+ of training
text (``--max-chars``) so merges are well estimated. Specials
(``<think>``, ``<tool_call>``, …) are registered for the released spec.

2. Offline smoke (no Hub)
-------------------------

::

   seraphin-pretrain --config configs/pretrain_smoke.kdl

``data { synthetic true }`` skips Hub datasets. On CPU/MPS,
``mixed_precision auto`` falls back to FP32 train and still writes
**BF16 safetensors** checkpoints.

3. Local Hub pretrain (debug model)
-----------------------------------

::

   seraphin-train-tokenizer --vocab-size 128000 --output-dir artifacts/tokenizer --max-chars 2000000000
   seraphin-pretrain --config configs/pretrain_local.kdl

Checkpoints land in ``artifacts/checkpoints/checkpoint-*`` as **BF16 safetensors**
plus modeling + tokenizer files.

4. ~3B pretrain
---------------

::

   seraphin-pretrain --config configs/pretrain_3b.kdl

Needs a large GPU (gradient checkpointing on; raise ``grad_accum`` / lower
``seq_len`` if OOM). Optional token budget in the KDL file::

   train {
     max_tokens 50000000000
   }

Defaults (frozen for local)
---------------------------

================== ==================================================
Knob               Value
================== ==================================================
Vocab              **128000** (HF ``tokenizers`` BPE)
Target model       ~3B Qwen-style (``configs/model_3b.kdl``), ``loop_k=2``
Local smoke        ``configs/model_debug.kdl``
Mix                FineWeb-Edu 60% / Cosmopedia-v2 30% / FineMath-3plus 10%
``python-edu``     **Off** (SWH fetch not wired)
Dtype / export     BF16 safetensors
================== ==================================================

Post-train
----------

See **Post-train recipe** in `architecture.md <architecture.md>`_
(TRL / Axolotl, keep tokenizer + array tool format).
