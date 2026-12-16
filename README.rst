========
Seraphin
========

Engineered specifically for **Magnitude-style** local inference engines
(tiered VRAM / RAM / SSD serving, quantized KV, prefix sharing, optional GGUF
ingest). Layout choices—Qwen-family dense tensors, GQA, hybrid RoPE/NoPE,
VRAM-friendly looped depth—target that class of runtime, not a generic
cloud-only stack.

Weights ship as **BF16 safetensors** on purpose: **safety** (no pickle ``.bin``
load path), **security** (explicit tensor maps, no arbitrary code in the weight
file), and **flexibility** (train, audit, and convert downstream—including to
GGUF—without Seraphin locking a single quant). Consumers convert for Magnitude;
we do not publish official GGUF.

Qwen-style **looped dense** base LM under **Apache-2.0** (modeling + HF BPE
tokenizer). **Scope:** pretrain + public architecture / post-train **spec**.
No mid-train / SFT / RLVR in this repo's jobs.

**Scale is open.** First-ship defaults (~3B: 36 layers, width 2048 / FFN 11008,
vocab **128000**) are starting points in ``configs/model_*.kdl`` and
``SeraphinConfig``—**not** hard ceilings. You can change **depth (layers)**,
**width** (``hidden_size`` / ``intermediate_size`` / heads), and **vocabulary
size** (retrain HF ``tokenizers`` BPE, then pretrain with that tokenizer)
without leaving the Magnitude-oriented Qwen-style layout. What stays fixed for
engine fit is the family shape (dense GQA, RoPE/NoPE, loop ``K``, BF16
safetensors)—not a single parameter count.

Navigation
----------

**Docs**

* `architecture.md <architecture.md>`_ — frozen model card, formats, pretrain mix, post-train recipe
* `JOURNAL.md <JOURNAL.md>`_ — dataset validation, decisions, checkpoint log
* `LICENSE <LICENSE>`_ — Apache-2.0

**Package guides (RST)**

* `seraphin/model/README.rst <seraphin/model/README.rst>`_ — architecture internals (GQA, RoPE/NoPE, loop ``K``, MTP)
* `seraphin/data/README.rst <seraphin/data/README.rst>`_ — mix, sharding, packing
* `seraphin/tokenizer/README.rst <seraphin/tokenizer/README.rst>`_ — 128K HF BPE + specials

**Package sources**

* `seraphin/__init__.py <seraphin/__init__.py>`_ — public exports
* `seraphin/model/configuration_seraphin.py <seraphin/model/configuration_seraphin.py>`_ — ``SeraphinConfig``
* `seraphin/model/modeling_seraphin.py <seraphin/model/modeling_seraphin.py>`_ — ``SeraphinForCausalLM``
* `seraphin/data/mix.py <seraphin/data/mix.py>`_ — Hub mix + rank shard
* `seraphin/data/packing.py <seraphin/data/packing.py>`_ — sequence packing
* `seraphin/tokenizer/train_tokenizer.py <seraphin/tokenizer/train_tokenizer.py>`_ — BPE train CLI
* `seraphin/tokenizer/chat_template.jinja <seraphin/tokenizer/chat_template.jinja>`_ — post-train chat template
* `seraphin/train/pretrain.py <seraphin/train/pretrain.py>`_ — Accelerate BF16 pretrain
* `seraphin/kdl_config.py <seraphin/kdl_config.py>`_ — KDL config loader

**Configs**

* `configs/model_3b.kdl <configs/model_3b.kdl>`_ — ~3B production shape
* `configs/model_debug.kdl <configs/model_debug.kdl>`_ — tiny smoke model
* `configs/pretrain_3b.kdl <configs/pretrain_3b.kdl>`_ — ~3B train recipe
* `configs/pretrain_local.kdl <configs/pretrain_local.kdl>`_ — local Hub debug pretrain
* `configs/pretrain_smoke.kdl <configs/pretrain_smoke.kdl>`_ — offline synthetic smoke

**Build**

* `pyproject.toml <pyproject.toml>`_ — package metadata and console scripts

Model architecture
------------------

Seraphin is a **Qwen-style dense** decoder-only Transformer aimed at Magnitude
local serve (consumers convert our **BF16 safetensors** to GGUF). Full field
tables and block details live in
`seraphin/model/README.rst <seraphin/model/README.rst>`_; the frozen product
spec is `architecture.md <architecture.md>`_.

**Production shape** (``configs/model_3b.kdl``):

* ~**3B** unique parameters: ``hidden_size=2048``, ``intermediate_size=11008``,
  **36** unique layers, **128000** vocab (HF ``tokenizers`` byte-level BPE).
* **GQA:** 16 attention heads, **2** KV heads (head dim 128).
* **Loop ``K=2``:** each unique layer is applied twice → deeper effective stack
  without doubling weight storage (important for VRAM-resident local decode).
* **Hybrid positions:** sliding-window **RoPE** on most layers; every 4th layer
  is **NoPE** (full causal, no rotary) for global mixing and stabler 8-bit Key
  quant on Magnitude.
* **RMSNorm + SwiGLU** MLP, bias-free linears (Qwen-family layout).
* **Tied** ``embed_tokens`` ↔ ``lm_head`` when ``tie_word_embeddings`` is true.
* **MTP:** three auxiliary heads predict tokens at offsets ``t+2…t+4`` during
  pretrain (loss weight ``0.1``) to support speculative scaffolding later.
* **No MoE / no vision** in v1.

Forward sketch::

   tokens → embed
         → for layer in layers:
               for _ in range(loop_k):   # weight-tied
                   x = DecoderLayer(x)  # Attn (RoPE|NoPE) + MLP
         → RMSNorm → lm_head (+ MTP aux losses if labels)

Context starts at **4096** tokens; later checkpoints may grow (see architecture).
Think/tool specials are **reserved in the tokenizer** for post-train; pretrain
is plain packed LM text.

Layout
------

================ ================================================
Path             Role
================ ================================================
``seraphin/model/``     Architecture — see ``seraphin/model/README.rst``
``seraphin/data/``      Mix + packing — see ``seraphin/data/README.rst``
``seraphin/tokenizer/`` BPE + specials — see ``seraphin/tokenizer/README.rst``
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
Details: `seraphin/tokenizer/README.rst <seraphin/tokenizer/README.rst>`_.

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
plus modeling + tokenizer files. Data path:
`seraphin/data/README.rst <seraphin/data/README.rst>`_.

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
