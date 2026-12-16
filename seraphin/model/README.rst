=================
seraphin.model
=================

**Nav:** `../../README.rst <../../README.rst>`_ ·
`../../architecture.md <../../architecture.md>`_ ·
`../../JOURNAL.md <../../JOURNAL.md>`_ ·
`../data/README.rst <../data/README.rst>`_ ·
`../tokenizer/README.rst <../tokenizer/README.rst>`_

Qwen-style dense Transformer used for Seraphin pretrain and Hub export.

Modules
-------

* `configuration_seraphin.py <configuration_seraphin.py>`_ — ``SeraphinConfig``
* `modeling_seraphin.py <modeling_seraphin.py>`_ — ``SeraphinModel``, ``SeraphinForCausalLM``
* `__init__.py <__init__.py>`_ — package exports

Shape (``configs/model_3b.kdl``)
--------------------------------

=========================== =========
Field                       Value
=========================== =========
``vocab_size``              128000
``hidden_size``             2048
``intermediate_size``       11008
``num_hidden_layers``       36
``num_attention_heads``     16
``num_key_value_heads``     2 (GQA)
``max_position_embeddings`` 4096
``rope_theta``              1e6
``loop_k``                  2
``sliding_window``          4096
``nope_every_n_layers``     4
``mtp_depth``               3
``mtp_loss_weight``         0.1
``tie_word_embeddings``     true
=========================== =========

Debug smoke shape: `../../configs/model_debug.kdl <../../configs/model_debug.kdl>`_.

Block stack
-----------

1. ``embed_tokens`` — vocab × hidden (tied to ``lm_head`` when configured).
2. For each of ``num_hidden_layers`` unique ``SeraphinDecoderLayer`` weights:

   * apply the layer ``loop_k`` times (weight-tied recursion; FLOPs ↑, params unchanged);
   * each pass: RMSNorm → GQA attention → residual → RMSNorm → SwiGLU MLP → residual.
3. Final RMSNorm → ``lm_head`` (next-token logits).
4. MTP heads — linear projections from the same final hidden states predicting
   tokens at offsets ``t+2 … t+(1+mtp_depth)``, auxiliary CE weighted by
   ``mtp_loss_weight``.

Attention and positions
-----------------------

* **GQA:** 16 query heads, 2 KV heads, head dim 128.
* **RoPE layers:** rotary on Q/K; optional **sliding window** causal mask
  (``sliding_window``).
* **NoPE layers:** every ``nope_every_n_layers``-th layer (0-based index
  ``layer % N == N-1``) skips RoPE and uses full causal attention (no window)
  for global mixing and stabler Key quantization on Magnitude.
* Implementation uses ``scaled_dot_product_attention``.

Norm / MLP
----------

* **RMSNorm** in FP32 accumulate, restored to input dtype (BF16/FP32 train).
* **SwiGLU** MLP: ``down(silu(gate(x)) * up(x))``, bias-free linears (Qwen-style).

Checkpoint / Magnitude notes
----------------------------

* Export is **BF16 safetensors**; tied ``lm_head.weight`` omitted when
  ``tie_word_embeddings`` (retied on load).
* Tensor layout and naming stay Qwen-adjacent so consumers can convert to GGUF.
* Hub ``auto_map`` points at ``configuration_seraphin`` / ``modeling_seraphin``
  shipped beside the weights.

See also
--------

* Full spec: `../../architecture.md <../../architecture.md>`_
* Pretrain entry: `../train/pretrain.py <../train/pretrain.py>`_
