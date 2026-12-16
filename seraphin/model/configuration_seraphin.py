"""SeraphinConfig — Qwen-style dense + loop K + MTP (+ hybrid RoPE/NoPE).

Nav: ``README.rst`` · ``architecture.md`` · ``JOURNAL.md``.
"""

from __future__ import annotations

from transformers import PretrainedConfig


class SeraphinConfig(PretrainedConfig):
    model_type = "seraphin"

    def __init__(
        self,
        vocab_size: int = 128000,
        hidden_size: int = 2048,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        hidden_act: str = "silu",
        max_position_embeddings: int = 4096,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        rope_theta: float = 1_000_000.0,
        rope_scaling=None,
        attention_dropout: float = 0.0,
        loop_k: int = 2,
        sliding_window: int = 4096,
        nope_every_n_layers: int = 4,
        mtp_depth: int = 3,
        mtp_loss_weight: float = 0.1,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_dropout = attention_dropout
        self.loop_k = loop_k
        self.sliding_window = sliding_window
        self.nope_every_n_layers = nope_every_n_layers
        self.mtp_depth = mtp_depth
        self.mtp_loss_weight = mtp_loss_weight
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def is_nope_layer(self, layer_idx: int) -> bool:
        n = max(1, int(self.nope_every_n_layers))
        return (layer_idx % n) == (n - 1)
