"""Seraphin causal LM: Qwen-style GQA, hybrid RoPE/NoPE, weight-tied loop K, MTP.

Nav: ``README.rst`` · ``architecture.md`` · ``JOURNAL.md``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast

from seraphin.model.configuration_seraphin import SeraphinConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos/sin: [B, 1, T, Dh] or [1, 1, T, Dh]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class SeraphinRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class SeraphinRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 4096, base: float = 1_000_000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x unused except device/dtype; position_ids: [B, T]
        inv_freq = self.inv_freq.to(device=x.device, dtype=torch.float32)
        position_ids = position_ids.to(dtype=torch.float32)
        freqs = torch.einsum("bi,j->bij", position_ids, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=x.dtype).unsqueeze(1)
        sin = emb.sin().to(dtype=x.dtype).unsqueeze(1)
        return cos, sin


class SeraphinMLP(nn.Module):
    def __init__(self, config: SeraphinConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SeraphinAttention(nn.Module):
    def __init__(self, config: SeraphinConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.use_nope = config.is_nope_layer(layer_idx)
        self.sliding_window = None if self.use_nope else config.sliding_window

        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.attention_dropout = config.attention_dropout

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return x
        b, h, t, d = x.shape
        x = x[:, :, None, :, :].expand(b, h, self.num_kv_groups, t, d)
        return x.reshape(b, h * self.num_kv_groups, t, d)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if not self.use_nope:
            assert cos is not None and sin is not None
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        # Prefer SDPA; build causal (+ optional window) bias when needed.
        attn_bias = attention_mask
        if self.sliding_window is not None and q_len > 1:
            # Additive mask [B, 1, T, T] or broadcastable: 0 keep, -inf mask
            device = q.device
            idx = torch.arange(q_len, device=device)
            # rel[q, k] = k - q; keep causal past within window
            rel = idx[None, :] - idx[:, None]
            forbidden = (rel > 0) | (rel < -(self.sliding_window - 1))
            win_mask = torch.zeros(q_len, q_len, device=device, dtype=q.dtype)
            win_mask = win_mask.masked_fill(forbidden, torch.finfo(q.dtype).min)
            win_mask = win_mask[None, None, :, :]
            attn_bias = win_mask if attn_bias is None else attn_bias + win_mask

        dropout_p = self.attention_dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=dropout_p,
            is_causal=attn_bias is None,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(out)


class SeraphinDecoderLayer(nn.Module):
    def __init__(self, config: SeraphinConfig, layer_idx: int):
        super().__init__()
        self.self_attn = SeraphinAttention(config, layer_idx)
        self.mlp = SeraphinMLP(config)
        self.input_layernorm = SeraphinRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = SeraphinRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask, position_ids, cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class SeraphinPreTrainedModel(PreTrainedModel):
    config_class = SeraphinConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["SeraphinDecoderLayer"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class SeraphinModel(SeraphinPreTrainedModel):
    def __init__(self, config: SeraphinConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [SeraphinDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = SeraphinRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = SeraphinRotaryEmbedding(
            config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self.gradient_checkpointing = False
        self.loop_k = config.loop_k
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds")
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)

        bsz, seq_len, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0).expand(bsz, -1)

        cos, sin = self.rotary_emb(inputs_embeds, position_ids)

        # HF-style additive mask for SDPA when padding present
        sdpa_mask = None
        if attention_mask is not None and not torch.all(attention_mask == 1):
            # attention_mask: 1 = keep, 0 = pad → [B, 1, 1, T] broadcast in SDPA with is_causal
            # For causal+pad, build [B, 1, T, T]
            pad = attention_mask[:, None, None, :].to(dtype=inputs_embeds.dtype)
            sdpa_mask = (1.0 - pad) * torch.finfo(inputs_embeds.dtype).min
            causal = torch.ones(seq_len, seq_len, device=inputs_embeds.device, dtype=torch.bool).tril()
            causal_bias = torch.zeros(seq_len, seq_len, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            causal_bias = causal_bias.masked_fill(~causal, torch.finfo(inputs_embeds.dtype).min)
            sdpa_mask = sdpa_mask + causal_bias[None, None, :, :]

        hidden_states = inputs_embeds
        for layer in self.layers:
            for _ in range(max(1, self.loop_k)):
                if self.gradient_checkpointing and self.training:
                    hidden_states = self._gradient_checkpointing_func(
                        layer.__call__,
                        hidden_states,
                        sdpa_mask,
                        position_ids,
                        cos,
                        sin,
                    )
                else:
                    hidden_states = layer(hidden_states, sdpa_mask, position_ids, cos, sin)

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class SeraphinForCausalLM(SeraphinPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: SeraphinConfig):
        super().__init__(config)
        self.model = SeraphinModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_depth = config.mtp_depth
        self.mtp_loss_weight = config.mtp_loss_weight
        # MTP: project hidden → vocab for tokens at offset 2..depth+1 (offset 1 is main LM)
        self.mtp_heads = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.mtp_depth)]
        )
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        hidden = outputs.last_hidden_state
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            # Standard next-token CE (shift)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # Multi-token prediction auxiliaries
            if self.mtp_depth > 0 and self.mtp_loss_weight > 0:
                mtp_losses = []
                for i, head in enumerate(self.mtp_heads):
                    offset = i + 2  # predict t+2, t+3, ...
                    if labels.size(1) <= offset:
                        continue
                    mtp_logits = head(hidden[:, :-offset, :])
                    mtp_labels = labels[:, offset:]
                    mtp_losses.append(
                        F.cross_entropy(
                            mtp_logits.reshape(-1, mtp_logits.size(-1)),
                            mtp_labels.reshape(-1),
                            ignore_index=-100,
                        )
                    )
                if mtp_losses:
                    loss = loss + self.mtp_loss_weight * torch.stack(mtp_losses).mean()

        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None)
