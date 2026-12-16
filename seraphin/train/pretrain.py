"""Local BF16 pretrain loop for Seraphin (Accelerate + safetensors checkpoints).

Nav: ``README.rst`` · ``architecture.md`` · ``JOURNAL.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from seraphin.data.mix import iter_pretrain_texts, iter_synthetic_texts
from seraphin.data.packing import PackedTextDataset
from seraphin.kdl_config import deep_get, load_kdl
from seraphin.model.configuration_seraphin import SeraphinConfig
from seraphin.model.modeling_seraphin import SeraphinForCausalLM

# Capable English/code/JSON default; still Hugging Face `tokenizers` byte-level BPE.
DEFAULT_VOCAB_SIZE = 128000


def _config_from_kdl(model_cfg: dict) -> SeraphinConfig:
    return SeraphinConfig(
        vocab_size=int(model_cfg.get("vocab_size", DEFAULT_VOCAB_SIZE)),
        hidden_size=int(model_cfg.get("hidden_size", 2048)),
        intermediate_size=int(model_cfg.get("intermediate_size", 11008)),
        num_hidden_layers=int(model_cfg.get("num_hidden_layers", 36)),
        num_attention_heads=int(model_cfg.get("num_attention_heads", 16)),
        num_key_value_heads=int(model_cfg.get("num_key_value_heads", 2)),
        max_position_embeddings=int(model_cfg.get("max_position_embeddings", 4096)),
        rope_theta=float(model_cfg.get("rope_theta", 1_000_000.0)),
        loop_k=int(model_cfg.get("loop_k", 2)),
        sliding_window=int(model_cfg.get("sliding_window", 4096)),
        nope_every_n_layers=int(model_cfg.get("nope_every_n_layers", 4)),
        mtp_depth=int(model_cfg.get("mtp_depth", 3)),
        mtp_loss_weight=float(model_cfg.get("mtp_loss_weight", 0.1)),
        tie_word_embeddings=bool(model_cfg.get("tie_word_embeddings", True)),
        pad_token_id=int(model_cfg.get("pad_token_id", 0)),
        bos_token_id=int(model_cfg.get("bos_token_id", 1)),
        eos_token_id=int(model_cfg.get("eos_token_id", 2)),
    )


def _bf16_state_dict_for_save(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detached CPU BF16 tensors for safetensors — never mutates ``module``.

    When ``tie_word_embeddings`` is set, omit ``lm_head.weight`` (HF reties from
    ``embed_tokens`` on load). All exported tensors are ``clone()``d so shared
    storages cannot trip ``save_file``.
    """
    tied = bool(getattr(getattr(module, "config", None), "tie_word_embeddings", False))
    out: dict[str, torch.Tensor] = {}
    for key, tensor in module.state_dict().items():
        if tied and key == "lm_head.weight":
            continue
        cpu = tensor.detach().to("cpu").clone()
        if torch.is_floating_point(cpu):
            cpu = cpu.to(dtype=torch.bfloat16)
        out[key] = cpu.contiguous()
    return out


def _save_checkpoint(
    accelerator: Accelerator,
    model: SeraphinForCausalLM,
    tokenizer_dir: str,
    output_dir: Path,
    step: int,
) -> None:
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    ckpt = output_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    # Drop stale package __init__ from older exporters (breaks Hub auto_map layout)
    stale_init = ckpt / "__init__.py"
    if stale_init.exists():
        stale_init.unlink()
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.config.auto_map = {
        "AutoConfig": "configuration_seraphin.SeraphinConfig",
        "AutoModelForCausalLM": "modeling_seraphin.SeraphinForCausalLM",
    }

    bf16_state = _bf16_state_dict_for_save(unwrapped)
    save_file(bf16_state, str(ckpt / "model.safetensors"))
    unwrapped.config.save_pretrained(ckpt)

    model_src = Path(__file__).resolve().parents[1] / "model"
    for name in ("configuration_seraphin.py", "modeling_seraphin.py"):
        p = model_src / name
        if p.exists():
            (ckpt / name).write_bytes(p.read_bytes())

    src = Path(tokenizer_dir)
    if src.is_dir():
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ):
            p = src / name
            if p.exists():
                (ckpt / name).write_bytes(p.read_bytes())
    meta = {
        "step": step,
        "dtype": "bf16",
        "format": "safetensors",
        "tie_word_embeddings": bool(unwrapped.config.tie_word_embeddings),
        "omitted_tied_lm_head": bool(unwrapped.config.tie_word_embeddings),
    }
    (ckpt / "train_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    accelerator.print(f"Saved {ckpt}")


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Seraphin local pretrain")
    parser.add_argument("--config", type=str, default="configs/pretrain_local.kdl")
    args = parser.parse_args(argv)

    cfg = load_kdl(args.config)
    model_path = deep_get(cfg, "model", "path", default="configs/model_debug.kdl")
    model_cfg = load_kdl(model_path)

    tokenizer_dir = deep_get(cfg, "tokenizer", "path", default="artifacts/tokenizer")
    output_dir = Path(deep_get(cfg, "train", "output_dir", default="artifacts/checkpoints"))
    seq_len = int(deep_get(cfg, "train", "seq_len", default=1024))
    micro_batch = int(deep_get(cfg, "train", "micro_batch_size", default=1))
    grad_accum = int(deep_get(cfg, "train", "grad_accum", default=8))
    max_steps = int(deep_get(cfg, "train", "max_steps", default=1000))
    lr = float(deep_get(cfg, "train", "learning_rate", default=3e-4))
    warmup = int(deep_get(cfg, "train", "warmup_steps", default=100))
    log_every = int(deep_get(cfg, "train", "log_every", default=10))
    save_every = int(deep_get(cfg, "train", "save_every", default=500))
    seed = int(deep_get(cfg, "train", "seed", default=42))
    fineweb = deep_get(cfg, "data", "fineweb_config", default="sample-10BT")
    use_synthetic = bool(deep_get(cfg, "data", "synthetic", default=False))
    max_train_tokens = deep_get(cfg, "train", "max_tokens", default=None)

    mixed = deep_get(cfg, "train", "mixed_precision", default="auto")
    if mixed == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            mixed = "bf16"
        else:
            mixed = "no"

    # We own IterableDataset sharding (doc_i % world_size). Do not prepare the
    # dataloader — Accelerate would dispatch from rank0 or shard again.
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision=mixed,
        dataloader_config=DataLoaderConfiguration(dispatch_batches=False),
    )
    set_seed(seed)
    accelerator.print(f"mixed_precision={mixed}")
    accelerator.print(
        f"data_shard owner=seraphin rank={accelerator.process_index}/{accelerator.num_processes}"
    )

    if max_train_tokens is not None:
        tokens_per_step = seq_len * micro_batch * grad_accum * accelerator.num_processes
        max_steps = max(1, math.ceil(int(max_train_tokens) / tokens_per_step))
        accelerator.print(f"max_tokens={max_train_tokens} → max_steps={max_steps}")

    seraphin_config = _config_from_kdl(model_cfg.get("model", model_cfg))
    seraphin_config.max_position_embeddings = max(
        seraphin_config.max_position_embeddings, seq_len
    )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    seraphin_config.vocab_size = len(tokenizer)
    seraphin_config.pad_token_id = tokenizer.pad_token_id
    seraphin_config.bos_token_id = tokenizer.bos_token_id
    seraphin_config.eos_token_id = tokenizer.eos_token_id

    model = SeraphinForCausalLM(seraphin_config)
    if deep_get(cfg, "train", "gradient_checkpointing", default=True):
        model.gradient_checkpointing_enable()

    rank = accelerator.process_index
    world_size = accelerator.num_processes

    def text_factory():
        if use_synthetic:
            return iter_synthetic_texts(rank=rank, world_size=world_size)
        return iter_pretrain_texts(
            fineweb_config=fineweb,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )

    dataset = PackedTextDataset(text_factory, tokenizer, seq_len)
    loader = DataLoader(dataset, batch_size=micro_batch, num_workers=0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=float(deep_get(cfg, "train", "weight_decay", default=0.1)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup, num_training_steps=max_steps
    )

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        n_params = sum(p.numel() for p in accelerator.unwrap_model(model).parameters())
        accelerator.print(f"Parameters: {n_params:,}")
        accelerator.print(f"Config: {args.config} model={model_path} seq_len={seq_len}")

    model.train()
    step = 0
    t0 = time.time()
    data_iter = iter(loader)
    live_param0 = next(accelerator.unwrap_model(model).parameters())

    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        batch = _to_device(batch, accelerator.device)

        with accelerator.accumulate(model):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if accelerator.sync_gradients:
                scheduler.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            step += 1
            if step % log_every == 0 or step == 1:
                elapsed = time.time() - t0
                accelerator.print(
                    f"step={step}/{max_steps} loss={loss.item():.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} elapsed_s={elapsed:.1f}"
                )
            if step % save_every == 0 or step == max_steps:
                _save_checkpoint(accelerator, model, tokenizer_dir, output_dir, step)
                after = next(accelerator.unwrap_model(model).parameters())
                if after is not live_param0:
                    raise RuntimeError(
                        "checkpoint export mutated live training parameters; aborting"
                    )

    accelerator.print("Pretrain finished.")


if __name__ == "__main__":
    main()
