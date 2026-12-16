# Seraphin

Qwen-style **looped dense** base LM: local **BF16 pretrain**, public **Apache-2.0** release (safetensors + modeling + HF BPE). Magnitude users convert to GGUF themselves.

**Scope:** pretrain + publish the [architecture](architecture.md) / post-train **spec**. No mid-train / SFT / RLVR in this repo’s jobs.

Journal: [JOURNAL.md](JOURNAL.md)

## Layout

| Path | Role |
| --- | --- |
| `seraphin/model/` | `SeraphinConfig` + `SeraphinForCausalLM` (GQA, RoPE/NoPE, loop `K`, MTP) |
| `seraphin/data/` | Streaming 60/30/10 mix + sequence packing |
| `seraphin/tokenizer/` | Byte-level BPE train + chat template |
| `seraphin/train/pretrain.py` | Accelerate BF16 pretrain → safetensors checkpoints |
| `configs/*.kdl` | Model + train configs |

## Setup

```bash
cd /Users/thempaleseed/Documents/Seraphin
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Hugging Face Hub access is required for streaming FineWeb-Edu / Cosmopedia / FineMath. For gated datasets later (post-train), run `huggingface-cli login`.

## 1. Train tokenizer (128K HF BPE)

```bash
seraphin-train-tokenizer --vocab-size 128000 --output-dir artifacts/tokenizer --max-chars 2000000000
```

Still **Hugging Face `tokenizers` byte-level BPE** (open source). **128K** is the capable default for English/code/JSON; use ~2GB+ of training text (`--max-chars`) so merges are well estimated. Specials (`<think>`, `<tool_call>`, …) are registered for the released spec.

## 2. Offline smoke (no Hub)

```bash
# one-time tiny tokenizer is created by the first offline path, or:
seraphin-pretrain --config configs/pretrain_smoke.kdl
```

`data { synthetic true }` skips Hub datasets. On CPU/MPS, `mixed_precision auto` falls back to FP32 train and still writes **BF16 safetensors** checkpoints.

## 3. Local Hub pretrain (debug model)

```bash
seraphin-train-tokenizer --vocab-size 128000 --output-dir artifacts/tokenizer --max-chars 2000000000
seraphin-pretrain --config configs/pretrain_local.kdl
```

Checkpoints land in `artifacts/checkpoints/checkpoint-*` as **BF16 safetensors** plus modeling + tokenizer files.

## 4. ~3B pretrain

```bash
seraphin-pretrain --config configs/pretrain_3b.kdl
```

Needs a large GPU (gradient checkpointing on; raise `grad_accum` / lower `seq_len` if OOM). Optional token budget in the KDL file:

```kdl
train {
  max_tokens 50000000000
}
```

## Defaults (frozen for local)

| Knob | Value |
| --- | --- |
| Vocab | **128000** (HF `tokenizers` BPE) |
| Target model | ~3B Qwen-style (`configs/model_3b.kdl`), `loop_k=2` |
| Local smoke | `configs/model_debug.kdl` |
| Mix | FineWeb-Edu 60% / Cosmopedia-v2 30% / FineMath-3plus 10% |
| `python-edu` | **Off** (SWH fetch not wired) |
| Dtype / export | BF16 safetensors |

## Post-train

See **Post-train recipe** in [architecture.md](architecture.md) (TRL / Axolotl, keep tokenizer + array tool format).
