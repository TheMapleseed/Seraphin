"""Train Hugging Face byte-level BPE for Seraphin and register agent specials.

Nav: ``README.rst`` · ``architecture.md`` · ``JOURNAL.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

SPECIALS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def _iter_texts(max_chars: int):
    """Stream a char budget from FineWeb-Edu + Cosmopedia for tokenizer training."""
    used = 0
    fw = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    for row in fw:
        text = row.get("text") or ""
        if not text:
            continue
        yield text
        used += len(text)
        if used >= max_chars // 2:
            break

    cosmo = load_dataset(
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        split="train",
        streaming=True,
    )
    for row in cosmo:
        text = row.get("text") or ""
        if not text:
            continue
        yield text
        used += len(text)
        if used >= max_chars:
            break


def train_tokenizer(vocab_size: int, output_dir: str, max_chars: int) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(_iter_texts(max_chars), trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offset=False)

    raw_path = out / "tokenizer.json"
    tokenizer.save(str(raw_path))

    chat_template = (Path(__file__).with_name("chat_template.jinja")).read_text(encoding="utf-8")
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=[
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_result>",
            "</tool_result>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
        ],
        chat_template=chat_template,
    )
    hf_tok.save_pretrained(out)

    meta = {
        "vocab_size": vocab_size,
        "specials": SPECIALS,
        "max_train_chars": max_chars,
        "note": "Byte-level BPE; specials reserved for post-train agent format",
    }
    (out / "seraphin_tokenizer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote tokenizer to {out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train Seraphin HF BPE tokenizer")
    p.add_argument(
        "--vocab-size",
        type=int,
        default=128000,
        help="HF tokenizers byte-level BPE size (open-source tokenizers; default 128K)",
    )
    p.add_argument("--output-dir", type=str, default="artifacts/tokenizer")
    p.add_argument(
        "--max-chars",
        type=int,
        default=2_000_000_000,
        help="Approx character budget for iterator (~2GB text default)",
    )
    args = p.parse_args(argv)
    train_tokenizer(args.vocab_size, args.output_dir, args.max_chars)


if __name__ == "__main__":
    main()
