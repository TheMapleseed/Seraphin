# Seraphin Training Journal

**Nav:** [README.rst](README.rst) · [architecture.md](architecture.md) · [LICENSE](LICENSE) · [model](seraphin/model/README.rst) · [data](seraphin/data/README.rst) · [tokenizer](seraphin/tokenizer/README.rst)

Running log of dataset validation, decisions, checkpoints, and eval gates. Architecture lives in [architecture.md](architecture.md). Setup and repo map: [README.rst](README.rst).

---

## 2026-03-16 — Scope freeze: pretrain + spec only

**Decision:** Seraphin runs **pretrain only**, then publishes weights + modeling + tokenizer + architecture/post-train **spec**. We do **not** generate Stage B synthetic tool trajectories, and we do **not** run SFT or RLVR.

- Canonical think/tool formats and Magnitude inference contracts remain in the spec for downstream post-trainers.
- Former “Stage B synthetic” is **out of our pipeline** (optional recipe only).
- Post-train tooling guidance (TRL / Axolotl / OpenRLHF / `datasets` / keep HF BPE) lives under **Post-train recipe** in [architecture.md](architecture.md).

---

## 2026-03-16 — Dataset source validation

Validated Hub cards for pretrain sources. SFT/tool datasets logged for the **spec recipe only** (not Seraphin jobs).

### Pretrain (Seraphin runs)

| Repo | Config | License (card) | Status | Notes |
| --- | --- | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` (also `sample-100BT`, `sample-350BT`) | ODC-By 1.0 (+ Common Crawl ToU) | OK | Streamable Parquet; `text` field ready |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | ODC-By (repo card) | OK | `text` ready; ~39M rows |
| `HuggingFaceTB/smollm-corpus` | `python-edu` | ODC-By card; **file bodies via Software Heritage / Stack-v2 terms** | Caution | **Metadata only** on Hub. SWH S3 fetch required — optional |
| `HuggingFaceTB/finemath` | `finemath-3plus` | ODC-By 1.0 | OK | `text` ready; ~21.4M docs |

### Post-train recipe (spec reference only — not our jobs)

| Repo | Notes |
| --- | --- |
| Synthetic tool/think mid-train | **Not run by Seraphin** |
| `HuggingFaceTB/smoltalk` | Mixed licenses; ~1M |
| `Salesforce/xlam-function-calling-60k` | Gated; CC-BY-4.0; 60K |
| `Team-ACE/ToolACE` | Apache-2.0; ~11.3K |
| `nvidia/When2Call` | 15K SFT + 9K pref; CC-BY-4.0 |
| `interstellarninja/hermes_reasoning_tool_use` | Apache-2.0; 51,004 |

### License fit (pretrain → Apache-2.0 weights)

| Concern | Action |
| --- | --- |
| ODC-By pretrain corpora | Attribution in model card |
| `python-edu` / Stack | Confirm SWH terms if included |

---

## 2026-03-16 — Code scaffold + local defaults

Frozen for implementation:

| Knob | Choice |
| --- | --- |
| Vocab | **128000** (HF `tokenizers` BPE; capable English/code/JSON default) |
| `python-edu` | **Skipped** (Cosmopedia covers the 30% slot) |
| Target | `configs/model_3b.kdl` — hidden 2048, 36 layers, GQA 16/2, `loop_k=2`, MTP 3 |
| Local smoke | `configs/model_debug.kdl` + `configs/pretrain_local.kdl` |
| Token budget | Still chosen per run (`max_steps` or `max_tokens` in KDL) |

## Open before first full train

- [ ] Choose production token budget (smoke 10–30B vs ≥50B)
- [x] Skip `python-edu` for local
- [x] Vocab **128000** HF BPE; ~3B Qwen-style width/depth
- [x] Scaffold repo: modeling, tokenizer train, pretrain loaders
- [x] ~~Stage B synthetic plan~~ — cancelled (spec-only)

---

## 2026-03-16 — Review fixes (pretrain integrity)

- Checkpoint: detached BF16 + omit tied `lm_head.weight` + `clone()`; never mutate live model.
- Data: Seraphin owns `doc_i % world_size` sharding; do not `prepare(loader)`; `dispatch_batches=False`.
- LR: `scheduler.step()` only when `accelerator.sync_gradients`.
- Packaging: `configuration_seraphin.py` + `modeling_seraphin.py` only.
- Vocab default **128000** (still HF `tokenizers` byte-level BPE).

## Checkpoint log

| Checkpoint | Context | Stage | Notes |
| --- | --- | --- | --- |
| `artifacts/checkpoints_smoke/checkpoint-5` | 128 | smoke | Re-run after sharding/tied-save fixes |
