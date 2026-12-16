# Seraphin Training Journal

Running log of dataset validation, decisions, checkpoints, and eval gates. Architecture lives in [architecture.md](architecture.md); this file tracks what we actually verified and ran.

---

## 2026-03-16 — Dataset source validation

Validated Hub cards / READMEs for every Stage A–C dataset named in the architecture. Mid-train synthetic trajectories are **ours to generate** (not a Hub source).

### Stage A — Pretrain

| Repo | Config | License (card) | Status | Notes |
| --- | --- | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` (also `sample-100BT`, `sample-350BT`) | ODC-By 1.0 (+ Common Crawl ToU) | OK | Streamable Parquet; `text` field ready |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | ODC-By (repo card) | OK | `text` ready; ~39M rows |
| `HuggingFaceTB/smollm-corpus` | `python-edu` | ODC-By card; **file bodies via Software Heritage / Stack-v2 terms** | Caution | **Metadata only** on Hub (`blob_id`, …). Must download contents from SWH S3 (`softwareheritage` bucket) before use — not drop-in `text` |
| `HuggingFaceTB/finemath` | `finemath-3plus` | ODC-By 1.0 | OK | `text` ready; ~21.4M docs / ~34B tokens. `finemath-4plus` is smaller/higher quality alternative |

### Stage B — Mid-train

| Source | Status | Notes |
| --- | --- | --- |
| Synthetic tool + think trajectories | Not on Hub | Generate into canonical template (JSON-array parallel tools). No third-party repo to validate yet |
| OpenAPI / JSON Schema packs | TBD | Prefer permissively licensed API docs / specs; list concrete URLs when chosen |

### Stage C — SFT

| Repo | Size (actual) | License (card) | Status | Notes |
| --- | --- | --- | --- | --- |
| `HuggingFaceTB/smoltalk` | ~1M (`all`) | **Mixed**: new Smol-* subsets Apache-2.0; embedded public sets keep original licenses | OK with caveat | Load `all` or named subsets; document composition for Apache-2.0 model release |
| `Salesforce/xlam-function-calling-60k` | 60K | CC-BY-4.0 | OK, **gated** | Requires HF login + accept terms. Fields: `query`, `tools`, `answers` (parallel-friendly) |
| `Team-ACE/ToolACE` | ~11.3K | Apache-2.0 | OK | Complex multi-turn tool dialogs |
| `nvidia/When2Call` | **15K SFT** + **9K pref** (+ test MCQ) | CC-BY-4.0 | OK; size corrected | Use config `train_sft` for SFT; `train_pref` for Stage D preference/RLVR. Architecture previously said “28K” — that was wrong |
| `interstellarninja/hermes_reasoning_tool_use` | 51,004 | Apache-2.0 | OK | ShareGPT + `<think>` / `<tool_call>`; map into our array tool format |

### Vision (Phase 2 only — not validating for v1 train)

Deferred: `allenai/pixmo-docs`, `allenai/pixmo-cap`, `agentsea/wave-ui`.

### License fit for public Apache-2.0 Seraphin weights

| Concern | Action |
| --- | --- |
| ODC-By pretrain (FineWeb-Edu, FineMath, Cosmopedia) | Attribution in model card; usually OK for training weights — keep notices |
| CC-BY-4.0 (xLAM, When2Call) | Attribution; commercial-ready per cards |
| SmolTalk mixture | Prefer Apache Smol-* subsets + clearly licensed slices; avoid silently folding restrictive sub-components |
| `python-edu` / Stack | Confirm Stack-v2 / SWH terms before including code bodies in the mix |
| xLAM gated | CI/train machines need `huggingface-cli login` |

### Architecture corrections from this pass

1. When2Call: **15K SFT / 9K pref**, not 28K aggregate as a single SFT dump.
2. `python-edu`: not stream-ready text — needs SWH download step.
3. xLAM: gated Hub dataset.
4. SmolTalk: not uniformly Apache-2.0.

---

## Open before first train code

- [ ] Choose concrete Stage A token budget (smoke 10–30B vs ≥50B)
- [ ] Decide: include `python-edu` (with SWH fetch) or substitute another Apache/ODC code corpus with inline `text`
- [ ] Freeze vocab size (32K vs 48K) and exact Qwen-style width/depth for ~3–4B
- [ ] Scaffold repo: modeling (Qwen-style + loop K + MTP), tokenizer train script, data loaders
- [ ] Generate Stage B synthetic trajectory plan

---

## Checkpoint log

| Checkpoint | Context | Stage | Notes |
| --- | --- | --- | --- |
| — | — | — | None yet |
