# Seraphin Architecture

**Nav:** [README.rst](README.rst) · [JOURNAL.md](JOURNAL.md) · [LICENSE](LICENSE) · [model](seraphin/model/README.rst) · [data](seraphin/data/README.rst) · [tokenizer](seraphin/tokenizer/README.rst)

**Scope (frozen):** Seraphin **pretrains** a Qwen-style base and **publishes the public spec** (this document + modeling/tokenizer artifacts). We do **not** run mid-train, SFT, or RLVR. Tool calling, think format, and Magnitude inference contracts are specified so others can post-train from the base.

Training decisions, dataset validation, and checkpoint notes: [JOURNAL.md](JOURNAL.md). Setup and repo map: [README.rst](README.rst).

## Goals

- One **pretrained** BF16 checkpoint (English + code + math mix) with a Qwen-style looped dense layout aimed at Magnitude.
- Public **Apache-2.0** release: weights, modeling code, HF BPE tokenizer, and this architecture/post-train spec.
- Architecture ready for later agent post-train: special tokens reserved, parallel tool format defined, think-KV eviction contract documented — **without Seraphin executing those stages**.

## Non-goals (v1)

- Mid-train on synthetic tool trajectories, SFT, or RLVR (out of scope; documented only as a **post-train recipe**).
- Shipping an instruction/tool-tuned “chat” model as the primary artifact — the Hub release is a **base** (+ spec).
- Multilingual or encyclopedic world knowledge.
- Ultra-sparse MoE, MLA, or Seismic early-router coupling in the first checkpoint.
- Native vision / UI grounding in the v1 weights (Phase 2).
- Frontier-scale pretrain token budgets; v1 targets SmolLM-class English/code capability.

## Hardware target

| Surface | Constraint |
| --- | --- |
| Serve | Magnitude local inference; core attention + MLP weights resident in VRAM |
| Train | Standard dense Transformer training (PyTorch); loop depth `K` is a train/serve hyperparameter |
| Context | Start packed at 4096; grow across checkpoints; durable prefixes kept short after think eviction |
| KV quant | 8-bit K / 4-bit V on Magnitude decode |

---

## Open-source tooling (frozen)

Use the common Hugging Face / PyTorch stack. **Seraphin publishes safetensors only**; Magnitude users (or Magnitude’s own ingest) convert to GGUF themselves — we do not ship GGUF quants.

| Layer | Choice | Notes |
| --- | --- | --- |
| Training | PyTorch | Dense Transformer + loop `K`; portable outside Magnitude |
| Datasets | `datasets` (HF) | Stream Parquet from the **pretrain** mix only |
| Weights | **safetensors (BF16)** | Only checkpoint tensor format for train/export/publish; no pickle `.bin`, no GGUF in our release |
| Config | HF-style `config.json` | Architecture hyperparams (`hidden_size`, GQA heads, `rope`, loop `K`, MTP) |
| Tokenizer | **Hugging Face `tokenizers` BPE** | Byte-level BPE via open-source `tokenizers`; default **128000** vocab for capable English/code/JSON; export `tokenizer.json` + configs |
| Chat template | Jinja `chat_template` in tokenizer config | Shipped for post-trainers; not used in our pretrain loop |
| Hub publish | Public Hugging Face model repo | BF16 safetensors, tokenizer, `config.json`, **modeling code**, Apache-2.0 license, README — full public release |
| License | **Apache-2.0** | Model weights, code, and tokenizer artifacts |
| Family layout | **Qwen-style** | Tensor names, GQA, RoPE metadata aligned to Qwen dense family for Magnitude convert |
| Train dtype | BF16 mixed precision | Match publish dtype; do not ship FP32 weights as the public artifact |
| Downstream serve | Consumer converts to GGUF | Magnitude / llama.cpp-class tools convert from our BF16 safetensors; out of Seraphin’s release scope |

**Why BF16, not FP32 publish:** An FP32 Hub dump would be immediately downcast when someone builds a float GGUF or Magnitude quant — an avoidable precision reduction on weights that were trained and used in BF16 anyway. Publish the dtype that matches training. GGUF is a **container**, not “just FP16”: it can store F32, F16, BF16, and integer quants (Q8, Q5, Q4, …). Magnitude users will usually pick a **quantized** GGUF; the lossy step that matters is that quant, not an FP32→F16 ritual we force by over-publishing.

### Tokenizer detail

Yes: **HF BPE via [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers)** — not SentencePiece, not tiktoken-as-source-of-truth.

- Algorithm: **byte-level BPE** via Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers) (still open-source BPE — not SentencePiece/tiktoken-as-source). Default vocab **128000** (128K) for a reasonably capable English/code/tooling base.
- Artifacts Magnitude-adjacent tooling expects: `tokenizer.json` (full merges + vocab + specials).
- Specials registered as non-splittable AddedTokens: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_result>`, `</tool_result>`, plus role markers.
- Train on the English/code/JSON slice described under Tokenizer in the model card.

### Publish path (safetensors only)

```mermaid
flowchart LR
  Train[PyTorch train] --> ST[safetensors + config.json]
  Tok[tokenizers BPE] --> TJ[tokenizer.json]
  ST --> Hub[HF model repo]
  TJ --> Hub
  Hub --> User[User or Magnitude]
  User --> GGUF[Their GGUF convert / quant]
```

1. Train in BF16 mixed precision; save **BF16 safetensors** + HF tokenizer/config.
2. Publish that HF repo — **no GGUF upload from Seraphin**; **no FP32 public weight dump** (avoids a pointless downcast before their convert/quant).
3. Downstream: users or Magnitude convert to GGUF (F16/BF16 float baselines or Q4/Q5/Q8/… quants) from our BF16 safetensors.

**Implication:** v1 uses a **Qwen-style** dense layout (GQA, RoPE fields, tensor naming) so Magnitude’s Qwen family convert/kernels apply. Loop `K` and MTP live in `config.json` + published modeling code; document convert notes in the README. Do not maintain official GGUF builds.

**Public Hub contents (required):** `model-*.safetensors` (BF16), `config.json`, `tokenizer.json` (+ tokenizer configs), `chat_template`, Apache-2.0 `LICENSE`, README with architecture/convert notes, and the **PyTorch modeling module** (Qwen-style class with loop `K` + MTP) so the repo loads without private code.

---

## Frozen model card (v1)

| Component | Spec |
| --- | --- |
| Family | **Qwen-style** dense (Magnitude-compatible layout) |
| Backbone | Dense Transformer, ~3B parameters (`configs/model_3b.kdl`), weight-tied looped blocks |
| Loop depth | **`K = 2`** (each unique layer applied twice; FLOPs↑, params unchanged) |
| Vocab | **128000** HF `tokenizers` byte-level BPE |
| Attention | Grouped-Query Attention (GQA); prefer ~2–8 KV heads |
| Positions | Interleaved sliding-window RoPE (local) + periodic global NoPE layers |
| Context | Starts at **4096**; grows across later checkpoints (8192+) via continued training — see Context growth |
| LM head | Standard next-token prediction, weight-tied to embeddings when practical |
| MTP head | Co-trained multi-token prediction (draft 3–5 tokens) during pretrain |
| MoE | None in v1 |
| Vision | None in v1 |
| License | Apache-2.0 |
| Release | Public HF repo (weights + modeling code + tokenizer) |

### Why this freeze

- Looped dense maximizes effective depth per VRAM byte without expert streaming during long think traces.
- GQA is simpler to train and serve than MLA while still compressing KV for Magnitude’s 8-bit K / 4-bit V path.
- Hybrid RoPE + NoPE keeps local order sharp, bounds KV growth on windowed layers, and reduces rotary channel outliers that hurt Key quantization.
- MTP amortizes forward passes over repetitive tool/JSON/think scaffolds without a separate draft model.
- Qwen-style layout maximizes chance that Magnitude users can convert BF16 safetensors without a custom family.

### Context growth

Training is **checkpointed**; context is not frozen at one length forever.

| Phase | `max_seq_len` | Notes |
| --- | --- | --- |
| Early Stage A / first public base | **4096** | Packed pretrain; `max_position_embeddings` matches |
| Later checkpoints | **8192+** | Continue train on longer packs; bump RoPE/`max_position_embeddings` in `config.json` for that release |

Each published checkpoint documents its context length. Inference durable prefixes stay short via think eviction regardless of max length.

### Tokenizer

- **Library:** Hugging Face `tokenizers` — **byte-level BPE**, vocab **128000** default (see Open-source tooling).
- Train mix (illustrative): ~2GB slice of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) + `HuggingFaceTB/smollm-corpus` (`python-edu`) + tool/JSON text from function-calling corpora.
- Bias toward English prose, Python/TypeScript/Bash, and JSON/XML schema fragments.
- Registered special tokens (non-splittable AddedTokens in `tokenizer.json`):

| Token | Role |
| --- | --- |
| `<think>` / `</think>` | Ephemeral reasoning scratchpad |
| `<tool_call>` / `</tool_call>` | Model-emitted tool invocation(s) |
| `<tool_result>` / `</tool_result>` | Environment-returned tool output |
| `<|system|>` / `<|user|>` / `<|assistant|>` | Chat role markers (wired through HF `chat_template`) |

---

## Canonical formats (spec for post-train)

Part of the **released spec**, not of Seraphin’s pretrain run. Downstream fine-tunes should use this single template. Prior thoughts are never durable across turns.

### Message layout

```
<|system|>
{system prompt}
{tool schemas as JSON / OpenAPI-style definitions}

<|user|>
{user message}

<|assistant|>
<think>
{compact plan / argument checks / retry hypothesis}
</think>
<tool_call>
[{"name": "tool_name", "arguments": { ... }}]
</tool_call>

<|user|>
<tool_result>
[{"ok": true, "data": { ... }}]
</tool_result>

<|assistant|>
{final answer OR another think + tool_call cycle}
```

### Rules

1. **Think before tools when verifying schemas or planning multi-step work.** Prefer short, structured scratchpads (not multi-thousand-token prose). Length is penalized in RLVR.
2. **Abstain when appropriate.** If no tool is needed, answer directly (optionally with a brief think). When2Call-style data teaches clarification vs forced calls.
3. **Parallel tool calling (frozen):** `<tool_call>` always wraps a **JSON array** of `{ "name", "arguments" }` objects — length 1 for a single call, length N for parallel calls. `<tool_result>` is a **JSON array** of results in the **same order** as the calls.
4. **Error recovery:** failed entries in the `<tool_result>` array carry error payloads; the model thinks briefly, then retries or explains.
5. **Durable transcript content:** system, user, assistant final answers, `<tool_call>`, `<tool_result>`. **Not durable:** `<think>…</think>` after the turn’s `</think>` (see Inference).

### Example (single tool)

```
<|system|>
You are Seraphin. Use tools only when they improve factuality or execute actions.
Tools:
[{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]

<|user|>
What's the weather in Austin?

<|assistant|>
<think>
Need live weather; call get_weather with city=Austin.
</think>
<tool_call>
[{"name":"get_weather","arguments":{"city":"Austin"}}]
</tool_call>

<|user|>
<tool_result>
[{"temp_f": 72, "conditions": "clear"}]
</tool_result>

<|assistant|>
It's 72°F and clear in Austin.
```

### Example (parallel tools)

```
<|assistant|>
<think>
Need weather and time zone; call both in parallel.
</think>
<tool_call>
[
  {"name":"get_weather","arguments":{"city":"Austin"}},
  {"name":"get_timezone","arguments":{"city":"Austin"}}
]
</tool_call>

<|user|>
<tool_result>
[
  {"temp_f": 72, "conditions": "clear"},
  {"tz": "America/Chicago"}
]
</tool_result>
```

---

## Training: pretrain only

```mermaid
flowchart LR
  Tok[HF BPE tokenizer + reserved specials]
  Pre[Pretrain FineWeb-Edu Cosmopedia FineMath]
  Pub[Public Hub BF16 + modeling + spec]
  Tok --> Pre --> Pub
  Pub --> Others[Others may post-train per recipe below]
```

### Pretrain (what Seraphin runs)

| Dataset | Config | License | Mix |
| --- | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` or larger | ODC-By 1.0 | ~60% |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` (+ optional `python-edu`) | ODC-By; python-edu bodies via Stack/SWH terms | ~30% |
| `HuggingFaceTB/finemath` | `finemath-3plus` | ODC-By 1.0 | ~10% |

- **Token budget:** smoke-test **10B–30B**; preferred production base **≥50B–100B**.
- **Seq:** packed `max_seq_len = 4096` first; later checkpoints extend (see Context growth).
- **Objective:** next-token LM; co-train **MTP** during pretrain if the head is in the graph (no tool mid-train required for that).
- **Ceiling:** SmolLM-class English/code — not a tool-calling chat model out of the box.
- **Tokenizer:** train BPE on the pretrain slice; **register** think/tool specials and ship `chat_template` so post-trainers do not resize embeddings later.
- **`python-edu` caveat:** Hub rows are metadata only; SWH fetch required. See [JOURNAL.md](JOURNAL.md). Omit if that pipeline is not ready.
- **Validation:** Pretrain source cards verified in the journal.

### Evaluation (pretrain release gates)

| Suite | What it measures |
| --- | --- |
| LM loss / perplexity | Held-out FineWeb-Edu / FineMath / Cosmopedia slices |
| Basic generation | Coherent English and code continuation smoke tests |
| Artifact check | BF16 safetensors load; config + modeling + tokenizer + specials present |

Tool/schema/abstention evals belong to **post-train**, not Seraphin’s release bar.

### Quick pipeline checklist (Seraphin)

1. Train 128K (128000) HF `tokenizers` BPE on a large text slice; register specials; ship chat template in the tokenizer config.
2. Pretrain on FineWeb-Edu / Cosmopedia / FineMath at 4096; checkpoint **BF16 safetensors**.
3. Publish **public** HF repo: weights + Qwen-style modeling code + tokenizer + **this spec** (Apache-2.0); leave GGUF to Magnitude/users.
4. Optional later base checkpoints: extend context, re-check LM gates, publish new revision.

---

## Post-train recipe (spec only — Seraphin does not run this)

Recommended path for anyone turning the base into a tool/reason agent. Datasets validated in [JOURNAL.md](JOURNAL.md) for reference; **not** Seraphin training jobs.

There is **no** synthetic mid-train in Seraphin’s own pipeline. Downstream trainers may add it.

### Tools for further training

Stay on the same open-source stack as the base release. Do **not** retrain the tokenizer or change the chat/tool wire format.

| Job | Use | Do not |
| --- | --- | --- |
| Load base | Published Seraphin modeling code + `safetensors` via **Hugging Face `transformers`** (or equivalent `from_pretrained` on the Hub repo) | Custom binary formats; discarding shipped `config.json` |
| Tokenizer | Shipped **`tokenizers` BPE** (`tokenizer.json` + chat template) | New SentencePiece/tiktoken vocab; dropping reserved specials |
| Data I/O | **`datasets`** (HF) streaming/map; render every row through the shipped `chat_template` | Ad-hoc prompt strings that bypass `<think>` / array `<tool_call>` |
| Mid-train / continued LM | **PyTorch** + HF Trainer or **TRL** continuum; keep BF16 | Changing tensor layout away from Qwen-style |
| SFT | **[TRL](https://github.com/huggingface/trl) `SFTTrainer`**, or **Axolotl** / **LLaMA-Factory** pointed at the Seraphin Hub repo | Formats that emit non-array tool JSON or strip specials |
| Preference (DPO / similar) | **TRL** (`DPOTrainer` / ORPO / KTO) on pairs such as When2Call `train_pref` | Preference data in a different tool schema without conversion |
| RL with verifiers (RLVR / GRPO-class) | **TRL** GRPO/PPO-style trainers, or **OpenRLHF** / **verl**, with a small tool sandbox that parses `<tool_call>` arrays and returns `<tool_result>` arrays | Rewards that ignore schema validity or encourage long unconstrained CoT |
| Packing / packing length | Same `max_seq_len` as the checkpoint (4096 first; match later long-context bases) | Packing past `max_position_embeddings` without extending RoPE |
| Checkpoint out | **BF16 `safetensors`** + updated tokenizer config if template text changes (vocab fixed) | FP32 Hub dumps; replacing specials |
| Serve check | Convert to GGUF yourself → **Magnitude** (or llama.cpp-class); exercise think-KV eviction per Inference contract | Assuming the base Hub revision is already tool-tuned |
| Evals | Simple Python harness + JSON Schema validation; optional **BFCL**-style tool benches; When2Call test splits | Judging only chat vibe without schema/parallel/abstention checks |

**Hard rules for post-trainers**

1. Keep **parallel tools** as a JSON **array** inside one `<tool_call>…</tool_call>`; results as a same-order JSON **array** in `<tool_result>`.
2. Do not resize or replace the embedding table unless you accept a new base; specials are already reserved.
3. Publish derivatives as BF16 safetensors (Apache-2.0 or compatible) so Magnitude users can convert again.
4. Document which Seraphin base revision you started from (`config.json` / Hub commit).

### Suggested stages (optional)

1. **Mid-train (optional):** schemas + tool/think trajectories in the canonical template; MTP on structured text.
2. **SFT:** SmolTalk (license-aware subsets), `Salesforce/xlam-function-calling-60k` (gated), `Team-ACE/ToolACE`, `nvidia/When2Call` (`train_sft`), `interstellarninja/hermes_reasoning_tool_use` — all rendered with the shipped chat template.
3. **RLVR / preference:** schema validity, tool exec success, abstention (`When2Call` `train_pref`), think-length penalty — via TRL or OpenRLHF/verl + sandbox.
4. **Post-train evals:** schema parse, parallel arity, abstention, think length, tool-task success, chat regression.

---

## Inference contract (Magnitude, for post-train / serve)

Applies once a checkpoint emits think/tool tokens. Base pretrain alone will not exercise this path.

### Durable vs ephemeral KV

| Region | Contents | After `</think>` |
| --- | --- | --- |
| Ephemeral think cache | Tokens inside `<think>…</think>` | Evicted from shared durable prefix |
| Durable prefix | System, user, `<tool_call>`, `<tool_result>`, final assistant text | Kept and prefix-shared across agents/turns |

**Multi-turn policy:** later turns do **not** attend to prior thoughts. Only tool calls, tool results, and final answers remain in the durable transcript.

### RoPE / position policy (frozen choice)

Evicting think tokens leaves a hole if rotary positions were absolute. Seraphin v1 uses:

1. **Separate think KV cache** during generation of `<think>…</think>`.
2. On `</think>`, **drop the think cache entirely** and continue decoding the durable stream with **contiguous positions** as if think tokens were never part of the durable sequence (they remain in the text log for the user/UI only if desired, but not in the shared KV prefix).
3. Sliding-window RoPE layers and global NoPE layers both see a **gap-free durable position index**. No “NoPE absorbs holes” hand-wave on RoPE layers.

Alternative rejected for v1: mask-in-place without eviction (wastes KV until turn end) or post-hoc RoPE index compaction across a mixed durable+think buffer (error-prone with hybrid RoPE/NoPE).

### Runtime sizing notes

- With GQA + 8-bit K / 4-bit V, a few thousand think tokens are cheap in VRAM (~tens of MB); the real cost of long CoT is **decode steps**, not storage — hence short think + loops + MTP.
- Keep think KV in fast VRAM while active; never spill think cache to NVMe.
- Use MTP to draft repetitive think scaffolds and tool JSON tags.

### Speculative decoding

- MTP head drafts 3–5 tokens per verification pass on structured regions (`<tool_call>`, JSON keys, `Step`-like scaffolds inside think).
- No separate draft model required for v1.

---

## Phase 2 (explicit deferrals)

Out of Seraphin v1 (pretrain + spec).

| Item | Rationale to defer |
| --- | --- |
| Mid-train / SFT / RLVR | Spec-only; not our training scope |
| Ultra-sparse MoE + pre-attention early router | Seismic/prefetch coupling; not needed for dense VRAM-resident base |
| MLA instead of GQA | Heavier train/serve complexity |
| Vision encoder + projector | Separate VRAM story on Magnitude |
| Multimodal datasets (`pixmo-docs`, `pixmo-cap`, `wave-ui`) | After someone post-trains text tools/reasoning |
| Hyperscaler-oriented unlooped wide MoE | Different from Magnitude local VRAM |

### Phase 2 multimodal sketch (non-binding)

- Lightweight SigLIP-style ViT (~300M–400M) + 2×2 / 3×3 spatial merge → ~256–512 visual tokens per screenshot.
- Encode on prefill only; offload encoder after visual KV is written.
- Keep 2D positions inside the vision stack; project into the text backbone’s RoPE/NoPE space.
- Freeze LLM → align projector → light co-train; do not restart Stage A for vision.

---

## Risks

| Risk | Mitigation |
| --- | --- |
| 10B–30B pretrain undertrains the base | Prefer ≥50B–100B for a publishable base |
| Users expect a tool chat model from the Hub | README: **base + spec**; post-train recipe is separate |
| Specials unused in pretrain | Still register + ship template so post-train does not resize embeddings |
| Think KV eviction vs RoPE bugs | Documented for post-train serve; separate think cache + contiguous durable positions |
| Scope creep (SFT, MoE, vision) | Pretrain-only freeze; Phase 2 table |
| Custom layout not in Magnitude families | **Qwen-style** tensor/config; ship modeling code + convert notes |
| Tokenizer mismatch after consumer GGUF convert | Ship HF `tokenizer.json` BPE as source of truth |

---

## Bottom line

Seraphin **pretrains** a **Qwen-style 3B–4B looped dense** base (**GQA**, **hybrid RoPE/NoPE**, **MTP**) on FineWeb-Edu / Cosmopedia / FineMath and **releases the public spec** (formats, inference, optional post-train recipe). We do **not** run synthetic mid-train, SFT, or RLVR. Hub artifact: **BF16 safetensors** + modeling + HF BPE (specials reserved) under **Apache-2.0**; GGUF left to Magnitude/users. Context starts at **4096** and can grow across base checkpoints.
