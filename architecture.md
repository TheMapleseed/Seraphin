# Seraphin Architecture

Single-model pretrain for English instruction-following, tool calling, and compact output reasoning. Magnitude-first local serving; portable PyTorch training path.

Training decisions, dataset validation, and checkpoint notes: [JOURNAL.md](JOURNAL.md).

## Goals

- One trainable checkpoint that does conversation, strict tool calling, and short `<think>` scratchpads.
- Fit a 3B–4B weight-tied looped dense backbone in GPU VRAM on Magnitude with minimal RAM/NVMe weight streaming.
- Reliable multi-turn agents: durable prefix holds tools, results, and answers; think KV is ephemeral.
- Speculative decoding via a co-trained Multi-Token Prediction (MTP) head on structured scaffolding (JSON, tool tags, step markers).

## Non-goals (v1)

- Multilingual or encyclopedic world knowledge.
- Ultra-sparse MoE, MLA, or Seismic early-router coupling in the first checkpoint.
- Native vision / UI grounding in the v1 weights (Phase 2).
- Frontier-scale pretrain token budgets; v1 targets SmolLM-class English/code capability with strong tooling.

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
| Datasets | `datasets` (HF) | Stream Parquet from the Stage A–D repos |
| Weights | **safetensors (BF16)** | Only checkpoint tensor format for train/export/publish; no pickle `.bin`, no GGUF in our release |
| Config | HF-style `config.json` | Architecture hyperparams (`hidden_size`, GQA heads, `rope`, loop `K`, MTP) |
| Tokenizer | **Hugging Face `tokenizers` BPE** | Train with the Rust `tokenizers` library (Python package `tokenizers`); export `tokenizer.json` + `tokenizer_config.json` + `special_tokens_map.json` |
| Chat template | Jinja `chat_template` in tokenizer config | Same canonical roles/specials as Formats below |
| Hub publish | Public Hugging Face model repo | BF16 safetensors, tokenizer, `config.json`, **modeling code**, Apache-2.0 license, README — full public release |
| License | **Apache-2.0** | Model weights, code, and tokenizer artifacts |
| Family layout | **Qwen-style** | Tensor names, GQA, RoPE metadata aligned to Qwen dense family for Magnitude convert |
| Train dtype | BF16 mixed precision | Match publish dtype; do not ship FP32 weights as the public artifact |
| Downstream serve | Consumer converts to GGUF | Magnitude / llama.cpp-class tools convert from our BF16 safetensors; out of Seraphin’s release scope |

**Why BF16, not FP32 publish:** An FP32 Hub dump would be immediately downcast when someone builds a float GGUF or Magnitude quant — an avoidable precision reduction on weights that were trained and used in BF16 anyway. Publish the dtype that matches training. GGUF is a **container**, not “just FP16”: it can store F32, F16, BF16, and integer quants (Q8, Q5, Q4, …). Magnitude users will usually pick a **quantized** GGUF; the lossy step that matters is that quant, not an FP32→F16 ritual we force by over-publishing.

### Tokenizer detail

Yes: **HF BPE via [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers)** — not SentencePiece, not tiktoken-as-source-of-truth.

- Algorithm: **byte-level BPE** (GPT-2 / Llama-3-style family), vocab **32K–48K**.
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
| Backbone | Dense Transformer, ~3B–4B parameters, weight-tied looped blocks |
| Loop depth | `K ∈ {2, 4}` (same weights reused `K` times per block stack) |
| Attention | Grouped-Query Attention (GQA); prefer ~2–8 KV heads |
| Positions | Interleaved sliding-window RoPE (local) + periodic global NoPE layers |
| Context | Starts at **4096**; grows across later checkpoints (8192+) via continued training — see Context growth |
| LM head | Standard next-token prediction, weight-tied to embeddings when practical |
| MTP head | Co-trained multi-token prediction (draft 3–5 tokens); enabled from mid-train onward |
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

- **Library:** Hugging Face `tokenizers` — **byte-level BPE**, vocab **32K–48K** (see Open-source tooling).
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

## Canonical formats

One chat template for mid-train, SFT, RLVR, and inference. Prior thoughts are never durable across turns.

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

## Training curriculum

Four stages. Special tokens and the chat template are fixed before mid-train so the base distribution already includes think/tool syntax.

```mermaid
flowchart LR
  subgraph stageA [Stage A Pretrain]
    FW[FineWeb-Edu]
    Code[SmolLM code]
    Math[FineMath]
  end
  subgraph stageB [Stage B Mid-train]
    Schema[API and JSON]
    Synth[Synthetic tool trajectories]
    ThinkFmt[Think and tool special tokens]
  end
  subgraph stageC [Stage C SFT]
    Chat[SmolTalk]
    Tools[xlam ToolACE When2Call]
    Hermes[Hermes think-before-tool]
  end
  subgraph stageD [Stage D RLVR]
    SchemaRew[Schema validity]
    ExecRew[Tool exec success]
    LenPen[Length penalty on think]
  end
  stageA --> stageB --> stageC --> stageD
  stageD --> Infer[Magnitude infer]
  Infer --> Evict[Evict think KV]
  Evict --> Prefix[Durable prefix]
```

### Stage A — Pretrain (base English + code + logic)

| Dataset | Config | License | Mix |
| --- | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` or larger | ODC-By 1.0 | ~60% |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` (+ optional `python-edu`) | ODC-By; python-edu bodies via Stack/SWH terms | ~30% |
| `HuggingFaceTB/finemath` | `finemath-3plus` | ODC-By 1.0 | ~10% |

- **Token budget:** smoke-test **10B–30B**; preferred production base **≥50B–100B**.
- **Seq:** packed `max_seq_len = 4096` first; later checkpoints extend (see Context growth).
- **Objective:** next-token LM only (MTP optional warmup late in Stage A; required from Stage B).
- **Ceiling:** SmolLM-class English/code — not a general encyclopedia.
- **`python-edu` caveat:** Hub rows are metadata (`blob_id`, …); file text must be fetched from Software Heritage S3 before training. See [JOURNAL.md](JOURNAL.md). Omit or replace if that pipeline is not ready.
- **Validation:** Source cards verified 2026-03-16 in the journal.

### Stage B — Mid-train (tools + reasoning injected into the base)

Missing from earlier drafts; this stage is where tooling and think format enter the distribution.

| Focus | Content |
| --- | --- |
| Schemas | OpenAPI / JSON Schema docs, packed function definitions |
| Trajectories | Synthetic multi-turn tool → result → retry chains using the canonical template |
| Reasoning format | Forced `<think>` / `<tool_call>` / `<tool_result>` special tokens |
| Code+JSON | Short structured emission practice for MTP |

- **Token budget:** **5B–20B**.
- **Objective:** LM + MTP on packed sequences.
- **Outcome:** special tokens and tool syntax are native before SFT, not bolted on.

### Stage C — SFT (dialogue, schemas, abstention)

Unify all sources into the **one** chat template above.

| Dataset | Size | License | Role |
| --- | --- | --- | --- |
| `HuggingFaceTB/smoltalk` | ~1M (`all`) | Mixed (Smol-* Apache-2.0; embedded sets keep originals) | Multi-turn chat; prefer Apache subsets for license clarity |
| `Salesforce/xlam-function-calling-60k` | 60K | CC-BY-4.0 (**gated**) | Single and parallel tool calls; requires HF auth |
| `Team-ACE/ToolACE` | ~11.3K | Apache 2.0 | Nested multi-step API chains |
| `nvidia/When2Call` | 15K SFT + 9K pref | CC-BY-4.0 | Configs `train_sft` / `train_pref`; abstain / clarify |
| `interstellarninja/hermes_reasoning_tool_use` | 51,004 | Apache 2.0 | Think-before-tool → map into `<think>` + array `<tool_call>` |

- **Epochs:** typically 1–2 over the mixed mix; upsample When2Call enough to avoid over-calling.
- **Length:** prefer concise think spans in supervised targets (aligns with RLVR length penalty).

### Stage D — RLVR (reliability, not imitation)

Rewards (verifiable where possible):

| Signal | Intent |
| --- | --- |
| Schema validity | Emitted `<tool_call>` parses and matches declared tool JSON Schema |
| Exec success | Tool sandbox returns success / task-complete |
| Abstention | No tool when none is needed; clarify when args are underspecified |
| Think length penalty | Discourage verbose scratchpads; favor compact plans |
| Answer quality | Task success / preference where a verifier exists |

Without Stage D, Stages B–C teach imitation; schema-correct, short-think, executable tool use will not stick.

### Evaluation (gate each stage / release)

Run before promoting a checkpoint to a public Hub revision.

| Suite | What it measures | Pass signal |
| --- | --- | --- |
| **Schema validity** | `<tool_call>` JSON parses; each element matches declared tool JSON Schema | High parse + schema pass rate on held-out tool prompts |
| **Parallel tools** | Multi-call arrays emit N≥2 when needed; `<tool_result>` order alignment | Correct arity and argument binding on parallel fixtures |
| **Abstention (When2Call-style)** | No tool when answerable directly; clarify when underspecified | Low false-positive tool rate; clarification when required |
| **Think length** | Tokens between `<think>` and `</think>` | Short median think; RLVR length penalty reflected |
| **Exec / task success** | Tool sandbox returns success on agent tasks | Task-complete rate on a fixed tool-eval set |
| **Regression chat** | SmolTalk-style instruction following without tools | No collapse of plain dialogue after tool mid-train/SFT |

Log metrics next to each checkpoint (`4096` vs later long-context releases). Do not publish a revision that regresses schema validity or abstention without a documented reason.

### Quick pipeline checklist

1. Train 32K–48K HF `tokenizers` BPE; register specials; write `tokenizer.json` + chat template (parallel array tool format).
2. Stage A pretrain on FineWeb-Edu / SmolLM / FineMath at 4096; checkpoint **BF16 safetensors**.
3. Stage B mid-train on schemas + synthetic tool/think trajectories (incl. parallel calls) + MTP.
4. Stage C SFT on unified template (SmolTalk + tool corpora + When2Call + Hermes).
5. Stage D RLVR with schema/exec/length/abstain rewards; run **Evaluation** gates.
6. Publish **public** HF repo: BF16 safetensors + Qwen-style modeling code + tokenizer + Apache-2.0; leave GGUF to Magnitude/users.
7. Later checkpoints: extend context, re-eval, publish new revision.

---

## Inference contract (Magnitude)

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

Do not block v1 on these. Revisit after the text agent base proves tool/reason quality.

| Item | Rationale to defer |
| --- | --- |
| Ultra-sparse MoE + pre-attention early router | Adds Seismic/prefetch coupling and expert I/O; hurts think-token latency until VRAM residency is proven insufficient |
| MLA instead of GQA | Stronger KV compression, heavier train/serve complexity |
| Vision encoder + projector | Dilutes token budget; separate VRAM residency story on Magnitude |
| Multimodal datasets (`pixmo-docs`, `pixmo-cap`, `wave-ui`) | Align after text tools+reasoning RLVR |
| Hyperscaler-oriented unlooped wide MoE | Cloud HBM tradeoffs differ from Magnitude local VRAM |

### Phase 2 multimodal sketch (non-binding)

- Lightweight SigLIP-style ViT (~300M–400M) + 2×2 / 3×3 spatial merge → ~256–512 visual tokens per screenshot.
- Encode on prefill only; offload encoder after visual KV is written.
- Keep 2D positions inside the vision stack; project into the text backbone’s RoPE/NoPE space.
- Freeze LLM → align projector → light co-train; do not restart Stage A for vision.

---

## Risks

| Risk | Mitigation |
| --- | --- |
| 10B–30B Stage A undertrains the base | Treat as smoke test; prefer ≥50B–100B for a publishable base |
| SFT-only tools = imitation, fragile schemas | Require Stage B mid-train + Stage D RLVR with schema/exec rewards |
| Think KV eviction vs RoPE bugs | Separate think cache + contiguous durable positions (Inference contract) |
| Over-calling tools | Upsample When2Call; RLVR abstention reward |
| Verbose think traces starve Magnitude decode | Length-penalized RLVR; loops for local deduction; MTP on scaffolds |
| Scope creep (MoE + vision + MLA) | Phase 2 table; v1 freeze above |
| Custom layout not in Magnitude families | **Qwen-style** tensor/config layout; ship modeling code + convert notes |
| Tokenizer mismatch after consumer GGUF convert | Ship HF `tokenizer.json` BPE as source of truth; document specials in the README |
| Long-context later checkpoints break tools | Re-run Evaluation suite after each context extension |

---

## Bottom line

Seraphin v1 is a **Qwen-style 3B–4B looped dense** model with **GQA**, **hybrid RoPE/NoPE**, **MTP**, **parallel JSON-array tool calls**, and a **four-stage curriculum** plus **eval gates**. Public **Apache-2.0** Hub release: **BF16 safetensors** + modeling code + HF BPE tokenizer; GGUF left to Magnitude/users. Context starts at **4096** and grows across checkpoints. Think KV is **evicted** from the durable prefix; MoE, MLA, early routing, and vision wait for Phase 2.
