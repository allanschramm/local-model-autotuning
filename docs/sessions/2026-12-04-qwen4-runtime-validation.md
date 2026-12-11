# 2026-12-04 — Qwen4-35B-A3B runtime validation and TPS ladder

## Goal

Validate `Qwen4-35B-A3B-UD-Q4_K_XL` at 100K context on an 8 GB-class discrete
GPU with 32 GB system RAM, then raise decode TPS **without changing weights,
context, or the fixed-reference PPL**.

## Hardware and engine (class-only)

- 8 GB-class discrete NVIDIA GPU (Windows WDDM), 32 GB system RAM.
- Prebuilt llama.cpp `b12994` (CUDA 13.5), first release family with Qwen4
  support after upstream [#33626](https://github.com/ggml-org/llama.cpp/pull/33626)
  (merged 2026-12-03). Pinned through `AUTORESEARCH_LLAMA_CPP_ROOT`; no engine
  rebuild and no vendor-tree edits.
- Shared GGUF store, publisher/repo layout; two shards per quant.

## Method

- `tuning-runtime-v1` with finite one-Trial plans: `minimum_context=102400`,
  `max_trials=1`, `BATCH_SIZE=[512]`. No autonomous Search.
- PPL: fixed `data/perplexity_val.txt`, one 2048-token chunk,
  `ppl_text_sha256=726d5f577118c3fa0951903254c3184b4eb3e54de4926d07df883eacfc4304e8`.
  First successful measurement (`4.9383`) is the frozen reference; ceiling +1%.
- TPS: median of three monitored 512-token generations (seed 1234, EOS ignored,
  cache reuse disabled); `/props` and `/slots` confirm the configured allocation
  and the responding slot. Prompt occupancy was 32 tokens in every sample —
  allocation is **not** proof of long-context retrieval.
- Samplers (publisher thinking defaults): temp 1.0, top-p 0.95, top-k 20,
  min-p 0.0, presence/repetition penalty 0/1.0.
- Engram shard stays on SSD through `--load-mode mmap` and lazy loading;
  routed experts stay in host RAM via `--n-cpu-moe 41` (auto from GGUF
  `block_count`). KV `q4_0`, `--n-gpu-layers 99`, `--flash-attn on`, threads 8.

## Findings

### Artifact identity and memory fit

- GGUF metadata via `scripts/model_info.py`: `arch=MoE`, `block_count=41`,
  `kv_f16_mb@65536=2624.0`, `n_cpu_moe(None)=41`. MTP head present.
- `UD-Q4_K_XL` = 24.7 GB backbone + 11.5 GB engram = 36.2 GB decimal. The
  second shard holds `per_layer_token_embd.weight` (128 × 160,003,584 ≈ 20.5B
  values, 10M bigram/trigram entries at layer 2), stored at `IQ4_NL`. It is
  fixed across all quants through Q4_K_XL, which explains why Qwen4 Q4 is
  ~13 GB larger than Qwen3.6-35B-A3B Q4 (22.1 GB, no engram). Engram at other
  precisions is swappable (`Q5_1` 15.4 GB, `Q8_0` 21.8 GB, BF16 41 GB).
- `--load-mode none` would read the engram into RAM: 23.7 + 11.5 = 35.2 GB,
  above the 32 GB host — rejected without a Trial.

### Validation at 65K and 100K

| Config | TPS median | PPL | ctx configured / observed | run_id |
|---|---:|---:|---:|---|
| baseline 65536 | 28.715 | 4.9383 | 65536 / 65536 | `e26689706ac24eea9d2aa2da995002e1` |
| baseline 102400 | 28.718 | 4.9383 | 102400 / 102400 | `91e871824b0b4275ab84d0b8c52eabc0` |

Raising context from 65K to 100K cost 0.003 tok/s (noise). Both runs:
`outcome=OK`, `accepted=1`, empty diagnostic.

### Sequential TPS ladder (one change per Trial)

| Step | Change over best accepted | TPS median | Samples | run_id |
|---|---|---:|---|---|
| E1 | `LLAMA_ARG_MOE_CACHE_MIB=2048` (env; flag exists in b12994) | 30.605 | 26.115 / 30.605 / 31.745 | `80effec77c9545cd80d0bcc2e96951c8` |
| E2 | `N_CPU_MOE=35` (6 expert layers on GPU) | 16.385 | 12.906 / 16.385 / 16.395 | `6d4a3f3f6a2b41bab84544feb0897b49` |
| E3 | `SPEC_TYPE=draft-mtp`, `SPEC_DRAFT_N_MAX=2` | 34.149 | 26.161 / 34.216 / 34.149 | `fb57e37f133249878adff332e78b75a7` |
| E2b | `N_CPU_MOE=38` (3 expert layers on GPU) | 21.119 | 25.671 / 21.119 / 11.798 | `023884532f82471c8f4648ea65f2f4bb` |
| E4 | `LLAMA_ARG_MOE_CACHE_CPU_SHARE=0.5` | **43.090** | 40.884 / 46.246 / 43.090 | `27dea4585cac43c0b5792538ed0bacc5` |

Every Trial: PPL 4.9383, `quality_admitted=True`, configured/observed ctx
102400, no RAM/VRAM/Shared kill. The first sample is cold in every run.

- E2 and E2b were accepted by the measurement guard but **discarded by the
  operator** (−46% and −38%). E2b degraded progressively across samples, which
  fits cache-miss/PCIe thrash. **Hypothesis (not measured):** partial GPU
  experts plus a 2 GB expert cache plus non-expert weights exceeded the
  ~6.9 GB of free VRAM and spilled into Shared memory. No Shared reading is
  retained in the artifacts and the 2048 MB Shared kill never fired.
- E4 is the best accepted point: **+50% over baseline**, reached the plan's
  stop rule (≥ 40 tok/s). PPL unchanged; MTP is target-verified and the cache
  only changes where experts are computed. Task-quality parity is out of scope
  for this repo.
- `IQ4_XS` was deliberately **not** tested: publisher figures trade precision
  for TPS (KLD 0.0532 vs 0.0375; Top-1 91.83% vs 93.20% vs Q4_K_XL),
  and the goal was TPS without precision loss.

## Decisions

- Keep the E4 configuration as the measured recipe for this artifact; the
  winning engine/sampler Fingerprint is retained in the local Fingerprint store.
- Never place some experts on the GPU on this host; the measured cliff is
  reproduced at both 6 and 3 layers.
- Never reduce `CTX_SIZE` for memory pressure; keep the engram lazy on SSD.
- No engine flags were added to the harness: the two MoE-cache settings were
  exercised through upstream `LLAMA_ARG_*` environment variables, which the
  model-process environment inherits.
- Stop the ladder after E4; remaining levers (poll/affinity, `--no-repack`)
  need harness wiring and have only external evidence.

## Open questions

- **TBD (2026-12-04):** Shared-memory spill during E2/E2b was not instrumented;
  a repeat with a Shared/PCIe probe would confirm or reject the hypothesis.
- **TBD (2026-12-04):** task-quality parity of MTP + expert cache on agentic
  work belongs to the independent benchmark, not to this runtime record.
- **TBD (2026-12-04):** `--poll`/`--cpu-mask`/`--prio` and `--no-repack`
  remain unmeasured on this host (see `docs/llamacpp-flags-audit.md`).

## Sources

- [Qwen4 model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
  [engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md),
  accessed 2026-12-04.
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4), accessed 2026-12-04
  (vendor numbers labelled external/unverified on this rig).
- [llama.cpp MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md),
  [speculative decoding docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md),
  [PR #30966](https://github.com/ggml-org/llama.cpp/pull/30966) (merged 2026-11-07),
  accessed 2026-12-04.
- Local protocol: [`TUNING.md`](../../autoresearch/TUNING.md),
  [`llamacpp-flags-audit.md`](../llamacpp-flags-audit.md),
  [`moe-expert-offload-ram-hygiene.md`](../discovery/moe-expert-offload-ram-hygiene.md).
- Related card: [`qwen4-35b-a3b.md`](../models/qwen4-35b-a3b.md).
