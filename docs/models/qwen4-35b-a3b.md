# Qwen4-35B-A3B

Runtime card for `Qwen/Qwen4-35B-A3B`, quantized by Unsloth. Architecture and
placement come from GGUF metadata (`scripts/model_info.py`, 2026-12-04), not
from filenames. Quality scores are not kept here.

## Identity

- Main GGUF: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ shard
  `00002-of-00002`, which holds only the n-gram table).
- Architecture string `qwen4exp`; **MoE**, `block_count=41` (40 model blocks +
  MTP), KV f16 estimate 2624 MB @ 65536. MTP head embedded in every quant.
- Publisher: 35B total (3B active) + 20B n-gram embedding + 2B MTP; 40 layers,
  hidden 2048, padded vocabulary 248320, native context 1,048,576.
- Samplers (frozen publisher thinking defaults): temp 1.0, top-p 0.95,
  top-k 20, min-p 0.0, presence 0.0, repetition 1.0.

## Memory fit

| Quant | Download | Backbone (engram off disk) | Engram shard |
|---|---:|---:|---|
| `UD-IQ4_XS` | 32,0 GB | 20,5 GB | IQ4_NL 11,5 GB |
| `UD-Q4_K_M` | 35,2 GB | 23,7 GB | IQ4_NL 11,5 GB |
| `UD-Q4_K_XL` | 36,2 GB | 24,7 GB | IQ4_NL 11,5 GB |
| `UD-Q5_K_M` | 42,4 GB | 27,0 GB | Q5_1 15,4 GB |
| `UD-Q6_K` | 50,9 GB | 29,2 GB | Q8_0 21,8 GB |
| `UD-Q8_K_XL` | 62,3 GB | 40,5 GB | Q8_0 21,8 GB |

Decimal GB. The engram is `per_layer_token_embd.weight`, 128 × 160,003,584
≈ 20.5B values (10M bigram/trigram entries at layer 2). It is a fixed-size
lookup table at every quant through Q4_K_XL (~30% of a 4-bit download), so a
Q4 download is ~13 GB larger than Qwen3.6-35B-A3B Q4 (22,1 GB, no engram).
Under `--load-mode mmap` and lazy loading it stays on SSD; `--load-mode none`
would pull 35,2 GB into host RAM and is not usable on a 32 GB host.

## Validated runtime configuration (2026-12-04)

Full protocol, all Trial rows and decisions:
[`2026-12-04-qwen4-runtime-validation.md`](../sessions/2026-12-04-qwen4-runtime-validation.md).

- Context 102400, KV `q4_0`/`q4_0`, `--n-gpu-layers 99`, `--flash-attn on`,
  batch/ubatch 512/128, threads 8, `--n-cpu-moe 41` (auto), engram lazy on SSD.
- Speculative decoding: `--spec-type draft-mtp`, `--spec-draft-n-max 2`
  (head embedded; no draft file).
- MoE cache: `--moe-cache-mib 2048`, `--moe-cache-cpu-share 0.5` (upstream
  since PR #30966, merged 2026-11-07). These were exercised through the
  environment aliases `LLAMA_ARG_MOE_CACHE_MIB` / `LLAMA_ARG_MOE_CACHE_CPU_SHARE`;
  no harness engine key was added.
- Faster defaults on this host require all routed experts in host RAM. Partial
  GPU expert placement was measured at 16,4 tok/s (6 layers) and 21,1 tok/s
  (3 layers) — both discarded.

## Measured performance (`tuning-runtime-v1`)

| Configuration | TPS median | PPL (fixed 2048-token chunk) | ctx |
|---|---:|---:|---:|
| no spec, no cache | 28,718 | 4,9383 | 102400 |
| + MoE cache 2048 | 30,605 | 4,9383 | 102400 |
| + draft-mtp n=2 | 34,149 | 4,9383 | 102400 |
| + cache cpu-share 0,5 | **43,090** | 4,9383 | 102400 |

All samples were complete 512-token generations with prompt occupancy 32
tokens; PPL is a quality guard, not a task score. 65K and 100K baselines were
28,715 and 28,718 tok/s (context increase is within noise). External vendor
numbers (Unsloth guide, 2026-12-04) report 95 vs 53 tok/s with `--moe-cache-mib`
on an 8 GB card and ~1.3x from MTP on 32 GB/128 GB machines — **external,
unverified on this rig**.

## Open questions

- **TBD (2026-12-04):** task-quality parity of MTP + expert cache is outside
  this repository; it belongs to the independent benchmark.
- **TBD (2026-12-04):** 1M-context retrieval was not tested; validation only
  proves a 102400-token allocation with a 32-token prompt.
- **TBD (2026-12-04):** poll/CPU affinity and `--no-repack` are unwired and
  unmeasured here.

## Sources

- [Qwen4 GGUF card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
  [engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md),
  accessed 2026-12-04.
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4), accessed 2026-12-04.
- [llama.cpp MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md),
  accessed 2026-12-04.
