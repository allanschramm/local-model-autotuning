# Qwen4-35B-A3B · GSQ-RCO IQ3_XXS

Runtime card for `Qwen/Qwen4-35B-A3B` quantized non-uniformly by ISTA-DASLab
(GSQ + RCO). This is a different artifact from the Unsloth `UD-Q4_K_XL` card at
[`qwen4-35b-a3b`](qwen4-35b-a3b.md); compare only after matching quant and
protocol.

## Artifact identity

- Publisher repo: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  accessed 2026-12-06.
- **Revision history:** first validated as commit
  `59927ab1c064e8e822557d052bc92023ec7e26c3` (2026-12-06). On 2026-12-07 the
  embedded MTP layer alone was updated in place with the publisher's
  `mtp-patch/` to the current Hub file (SHA-256
  `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`,
  commit `44ffdcf79f095f919c39039aec829d7591813fe9`). RCO weights, token
  embedding, n-gram table and projector are unchanged; measured points below
  identify which MTP head they used.
- Main shard `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, `14818.1 MiB`.
  The publisher ships one n-gram table shared by all quants; the BF16 table
  (`40.96 GB` decimal, `38.15 GiB` on disk) was hard-linked in place as the
  second shard, so no second copy is stored.
- GGUF metadata via `scripts/model_info.py`: `arch=MoE`, `block_count=41`,
  `kv_f16_mb@65536=2624.0`, `n_cpu_moe(None)=41` (auto). Publisher describes
  40 layers, 256 routed experts with 8 active plus one shared expert, BF16
  token embedding (`token_embd.weight`), and an embedded Q4_K MTP head.
- Runtime support requires llama.cpp with Qwen4 support (upstream
  [#33626](https://github.com/ggml-org/llama.cpp/pull/33626), merged
  2026-12-03). Validation used prebuilt `upstream@b12994` (CUDA 13.5).

## Configuration and memory fit

- Sampler seed from the publisher's thinking defaults: temp 1.0, top-p 0.95,
  top-k 20, min-p 0.0. No quality claim is made here.
- All routed experts stay in host RAM (`--n-cpu-moe 41` auto); the GPU caches
  hot experts when `LLAMA_ARG_MOE_CACHE_MIB` is set. The harness VRAM limit was
  clamped to 7932 MB by the host keepout gate; no Shared-memory kill or OOM
  fired in any measured point.
- Do not lower context for memory pressure: keep the n-gram table memory-mapped
  and adjust offload/batch/KV instead.

## Measured runtime points

**Engine comparison (2027-01-01, same client, sampled code/prose/JSON):** Strata **101.7 TPS**, RustingStrata 61.8, `qwen4_fast` 57.6 (unstable), Betelgeuse 55.1, `llama.cpp` 54.6. Strata needs about 18.3 GiB of RAM available at start. [Evidence and limits](../sessions/2027-01-01-qwen4-engine-comparison.md).

**Latest `llama.cpp` point (`tuning-runtime-v2`, 2027-01-01, `upstream@b13735`, MoE cache 3072 MiB, ubatch 512):** MTP n=2 **51.8 TPS** (code 55.2, prose 44.7, JSON 57.3), n=4 43.9, off 37.3, context 102400. [Evidence and limits](../sessions/2027-01-01-qwen4-tuning-runtime-v2.md). The v1 points below time one highly predictable prompt and are not comparable.

Protocol: `tuning-runtime-v1`, context 102400 configured and observed, KV
`q4_0`, `-ngl 99`, flash attention on, batch 512 / ubatch 128, threads 8 / 8,
`--load-mode mmap`, 32-token prompt, 512 generated tokens, seed 1234, EOS
ignored. PPL reference `4.9758` on the fixed 2048-token text.

| Point | MTP head | Change | TPS median | Evidence |
|---|---|---|---:|---|
| Baseline | Dec 06 | — | 28.593 | [2026-12-06](../sessions/2026-12-06-qwen4-gsq-rco-validation.md) |
| L1 | Dec 06 | `LLAMA_ARG_MOE_CACHE_MIB=2048` | 45.448 | [2026-12-07 ladder](../sessions/2026-12-07-qwen4-gsq-rco-tps-ladder.md) |
| L2 | Dec 06 | + `draft-mtp` n=2 | 66.362 | [2026-12-07 ladder](../sessions/2026-12-07-qwen4-gsq-rco-tps-ladder.md) |
| L3 | Dec 06 | + `moe-cache-cpu-share 0.5` | 50.701 / 58.197 (rerun) | [ladder](../sessions/2026-12-07-qwen4-gsq-rco-tps-ladder.md) · [rerun](../sessions/2026-12-07-qwen4-gsq-rco-e3-rerun.md) |
| L2 | Dec 07 | same config, updated MTP | **76.584** | [patch validation](../sessions/2026-12-07-qwen4-mtp-patch-validation.md) |

Best accepted point: L2 with the December 7 MTP head, cache 2048 MiB plus
embedded MTP, **without** `cpu-share`. Values are medians of three monitored samples at 32-token prompt
occupancy; allocation is not long-context retrieval evidence. Quality parity
belongs to the independent benchmark repository.

## Vision (2026-12-07)

- Projector `mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB). The launcher serves
  the measured Fingerprint flags plus whitelisted alias extras `--mmproj`,
  `--no-mmproj-offload` (projector in host RAM, GPU expert cache untouched) and
  `--image-min-tokens 1024` (upstream Qwen-VL warning); see
  [launcher and no-reasoning session](../sessions/2026-12-07-qwen4-model-up-vision-aliases.md).
  A local wrapper shortcut remains for each alias.
- Smoke test: a 64×64 red PNG returned `Red` at 102400 configured context;
  see [vision smoke session](../sessions/2026-12-07-qwen4-vision-smoke.md).
- Direct TPS/VRAM probe (three 512-token `/completion` samples, not a
  `tuning-runtime-v1` Trial): text-only 76.146, vision + reasoning 70.561,
  vision + `--reasoning off` 75.324 median tok/s. Dedicated VRAM 6510 idle /
  6624 MB peak for the first two, 6554 / 6668 MB for no-reasoning; Shared
  78 / 130 / 130 MB. With `--no-mmproj-offload` the projector costs no
  dedicated VRAM and the TPS differences are within three-sample variance. See
  [vision TPS/VRAM session](../sessions/2026-12-07-qwen4-vision-tps-vram.md)
  and [launcher session](../sessions/2026-12-07-qwen4-model-up-vision-aliases.md).
- The server disables `cache_reuse` for multimodal input. A second full model
  load on the same port caused the first request to hit a stale text server;
  stop the running model before starting another.
- Three local launch variants exist: text-only with reasoning on, vision with
  reasoning on, and vision with `--reasoning off`. Smoke tests confirmed
  `reasoning_content` is present only in the reasoning-on variants; the
  no-reasoning variant answered the same text and image prompts in 4 and 2
  tokens instead of 22 and 28. `--image-min-tokens 1024` (upstream Qwen-VL
  grounding warning) expands even a tiny image to ~1024 tokens, so a single
  image prompt eval took ~18.5 s at 100K; lower it only if grounding accuracy
  is not needed.

## Cross-quant `cpu-share` observation (hypothesis, not measured)

On UD-Q4_K_XL, `cpu-share 0.5` raised 100K TPS from 34.149 to 43.090; on this
IQ3_XXS build with the December 6 MTP head it lowered L2 from 66.362 to 50.701
(58.197 on rerun). The combination was not re-tested after the December 7 MTP
update. Both L3
runs were fast on the first sample and dropped after the cache filled. Plausible
mechanism: the option routes cache misses from PCIe upload to CPU compute;
Q4_K misses are large tensors where CPU k-quant kernels win, while IQ2/IQ3
experts are small and costly to bit-unpack on eight threads, so CPU handling
loses. MTP multiplies the number of expert lookups per generated token. Host
contention explains the rerun difference, not the gap to L2. No cache-hit or
PCIe probe was instrumented; this remains a hypothesis.

## Sources

- [GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  and [measurement protocol](../../autoresearch/TUNING.md) ·
  [upstream flag audit](../llamacpp-flags-audit.md).
