# 2026-12-06 — Qwen4-35B-A3B GSQ-RCO IQ3_XXS runtime validation

## Goal

Validate that the non-uniform `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
`IQ3_XXS` build loads and completes a bounded 100K-context Trial on an 8 GB-class
discrete CUDA GPU (Windows WDDM), and compare it with the existing
`UD-Q4_K_XL` runtime record. This validates runtime behavior, not model task
quality.

## Hardware and engine

- 8 GB-class discrete NVIDIA GPU on Windows WDDM; host memory unchanged from the
  operator setup.
- Prebuilt `upstream@b12994` (CUDA 13.5), the release family with Qwen4 support
  after upstream [#33626](https://github.com/ggml-org/llama.cpp/pull/33626)
  (merged 2026-12-03). Selected through `AUTORESEARCH_LLAMA_CPP_ROOT`.
- Artifact: [GSQ-RCO GGUF repository](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  shard `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (14.47 GiB) paired
  with the publisher's BF16 n-gram table (38.15 GiB) linked in place as
  `...-00002-of-00002.gguf`. No second copy of the table was stored.

## Method

- `tuning-runtime-v1`, finite one-Trial plan: `minimum_context=102400`,
  `max_trials=1`, `BATCH_SIZE=[512]` (unchanged Baseline value). No autonomous
  Search.
- PPL: fixed `data/perplexity_val.txt`, one 2048-token chunk,
  `ppl_text_sha256=726d5f577118c3fa0951903254c3184b4eb3e54de4926d07df883eacfc4304e8`.
  The first successful measurement (`4.9758`) is the frozen reference for this
  Search.
- TPS: median of three monitored 512-token generations (seed 1234, EOS ignored,
  cache reuse disabled). `/props` confirmed the 102400 allocation; `/slots`
  confirmed slot 0 responded with `n_ctx=102400`. Prompt occupancy was 32 tokens
  in every sample — allocation is **not** proof of long-context retrieval.
- Configuration: `CTX_SIZE=102400`, KV `q4_0`, `-ngl 99`, flash attention on,
  batch 512 / ubatch 128, threads 8 / batch threads 8, `--load-mode mmap`,
  `--n-cpu-moe 41` (auto from GGUF `block_count`), no speculation. Samplers:
  temp 1.0, top-p 0.95, top-k 20, min-p 0.0 (publisher thinking defaults).
- GGUF metadata via `scripts/model_info.py`: `arch=MoE`, `block_count=41`,
  `kv_f16_mb@65536=2624.0`, `n_cpu_moe(None)=41`, `size_mib=14818.1` — matches
  the `UD-Q4_K_XL` layout. The VRAM limit was clamped to 7932 MB by the host
  keepout gate; no Shared-memory kill or OOM fired.

## Results

| Field | Value |
|---|---|
| run_id | `2f8671a3b8514a7c88fcb6ac869d14cb` |
| trial_id | `3811332b8b5a4bf087f42c0c1edf01e3` |
| outcome / accepted | `OK` / 1 |
| diagnostic | empty |
| engine_build | `upstream@b12994` |
| PPL (reference / trial) | 4.9758 / 4.9758 |
| TPS samples | 27.1019 / 28.5928 / 28.6436 |
| TPS median | 28.5928 tok/s |
| context configured / observed | 102400 / 102400 |
| prompt occupancy | 32 tokens, 512 generated |
| elapsed | 191.2 s |

Evidence: [`tuning-artifacts/2f8671a3b8514a7c88fcb6ac869d14cb/3811332b8b5a4bf087f42c0c1edf01e3.json`](../../tuning-artifacts/2f8671a3b8514a7c88fcb6ac869d14cb/3811332b8b5a4bf087f42c0c1edf01e3.json)
and its sibling Fingerprint file. Canonical rows are `tuning_runs` /
`tuning_trials` in `results.db`.

## Findings

- The IQ3_XXS build loads and completes a full 100K Trial with all routed experts
  on the CPU. TPS median `28.5928` is within noise of the 2026-12-04
  `UD-Q4_K_XL` baseline (`28.718`) at the same context and allocation policy.
- PPL `4.9758` is 0.76% above the earlier artifact's `4.9383`, below that
  artifact's +1% ceiling; each Search froze its own first measurement, so this
  is a cross-run observation, not an admission decision in either run.
- No VRAM/Shared kill, no configuration drift, and `quality_admitted=True`.
- Throughput figures published outside this repo (larger batch, partial GPU
  experts, MoE cache share, vision projector, 64K/256K presets) were **not**
  reproduced here; this run used the harness's default placement and sampling.

## Decisions

- Baseline, launcher aliases and Fingerprints were left unchanged: the
  validation config was temporary and restored after the Trial.
- No engine flags were added to the harness; upstream flags are already
  sufficient. The n-gram shard is a hard link to the downloaded table, not a
  second copy.
- Task-quality parity belongs to the independent benchmark repository.

## Sources

- [GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  accessed 2026-12-06.
- [Measurement protocol](../../autoresearch/TUNING.md) ·
  [upstream-first flag audit](../llamacpp-flags-audit.md) ·
  [2026-12-04 Qwen4 UD-Q4_K_XL validation](2026-12-04-qwen4-runtime-validation.md).
