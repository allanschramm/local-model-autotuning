# 2026-12-07 — GSQ-RCO IQ3_XXS TPS ladder at 100K

## Goal

Repeat the 2026-12-04 `UD-Q4_K_XL` tuning ladder on the
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS` build and compare the effect
of each lever at the same context. Runtime behavior only; task quality is out
of scope.

## Hardware and engine

- Same 8 GB-class discrete CUDA GPU on Windows WDDM and the same 100K artifact
  setup as [2026-12-06](2026-12-06-qwen4-gsq-rco-validation.md): IQ3_XXS shard 1
  plus the publisher's BF16 n-gram table as shard 2.
- Prebuilt `upstream@b12994` (CUDA 13.5), selected via
  `AUTORESEARCH_LLAMA_CPP_ROOT`. No engine rebuild.

## Method

Three finite one-Trial plans (`minimum_context=102400`, `max_trials=1`,
`BATCH_SIZE=[512]`), cumulative over the 2026-12-06 baseline config (KV `q4_0`,
`-ngl 99`, flash attention on, batch 512 / ubatch 128, threads 8 / 8, mmap,
`--n-cpu-moe 41` auto, publisher samplers temp 1.0 / top-p 0.95 / top-k 20 /
min-p 0, no speculation in L1):

| Step | Change over previous | Evidence |
|---|---|---|
| L1 | `LLAMA_ARG_MOE_CACHE_MIB=2048` | `3a8d1d74cec34fda8da15dbd66e4abd5` / `6636f384296a495a991454c6f17c6d4f` |
| L2 | + `SPEC_TYPE=draft-mtp`, `SPEC_DRAFT_N_MAX=2` | `37946b82551349bbb7ac11bc39529ba2` / `d880cd66beff4f4f81aae788578418ab` |
| L3 | + `LLAMA_ARG_MOE_CACHE_CPU_SHARE=0.5` | `aef51a39e3a242968d096356784543c0` / `8c58f11dda5f4caba4b0c6b40806bdd1` |

Upstream `LLAMA_ARG_*` environment variables are inherited by the model
process; no harness flag was added. PPL reference `4.9758` (frozen in the
2026-12-06 Search; each new Search adopted it as its own reference). TPS is the
median of three monitored 512-token generations with a 32-token prompt,
seed 1234, EOS ignored, cache reuse disabled, slot 0 `n_ctx=102400`.

## Results

| Step | TPS samples | TPS median | Outcome | Diagnostic |
|---|---|---:|---|---|
| Baseline (2026-12-06) | 27.1019 / 28.5928 / 28.6436 | 28.5928 | OK | empty |
| L1 cache 2048 | 40.5152 / 45.4483 / 45.5960 | **45.4483** | OK | empty |
| L2 + draft-mtp n=2 | 60.3285 / 66.6564 / 66.3624 | **66.3624** | OK | empty |
| L3 + cpu-share 0.5 | 62.9193 / 49.6281 / 50.7005 | **50.7005** | OK | empty |

Every Trial: PPL 4.9758, configured/observed ctx 102400, `accepted=1`,
`engine_build=upstream@b12994`, no VRAM/Shared kill, elapsed 159–175 s.
Evidence: `tuning-artifacts/<run-id>/<trial-id>.json` plus sibling Fingerprint
files; canonical rows in `tuning_runs` / `tuning_trials` of `results.db`.

## Comparison with UD-Q4_K_XL at 100K

| Lever | UD-Q4_K_XL | GSQ-RCO IQ3_XXS |
|---|---:|---:|
| Baseline | 28.718 | 28.593 |
| + MoE cache 2048 | 30.605 | 45.448 |
| + draft-mtp n=2 | 34.149 | 66.362 |
| + cpu-share 0.5 | 43.090 | 50.701 |

- The two quants start at the same baseline. IQ3_XXS gains far more from the
  GPU expert cache (+16.9 vs +1.9 tok/s) and from MTP (+20.9 vs +3.5).
- `cpu-share 0.5` is the opposite: +8.9 on UD-Q4_K_XL, −15.7 on IQ3_XXS.
  **Hypothesis (not measured):** smaller non-expert weights leave more VRAM
  headroom for the 2 GiB cache, so cache hits dominate; routing misses to CPU
  costs more with these much smaller expert tensors. The L3 samples also show
  variance (62.9 → 49.6 → 50.7); no Shared/PCIe probe was instrumented.
- Best accepted point for this quant is L2 (`66.3624` tok/s), reached without
  `cpu-share`; the ladder stopped there.

## Decisions and caveats

- Baseline, aliases and Fingerprints were left unchanged; the validation config
  was restored byte-for-byte after the runs. Nothing was committed or pushed.
- An accidental duplicate launch of L3 was terminated before it started a
  server. Its empty artifact directory `d094d8a098d049beb8510a33fcd3f73a` and
  the corresponding `running` row remain as an aborted infrastructure attempt,
  not a model score; the harness intentionally leaves unfinished runs `running`.
- Prompt occupancy stayed at 32 tokens; allocation is not long-context
  retrieval evidence. Quality parity belongs to the independent benchmark.

## Sources

- [2026-12-06 GSQ-RCO validation](2026-12-06-qwen4-gsq-rco-validation.md) ·
  [2026-12-04 UD-Q4_K_XL ladder](2026-12-04-qwen4-runtime-validation.md) ·
  [measurement protocol](../../autoresearch/TUNING.md) ·
  [MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md).
