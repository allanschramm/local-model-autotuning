# 2026-12-11 — Qwen4-35B-A3B prefill & TTFT ladder (`llama.cpp` + `RustingStrata`)

## Goal

Measure and reduce prompt-ingestion latency (prefill tok/s and TTFT) on
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, Dec 07 MTP revision) at
**102,400 configured context** on an 8 GB-class discrete NVIDIA GPU (Ada SM89,
Windows WDDM) and 32 GB system RAM, preserving configured context and exact
model precision. Follow-up to
[`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md).

## Hardware and engines (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM), 32 GB system RAM,
  8 threads.
- Artifact: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (14.47 GiB,
  Dec 07 MTP head) + BF16 n-gram shard (38.15 GiB, mmap on SSD).
- Engines:
  - Prebuilt `llama.cpp` `upstream@b12994` (CUDA 13.5) with the new
    `tuning-runtime-v1` ~2K-token prefill probe (`autoresearch/tuning.py`
    commit `a95618f`).
  - Prebuilt `RustingStrata v1.8.2` (`RustingStudio/RustingStrata`, CUDA
    NVRTC 13.5).

## Method

- **`llama.cpp` (`tuning-runtime-v1`):** `CTX_SIZE=102400`, KV `q4_0/q4_0`,
  `-ngl 99`, `--n-cpu-moe 41`, `LLAMA_ARG_MOE_CACHE_MIB=3072` (safe multi-app
  VRAM headroom), `LLAMA_ARG_MOE_CACHE_CPU_SHARE=""`, `draft-mtp n=2`,
  `BATCH_SIZE=512`, comparing `UBATCH_SIZE=128` vs `512`. Fixed-reference PPL
  on `data/perplexity_val.txt` (2048-token chunk). Prefill probe: fixed
  `data/perplexity_val.txt[:8192]` (`2,098` tokens evaluated), `n_predict=1`,
  `cache_prompt=False`, `/slots` verified at `n_ctx=102400`.
- **`RustingStrata v1.8.2` (`rustingstrata bench`):** `--gpu --backend cuda
  --arena --ctx 102400 --kv q4 --mmproj none --mtp 3 --tg 128 --reps 3`,
  default 512 MB VRAM margin, `--fast-cpu` and `--tail-skip` off, sweeping
  `--chunk` (`512`, `1024`, `2048`, `dynamic`) at `--pp 2048` and `--pp 8192`.

## Results

### 1. `llama.cpp` `UBATCH_SIZE` sweep (`results.db`, `2,098` prompt tokens)

| `BATCH_SIZE` | `UBATCH_SIZE` | Prefill (tok/s) | TTFT (`prefill_ms`) | Decode median (tok/s) | PPL | `run_id` / `trial_id` |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 128 | 168.18 | 12,475 ms (12.48 s) | 86.46 | 4.9758 | `1c457ca4` / `c3545136` |
| 512 | 128 | 169.95 | 12,345 ms (12.35 s) | 86.84 | 4.9758 | `547e0644` / `129124e9` |
| 512 | **512** | **345.64** | **6,070 ms (6.07 s)** | 86.19 | **4.9505** | `547e0644` / `a7aa2a7f` |

- Raising `UBATCH_SIZE` from `128` to `512` **doubled `llama.cpp` prefill
  throughput (+103%, 169.95 → 345.64 tok/s)**, halving 2K-token TTFT from
  12.35 s to 6.07 s with negligible decode delta (−0.65 tok/s) and slightly
  lower PPL (`4.9505` vs `4.9758`).

### 2. `RustingStrata v1.8.2` `--chunk` sweep (`--ctx 102400 --kv q4 --mtp 3 --arena`)

| `--chunk` | Prompt tokens | Prefill mean (min–max) | TTFT (mean) | Decode mean (min–max) | GPU expert slots / hit rate |
|---|---:|---|---:|---|---|
| `512` | 2,048 | 869.1 (752.1–940.1) tok/s | 2.36 s | 93.6 (92.8–95.0) tok/s | 3,009 / 10,496 (95.6%) |
| `1024` | 2,048 | 1,481.2 (1,268.8–1,594.7) tok/s | 1.38 s | 138.9 (128.3–144.7) tok/s | 2,886 / 10,496 (95.2%) |
| **`2048`** | **2,048** | **1,647.0 (1,410.3–1,775.9) tok/s** | **1.24 s** | **139.5 (134.7–144.2) tok/s** | **2,642 / 10,496 (94.2%)** |
| `dynamic` | 2,048 | 1,141.1 (654.0–1,422.4) tok/s | 1.79 s | 127.4 (120.2–132.3) tok/s | 1,849 / 10,496 |
| `dynamic` | 8,192 | 1,615.5 (1,593.0–1,632.0) tok/s | 5.07 s | 126.0 (119.8–129.3) tok/s | 1,849 / 10,496 (87.9%) |

- **`--chunk 2048` is the best overall point on `RustingStrata v1.8.2`:**
  **1,647.0 tok/s** mean (**1,775.9** peak, **1.24 s** TTFT for 2K tokens) —
  **9.8× faster prefill** than the original `llama.cpp` `ubatch=128` baseline
  (`168.18 tok/s` / `12.48 s`) and **4.8× faster** than `llama.cpp`
  `ubatch=512` (`345.64 tok/s` / `6.07 s`), while maintaining **139.5 tok/s**
  decode.
- `--chunk dynamic` reserves 1,914 MB outside the expert pool for deep
  attention passes (dropping GPU experts to 1,849), so fixed `--chunk 2048`
  wins both prefill and decode at 2K while still keeping 512 MB VRAM free.

## Decisions

- Adopt `UBATCH_SIZE=512` with `LLAMA_ARG_MOE_CACHE_MIB=3072` for `llama.cpp`
  `upstream@b12994` serving (2× faster prefill, safe desktop VRAM headroom).
- Adopt `--chunk 2048` (replacing `--chunk 512`) for `RustingStrata v1.8.2`
  serving.
- Keep `CTX_SIZE=102400` inviolable across all configurations.

## Open questions

- **TBD (2026-12-11):** test `BATCH_SIZE=1024` / `2048` paired with
  `UBATCH_SIZE=512` / `1024` in `llama.cpp` to see if prefill scales beyond
  345.6 tok/s without exceeding the 8 GB VRAM keepout.
- **TBD (2026-12-11):** verify `RustingStrata v1.8.2` logit/PPL parity against
  `llama.cpp b12994` via `rustingstrata perplexity --kld-base`.

## Sources

- Prior session:
  [`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md).
- Measurement protocol: [`TUNING.md`](../../autoresearch/TUNING.md).
- Canonical `llama.cpp` rows: `results.db` (`tuning_runs` `1c457ca4` and
  `547e0644`).
