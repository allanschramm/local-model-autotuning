# 2026-12-15 — Qwen4-35B-A3B `Strata v0.2.32` & `RustingStrata v1.8.5` K-Quants (`Q3_K` vs `Q3_K_XXS` vs `IQ3_XXS`) + Deep-Context & Sub-Agent Concurrency SSE Bench

## Goal

1. Evaluate ISTA-DASLab's new GSQ-RCO K-quant builds (`Q3_K` and `Q3_K_XXS`) against the existing `IQ3_XXS` (Dec 07 MTP revision, verified unchanged SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`) at **102,400 configured context** on an 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM) and 32 GB system RAM.
2. Benchmark updated serving runtimes: **`Niko1221/Strata v0.2.32`** (`strata-q4-lite 0.1.81`, CUDA 13) and **`RustingStudio/RustingStrata v1.8.5`** (upgraded from `v1.8.2`), alongside **`chenwainuo/qwen4_fast`** (`main`, `sm_89`).
3. Evaluate **GuideLLM** (`vllm-project/guidellm`) for local Windows OpenAI-compatible benchmarking and measure **deep-context prefill/decode (`2K → 64K` filled tokens)** and **multi-stream concurrency (`streams = 1, 2, 4`, `2K` shared system prefix)** to determine the best local runtime for a sub-agent workhorse setup.

## Hardware and engines (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM, CUDA 13.5 driver), 32 GB system RAM, 8 threads, NVMe SSD storage.
- Target artifacts from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (all sharing one hard-linked `38.15 GiB` BF16 n-gram shard on SSD, zero duplicate n-gram storage):
  - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`14.47 GiB`, SHA-256 `6c9edd5e...`, external ISTA 3-benchmark retention: `99.6%` BF16 — *external / unverified on this rig*).
  - `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` (`15.47 GiB`, external ISTA retention: `99.4%` BF16 — *external / unverified on this rig*).
  - `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf` (`13.47 GiB`, external ISTA retention: `97.2%` BF16 — *external / unverified on this rig*).
- Engines tested locally:
  - `Niko1221/Strata v0.2.32` (`strata-q4-lite 0.1.81` + `strata-control 0.1.82`, CUDA 13, `--context 102400 --kv q4_0 --vision off --parallel 1`, auto `--kv-resident 16384`, `MTP 3`, `--ple-io direct`, 17 Ada `sm_89` speed switches enabled by default).
  - `RustingStudio/RustingStrata v1.8.5` (Windows x86_64 CUDA NVRTC 13.5, `--gpu --backend cuda --arena --ctx 102400 --kv q4 --mmproj none --chunk 2048 --mtp 3`).
  - `chenwainuo/qwen4_fast` (`main`, `sm_89`, `--max-seq 102400 --kv int4 --ple-io direct --mode hybrid --prefix-cache-slots 4`, 5-layer DFlash2 Q4).

## GuideLLM on Windows note

- `guidellm 0.9.0` failed native Windows pip/uv installation because it unconditionally depends on `uvloop==0.24.0` (`RuntimeError: uvloop does not support Windows at the moment`). Running GuideLLM on Windows requires Docker Desktop or WSL2, which consumes host RAM needed for 35B MoE offloading on 32 GB systems.
- To measure identical SSE metrics (TTFT, effective prefill tok/s, decode tok/s, ITL p50/p95/p99, wall time, peak `nvidia-smi` VRAM) with zero VM overhead, we used a native Python stdlib streaming SSE harness (`bench_openai_sse.py`, `/v1/chat/completions`, `stream=True`, `temperature=0`, `seed=1234`, thinking disabled) against each engine's live HTTP server.

## Results

### 1. Quant comparison at `102,400 ctx` (`IQ3_XXS` vs `Q3_K` vs `Q3_K_XXS`)

#### `Strata v0.2.32` (`q4_lite 0.1.81`, `2,175` prose prompt → `256` tokens, `reps=3`, `--kv q4_0`, `MTP 3`)

| Quant | Size (GiB) | External score vs BF16 | Prefill med (tok/s) | TTFT med (ms) | Decode med (tok/s) | ITL p95 (ms) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`IQ3_XXS`** | 14.47 | **99.6%** | **1,255.78** | **1,649.17** | **104.42** | 25.57 | 7,162 MiB |
| **`Q3_K`** | 15.47 | 99.4% | 1,193.84 | 1,736.41 | 95.82 | 28.28 | 7,165 MiB |
| **`Q3_K_XXS`** | 13.47 | 97.2% | 1,191.96 | 1,739.16 | 95.45 | **24.17** | 7,169 MiB |

#### `RustingStrata v1.8.5` (`bench`, `pp2048 → tg512`, `reps=3`, `--kv q4 --chunk 2048 --mtp 3`)

| Quant | Size (GiB) | Dense+State VRAM | GPU Experts | Hit rate | Prefill `pp2048` mean (min–max) | Decode `tg512` mean (min–max) |
|---|---:|---:|---:|---:|---:|---:|
| **`IQ3_XXS`** | 14.47 | 3,545 MB | **2,527 / 10,496** (2,885 MB) | **95.2%** | 1,079.0 (730.7–1,671.6) tok/s | **145.7** (138.6–149.8) tok/s |
| **`Q3_K`** | 15.47 | 4,070 MB | 1,987 / 10,496 (2,363 MB) | 91.5% | 1,284.4 (752.1–1,591.6) tok/s | 132.7 (131.3–133.9) tok/s |
| **`Q3_K_XXS`** | 13.47 | 4,005 MB | 2,433 / 10,496 (2,432 MB) | **95.3%** | **1,640.6** (1,445.4–1,773.0) tok/s | 141.4 (130.5–149.8) tok/s |

- **Why `IQ3_XXS` wins on 8 GB VRAM:** K-quant builds carry `+460–525 MB` heavier dense tensors in VRAM (`4,005–4,070 MB` vs `3,545 MB`), shrinking the hot GPU expert pool on an 8 GB card. `IQ3_XXS` keeps more experts resident, wins decode on **both** `Strata v0.2.32` and `RustingStrata v1.8.5`, wins prefill on `Strata v0.2.32`, and retains the highest external quality score (`99.6%` BF16). Between the two K-quants, `Q3_K` (`99.4%`) matches `Q3_K_XXS` (`97.2%`) on `Strata v0.2.32`, making `Q3_K_XXS` dominated on 8 GB.

### 2. Deep-context prefill & decode ladder (`IQ3_XXS`, `102,400 ctx`, `2K → 64K` filled tokens, `reps=2`, `max_tokens=64`)

| Prompt tokens | `Strata v0.2.32` TTFT / pp / **decode** (VRAM) | `qwen4_fast` (`sm_89`) TTFT / pp / **decode** (VRAM) | `RustingStrata v1.8.5` (`p=1`) TTFT / pp / **decode** (VRAM) |
|---:|---|---|---|
| **~2K** | **1.59 s** / **1,338** / **83.2 tok/s** (`7,133 MiB`) | 5.59 s / 371 / 49.3 tok/s (`7,529 MiB`) | 8.10 s / 430 / 40.7 tok/s (`7,552 MiB`) |
| **~8K** | **4.42 s** / **1,830** / **95.5 tok/s** (`7,133 MiB`) | 9.44 s / 994 / 62.6 tok/s (`7,529 MiB`) | 7.85 s / 1,071 / 61.5 tok/s (`7,564 MiB`) |
| **~16K** | 9.10 s / 1,818 / **94.2 tok/s** (`7,133 MiB`) | **8.91 s** / **1,841** / 49.9 tok/s (`7,529 MiB`) | 11.74 s / 1,398 / 66.2 tok/s (`7,576 MiB`) |
| **~32K** | **17.55 s** / **1,874** / **94.0 tok/s** (`7,133 MiB`) | 17.71 s / 1,852 / 55.9 tok/s (`7,529 MiB`) | 25.76 s / 1,273 / 59.8 tok/s (`7,576 MiB`) |
| **~65K** | 35.48 s / 1,849 / **94.5 tok/s** (`7,133 MiB`) | **35.21 s** / **1,862** / 68.0 tok/s (`7,529 MiB`) | 58.85 s / 1,114 / 66.8 tok/s (`7,571 MiB`) |

- Unlike `Strata v0.2.22` on Inkling-2-Mini ([2026-11-25](2026-11-25-inkling-runtime-comparison.md)), **`Strata v0.2.32` preserved the full `102,400` context** cleanly via KV streaming (`--kv-resident 16384`, full `102,400` `q4_0` KV in `0.55 GiB` pinned RAM), holding **flat `94.0–95.5 tok/s` decode and `1,849 tok/s` prefill at 65,629 filled tokens** with `~775 MiB` VRAM headroom (`7,133 MiB` peak, zero WDDM spill).

### 3. Sub-agent concurrency (`IQ3_XXS`, `102,400 ctx`, `4,096` prompt with `2,048` shared prefix, `128` output tokens)

| Engine / mode | Streams | Wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | Decode/stream med (tok/s) | ITL p95 (ms) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Strata v0.2.32` (`p=1`, MTP 3)** | 1 / 2 / 4 | **3.71 / 6.97 / 13.25** | **2,249 / 3,887 / 7,225** | **2,249 / 5,431 / 11,777** | **95.1 / 95.7 / 101.0** | **25.3 / 25.8 / 25.4** | **7,133 MiB** |
| **`qwen4_fast` (`sm_89`, DFlash2)** | 1 / 2 / 4 | 4.56 / 8.33 / 16.40 | 2,403 / 4,380 / 8,882 | 2,403 / 6,176 / 14,291 | 60.0 / 71.8 / 76.3 | 62.0 / 59.7 / 60.4 | 7,529 MiB |
| **`RustingStrata v1.8.5` (`p=1`, MTP 3)** | 1 / 2 / 4 | 5.28 / 9.89 / 19.51 | 3,103 / 5,435 / 10,264 | 3,103 / 7,688 / 16,936 | 60.9 / 63.6 / 67.9 | 44.3 / 43.0 / 42.8 | 7,582 MiB |
| **`RustingStrata v1.8.5` (`p=2`, no MTP)** | 1 / 2 / 4 | 20.76 / 12.83 / 23.66 | 17,610 / 6,965 / 12,820 | 17,610 / 9,862 / 20,451 | 41.7 / 33.3 / 22.7 | 27.4 / 24.8 / 21.7 | 7,523 MiB |

- **8 GB concurrency rule:** On 8 GB VRAM, `Strata v0.2.32` automatically clamps `--parallel 2` to 1 queued slot (`--prompt-cache 6`), and `RustingStrata v1.8.5 --parallel 2` proves why: allocating a 2nd KV slot and disabling MTP slows 4 concurrent sub-agents from `19.51 s` down to `23.66 s` (`22.7 tok/s` per stream). **One fast MTP slot with queueing + prefix cache (`Strata v0.2.32`) completes 4 concurrent sub-agent calls 1.8× faster (`13.25 s`) than 2 true-parallel non-MTP slots.**

## Decisions

- **Keep `IQ3_XXS`** (`14.47 GiB`, `99.6%` BF16 external score) as the primary Qwen4-35B-A3B quantization on 8 GB VRAM; `Q3_K` and `Q3_K_XXS` do not beat `IQ3_XXS` in decode on 8 GB and `Q3_K_XXS` loses 2.4 p.p. external score.
- **Adopt `Niko1221/Strata v0.2.32` (`q4_lite 0.1.81` CUDA 13)** (`--context 102400 --kv q4_0 --parallel 1`, OpenAI `/v1` + Anthropic `/v1/messages` + `strata-vision`) as the primary **local workhorse sub-agent runtime** for `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`: fastest real-prose decode (`94–104 tok/s` flat to 65K), fastest 4-stream sub-agent completion (`13.25 s`), and lowest VRAM footprint (`7,133 MiB`).
- Keep **`qwen4_fast`** (`main`, `sm_89`) for high-acceptance burst code/DFlash2 workloads, **`RustingStrata v1.8.5`** as a lightweight zero-prepare single-binary fallback, and **`llama.cpp` `upstream@b12994`** for `tuning-runtime-v1` harness Trials.

## Open questions

- **TBD (2026-12-15):** verify `Strata v0.2.32` (`IQ3_XXS` + `--kv q4_0` + `STRATA_PREFILL_CPU_SHARE`) logit/PPL parity against `llama.cpp b12994` on `data/perplexity_val.txt`.
- **TBD (2026-12-15):** test `Strata v0.2.32` with `--vision on` (`strata-vision.exe` CPU vs GPU) to see if it can also replace `RustingStrata` for multimodal serving on 8 GB.

## Sources

- [`Niko1221/Strata` `v0.2.32`](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) (`strata-q4-lite 0.1.81` + `strata-control 0.1.82`, accessed 2026-12-15).
- [`RustingStudio/RustingStrata` `v1.8.5`](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.5) (accessed 2026-12-15).
- [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (K-quant additions + unchanged `IQ3_XXS` SHA-256 `6c9edd5e...`, accessed 2026-12-15).
- [`vllm-project/guidellm`](https://github.com/vllm-project/guidellm) (`v0.9.0` Windows `uvloop` constraint, verified 2026-12-15).
- Prior local sessions:
  [`2026-12-14-qwen4-fast-sm89-100k.md`](2026-12-14-qwen4-fast-sm89-100k.md) ·
  [`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md) ·
  [`2026-11-25-inkling-runtime-comparison.md`](2026-11-25-inkling-runtime-comparison.md).
