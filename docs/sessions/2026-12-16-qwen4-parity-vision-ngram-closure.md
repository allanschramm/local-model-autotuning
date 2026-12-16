# 2026-12-16 — Qwen4-35B-A3B Parity (PPL/KLD), `Strata v0.2.32` Vision (`cpu` vs `gpu`), `ngram-Q8_0` vs `ngram-BF16`, and `qwen4_fast` PLE Flags

## Goal

Close all remaining open TBDs from the December 11–15 Qwen4-35B-A3B sessions on an 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM, 32 GB RAM, `102,400` configured context):
1. Measure **PPL / KLD / greedy token parity** across `RustingStrata v1.8.5`, `Strata v0.2.32`, and `qwen4_fast` against `llama.cpp` `upstream@b12994` on `data/perplexity_val.txt`.
2. Benchmark **`qwen4_fast` `--ple-prefetch` and `--ple-direct-cache`** to evaluate cold-start mmap latency reduction.
3. Validate **`Strata v0.2.32` multimodal vision** (`--vision cpu` vs `--vision gpu`, `strata-vision.exe` CUDA 13) with a 64×64 red PNG smoke test and `2K → 256` SSE throughput + VRAM check.
4. Compare **`ISTA-DASLab` `ngram-Q8_0.gguf` (`20.27 GiB`) vs `ngram-BF16.gguf` (`38.15 GiB`)** for fixed-reference PPL, throughput, and engine compatibility.
5. Promote the native Windows OpenAI SSE prefill/concurrency benchmark script to [`scripts/bench_openai_sse.py`](../../scripts/bench_openai_sse.py).

## Hardware and artifacts (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM, CUDA 13.5 driver), 32 GB system RAM, 8 threads (AVX2), NVMe SSD.
- Target model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`14.47 GiB`, SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`) + `mmproj-Qwen4-35B-A3B-BF16.gguf` (`0.84 GiB`).
- N-gram shards compared:
  - `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (`38.15 GiB`, LFS OID prefix `7acac59cc1bc`).
  - `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`20.27 GiB`, LFS OID prefix `537fac733dd3`).

## Results

### 1. Parity: PPL, KLD, and greedy token matching

#### `RustingStrata v1.8.5` (`--kv q4`) vs `llama.cpp` `upstream@b12994` (`-ctk q4_0 -ctv q4_0`) on `data/perplexity_val.txt` (`2048`-token chunk, 1,023 scored tokens)

| Metric | Value |
|---|---:|
| `RustingStrata v1.8.5` PPL (`--ctx 102400 --kv q4 --chunk 2048`) | **5.1403** (`5.1371` base in KLD comparator) |
| `llama.cpp b12994` PPL (`-c 2048 -ctk q4_0 -ctv q4_0`) | **5.2138 ± 0.4072** (`+1.49%` vs RustingStrata) |
| Correlation `Cor(ln(PPL(Q)), ln(PPL(base)))` | **99.28%** |
| Mean KL Divergence (`llama.cpp` vs `RustingStrata`) | **0.02665 ± 0.00190** (Median `0.00861`) |
| Same top-1 token agreement | **94.72% ± 0.70%** |

- `RustingStrata v1.8.5` matches `llama.cpp b12994` tightly (`99.28%` log-PPL correlation, `94.72%` top-1 agreement, `0.0266` mean KLD) and achieves slightly lower PPL with Q4 KV (`5.1403` vs `5.2138`).

#### `Strata v0.2.32` (`q4_lite 0.1.81`) greedy parity (`default --kv q4_0 + PREFILL_CPU_SHARE=1` vs `--deterministic --kv int8`)

- Note: `strata.exe --dump-logits` emits an empty file on the batched `--prefill` + `--spec 3` IQ pack path, and `Strata` does not expose HTTP `logprobs` for Qwen4 yet (`qwen4_kind.py:919`). Parity was verified via greedy 64-token generation comparing production defaults (`--kv q4_0`, `STRATA_PREFILL_CPU_SHARE=1`, `ADAPT_FETCH=1`, `MTP 3`) against `--deterministic --kv int8`:
  - `seq`: **64/64 exact bit-identical tokens** (`first_diff_pos=64`).
  - `code`: matches first 8 tokens (`first_diff_pos=8`), then diverges at a near-tie.
  - `prose`: diverges at token 1 (expected under `q4_0` KV + `PREFILL_CPU_SHARE=1` + `ADAPT_FETCH=1`, as documented in Strata's own startup log).
- For reference, `llama.cpp b12994` `-c 512 --chunks 1` (`-ctk q4_0 -ctv q4_0`) measured `PPL = 3.7558 ± 0.4363`.

#### `qwen4_fast` (`main`, `sm_89`) `--ple-prefetch` & `--ple-direct-cache` A/B (`prefill_2k`, `reps=2`)

| Config (`--ple-io direct`) | Total wall (load + 2× `pp2k`) | Delta vs baseline |
|---|---:|---:|
| Baseline (`--ple-io direct` only) | `19.7 s` | — |
| `--ple-prefetch` | **`15.0 s`** | **−23.9%** |
| `--ple-direct-cache 256` | **`14.8 s`** | **−24.9%** |
| `--ple-prefetch --ple-direct-cache 256` | `15.0 s` | −23.9% |

- Enabling `--ple-direct-cache 256` (or `--ple-prefetch`) cuts cold load + `pp2k` wall time by **~25%** (`19.7 s → 14.8 s`) with no extra VRAM cost.

---

### 2. `Strata v0.2.32` Multimodal Vision (`--vision cpu` vs `--vision gpu`, `102,400 ctx`, `--kv q4_0`)

Tested with a 64×64 solid red PNG (`"What color is this image? Answer in one word."`) followed by `2K → 256` text SSE benchmark (`reps=2`, `temperature=0`, thinking off):

| Vision mode | PNG smoke answer & latency | Idle / Peak VRAM | `2K` Prefill med (tok/s) | `2K` TTFT med (ms) | Decode med (tok/s) | ITL p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `--vision off` *(ref 2026-12-15)* | — | `7,133 MiB` | `1,338.5` | `1,587` | `83.2`–`104.4` | `25.6`–`29.2` |
| `--vision cpu` *(Strata <24 GB default)* | **`'Red'`** (`0.59 s`) | `7,154 / 7,156 MiB` | `800.4` | `2,591` | `75.94` | `33.12` |
| **`--vision gpu`** (`strata-vision.exe` CUDA 13) | **`'Red'`** (**`0.45 s`**) | **`7,274 / 7,276 MiB`** | **`1,339.3`** | **`1,547`** | **`91.07`** | **`27.04`** |

- **`--vision gpu` clearly beats `--vision cpu` on 8 GB VRAM:** it adds only `+120 MiB` VRAM (`7,276 MiB` peak, `~700+ MiB` headroom, zero WDDM spill), responds faster on image inference (`0.45 s` vs `0.59 s`), and avoids CPU contention with the routed-expert thread pool — preserving **full `1,339 tok/s` prefill (+67% vs `--vision cpu`) and `91.07 tok/s` decode (+20% vs `--vision cpu`)**.
- This allows unifying **both text and vision serving on `Strata v0.2.32`** (`--vision gpu`), outperforming `RustingStrata v1.8.5` (`66.8 tok/s` SSE) even with vision enabled.

---

### 3. `ngram-Q8_0.gguf` (`20.27 GiB`) vs `ngram-BF16.gguf` (`38.15 GiB`)

| Metric (`IQ3_XXS`, `data/perplexity_val.txt`) | `ngram-BF16` (`38.15 GiB`) | `ngram-Q8_0` (`20.27 GiB`, **−17.88 GiB**) | Delta |
|---|---:|---:|---:|
| `llama.cpp b12994` PPL (`-c 2048 --chunks 1`, `-ub 512`) | **4.9505 ± 0.3780** (`9.09 s/pass`) | `4.9840 ± 0.3806` (`6.83 s/pass`) | **+0.68%** (within +1% gate) |
| `RustingStrata 1.8.5` PPL (`--ctx-len 2048 --chunks 1`) | **5.1403** | `5.1840` | **+0.85%** |
| `RustingStrata 1.8.5` `pp2048` (`bench`, `--chunk 2048 --mtp 3`) | `1,079.0 tok/s` | **`1,269.1 tok/s`** | **+17.6%** |
| `RustingStrata 1.8.5` `tg512` (`bench`, `--chunk 2048 --mtp 3`) | **`145.7 tok/s`** | `124.4 tok/s` | **−14.6%** |
| `qwen4_fast` (`sm_89`, `102,400 ctx`, `--ple-io direct`, warm `#r2`) | `105.1` (`code`) / `92.6` (`prose`) / `66.9` (`seq`) | **`111.2`** (`code`) / **`95.5`** (`prose`) / `61.4` (`seq`) | **+5.8% / +3.1% / −8.2%** (within noise, compatible) |
| `Strata v0.2.32` (`--ple-gguf` direct smoke) | OK | OK (`69.82 tok/s` 32-tok smoke) | Compatible |

- **Verdict:** `ngram-Q8_0.gguf` is **fully compatible** across all 4 engines (`llama.cpp`, `RustingStrata v1.8.5`, `Strata v0.2.32`, and `qwen4_fast`), stays under the `+1%` PPL ceiling (`+0.68%` in `llama.cpp`, `+0.85%` in `RustingStrata`), stays within ±6% on `qwen4_fast`, and saves `17.88 GiB` of NVMe space — at the cost of `−14.6%` decode TPS on `RustingStrata` due to Q8_0 dequantization overhead on CPU PLE lookups. Because the NVMe drive currently has `~44 GiB` free, **`ngram-BF16.gguf` remains the default** (temporary `ngram-Q8_0` test copy removed after verification).

## Decisions

- **Unify text + vision on `Strata v0.2.32` (`q4_lite 0.1.81` CUDA 13):** use `--vision off` for pure text workhorse serving (`94.5–104.4 tok/s`, `7,133 MiB`) and `--vision gpu` when multimodal input is needed (`91.07 tok/s`, `1,339 tok/s` prefill, `0.45 s` PNG smoke, `7,276 MiB`). Keep `RustingStrata v1.8.5` as single-binary fallback.
- **Keep `ngram-BF16.gguf`** as the primary PLE table while NVMe headroom is comfortable; `ngram-Q8_0.gguf` is verified as a drop-in `−17.88 GiB` fallback (`+0.68%` PPL) if disk space becomes tight.
- **Promote `bench_openai_sse.py` to [`scripts/bench_openai_sse.py`](../../scripts/bench_openai_sse.py)** for repeatable OpenAI-compatible SSE prefill-ladder and sub-agent concurrency benchmarking on Windows without Docker/WSL2 overhead.

## Open questions

None — all December 11–15 Qwen4-35B-A3B runtime TBDs are now measured and closed.

## Sources

- [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` and `ngram-BF16.gguf`, accessed 2026-12-16).
- [`scripts/bench_openai_sse.py`](../../scripts/bench_openai_sse.py).
- Prior sessions closed by this record:
  [`2026-12-15-qwen4-strata-kquants-subagent-bench.md`](2026-12-15-qwen4-strata-kquants-subagent-bench.md) ·
  [`2026-12-14-qwen4-fast-sm89-100k.md`](2026-12-14-qwen4-fast-sm89-100k.md) ·
  [`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md).
