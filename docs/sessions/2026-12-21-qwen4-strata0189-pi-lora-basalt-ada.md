# 2026-12-21 — Qwen4-35B-A3B `Strata v0.2.37` (`0.1.89`) vs `v0.2.32` (`0.1.81`), `pi-adapted` LoRA F16 A/B (`llama.cpp` & `RustingStrata`), and `Basalt-Ada v0.10.0-ada.2` Check

## Goal

Empirically evaluate the three Ada (`sm_89`) inference-research candidates on an 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM, CUDA 13.5 driver, 32 GB system RAM, `102,400` configured context) against the existing `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, Dec 07 MTP revision):
1. Benchmark **`Niko1221/Strata v0.2.37`** (`strata-q4-lite 0.1.89`, CUDA 13) vs **`v0.2.32`** (`0.1.81`) under identical host load (`2K → 65K` prefill ladder + `1/2/4`-stream SSE concurrency) and test `--mode dflash2`.
2. Convert Hugging Face's **`harness-hub/Qwen4-35B-A3B-pi-adapted`** LoRA (`r=32`, `α=64`, 80 full-attention `q/k/v/o_proj` F32 tensors, `26.26 MB`) to GGUF F16 (`13.77 MB`) and measure PPL, VRAM, TPS, and output token count (`--lora` OFF vs ON) on **`llama.cpp` `upstream@b12994`** (`102,400` ctx, `draft-mtp n=2`) and **`RustingStrata v1.8.5`** (`102,400` ctx, `MTP 3`).
3. Verify **`KurrynDev13/Basalt-Ada v0.10.0-ada.2`** Windows x64 archive readiness (`basalt doctor`) and storage/conversion constraints on this rig.

## Hardware and artifacts (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, 24 SMs, Windows WDDM, CUDA 13.5 driver), 32 GB system RAM, 8 physical cores (AVX2), NVMe SSD (`~27.8 GB` free before tests).
- Host state during matched Strata runs: `~855–890 MiB` desktop VRAM occupied and `~12.6 GiB` host RAM occupied before engine load (tighter than the clean-desktop Dec 15 session; matched control run of `0.1.81` was executed immediately alongside `0.1.89` under the same load).
- Base model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`14.47 GiB`, SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`) + `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` (BF16 PLE shard, `38.15 GiB`).
- LoRA adapter: [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (`adapter_model.safetensors`, `26.26 MB` F32, 80 tensors across full-attention layers `3,7,11,15,19,23,27,31,35,39`, `q_proj`/`k_proj`/`v_proj`/`o_proj`), converted without transposition to F16 GGUF (`13.77 MB`, `general.architecture=qwen4exp`, `adapter.lora.alpha=64.0`).

---

## Results

### 1. `Strata v0.2.37` (`0.1.89`) vs `Strata v0.2.32` (`0.1.81`) at `102,400` ctx (`--kv q4_0`, `--kv-resident 16384`, `MTP 3`, `--vision off`)

#### Regression & workaround discovered in `0.1.89`

- With default environment variables on 8 GB Ada, `0.1.89` auto-enables `STRATA_PREFILL_LAYER_MAJOR` on prompts `>= 16K`, which immediately crashes with CUDA **`an illegal memory access was encountered`** (`prefill: the PLE rows' upload failed` / `prefill gr_write`).
- Setting **`STRATA_PREFILL_LAYER_MAJOR=0`** completely resolves the crash: all `2K → 65K` prefill runs (`10/10`) and `1/2/4`-stream concurrency runs (`7/7`) completed with zero errors and `7,145 MiB` peak VRAM (zero WDDM Shared spill).
- Note on `STRATA_KQP_CUDA`: `0.1.89` refuses `KQP_CUDA` on 24-SM 8 GB Ada GPUs (`requires >= 28 SMs`).
- Note on `DFlash2`: `strata drafting fetch --mode dflash2` downloaded and packed `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.79 GB` download → `0.22 GB` pack), but Strata `0.1.89`'s own safety check rejected and removed the pack on `GSQ-RCO IQ3_XXS`. `MTP 3` remains the active drafter.

#### Matched same-host SSE benchmark (`scripts/bench_openai_sse.py`, `~855–890 MiB` desktop VRAM, `reps=2`, `max_tokens=64`, thinking off)

| Prompt / Metric | `Strata 0.1.81` (`v0.2.32`, matched control) | **`Strata 0.1.89`** (`v0.2.37`, `LAYER_MAJOR=0`) | Delta (`0.1.89` vs `0.1.81`) |
|---|---:|---:|---:|
| **Cold server ready** | `42.6 s` | **`19.8 s`** | **2.15× faster** |
| **~2K** (`2,175t`) TTFT / PP / **Decode** | `3,223 ms` / `671.5` / `56.71 tok/s` | **`2,569 ms` / `844.1` / `74.38 tok/s`** | **+25.7% PP / +31.2% TG** |
| **~8K** (`8,045t`) TTFT / PP / **Decode** | `5,484 ms` / `1,478.0` / `73.38 tok/s` | **`4,647 ms` / `1,744.7` / `81.94 tok/s`** | **+18.0% PP / +11.7% TG** |
| **~16K** (`16,507t`) TTFT / PP / **Decode** | `10,357 ms` / `1,597.1` / **`70.20 tok/s`** | **`8,873 ms` / `1,864.4`** / `64.50 tok/s` | **+16.7% PP** / −8.1% TG |
| **~32K** (`33,002t`) TTFT / PP / **Decode** | *(Dec 15 clean host: `1,874` PP / `94.0` TG)* | **`16,699 ms` / `1,969.2`** / `64.00 tok/s` | **+5.1% PP** vs Dec 15 |
| **~65K** (`65,630t`) TTFT / PP / **Decode** | *(Dec 15 clean host: `1,849` PP / `94.5` TG)* | **`33,763 ms` / `1,943.4`** / `61.46 tok/s` | **+5.1% PP** vs Dec 15 |
| **Peak VRAM** | `7,042 MiB` | `7,145 MiB` | Zero WDDM spill |

- `0.1.89` concurrency (`4,096` prompt, `2,048` shared prefix, `128` output tokens, `streams=1/2/4`): wall **`4.03 / 7.46 / 15.10 s`**, decode/stream med **`75.99 / 81.98 / 78.91 tok/s`**, ITL p95 **`36.17 / 31.89 / 32.33 ms`**, peak VRAM `7,141 MiB`, `7/7 OK`.
- Why both `0.1.81` and `0.1.89` decoded slower than the Dec 15 clean-desktop run (`94–104 tok/s`): desktop apps held `~12.6 GiB` RAM, triggering `0.1.89`'s `STRATA_RAM_KEEP_GIB=7` guard so only `8.02 GiB` of experts stayed pinned in RAM (rest read via file cache) alongside `~2,023` GPU expert slots. Under matched load, `0.1.89` (`LAYER_MAJOR=0`) clearly leads on boot (`2.15×`), prefill (`+16.7%–25.7%`), and `2K/8K` decode (`+31.2% / +11.7%` via `CpuMoeMissPool`).

---

### 2. `harness-hub/Qwen4-35B-A3B-pi-adapted` LoRA F16 (`13.77 MB` GGUF) A/B

#### Structural verification

- `adapter_model.safetensors` (`26.26 MB` F32) contains **80 tensors** touching **only the 10 full-attention blocks** (`layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q,k,v,o}_proj`), with zero linear-attention (`in_proj_qkv`/`in_proj_z`) and zero MoE expert tensors. It avoids both upstream `llama.cpp` Qwen4 LoRA bugs ([#33843](https://github.com/ggml-org/llama.cpp/issues/33843) and [#34019](https://github.com/ggml-org/llama.cpp/issues/34019)).

#### `llama.cpp` `upstream@b12994` (`102,400` ctx, `MOE_CACHE_MIB=2560`, `draft-mtp n=2`, `ubatch 512`, `q4_0` KV)

| Metric | **BASE (no LoRA)** | **+ `pi-adapted` LoRA F16** | Delta |
|---|---:|---:|---:|
| Fixed PPL (`data/perplexity_val.txt`, `-c 2048 --chunks 1`) | `4.9505 ± 0.3780` | **`4.9319 ± 0.3713`** | **`−0.38%`** (improved) |
| Idle / Peak VRAM (`102,400` ctx) | `7,264 / 7,520 MiB` | `7,418 / 7,532 MiB` | **`+12 MiB` peak** (runtime low-rank) |
| `seq` decode median (`3` reps, `256` tok, greedy) | `70.60` (`77.61` peak) tok/s | **`77.64` (`79.04` peak) tok/s** | Zero TPS penalty (`MTP 100%`, CUDA graphs reused) |
| Pi-style coding agent prompt (`temp=0, seed=1234`) decode TPS | `49.32 tok/s` | **`50.33 tok/s`** | `+2.0%` (`MTP 78.8%`, `mean len 2.58`) |
| Pi-style coding agent prompt completion length | `1,268 tokens` (`4,248 chars`) | **`980 tokens` (`3,329 chars`)** | **`−22.7%` fewer tokens** |

#### `RustingStrata v1.8.5` (`102,400` ctx, `MTP 3`, `--kv q4 --chunk 2048`)

| Metric | **BASE (no LoRA)** | **+ `pi-adapted` LoRA F16 (`:1.0`)** | Delta |
|---|---:|---:|---:|
| Fixed PPL (`data/perplexity_val.txt`, `--ctx-len 2048 --chunks 1`) | `5.2152` | **`5.1278`** | **`−1.68%`** (improved) |
| GPU weights+state / resident GPU experts | `3,545 MB` / `2,527` | `4,399 MB` / `1,784` | **`+854 MB`** (bakes 40 tensors to F32) |
| `bench` `pp2048` mean | `1,174.1 tok/s` | `1,142.8 tok/s` | −2.7% |
| `bench` `tg256` mean | **`145.0 tok/s`** | `93.0 tok/s` | **−35.9%** (hit rate `94.7% → 89.1%`) |

- **Takeaway:** Both engines confirm exact conversion (lower PPL in both). `llama.cpp b12994` is the clean runtime LoRA path on 8 GB VRAM (`+12 MiB` peak, zero TPS penalty, `−22.7%` tokens on the coding-agent prompt), whereas `RustingStrata v1.8.5` bakes the 40 attention tensors to F32 (`+854 MB`), starving the GPU expert pool.

---

### 3. `KurrynDev13/Basalt-Ada v0.10.0-ada.2` readiness check

- `basalt.exe doctor` passed all hardware checks on Windows x64: NVIDIA driver `621.47` (CUDA `13.5`), Ada `sm_89`, `cuBLAS 13.0.2`, 31 GiB host RAM.
- **Deferred (not benchmarked yet):** the prebuilt Windows archive omits `tools/convert/convert.py` (git source only), and `Basalt-Ada` requires a monolithic `.basalt` pack embedding both weights and PLE table (`Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` = `24.68 GiB`, exceeding comfortable free SSD headroom vs reusing `GSQ-RCO IQ3_XXS`). Re-evaluate when future `Basalt-Ada` releases ship direct GGUF loading or external PLE shard sharing.

## Decisions

- **Upgrade local `Strata` workhorse to `v0.2.37` (`q4-lite 0.1.89` CUDA 13)** with mandatory **`STRATA_PREFILL_LAYER_MAJOR=0`** on 8 GB Ada, keeping `0.1.81` installed for rollback.
- **Whitelist `--lora` and `--lora-scaled` in `scripts/model_up.py`** (`_ALLOWED_EXTRA_FLAGS`) and adopt `harness-hub/Qwen4-35B-A3B-pi-adapted` (`F16` GGUF, `13.77 MB`) on `llama.cpp b12994` as an opt-in Pi-SDK / coding-agent serving profile.
- **Defer `Basalt-Ada`** and remove the local `v0.10.0-ada.2` test archive until future versions add external PLE / direct GGUF support or disk headroom increases.

## Open questions

- **TBD (2026-12-21):** Re-test `Strata` `STRATA_PREFILL_LAYER_MAJOR` and `--mode dflash2` on `GSQ-RCO IQ3_XXS` after upstream fixes the ≥16K `sm_89` CUDA `illegal memory access` and DFlash2 safety-check rejection.
- **TBD (2026-12-21):** Re-evaluate `Basalt-Ada` in future releases if direct GGUF or split PLE shard support lands.

## Sources

- [`Niko1221/Strata` `v0.2.37`](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) (`strata-q4-lite 0.1.89` + `strata-control 0.1.89`, verified 2026-12-21).
- [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (`adapter_config.json` + `adapter_model.safetensors`, verified 2026-12-21).
- [`KurrynDev13/Basalt-Ada` `v0.10.0-ada.2`](https://github.com/KurrynDev13/Basalt-Ada/releases/tag/v0.10.0-ada.2) (`basalt-v0.10.0-ada.2-windows-x64.zip`, verified 2026-12-21).
- Prior sessions: [`2026-12-16-qwen4-parity-vision-ngram-closure.md`](2026-12-16-qwen4-parity-vision-ngram-closure.md) · [`2026-12-15-qwen4-strata-kquants-subagent-bench.md`](2026-12-15-qwen4-strata-kquants-subagent-bench.md).
