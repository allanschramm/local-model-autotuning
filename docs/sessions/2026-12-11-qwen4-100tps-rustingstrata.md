# 2026-12-11 — Qwen4-35B-A3B GSQ-RCO IQ3_XXS >100 tok/s ladder (`llama.cpp` + `RustingStrata`)

## Goal

Push decode throughput on `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`,
Dec 07 MTP revision) above 100 tok/s at **102,400 context** on an 8 GB-class
discrete NVIDIA GPU (Ada SM89, Windows WDDM) and 32 GB system RAM **without
reducing context or sacrificing precision**. Also audit alternative engines
(`Basalt`, `vLLM`, `SGLang`, `ExLlamaV3`, `ik_llama.cpp`, `Strata`,
`RustingStrata`) and quantization families (`EXL3`, `NVFP4`, `MXFP4`, `GSQ-RCO`,
`Unsloth UD`).

## Hardware and engines (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM), 32 GB system RAM,
  8 threads.
- Artifact: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (14.47 GiB,
  SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`,
  verified byte-identical against HF commit `5ad37d06` on 2026-12-11) paired
  with the BF16 n-gram shard (38.15 GiB, memory-mapped from SSD).
- Engines tested locally:
  - Prebuilt `llama.cpp` `upstream@b12994` (CUDA 13.5) and `upstream@b13171`
    (CUDA 13.5), pinned via `AUTORESEARCH_LLAMA_CPP_ROOT`. No vendor-tree edits.
  - Prebuilt `RustingStrata v1.8.2` (`RustingStudio/RustingStrata`, Windows
    x86_64 CUDA NVRTC 13.5, pure-Rust GGUF runtime).

## Method

### `llama.cpp` bounded tuning (`tuning-runtime-v1`)

- Finite one-Trial and bounded multi-Trial plans (`minimum_context=102400`,
  `CTX_SIZE=102400`, KV `q4_0/q4_0`, `-ngl 99`, `--n-cpu-moe 41`, flash
  attention on, batch 512 / ubatch 128, threads 8/8, `--load-mode mmap`,
  `LLAMA_ARG_MOE_CACHE_CPU_SHARE=""`, publisher thinking samplers).
- Fixed-reference PPL on `data/perplexity_val.txt` (2048-token chunk,
  `ppl_text_sha256=726d5f577118c3fa0951903254c3184b4eb3e54de4926d07df883eacfc4304e8`).
- TPS: median of three 512-token generations on the fixed 32-token integer
  sequence prompt (seed 1234, EOS ignored, cache reuse disabled, slot 0
  `n_ctx=102400`). Prompt occupancy was 32 tokens — allocation is **not** proof
  of long-context retrieval.

### `RustingStrata v1.8.2` direct bench (external to harness)

- `rustingstrata bench` on the identical `GSQ-RCO IQ3_XXS` GGUF, `--gpu
  --backend cuda --ctx 102400 --kv q4 --mmproj none --chunk 512 --pp 32 --tg 512
  --reps 3`, with default 512 MB VRAM margin (exact output: `--fast-cpu` and
  `--tail-skip` left off).
- Tested on both built-in prose (realistic MTP acceptance) and the exact same
  32-token integer sequence prompt via `--prompt-file` for an apples-to-apples
  throughput comparison against `tuning-runtime-v1`.

## Results

### 1. `llama.cpp` MoE cache, MTP depth, and build comparison (`results.db`)

| Engine | `MOE_CACHE_MIB` | `SPEC_DRAFT_N_MAX` | TPS samples (tok/s) | TPS median | PPL | `run_id` | Outcome |
|---|---:|---:|---|---:|---:|---|---|
| `upstream@b12994` (07/12 ref) | 2048 | 2 | 68.05 / 76.58 / 76.70 | 76.58 | 4.9758 | `f65b246c` | OK |
| `upstream@b12994` | 3072 | 2 | 74.68 / 86.11 / 86.98 | **86.11** | 4.9758 | `abd7e167` | OK |
| `upstream@b12994` | 3584 | 2 | 78.38 / 90.46 / 91.77 | **90.46** | 4.9758 | `82bbcbf5` | OK |
| `upstream@b12994` (repeat) | 3584 | 2 | 78.00 / 89.60 / 92.06 | 89.60 | 4.9758 | `ca18a1df` | OK |
| `upstream@b12994` | 3584 | 3 | 70.62 / 84.12 / 84.44 | 84.12 | 4.9758 | `ca18a1df` | OK (−5.48 vs n=2) |
| `upstream@b12994` | 3712 | 2 | — | 66.89 | 4.9758 | `1e805df1` | OK (early spill) |
| `upstream@b12994` | 4096 | 2 | — | 15.43 | 4.9758 | `3991b7d7` | OK (WDDM Shared cliff) |
| `upstream@b13171` | 3584 | 2 | — | 81.64 | 4.9928 | `a0694185` | OK (−9.7% vs b12994) |

Every Trial kept `ctx=102400`, `accepted=1`, empty diagnostic, and zero
VRAM/Shared kill.

- **Exact `llama.cpp` ceiling on 8 GB VRAM:** `3584 MiB` reaches **90.46 tok/s**
  median (92.06 warm peak) with `draft-mtp n=2` (`340/340` accepted), **+18.1%**
  over the 2026-12-07 baseline (`76.58`) with identical PPL (`4.9758`).
  `3712 MiB` begins spilling (66.89) and `4096 MiB` hits the full WDDM Shared
  cliff (15.43). For desktop multi-app headroom, `3072 MiB` (**86.11 tok/s**)
  retains ~500+ MB margin before the cliff.
- **`draft-mtp n=3` regressed on `llama.cpp`:** acceptance fell to `373/412` and
  verification overhead on RAM-offloaded experts dropped median TPS to `84.12`.
- **`upstream@b13171` regressed vs `b12994`:** `81.64` vs `90.46` tok/s (−9.7%)
  and PPL `4.9928` vs `4.9758` at identical settings. `b12994` stays pinned.

### 2. `RustingStrata v1.8.2` direct bench (same GGUF, `102400 ctx`, `kv q4`)

| Config | Prompt (32→512) | Prefill mean (tok/s) | Decode mean (min–max) | Expert hits / GPU slots | MTP accepted |
|---|---|---:|---:|---|---|
| `--chunk 512 --mtp 2` | Built-in prose | 133.3 | **62.5** (60.1–65.9) | 91.6% (3060/10496 in 3493 MB) | 457/716 (63.8%) |
| `--chunk 512 --mtp 2 --arena` | Fixed integer seq | 164.5 | **122.9** (96.1–137.6) | 94.5% (3060/10496 in 3493 MB) | 1018/1023 (99.5%) |
| `--chunk 512 --mtp 3 --arena` | Fixed integer seq | 193.8 | **139.0** (116.6–150.5) | 96.7% (3009/10496 in 3435 MB) | 1152/1152 (100.0%) |

- `RustingStrata` allocates **562 MB** for the 102,400-token `q4` KV cache and
  **214 MB** for the `--chunk 512` prefill buffer, leaving ~3.4–3.5 GB for hot
  GPU experts (~29% of all 10,496 routed experts) while keeping the default
  512 MB VRAM margin.
- Note on `--vram-margin` in `v1.8.2`: passing `--vram-margin` explicitly
  enforces the floor on every allocation after sizing expert slots, triggering
  a 1 MiB OOM error during startup. Omitting `--vram-margin` uses the 512 MB
  expert-slot margin cleanly.
- On the matched 32→512 sequence prompt, `RustingStrata v1.8.2` (`--mtp 3
  --arena`) hit **139.0 tok/s mean / 150.5 tok/s peak** (**+53.7%** over
  `llama.cpp b12994`'s `90.46` median). Note that `rustingstrata bench` runs
  outside `tuning-runtime-v1` (no harness PPL check was run inside
  `RustingStrata`; parity verification via `rustingstrata perplexity --kld-base`
  remains open).

### 3. Engine and quantization desk audit (2026-12-11)

- **Basalt (`jesdga95/basalt` `v0.7.3`):** README verified via GitHub API —
  **NVIDIA Blackwell only (`sm_120` / `sm_121`, CUDA 13)**. Incompatible with
  Ada (`sm_89`).
- **NVFP4 / MXFP4 / FP8 / AWQ / GPTQ (`IteraCompute`, `HisyamN`, `Qwen-FP8`):**
  24.6–46.9 GB weight footprints exceed 8 GB VRAM by 3×+, and Ada SM89 lacks
  native FP4 Tensor Cores (falls back to Marlin W4A16; see
  [`nvfp4-quantization.md`](../discovery/nvfp4-quantization.md)).
- **vLLM / SGLang / TensorRT-LLM / LMDeploy:** Linux/WSL2 datacenter runtimes
  expecting full weight residency in VRAM (24–80 GB+); impractical for 35B MoE
  on 8 GB Windows.
- **ExLlamaV3 (`v1.7.0+`, `turboderp/Qwen4-35B-A3B-exl3`):** supports Qwen4,
  but static offload on 8 GB VRAM lacks dynamic hot-expert caching and suffers
  PCIe/MTP contention (*external / unverified on this rig*).
- **`GSQ-RCO` quality reference (ISTA-DASLab, *external / unverified on this
  rig*):** `IQ3_XXS` (3.25 bpw, 14.03 GB) reports 84.59 task average across
  AIME25 / GPQA-D / LiveCodeBench v6 (**99.6% of BF16's 84.97**), ahead of
  `Q2_K_XL` (97.7%) and `IQ2_S` (96.8%).
- **`gpu-unlock` (`Zagitta/gpu-unlock`):** unlocks FP16/BF16/TF32 FP32-acc
  tensor throughput (helps training / dense prefill), but quantized GGUF MoE
  decode is memory-bandwidth bound (~0% decode gain) with Windows UEFI/WDDM
  stability risk — rejected.

## Decisions

- Keep `llama.cpp` `upstream@b12994` (not `b13171`) for harness Trials and
  `llama-server` serving; use `3072 MiB` MoE cache (`86.11 tok/s`) for daily
  multi-app desktop headroom and `3584 MiB` (`90.46 tok/s`) as the maximum
  dedicated-benchmark point.
- Adopt `RustingStrata v1.8.2` (`--gpu --backend cuda --arena --ctx 102400
  --kv q4 --chunk 512 --mtp 3`) as a local fast-serving runtime option for the
  existing `GSQ-RCO IQ3_XXS` GGUF.
- Baseline (`autoresearch/core/config.py`) left untouched by the tuning runs.

## Open questions

- **TBD (2026-12-11):** verify `RustingStrata v1.8.2` logit/PPL parity against
  `llama.cpp b12994` on `data/perplexity_val.txt` using
  `rustingstrata perplexity --kld-base`.
- **TBD (2026-12-11):** measure `RustingStrata` decode throughput at deep
  prompt occupancy (e.g. 32K / 64K filled tokens) and with the BF16 vision
  projector loaded.
- **TBD (2026-12-11):** test `ISTA-DASLab` `ngram-Q8_0.gguf` (added 2026-12-08)
  vs `ngram-BF16.gguf` for PPL parity and ~19 GB SSD savings.

## Sources

- [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (commit `5ad37d06`, accessed 2026-12-11).
- [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)
  `v1.8.2` release and `docs/MODELS.md`, accessed 2026-12-11.
- [jesdga95/basalt](https://github.com/jesdga95/basalt) `v0.7.3` README
  (Blackwell-only requirement), accessed 2026-12-11.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) releases `b12994`
  and `b13171`, accessed 2026-12-11.
- Prior local sessions:
  [`2026-12-07-qwen4-mtp-patch-validation.md`](2026-12-07-qwen4-mtp-patch-validation.md) ·
  [`2026-12-07-qwen4-gsq-rco-tps-ladder.md`](2026-12-07-qwen4-gsq-rco-tps-ladder.md) ·
  [`2026-12-04-qwen4-runtime-validation.md`](2026-12-04-qwen4-runtime-validation.md).
