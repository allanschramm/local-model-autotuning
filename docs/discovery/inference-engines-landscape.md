# High-Performance LLM Inference Engines — Architecture & Taxonomy Guide

## Executive Summary

The LLM inference engine ecosystem has matured into distinct specialized tiers based on deployment constraints (datacenter server high-concurrency vs local consumer hardware) and execution strategies (dynamic runtime vs compiled engine graph).

This guide surveys the primary inference engines, analyzing their memory managers, attention mechanisms, KV cache strategies, and hardware targets.

> Fastest-TPS on the operator host (discrete 8 GB-class NVIDIA / Windows): see [fastest-tps-inference-engine.md](./fastest-tps-inference-engine.md) — llama.cpp CUDA stays baseline; ExLlamaV3/EXL3 is the only Windows-capable raw-TPS challenger.

### Comparing engines without confusing formats

| Level | Weights | What you may claim |
| :-- | :-- | :-- |
| **Same-bytes** | Identical checkpoint on every engine that can load it (e.g. GGUF on llama.cpp and on vLLM/SGLang NVIDIA GGUF paths) | Engine difference |
| **Native-stack** | Best practical pack per engine (GGUF vs AWQ vs NVFP4, …) | Compound engine+format — label it |

vLLM/SGLang are Linux-first (WSL2/Docker on Windows). Size every pack against Baseline `VRAM_LIMIT_MB` / no-spill rules; HF multimodal 4-bit packs are often much larger than text GGUF Q4 of the same family ([quantization-cascade.md](./quantization-cascade.md) § HF vs GGUF).

---

## Quantization equivalence — the "Q4_K_M of each engine"

Q4_K_M is llama.cpp's classic 4-bit "good enough" pack: mixed 4/6-bit (attention + first/last blocks at 6-bit), ~0.1–0.15 PPL of FP16 on WikiText, 1–3% MMLU loss, ~95% of BF16 quality on 8B (**external / unverified on this rig**). GGUF-side quality cascade (UD-Q4_K_XL / UD-Q4_K_M > Q4_K_M > IQ4_XS for compression): [quantization-cascade.md](./quantization-cascade.md). Every other engine has a format filling the same niche (≈4-bit, ~1–3% quality-loss band):

| Engine | Q4_K_M-equivalent | Hardware gate | Same-bytes path? |
| :-- | :-- | :-- | :-- |
| **llama.cpp** | Q4_K_M (classic) · UD-Q4_K_XL/UD-Q4_K_M (best 4-bit) · IQ4_XS (smallest) | any (CPU→GPU) | — (native) |
| **vLLM** | AWQ W4A16 gs128 (best 4-bit quality) · GPTQ W4A16 (4/8-bit flexible) · NVFP4 W4A16 (ModelOpt) | AWQ/GPTQ SM75+ (Marlin; Conch SM80+, Machete SM90+) · NVFP4 W4A4 SM100+ / W4A16-Marlin SM75+ | GGUF via `vllm-gguf-plugin` (OOT, experimental, GPU-only) |
| **SGLang** | AWQ/GPTQ (Triton/vLLM kernels; `awq_marlin`/`gptq_marlin` CUDA-only) · torchao int4wo-128 · NVFP4 (SM100+) | matrix: [sglang-inference-engine.md](./sglang-inference-engine.md) §5.1 | GGUF (`--load-format gguf`, NVIDIA-only) |
| **TensorRT-LLM** | FP8 · NVFP4 · MXFP4 (ModelOpt) · INT4 AWQ (legacy) | compiled per-GPU; W4A4 needs Blackwell | ❌ |
| **ExLlamaV3** | EXL3 / QTIP (~4 bpw) | consumer NVIDIA, source build on Windows | ❌ (EXL3-only format) |
| **LMDeploy** | AWQ / INT4 / INT8 | NVIDIA datacenter | ❌ |
| **TGI** | GPTQ / AWQ / FP8 | datacenter | ❌ |

Best-per-engine on this repo's hardware class (discrete 8 GB-class NVIDIA, SM89):

- **llama.cpp**: UD-Q4_K_XL — repo-measured (Qwen3.5-9B-UD, gemma-4-E4B rows in `results.tsv`; cascade doc).
- **vLLM / SGLang**: AWQ (Marlin W4A16, SM75+ — runs on this GPU class) — or GGUF when a same-bytes claim is wanted (vLLM plugin experimental/under-optimized; SGLang GGUF NVIDIA-only). **NVFP4 also loads on this class via Marlin W4A16 fallback** (memory win, W4A16 speed — not native W4A4) — see [nvfp4-quantization.md](./nvfp4-quantization.md). See [vllm-quant-deep-dive.md](./vllm-quant-deep-dive.md) §5 for the SM75/SM80-usable list (GPTQ/AWQ/INT8/FP8-W8A16-Marlin/GGUF/NVFP4-Marlin; bnb = slow dequant path).
- **Native Blackwell tier** (Blackwell rig, for speed): NVFP4 **W4A4** or MXFP4 — native FP4 tensor cores, ~2.3× INT4 throughput (**external**); W4A16 is the same checkpoint without the activation-quant speed edge. FP8 W8A8 is the 8-bit tier (Q8_0-class quality), **not** a Q4 equivalent.

Quality ordering (**external / unverified on this rig**): UD-Q4_K_XL ≈ AWQ > GPTQ ≈ Q4_K_M > Q4_0. NVFP4 W4A16 sits in the AWQ band (2–4× better KLD than W4A4 from the same weights — config switch, not re-quant; NVIDIA forums 2026); NVFP4 W4A4 slightly behind INT4/AWQ on some tasks; AWQ beats GPTQ in PPL/MMLU and is more calibration-robust (AWQ paper arXiv 2306.00978; gingerlabs 2024; Microsoft Data Science guide). Caveat: one vLLM-GGUF-plugin benchmark showed GGUF worst-PPL-but-best-HumanEval among quants — GGUF path was unoptimized there; not a llama.cpp verdict (r/LocalLLaMA, 2026-05).

**TBDs (research sharpened, still open):**

- **TBD:** AWQ vs GGUF Q4_K_M quality parity **on this rig** — external evidence only; no local measurement. Falsifiable: same model, same tasks, llama.cpp Q4_K_M vs SGLang/vLLM AWQ. The blocker from issue #59 (SGLang harness path) is **resolved 2026-08-18**: `SGLangServerRunner` + `venv-sglang` (WSL2) exist and produced a `backend=sglang` row; the parity run is now executable, still unmeasured. Next missing piece: a Qwen3.8-class AWQ pack (no AWQ/GPTQ pack exists on HF for Qwen3.8-9B as of 2026-08-18 — the 2B fp16 fit is the only same-family SGLang comparison so far).
- **TBD:** SGLang `--load-format gguf` same-bytes run — support still documented (server args; NVIDIA-only) and on the SGLang 2H2026 quantization refactor roadmap (GGUF/Autoround standardization); never executed on this hardware. `venv-sglang` now exists (WSL2), so the run is executable — still unmeasured.
- **TBD:** NVFP4 Marlin fallback (W4A16) vs GGUF Q4_K_M on the 8 GB-class rig — NVFP4 *loads* (SM89 Marlin), but TPS/quality gap unmeasured. Falsifiable: `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` via `vllm --quantization modelopt_fp4` (Marlin) vs `Ornith-1.5-35B-A3B-GGUF Q4_K_M` via `llama-server`, same tasks. Native W4A4 delta still needs Blackwell.
## Technical Comparison Matrix

| Engine | Primary Memory Innovation | KV Cache Sharing Mechanism | Primary Target Hardware | Ideal Workload Pattern | Status / Lifecycle |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **vLLM** | PagedAttention (Virtual Memory Paging) | Block-level Prefix Caching | Datacenter GPUs (NVIDIA/AMD/Intel) | General Production Serving (Multi-tenant API) | Active (Production Standard) |
| **SGLang** | RadixAttention (Trie/Radix Tree) | Token-level Radix Tree Sharing | Datacenter / High-End Workstation GPUs | RAG, Agentic Multi-turn, Structured JSON | Active (Frontier Speed) |
| **TensorRT-LLM** | TensorRT Compiled Engine Graph | Static / Custom Memory Pools | NVIDIA Enterprise GPUs (H100/H200/B200) | Static High-Traffic Monolithic Models | Active (Peak Throughput) |
| **LMDeploy** | TurboMind Engine / Memory Pools | Page-based KV Allocation | NVIDIA Datacenter GPUs | High-throughput server deployment | Active |
| **llama.cpp** | Mmap / Direct CPU/GPU Offload | Static / Slot-based KV | Consumer CPUs, Apple Silicon, Consumer GPUs | Single-user local execution, Edge devices | Active (Local Standard) |
| **Colibrì** | 3-Tier Hierarchy (VRAM $\rightarrow$ RAM $\rightarrow$ NVMe) | LRU Cache + Usage Ledger (`.coli_usage`) | Consumer PCs (~25 GB RAM) | Ultra-large MoE (GLM-5.2 744B) on low RAM | Active (Streaming MoE) |
| **HorizonKV (`ashhart/HKV`)** | $O(1)$ Virtual KV (10–56 MiB GPU + NVMe Direct-I/O) | `DC-Box` sparse block index + persistent NVMe cold sessions | Apple Silicon MLX/Metal (primary); Linux CUDA MLA (`torch_mla`) | Extreme context (256K–1M) on unified memory / DeepSeek MLA servers | Active (Watchlist — no Windows/GGUF path) |
| **TGI** | Paged KV / FlashAttention | Chunked Prefix Caching | Datacenter GPUs | Legacy HuggingFace serving | Maintenance Mode |

---

## Detailed Engine Breakdown

### 1. vLLM (PagedAttention Architecture)
- **Core Mechanism**: Introduced **PagedAttention**, dividing KV cache into fixed-size physical memory blocks, eliminating external memory fragmentation and reducing internal fragmentation to under 4%.
- **Scheduling**: Continuous Batching (iteration-level scheduling) ensuring decode steps execute without waiting for full sequence completion.
- **Hardware & Architecture**: Broadest support across NVIDIA, AMD (ROCm), Intel Gaudi, and Google TPU. Supports over 400+ model architectures.
- **Quantization Support**: AWQ, GPTQ, bitsandbytes, GGUF (GPU-only), FP8/INT8/INT4 via LLM Compressor, NVFP4 via NVIDIA Model Optimizer. Full matrix: [vllm-quantization.md](./vllm-quantization.md).
- **Strengths**: Enterprise standard, robust OpenAI API server compatibility, seamless multi-GPU Tensor Parallelism (TP) and Pipeline Parallelism (PP).

### 2. SGLang (RadixAttention & Structured Decoding)
- **Core Mechanism**: Uses **RadixAttention**, organizing the KV cache as a dynamic radix tree (trie). Matches prefix tokens hierarchically rather than via discrete block chunks.
- **Optimization Strategy**: Token-level prefix reuse drastically lowers **Time to First Token (TTFT)** when multiple queries share system prompts, RAG context blocks, or multi-turn agent histories.
- **Structured Output**: Native integration with compressed finite-state machine (FSM) grammar execution for accelerated JSON/schema decoding.
- **Strengths**: Best-in-class performance for agentic coding workflows, long-context RAG pipelines, and complex prompt DAGs.
- **Deep dive**: [sglang-inference-engine.md](./sglang-inference-engine.md) — RadixAttention internals, XGrammar structured outputs, speculative decoding (EAGLE/MTP/DFlash), quantization matrix, hardware support, GGUF/Windows limits.

### 3. TensorRT-LLM (Compiled Graph & Custom Kernels)
- **Core Mechanism**: Converts PyTorch model definitions into optimized C++ **TensorRT engine graphs**, performing ahead-of-time (AOT) kernel fusion, fp8/fp4 precision selection, and custom GEMM tuning.
- **In-Flight Batching**: Highly customized C++ execution runtime with custom CUDA kernels (e.g. FlashAttention-3, XQA kernels).
- **Trade-Offs**: Requires compilation per GPU architecture and configuration. High operational setup complexity; less flexible for fast model iteration.
- **Strengths**: Industry-peak raw token throughput for fixed production models on NVIDIA hardware.

### 4. LMDeploy (TurboMind Backend)
- **Core Mechanism**: Developed by OpenMMLab, utilizing the TurboMind C++ inference engine for aggressive memory allocation and fused matrix multiplications.
- **Quantization Support**: Native support for AWQ, INT4, and INT8 weight-only and KV-cache quantization.
- **Strengths**: Extremely low latency and high concurrency serving on NVIDIA H100/A100 clusters with minimal memory overhead.

### 5. llama.cpp (Cross-Platform & Edge Execution)
- **Core Mechanism**: Pure C/C++ engine utilizing custom GGUF quantization formats (Q4_K_M, IQ3_XS, etc.).
- **Hardware Agnostic**: Runs across x86 CPU (AVX2/AVX-512/AMX), ARM (NEON), Apple Silicon (Metal), NVIDIA (CUDA), AMD (HIP), and Vulkan.
- **Local Autotuning Target**: The core backend engine integrated into `local-model-autotuning` via `llama-server` and `llama-cli`. Default Search path is **upstream** `llama.cpp` (MoE: `--n-cpu-moe`). Arch forks only when required by the GGUF.
- **Related fork (not default):** [Randozart/VITRIOL](https://github.com/Randozart/VITRIOL) — page-locked host experts + GPU PCIe DMA (+ optional Chimera CUDA/Vulkan). Study notes: [vitriol-technique.md](vitriol-technique.md).

### 5.1 The `llama.cpp` Fork & Distribution Ecosystem

The `llama.cpp` ecosystem includes distinct classes of forks and distributions, ranging from user-facing GUI wrappers to deep architectural and kernel experiments. The matrix below benchmarks four prominent projects against the requirements of autonomous tuning on consumer 8 GB-class hardware:

| Project | Primary Focus | Architecture & Backend | KV Cache & Speculative Tech | 8 GB Hardware Relevance | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[LostRuins/koboldcpp](https://github.com/LostRuins/koboldcpp)** | Turn-key consumer app / WebUI | Standard `llama.cpp` CUDA/Vulkan/Metal + Python server wrapper | Context Shift (sliding KV cache recycling), Smart Context | Identical kernel TPS ceiling; adds process wrapper overhead | **Wrapper — No TPS gain** |
| **[antimatter15/alpaca.cpp](https://github.com/antimatter15/alpaca.cpp)** | Early historical prototype (March 2023) | Pre-GGUF / Pre-GGJT `.bin`, CPU-only AVX2 | None (hardcoded Alpaca instruction prompt template) | Obsolete; lacks CUDA, GGUF, modern quants, RoPE, MoE | **Dead end (Historical artifact)** |
| **[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)** | Low-bit KV cache compression | `llama.cpp` fork + custom WHT / Polar Quant kernels | `turbo2`, `turbo3`, `turbo4` (2–4 bit KV), Asymmetric KV (`q8_0`/`turbo3`) | Fits 65k–131k ctx on tight VRAM; ~5–10% decode TPS penalty | **Specialized niche (High ctx only)** |
| **[Anbeeld/beellama.cpp](https://github.com/Anbeeld/beellama.cpp)** | Experimental performance & speculative decoding | Aggressive `llama.cpp` fork + DFlash drafter / TCQ | KVarN, KV precision tail, DFlash, CopySpec, TCQ (`turbo3_tcq`) | Measured: -20% baseline TPS, DFlash collapses (3.3 TPS), server crashes | **Measured dead end on 8 GB** |
| **[Betelgeuse-AI/Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse)** | Out-of-core MoE + DFlash2 + BasinKV | `llama.cpp` fork (`sm_86` CUDA 13 Windows GGUF; native Inkling Linux-only) | BasinKV (`nvfp4`, Linux tiled QSA only), `draft-dflash2` (`--spec-verify batched`, `Sagittarius-A`) | Measured at 100K Qwen4: beats `llama.cpp b12994` (`102.2` vs `90.5` seq, `877` vs `346` pp2k), but trails `RustingStrata v1.8.2` (`139.5` seq / `88.7` code / `63.9` prose / `1647` pp2k); `BasinKV` blocked on Windows | **Measured behind RustingStrata on 8 GB Windows** |
| **[chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast)** | Dedicated Qwen4-35B-A3B native engine | Standalone C++17 + CUDA (`sm_80..120a`) / Metal 3.1; `main` loads GGUF trunk directly + Windows unpinned mmap PLE (`--ple-io direct`); text-only (no `mmproj`) | INT4/INT8/FP8/BF16 KV + QSA Top-2048 INT8-TC, 5-layer DFlash2 + Lattice-DDTree + SamLookup, HybridPrefixCache | Measured at 100K Qwen4 (`sm_89` build, 7.73 GB peak VRAM, zero WDDM spill): **262.9 med / 265.0 peak `seq`**, **133.4 / 159.1 `code`**, **68.2 / 89.8 `prose`**, **1,511 `pp2k`** — beats `RustingStrata v1.8.2` on all decode workloads; vision stays on `Strata`/`RustingStrata` ([session](../sessions/2026-12-14-qwen4-fast-sm89-100k.md)) | **Measured fastest burst text runtime on 8 GB Windows (Qwen4-only)** |
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** | Cross-vendor MoE + multimodal runtime | Native CUDA 13 / HIP / SYCL / Metal (`strata-q4-lite`); direct GGUF + `--ple-io direct` + `strata-vision` | `--kv q4_0` + `--kv-resident 16384` pinned-RAM KV streaming, `MTP 3`, opt-in `--drafting dflash2` (`v0.2.37`) | Measured `v0.2.32` (`0.1.81`) at 100K Qwen4: flat **94–104 tok/s** prose to 65K, `--vision gpu` **91.1 tok/s** ([2026-12-15](../sessions/2026-12-15-qwen4-strata-kquants-subagent-bench.md), [2026-12-16](../sessions/2026-12-16-qwen4-parity-vision-ngram-closure.md)). Measured `v0.2.37` (`0.1.89`): **2.15× faster boot (`19.8 s`)**, **+17–26% prefill (`1,969 tok/s` @ 32K)** & **+12–31% 2K/8K decode** vs `0.1.81`, **requires `STRATA_PREFILL_LAYER_MAJOR=0`** on 8 GB Ada (≥16K CUDA illegal memory access bug); DFlash2 pack rejected by Strata safety check on `IQ3_XXS` ([2026-12-21](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)); lacks GGUF `--lora` on `q4-lite` (#8232) | **Measured primary 8 GB workhorse (`0.1.89` + `LAYER_MAJOR=0`)** |
| **[RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)** | Pure-Rust zero-prepare GGUF engine | Single Windows x64 CUDA NVRTC 13.5 binary; direct GGUF + `--arena` + `--lora PATH:SCALE` (`qwen4exp`) | `--kv q4`, `MTP 3`, dynamic GPU hot-expert pool (~3.4 GB) | Measured `v1.8.5` at 100K Qwen4: **145.7 tok/s** bench, **66.8 tok/s** SSE @ 65K, KLD `0.0266` vs `llama.cpp` ([2026-12-16](../sessions/2026-12-16-qwen4-parity-vision-ngram-closure.md)); `--lora` bakes 40 attention tensors to F32 (`+854 MB` VRAM, `145 → 93 tok/s`, [2026-12-21](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)) | **Measured fallback (use `llama.cpp` for low-VRAM `--lora`)** |
| **[KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** | Ada (`sm_89`) fork of Blackwell-only `Basalt` | Native `sm_89` CUDA (`hc_fused cp.async`, NVFP4/MXFP8/MMQ prefill, wide Q4_K–Q8_0 decode, AVX2 Q6_K CPU offload), Windows x64 + Linux x64; monolithic `.basalt` pack (`convert.py` source-only) | Hybrid `--kv k8v4 --kv-resident` paged KV streaming (8–16 GB target), MTP expert LRU cache, DFlash2, vision, Windows `/v1/trim` | `v0.10.0-ada.2` `basalt doctor` passed CUDA 13.5 / Ada `sm_89` / `cuBLAS 13.0.2` on Windows x64, but prebuilt archive omits `convert.py` and requires a `~24.7 GiB` monolithic `.basalt` pack (no GGUF/external-PLE reuse; [2026-12-21](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)). Reports 300–450+ tok/s on 24 GB RTX 4090 NVFP4 (**external / unverified on this rig**) | **Deferred — wait for direct GGUF / external PLE support** |
| **[Desert Ant Labs / Ant Kernels](https://github.com/Desert-Ant-Labs/desert-ant-core)** | Proprietary cross-platform `.antk` runtime | Source-available runtime (`desert-ant-cli` / `da`, CUDA/Vulkan/Metal/WebGPU/CPU, Windows x64); proprietary `.antk` pre-packed weights (`desert-ant-labs/qwen4-35b-a3b` Silver pack) | Fused passes, custom sub-4-bit Silver/NL4 packs, native MTP/block-diffusion | Vendor claims up to 3× faster / 75% less memory vs `llama.cpp`/MLX (**external / unverified on this rig**); 35B card targets 32 GB+ memory; `.antk` lockout (no GGUF, no `--lora`, no harness path); 8 GB fit + HTTP server **TBD** | **Watchlist only — proprietary format lockout** |

#### Detailed Comparative Breakdown

1. **LostRuins/koboldcpp** ([GitHub](https://github.com/LostRuins/koboldcpp), release `v1.120` published 2026-08-29; active commits 2026-09-02; 11.6k stars):
   - *Mechanism*: Packages `llama.cpp` and `ggml` C/C++ backend, embedded Python HTTP server, and the Kobold Lite web UI into a single self-contained PyInstaller executable (`koboldcpp.exe` on Windows).
   - *Memory & Inference*: Features mature **Context Shifting** (sliding KV cache without reprocessing prompts, cutting multi-turn prompt ingestion latency by up to ~85% in chat/roleplay), Smart Context, DirectIO model loading (`--usedirectio`), combined mlock+mmap, and multimodal extensions (Stable Diffusion, Whisper, OuteTTS). Supports new architectures like Qwen3.8-Flash-Next and Ling-3.0-flash.
   - *Assessment on 8 GB rig*: Relies on stock `llama.cpp` compute kernels; generation TPS ceiling is identical to upstream `llama.server`. For automated benchmarking and search loops (Claw-Eval, LiveCodeBench), the bundled web server adds process overhead and API latency without compute gains.

2. **antimatter15/alpaca.cpp** ([GitHub](https://github.com/antimatter15/alpaca.cpp), created 2023-03-16; release `81bd894` on 2023-03-21; dormant since 2023-04-19; 10.1k stars):
   - *Mechanism*: Created in mid-March 2023 immediately following Stanford Alpaca 7B, this was the first viral fork enabling local instruction-following on personal computers.
   - *Assessment on 8 GB rig*: Entirely obsolete. Built on pre-GGUF/pre-GGJT legacy `.bin` formats (`ggml-alpaca-7b-q4.bin`), CPU-only (no GPU acceleration), hardcoded prompt formats (`### Instruction: ... ### Response:`), and primitive 4-bit quantizers. Completely superseded by upstream `llama.cpp`.

3. **TheTom/llama-cpp-turboquant** ([GitHub](https://github.com/TheTom/llama-cpp-turboquant), created 2026-03-25; release `tqp-v0.3.0` published 2026-07-12; active commits 2026-09-02; 2.3k stars; companion `TheTom/turboquant_plus`):
   - *Mechanism*: Implements Walsh-Hadamard Transform (WHT) rotation and polar quantization based on TurboQuant (ICLR 2026) to compress Key-Value caches down to 2–4 bits (`turbo2`, `turbo3`, `turbo4`). Release `tqp-v0.3.0` added DFlash speculative decoding (#201), server slot save/restore across restarts via `.ckpt` sidecars (#206; ~720x delta prefill on 100k sessions), and fused-MMA decode for `head_dim 128` (up to +69% at 131k ctx).
   - *Assessment on 8 GB rig*: Niche lever for long-context survival ([`2026-08-01-turboquant-release-research.md`](../sessions/2026-08-01-turboquant-release-research.md)). Documented best practice is asymmetric KV (`--cache-type-k q8_0 --cache-type-v turbo3`). Tradeoffs: incurs ~5–10% decode TPS overhead due to dequantization math; on GQA 8:1 models `turbo4` K-cache auto-upgrades to `q8_0` yielding negligible savings over standard `q4_0` ([`CONTEXT.md`](../../CONTEXT.md)); tested Ornith 9B @ 100k still exceeded the 7900 MB physical limit with MTP ([`2026-08-01-ornith-turboquant-100k.md`](../performance/2026-08-01-ornith-turboquant-100k.md)). Treat as an isolated external binary toolchain (`llama.cpp-releases/turboquant/tqp-v0.3.0`), not the default engine.

4. **Anbeeld/beellama.cpp** ([GitHub](https://github.com/Anbeeld/beellama.cpp), created 2026-05-05; release `v0.4.4` published 2026-08-29; active commits 2026-09-02; 1.0k stars):
   - *Mechanism*: Performance testbed tracking `llama.cpp` (base `6fdd0ac89`, ggml `0.22.0`) and implementing DFlash/DFlash2 (cross-attention feature-level speculative decoding), CopySpec (context suffix-matching speculation), KVarN (variance-normalized KV cache quantization), KV precision tail (keeping recent N tokens in FP16), TCQ, MTP multi-ubatch synchronization, and pathological reasoning-loop force-close detection.
   - *Assessment on 8 GB rig*: Measured dead end ([`2026-06-29-beellama-tcq-copyspec-dflash-iq3.md`](https://github.com/allanschramm/local-model-autotuning/blob/ea43a71f48571811ec1ba25df4ab71ed272d34f1/docs/sessions/2026-06-29-beellama-tcq-copyspec-dflash-iq3.md)). Pure inference baseline ran 20% slower than stock fork (Ornith 9B: 41.7 vs 52.2 TPS; 35B MoE: 26.2 vs 31.5 TPS). Speculative decoding collapsed under hardware constraints: DFlash on GPU dropped throughput to 3.3 TPS (draft model competed for saturated compute); DFlash CPU offload OOMed system RAM; CopySpec slowed MoE decode; TCQ (`turbo3_tcq`) crashed with HTTP 500 at 131k ctx on hybrid architectures; server suffered connection drops between benchmark rounds. Suitable primarily for 24 GB+ GPUs with compute surplus, not 8 GB budget tiers.

5. **Betelgeuse-AI/Betelgeuse** ([GitHub](https://github.com/Betelgeuse-AI/Betelgeuse), release `v0.10.0` published 2026-12-10; companion draft [`Betelgeuse-AI/sagittarius-a`](https://huggingface.co/Betelgeuse-AI/sagittarius-a), verified 2026-12-12):
   - *Mechanism*: `llama.cpp` fork focused on consumer-GPU MoE offloading with dynamic GPU expert caching (`--moe-cache-mib`), phase-aware prefill (`--prefill-ubatch`), host-backed NVFP4 KV cache (`BasinKV`: `-ctk/-ctv nvfp4`, `--kv-host-mib`), and adaptive batched DFlash2 speculative decoding (`--spec-type draft-dflash2 --spec-verify batched`). Reports up to `195.3 tok/s` peak on batched coding with `Qwen4-35B-A3B` on a 12 GB-class Linux GPU (**external / unverified on this rig**).
   - *Assessment on 8 GB rig*: Measured on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` at `102,400` ctx ([`2026-12-12-qwen4-betelgeuse-dflash2.md`](../sessions/2026-12-12-qwen4-betelgeuse-dflash2.md)). Windows CUDA 13 builds are GGUF-only (`sm_86`) and lack tiled QSA `BasinKV` support (`BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support`). With `q4_0` target/draft KV, `-ngld 99`, `--spec-draft-n-ubatch 64`, and `--load-mode none`, the clean 8 GB ceiling is `--moe-cache-mib 2816` (`3072 MiB` hits the WDDM Shared spill cliff), reaching `102.18 tok/s` (`seq`), `63.51 tok/s` (`code`), `36.88 tok/s` (`prose`), and `877.11 tok/s` (`prefill_2k`). This beats `llama.cpp b12994` (`90.46` seq / `345.64` pp2k), but trails `RustingStrata v1.8.2` (`139.5` seq / `88.7` code / `63.9` prose / `1,647.0` pp2k) across every workload because the separate 211 MiB draft model + buffers shrink the 8 GB expert pool. Re-evaluate only if Windows gains tiled QSA `BasinKV` host KV offload.

6. **Ada Lovelace (`sm_89`) Standalone Engines Survey (verified 2026-12-21):**
   - **[KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** (`v0.10.0-ada.2`, verified 2026-12-21): Community port of Blackwell-only `jesdga95/basalt` to Ada `sm_89` (Windows 10 1903+ x64 and Linux x64). Implements native `sm_89` `hc_fused cp.async` kernels, NVFP4/MXFP8/MMQ prefill, wide Q4_K–Q8_0 decode, AVX2 Q6_K CPU offload, Q4_1/Q4_0 PLE decode, hybrid `--kv k8v4 --kv-resident` paged KV streaming explicitly targeting 8–16 GB VRAM cards, MTP expert LRU cache, DFlash2, vision, and Windows memory trimming (`POST /v1/trim`). External RTX 4090 NVFP4 reports reach 300–450+ tok/s (**external / unverified on this rig**). **Checked on rig (2026-12-21, [session](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)):** `basalt.exe doctor` passed CUDA 13.5 / Ada `sm_89` / `cuBLAS 13.0.2`, but the prebuilt Windows archive omits `tools/convert/convert.py` and requires a monolithic `.basalt` pack (`Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` = `24.68 GiB`) instead of reusing our existing GGUF + PLE shard. **Deferred (TBD):** re-evaluate when future `Basalt-Ada` releases add direct GGUF or split PLE support.
   - **[Desert Ant Labs / Ant Kernels](https://github.com/Desert-Ant-Labs/desert-ant-core)** ([`desert-ant-cli`](https://github.com/Desert-Ant-Labs/desert-ant-cli), [`desert-ant-labs/qwen4-35b-a3b`](https://huggingface.co/desert-ant-labs/qwen4-35b-a3b), verified 2026-12-21): Amsterdam startup runtime executing proprietary `.antk` pre-packed models via fused hardware kernels across CUDA (Windows/Linux), Metal, Vulkan, WebGPU, and CPU (source-available license, free up to 100k MAU). Vendor claims up to 3× speedup and 75% lower memory footprint vs `llama.cpp`/MLX and publishes a `qwen4-35b-a3b` Silver sub-4-bit `.antk` pack (**external / unverified on this rig**). Caveats on an 8 GB-class Ada Windows rig: (1) proprietary `.antk` format cannot reuse the GGUF store, `tuning-runtime-v1`, or GGUF LoRAs; (2) the 35B card targets 32 GB+ memory systems (primarily benchmarked on Apple Silicon unified memory and 32 GB-class RTX 5090). **TBD (2026-12-21):** verify whether `da` (`desert-ant-cli`) supports an OpenAI-compatible HTTP server, dynamic expert offloading inside 8 GB VRAM at `102,400` ctx, and Ada `sm_89` Windows CUDA without WDDM spill.
   - **[Niko1221/Strata](https://github.com/Niko1221/Strata/releases)** (`v0.2.37` / `q4_lite 0.1.89`, measured 2026-12-21): **Measured on rig ([session](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)):** beats `0.1.81` on cold boot (`19.8 s` vs `42.6 s`, **2.15×**), prefill (`+16.7%–25.7%`, reaching **`1,969 tok/s`** at 32K and **`1,943 tok/s`** at 65K), and 2K/8K decode (`+31.2% / +11.7%` via `CpuMoeMissPool`), with **`7,145 MiB`** peak VRAM and zero WDDM spill — **mandatory workaround on 8 GB Ada:** set **`STRATA_PREFILL_LAYER_MAJOR=0`**, because the new auto-enabled layer-major prefill crashes with CUDA `illegal memory access` at ≥16K prompts. `strata drafting fetch --mode dflash2` failed Strata's own safety check on `GSQ-RCO IQ3_XXS`, so `MTP 3` stays active. **TBD (2026-12-21):** re-test `STRATA_PREFILL_LAYER_MAJOR` and `--mode dflash2` after upstream fixes.
   - **24 GB-class Ada (`sm_89`) engines (out-of-class for 8 GB VRAM, tracked for reference only):** [`T-Crypt/halocline`](https://github.com/T-Crypt/halocline) (single 24 GB-class Ada sparse/dense MoE with pinned RAM spill), [`spk-c/ninfer-all-rtx4090`](https://github.com/spk-c/ninfer-all-rtx4090) (24 GB-class Windows/Linux C++/CUDA with MTP/DFlash2/vision), and [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (C++20/CUDA NVFP4 + packed W4A16 MMA for 24–32 GB GPUs). All assume 24 GB+ VRAM budgets for primary residency (**external / unverified on this rig**).


### 6. Colibrì (Streaming MoE Runtime)
- **Core Mechanism**: Specialized zero-dependency single-file C runtime (`c/glm.c`) designed for 700B+ MoE models (GLM-5.2).
- **Storage Tiering**: Holds dense core in RAM (~9.9 GB int4) while streaming 19,456 routed experts (~370 GB int4) from NVMe SSD on demand.
- **Strengths**: Enables frontier-scale MoE execution on ~25 GB RAM consumer PCs without quality degradation.

### 7. HorizonKV (`ashhart/HKV`) — NVMe Sparse KV Virtualization (verified 2026-12-26)
- **Source & License**: [ashhart/HKV](https://github.com/ashhart/HKV) (MIT; companion Zig engine [ashhart/TensorFold](https://github.com/ashhart/TensorFold)); secondary analysis at [vramcalculator.com](https://vramcalculator.com) (accessed 2026-12-26).
- **Core Mechanism**: Bolts onto frozen models without retraining, keeping a flat `10–56 MiB` GPU KV working set and spilling cold KV blocks directly to NVMe with OS page-cache bypass (`F_NOCACHE` on macOS, `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux → `0.000 MiB` permanent host RAM retention). Indexes cold blocks with Dual-Channel Exact Min-Max + Midpoint Box Bounds (`DC-Box`), skipping ~93% of cold blocks per decode step, and persists cold sessions on NVMe for millisecond resume without re-prefill.
- **Reported Claims & Caveats** (**external / unverified on this rig**):
  - **Apple Silicon unified-memory primary target:** Headline `Qwen4-35B-A3B` 1M-token receipts (`25 GiB → 10 MiB` full-attention KV, `30.97 GiB` peak GPU, `60.4 tok/s`) come from **Apple Silicon MLX + Metal** (e.g., M5 Max unified memory). The `30.97 GiB` peak still holds model weights + fixed state; in 256K Qwen4 chat analysis (`vramcalculator.com`), total memory dropped `37.79 → 30.97 GiB` (~18% total savings, not `2560×` total VRAM).
  - **Sparse-attention & RoPE tradeoffs:** External LongBench results report `57.78%` (~`98.9%` full-KV parity) with strong NIAH/multi-hop/cross-file coding recall, but pruning ~93% of cold blocks degrades dense multi-step synthesis over large symbol sets. Frozen RoPE limits remain untouched (e.g., Llama-3.1-8B still scores `0/8` recall at 1M beyond its 128K RoPE bound). Short contexts incur sparse-indexing overhead; throughput gains appear only at long context (64K–1M) where dense KV bandwidth saturates.
  - **Backend / OS gap:** Broad dense/MoE/Qwen4 support (`horizonkv.attach`) is **MLX/macOS-only**. The PyTorch/CUDA path (`horizonkv/torch_mla.py`) is **Linux-first** (`posix_fadvise`) and scoped to **DeepSeek MLA** (`c_KV`/`k_pe`), with no `llama.cpp`/GGUF or Windows page-cache bypass path.
- **Assessment on 8 GB-class Windows / CUDA (`sm_89`) rig**: **Not applicable today (watchlist only).** At 100K ctx on `Qwen4-35B-A3B`, `Strata v0.2.37` (`--kv q4_0 --kv-resident 16384`, `7,145 MiB` peak, `94–104 tok/s` prose to 65K) and `qwen4_fast` (`7.73 GB` peak) already fit without NVMe KV paging.
- **TBD (2026-12-26):** Whether `ashhart/TensorFold` (`hkv tf` / `--horizon-kv`) or a future `llama.cpp`/Strata port ships Windows Direct-I/O + CUDA `sm_89` Qwen4 GGUF support inside 8 GB VRAM without WDDM spill. **Falsifiable experiment when available:** same Qwen4 GGUF, same 65K–256K prompts, HKV NVMe L4 on vs. `--kv q4_0` resident/pinned-RAM, measuring fixed-text PPL + NIAH/dense recall + TPS + peak VRAM/RAM.

---

## Architectural Decision Framework

```
                          [Inference Requirement]
                                     |
           +-------------------------+-------------------------+
           |                                                   |
   [Local / Edge / Consumer]                          [Datacenter / Server]
           |                                                   |
     +-----+-----+                                       +-----+-----+
     |           |                                       |           |
[MoE Stream] [General Local]                       [Prefix Heavy] [Fixed High-Traffic]
     |           |                                       |           |
 [Colibrì]   [llama.cpp]                             [SGLang]   [TensorRT-LLM]
                                                         |
                                                 [General Production]
                                                         |
                                                       [vLLM]
```

1. **Choose vLLM**: For standard enterprise deployment needing broad model support, reliable scaling, and OpenAI-compatible API endpoints.
2. **Choose SGLang**: For long-context RAG, multi-turn AI agents, or heavy prompt sharing where RadixAttention token reuse delivers 20–40% TTFT reduction.
3. **Choose TensorRT-LLM**: For maximum static hardware throughput on dedicated NVIDIA infrastructure where engine compilation cost is acceptable.
4. **Choose llama.cpp / Ollama**: For local development, Apple Silicon, CPU-only execution, or GGUF quantized model deployment.
5. **Choose Colibrì**: For streaming 700B+ MoE models on RAM-constrained consumer hardware.
