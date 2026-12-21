# Advanced Inference Optimizations Guide

This guide documents advanced, high-performance optimization techniques for local LLM inference engines (such as `llama.cpp` and `vLLM`), drawing lessons from the official **Fast Gemma Challenge** (Google DeepMind & Hugging Face, 2026) and our own empirical benchmarks.

---

## 1. CUDA Graph Capture (Static Execution Graph)

For small models (e.g. Gemma-4 E4B, Qwen3.5-9B), GPU kernels execute so quickly that the **CPU overhead of launching kernels** (CUDA API call latency) becomes the primary performance bottleneck.

*   **Technique:** CUDA Graphs allow the engine to record the execution sequence of GPU kernels once during initialization and replay the entire sequence with a single launch command.
*   **Performance Impact:** Eliminates CPU-to-GPU launch latency. Can boost TPS by **15% to 40%** on small models.
*   **In `llama.cpp`:** there is **no `--cuda-graph` CLI flag** — CUDA graphs are compiled into the CUDA backend (`USE_CUDA_GRAPH`) and **enabled automatically** at runtime. Each graph is checked for compatibility (graph capture is skipped when the node mix needs it); disable via the `GGML_CUDA_DISABLE_GRAPHS` environment variable, not a flag. b10488 relaxed one over-conservative disable for `mul_mat_id` ([#26802](https://github.com/ggml-org/llama.cpp/pull/26802)). Capturing requires fixed input shapes; effective with a fixed batch size and context window during serving.

---

## 2. Memory Allocators (`tcmalloc` / `jemalloc`)

Standard Linux/Windows memory allocators (`glibc malloc` / `msvcrt`) are designed for general-purpose applications and suffer from thread lock contention when multiple CPU threads allocate memory concurrently (such as during KV cache allocation and prefill).

*   **Technique:** Replace the default system allocator with **`tcmalloc`** (Google) or **`jemalloc`** (used by FreeBSD/Rust) which use thread-local cache structures to allocate memory lock-free.
*   **Performance Impact:** Accelerates prefill speed and reduces latency spikes by **10% to 25%** under high concurrency or deep contexts.
*   **How to apply:**
    - On Linux, preload the allocator: `LD_PRELOAD=/usr/lib/libtcmalloc.so.4 ./venv/bin/python -m autoresearch.tuning --plan <plan.json>`
    - On Windows, link the binary against `tcmalloc.lib` or `jemalloc.lib` during compilation.

---

## 3. KV Cache Quantization & Centroid Top-K

As context size grows (e.g., our 65k target context), memory bandwidth becomes the main bottleneck. Loading uncompressed 16-bit keys and values (FP16) from VRAM on every step throttles generation.

*   **Technique:** Quantize the KV Cache to **8-bit (`q8_0`)** or **4-bit (`q4_0`)** formats, or use **KV Centroid Top-K** to load only the most relevant clusters of keys/values instead of the entire history.
*   **Performance Impact:** Saves **50% to 75%** of KV Cache VRAM footprint, directly translating to:
    1.  Lower VRAM memory bandwidth requirements (boosting generation speed at deep contexts).
    2.  Massive headroom to load deeper contexts (e.g., moving from 32k to 65k+ depth).
*   **In `llama.cpp`:**
    - Pass `-ctk q4_0 -ctv q4_0` to compress both keys and values.

*   **Sizing math (measured 2026-08-20, b10375, 8 GB-class):** `gguf_kv_f16_mb`
    (`autoresearch/core/model_arch.py`) returns the f16 MiB; scale by bits/16
    for the actual cache type: `q8_0 ×0.5`, `q4_0/tq4 ×0.25`, `tq2_0 ×0.125`,
    `tq1_0 ×0.0625`. Validated against Ornith-1.5-9B: f16 @65k = 4096 MiB →
    q4_0 = 1024 MiB; measured total ≈ weights 5358 MiB +
    KV 1024 MiB + residual ~1042 MiB (CUDA ctx + compute + allocator slack).
    Per-token q4 cost ≈ 16 KiB (9B), ≈10 KiB (Ornith-1.5-35B A3B, f16 @65k
    2624 MiB). Caveat: the residual is not constant — prefill scratch grows
    with ctx, so 96k on the 9B (~278 MiB margin) is spike-risky.

---

## 4. Embedding Folding (Per-Layer Embeddings)

Embedding tables are typically very large. In models with tied embeddings (where inputs and outputs share the same weight table) or large vocabulary sizes, loading the embedding layer for every token evaluation is expensive.

*   **Technique:** Fold the embedding matrix directly into the initial attention/transformer layers or compress the representation using Per-Layer Embedding (PLE) folding.
*   **Performance Impact:** Streamlines the graph, reducing memory lookup overhead during prefill.

---

## 5. CPU/GPU Offloading Bottlenecks (MoE Routing)

As discovered in our Qwen3.6-35B-A3B and Bonsai-27B speculative decoding benchmarks, neural networks (like Eagle-3 or DSpark) assume that the draft model is running on the same device and is significantly faster than the target model.

*   **The MoE / Offloading Bottleneck:**
    - When active experts are offloaded to CPU to fit in VRAM, speculative decoding forces the engine to run sequential CPU-GPU synchronization calls for every single draft token proposed.
    - This overhead completely destroys throughput (**-60% slowdown**).
*   **Actionable Rule:** Disable neural speculation (`--spec-type none`) for Mixture-of-Experts (MoE) models if experts are running on the CPU. Only use speculative decoding if **both** target and draft models fit entirely in VRAM.

### Inkling 2 Mini with experts in RAM

- Upstream added `inkling2_loop` in #32694 and corrected copies of shared host experts in #32807, both included in `b12651`. The compact relative-position bias for Flash Attention merged later in #32740. It adds the GGML primitive. Check that a candidate also routes the Inkling graph and the chosen KV type through an applicable kernel. [Model support](https://github.com/ggml-org/llama.cpp/pull/32694) · [Host copy fix](https://github.com/ggml-org/llama.cpp/pull/32807) · [Compact bias](https://github.com/ggml-org/llama.cpp/pull/32740)
- The Windows CUDA prebuilt `b12649-mix-c7059d6` packages Unsloth's banded Flash Attention, loop-aware device placement and small-batch CUDA optimizations. Its closest published hybrid measurement was 23.90 vs 19.71 tokens/s on a T4 with five blocks of experts on the CPU, `UD-Q4_K_XL` and F16 KV. The vendor's larger headline gain came from other hardware. [Release](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6) · [Vendor measurements](https://unsloth.ai/docs/models/inkling-2-mini#inference-speed)
- `--n-cpu-moe N` offloads the first N expert blocks, so `N=20` leaves the repeated blocks 6–17 in RAM. The same count of GPU-resident blocks can instead prioritize repeated experts using `--override-tensor`. Size the actual tensor placement in preflight and record the mapping with the Trial. An external 16 GiB-class run reported about 14 to 36 tokens/s with the repeated blocks on GPU, a changed microbatch and op offload disabled, at 11.8 GB VRAM. [Placement report](https://github.com/ggml-org/llama.cpp/issues/32778)
- GPU caching of host experts is promising with loop-aware fixes. An external experimental fork reported 34.1 and 32.8 tokens/s at about 1K and 4.8K prompt tokens with the same `UD-Q4_K_M`, an 8 GiB-class GPU, 32,768 configured context and multiple patches. The upstream Inkling cache has a reported correctness issue. [External performance log](https://github.com/eiselems/llama.cpp/blob/dafda2ad7/docs/inkling-perf/README.md) · [Upstream cache issue](https://github.com/ggml-org/llama.cpp/issues/32830)

The local runtime swap and expert placement Trials completed at 65,536 tokens. At 100K, the experimental fast build failed PPL and slot checks, and the Strata comparison separated the same-GGUF result from its native SQ-10 pack. An expert-cache comparison should hold the GGUF, input occupancy and slot capacity constant while checking output, PPL and placement. The vendor's 1.11× sampled DSpark gain was measured on a B200. Local Strata disabled its draft after a slower probe. [Expert placement Trials](../sessions/2026-11-23-inkling-expert-placement.md) · [Runtime comparison](../sessions/2026-11-25-inkling-runtime-comparison.md) · [DSpark integration](https://github.com/ggml-org/llama.cpp/pull/32218) · [Vendor measurements](https://unsloth.ai/docs/models/inkling-2-mini#inference-speed)

---

## 6. Optimization Decision Matrix for Local Rigs

| Hardware/Model Scenario | Recommended Engine | Essential Flags | Memory Settings |
| :--- | :--- | :--- | :--- |
| **Small Models (<10B) on GPU** | `llama.cpp` / `vLLM` | `-fa on` (CUDA graphs are automatic in llama.cpp; `GGML_CUDA_DISABLE_GRAPHS` to disable) | tcmalloc, MTP active |
| **Large Models (>20B) fully on GPU** | `llama.cpp` | `-ctk q4_0 -ctv q4_0`, `-fa on` | MTP active |
| **MoE Models with CPU expert offloading** | `llama.cpp` | `--n-cpu-moe <N>`, `--spec-type none` | Disable speculative decoding |
| **Ultra low-bit Quantization (e.g. Q1_0)** | `llama.cpp` | `--spec-type none`, `--dry-multiplier 0.8` | Disable speculative decoding, DRY active |

---

## 7. DRY Sampling Guardrails for Ultra-Low-Bit Quants

Aggressively quantized reasoning models (e.g. 1-bit to 2.5-bit quants like Q1Q/Q1Z/Q2) are prone to degenerate repetition and infinite thinking loops under default samplers.

*   **Technique:** Use Don't Repeat Yourself (DRY) sampling to apply an exponential penalty to repeated token sequences dynamically.
*   **Key Flags (`llama.cpp`):**
    - `--dry-multiplier N`: Penalty multiplier strength (default `0.0`, recommended `0.8`).
    - `--dry-base N`: Base for exponential penalty curve (default `1.75`).
    - `--dry-allowed-length N`: Allowed unpenalized repeat length (default `2`).
    - `--dry-penalty-last-n N`: History window scanned for matching prefixes (default `64`).
    - `--dry-sequence-breaker STRING`: Sequence breakers interrupting repetition matching (defaults: `\n`, `:`, `"`, `*`).

---

## 8. Reasoning Budget & Multi-Turn Preservation

When serving reasoning-capable models (e.g. Qwen3.5/3.8, DeepSeek R1-derived architectures) in automated coding or agentic loops, unbounded reasoning tokens can cause latency explosions.

*   **Technique:** Bound reasoning step length and control reasoning trace persistence across multi-turn sessions.
*   **Key Flags (`llama.cpp`):**
    - `--reasoning [on|off|auto]`: Control reasoning template activation (`-rea`).
    - `--reasoning-budget N`: Enforce a hard ceiling of $N$ thinking tokens per generation turn.
    - `--reasoning-budget-message STRING`: Custom transition injected when budget is exhausted before concluding thoughts.
    - `--reasoning-preserve` / `--no-reasoning-preserve`: Control whether thinking traces are kept in long multi-turn context or stripped to conserve KV budget.
    - `--reasoning-format [deepseek|deepseek-legacy|none]`: Structure thought output into `message.reasoning_content`.

---

## 9. Unified Dynamic KV Buffer Allocation (`-kvu`)

*   **Technique:** Allocate a single unified KV buffer shared across all sequences and slots rather than pre-partitioning fixed slot memory slices.
*   **Impact:** Minimizes VRAM memory fragmentation on multi-turn agentic workloads with variable query lengths.
*   **Flag (`llama.cpp`):** `-kvu` / `--kv-unified` (default enabled with `-np auto`).

---

## 10. Runtime LoRA & Harness Adapters (`Qwen4-35B-A3B`, verified 2026-12-21)

*   **Mechanism:** Harness adapters are lightweight LoRA checkpoints trained via RL (GRPO via TRL `AsyncGRPOTrainer`) inside a specific coding-agent harness while keeping base weights frozen. Hugging Face's [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (released Dec 2026, model soup across `low`/`high`/`xhigh` effort on the 447-task UltraTerminal hard subset) uses rank `r=32`, `α=64`, `dropout=0`, targeting **attention projections only** (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
*   **Why attention-only matters on 8 GB MoE rigs:** Because the adapter does not touch the 256 routed MoE experts or the 38.15 GiB PLE n-gram table, the runtime LoRA delta applies only to dense GPU-resident attention layers — preserving MoE expert caching and adding negligible VRAM overhead compared to full-model merges.
*   **Published efficiency claim (external / unverified on this rig):** Inside the Pi coding-agent harness (SWE-bench Pro Hard, Terminal-Bench 2.1), Hugging Face reports matching base solve accuracy (within 95% CI; e.g., ~69.3% avg@3 on SWE-bench Pro Hard at `high`) while cutting output tokens by **~19–33%** and trimming redundant tool calls ("think like high, spend like low"). Companion pre-merged GGUFs exist at [`harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF), plus community Pi adapters (`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA`, `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`).
*   **Tradeoff (harness specialization):** Because the RL reward optimizes the Pi harness's exact system prompt, tool schemas (`read`/`bash`/`edit`), and stop behavior, gains are expected inside Pi-SDK workloads, whereas general-purpose multi-client serving (non-Pi prompts/tools) may see negligible benefit or slight behavior drift and must be A/B tested before default-enabling.
*   **Engine compatibility & local measurements on 8 GB Windows (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, [2026-12-21 session](../sessions/2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md)):**
    - **Confirmed structure:** `adapter_model.safetensors` (`26.26 MB` F32) contains **80 tensors** across only the 10 full-attention layers (`3,7,11,15,19,23,27,31,35,39`, `q/k/v/o_proj`), converting cleanly to **`13.77 MB` F16 GGUF** without hitting `llama.cpp` Issue [#33843](https://github.com/ggml-org/llama.cpp/issues/33843) (linear-attention merges) or Issue [#34019](https://github.com/ggml-org/llama.cpp/issues/34019) (3D fused MoE expert LoRAs).
    - **`llama.cpp` `upstream@b12994` (recommended runtime `--lora` path):** Applies LoRA in low rank at runtime (`--lora` / `--lora-scaled`, whitelisted in `scripts/model_up.py`). Measured at `102,400` ctx (`MOE_CACHE_MIB=2560`, `draft-mtp n=2`): **PPL improved `4.9505 → 4.9319` (`−0.38%`)**, peak VRAM **`+12 MiB`** (`7,520 → 7,532 MiB`), zero TPS penalty (`seq` `77.64` vs `70.60`, coding prompt `50.33` vs `49.32 tok/s`, CUDA graphs + MTP `78.8%` acceptance intact), and **`−22.7%` fewer completion tokens** (`980` vs `1,268`) on a Pi-style coding-agent prompt.
    - **`RustingStrata v1.8.5`:** Supports GGUF `--lora PATH:SCALE` on `qwen4exp` ([`docs/LORA.md`](https://github.com/RustingStudio/RustingStrata/blob/main/docs/LORA.md)) and improved PPL (`5.2152 → 5.1278`, `−1.68%`), **but bakes all 40 attention tensors to F32 (`+854 MB` VRAM)**, shrinking GPU experts `2,527 → 1,784` and cutting `tg256` from `145.0 → 93.0 tok/s`.
    - **`Niko1221/Strata` (`q4-lite`):** Currently lacks direct projection-level GGUF `--lora` support (feature request [#8232](https://github.com/Niko1221/Strata/issues/8232); only `--loop-adapter` exists).
    - **`chenwainuo/qwen4_fast`:** No runtime GGUF `--lora` loader.
*   **Open questions:**
    - **TBD (2026-12-21):** Check whether `harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF` preserves the embedded Qwen4 MTP head and whether its quant sizes fit 8 GB VRAM @ `102,400` ctx vs runtime `--lora` on `GSQ-RCO IQ3_XXS`.
