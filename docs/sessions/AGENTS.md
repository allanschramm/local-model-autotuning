# Runtime session records

## Purpose
Historical runtime-only empirical records. Mixed quality/performance originals are archived; their derived runtime excerpts are indexed separately.

## Ownership
Repository developers; parent docs/AGENTS.md.

## Local Contracts
- Completed originals are immutable except privacy/typo fixes. Keep dates, engine/configuration, measurement method, findings and errors.
- No private paths, GPU SKUs, aliases, machine inventory or operator identifiers.
- Past commands may be retired; current AGENTS.md and TUNING.md govern new execution.

## Work Guidance
- New sessions capture actual runtime evidence. Derived excerpts belong to docs/performance, not a rewritten original session.

## Verification
- Preserve measurement versus estimate and configured context versus occupancy. File/source links resolve.

## Child DOX Index
- [2027-01-01-qwen4-engine-comparison](2027-01-01-qwen4-engine-comparison.md) — Qwen4 GSQ-RCO IQ3_XXS on five engines with one client at 102,400 ctx: Strata 101.7 TPS, RustingStrata 61.8, `qwen4_fast` 57.6 (unstable), Betelgeuse 55.1, `llama.cpp` 54.6.
- [2027-01-01-qwen4-tuning-runtime-v2](2027-01-01-qwen4-tuning-runtime-v2.md) — Qwen4 GSQ-RCO IQ3_XXS `llama.cpp` recipe on v2 at 102,400 ctx: MTP n=2 51.8 TPS, n=4 43.9, off 37.3.
- [2027-01-01-tuning-runtime-v2-validation](2027-01-01-tuning-runtime-v2-validation.md) — MTP on/off A/B/B/A by workload and the first real `tuning-runtime-v2` Search with mirrored confirmation.
- [2026-12-21-qwen4-strata0189-pi-lora-basalt-ada](2026-12-21-qwen4-strata0189-pi-lora-basalt-ada.md) — Qwen4 GSQ-RCO IQ3_XXS `Strata v0.2.37` (`0.1.89`, `STRATA_PREFILL_LAYER_MAJOR=0` workaround, `2.15×` boot & `+17–26%` prefill vs `0.1.81`), `pi-adapted` F16 GGUF LoRA A/B (`llama.cpp b12994`: `+12 MiB`, `−0.38%` PPL, `−22.7%` coding-agent tokens; `RustingStrata v1.8.5`: F32 bake `+854 MB`), and `Basalt-Ada v0.10.0-ada.2` readiness/deferral.
- [2026-12-16-qwen4-parity-vision-ngram-closure](2026-12-16-qwen4-parity-vision-ngram-closure.md) — Qwen4 GSQ-RCO IQ3_XXS PPL/KLD parity (`RustingStrata v1.8.5` KLD `0.0266`, `Strata v0.2.32` greedy parity, `qwen4_fast` `--ple-direct-cache` −25% wall), `Strata v0.2.32` `--vision gpu` (`91.1 tok/s`, `7,276 MiB`), and `ngram-Q8_0` vs `ngram-BF16` (`+0.68%` PPL, `−17.88 GiB` SSD).
- [2026-12-15-qwen4-strata-kquants-subagent-bench](2026-12-15-qwen4-strata-kquants-subagent-bench.md) — Qwen4 GSQ-RCO K-quants (`Q3_K`, `Q3_K_XXS`) vs `IQ3_XXS` on `Strata v0.2.32` & `RustingStrata v1.8.5`, plus `2K→64K` prefill ladder and `1/2/4`-stream sub-agent concurrency SSE bench vs `qwen4_fast` at 102,400 ctx.
- [2026-12-14-qwen4-fast-sm89-100k](2026-12-14-qwen4-fast-sm89-100k.md) — Qwen4 GSQ-RCO IQ3_XXS `qwen4_fast` (`main`, native `sm_89`, direct GGUF + `--ple-io direct`) vs `RustingStrata v1.8.2` & `Betelgeuse v0.10.0` at 102,400 ctx (262.9 med / 265.0 peak `seq`, 133.4 / 159.1 `code`, 68.2 / 89.8 `prose`).
- [2026-12-12-qwen4-betelgeuse-dflash2](2026-12-12-qwen4-betelgeuse-dflash2.md) — Qwen4 GSQ-RCO IQ3_XXS `Betelgeuse v0.10.0` (`Sagittarius-A` DFlash2 batched) vs `RustingStrata v1.8.2` at 102,400 ctx.
- [2026-12-11-qwen4-prefill-tuning](2026-12-11-qwen4-prefill-tuning.md) — Qwen4 GSQ-RCO IQ3_XXS prefill & TTFT ladder (`llama.cpp` ubatch 128 vs 512 + `RustingStrata` chunk 512–2048/dynamic).
- [2026-12-11-qwen4-100tps-rustingstrata](2026-12-11-qwen4-100tps-rustingstrata.md) — Qwen4 GSQ-RCO IQ3_XXS >100 tok/s ladder (`llama.cpp` b12994 vs b13171 + `RustingStrata v1.8.2`) and engine/quant audit.
- [2026-12-07-qwen4-model-up-vision-aliases](2026-12-07-qwen4-model-up-vision-aliases.md) — launcher fix for all variants and the no-reasoning TPS/VRAM probe.
- [2026-12-07-qwen4-vision-tps-vram](2026-12-07-qwen4-vision-tps-vram.md) — vision TPS/VRAM measurement against the text-only recipe.
- [2026-12-07-qwen4-vision-smoke](2026-12-07-qwen4-vision-smoke.md) — vision projector smoke test and the port-collision incident.
- [2026-12-07-qwen4-mtp-patch-validation](2026-12-07-qwen4-mtp-patch-validation.md) — Dec 07 MTP head patch and the 76.58 tok/s comparison.
- [2026-12-07-qwen4-gsq-rco-e3-rerun](2026-12-07-qwen4-gsq-rco-e3-rerun.md) — E3 rerun: cpu-share 0.5 under a different host load.
- [2026-12-07-qwen4-gsq-rco-tps-ladder](2026-12-07-qwen4-gsq-rco-tps-ladder.md) — GSQ-RCO IQ3_XXS TPS ladder at 100K versus UD-Q4_K_XL.
- [2026-12-06-qwen4-gsq-rco-validation](2026-12-06-qwen4-gsq-rco-validation.md) — GSQ-RCO IQ3_XXS validation at 100K against the UD-Q4_K_XL baseline.
- [2026-12-04-qwen4-runtime-validation](2026-12-04-qwen4-runtime-validation.md) — Qwen4 Q4_K_XL validation at 100K and the sequential TPS ladder.
- [2026-11-25-inkling-runtime-comparison](2026-11-25-inkling-runtime-comparison.md) — Strata decoding smoke and experimental CUDA runtime failures.
- [2026-11-24-long-context-serving](2026-11-24-long-context-serving.md) — actual slot and prompt occupancy at 100K, client and launcher checks.
- [2026-11-23-inkling-expert-placement](2026-11-23-inkling-expert-placement.md) — looped MoE runtime and expert placement Trials.
- [2026-11-22-sensenova-loop-cuda](2026-11-22-sensenova-loop-cuda.md) — dense placement and matched CUDA runtime Trials.
- [2026-11-10-windows-memory-fit](2026-11-10-windows-memory-fit.md) — TwIL batch Search and Nemotron host-memory gates.
- [2026-10-31-tuning-only-release-smoke](2026-10-31-tuning-only-release-smoke.md) — real Windows/CUDA validation, bounded Search and release limitations.
- [2026-06-19-alias-system](2026-06-19-alias-system.md)
- [2026-06-19-whichllm-plan](2026-06-19-whichllm-plan.md)
- [2026-07-06-windows-model-up](2026-07-06-windows-model-up.md)
- [2026-08-01-turboquant-release-research](2026-08-01-turboquant-release-research.md)
- [2026-08-02-qwythos-v2-mtp-b16-vram](2026-08-02-qwythos-v2-mtp-b16-vram.md)
- [2026-08-02-qwythos-v2-mtp-n4-preflight](2026-08-02-qwythos-v2-mtp-n4-preflight.md)
- [2026-08-02-qwythos-v2-normal-100k-vram](2026-08-02-qwythos-v2-normal-100k-vram.md)
- [2026-08-02-research-gap-closure](2026-08-02-research-gap-closure.md)
- [2026-08-12-qwen36-dflash-tps](2026-08-12-qwen36-dflash-tps.md)
- [2026-08-18-qwen38-27b-rejected](2026-08-18-qwen38-27b-rejected.md)
- [2026-08-24-codacus-cache-full-offload](2026-08-24-codacus-cache-full-offload.md)
- [2026-08-24-codacus-fork-validation](2026-08-24-codacus-fork-validation.md)
- [2026-08-26-ornith-mtp-cache-ladder](2026-08-26-ornith-mtp-cache-ladder.md)
- [2026-08-31-qwen35-9b-exl3-probe](2026-08-31-qwen35-9b-exl3-probe.md)
- [2026-09-24-upstream-b11149-upgrade](2026-09-24-upstream-b11149-upgrade.md)
- [Performance extracts](../performance/README.md) — mixed-record projections.
