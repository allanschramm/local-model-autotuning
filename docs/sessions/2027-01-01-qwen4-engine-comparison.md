# 2027-01-01 — Qwen4-35B-A3B GSQ-RCO: five engines, one client

## Goal

Compare local engines on the same model, prompts and clock. The [v2 Search](2027-01-01-qwen4-tuning-runtime-v2.md) covers `llama.cpp` only.

## Setup

- 8 GB-class discrete NVIDIA GPU, Windows WDDM, 32 GB-class RAM. `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, context 102400, 4-bit KV, one slot, loopback.

| Engine | Speculation and cache |
|---|---|
| `Strata v0.2.44` (`q4_lite 0.1.94`) | MTP 3, `--kv q4_0`, `STRATA_PREFILL_LAYER_MAJOR=0`, automatic expert cache |
| `RustingStrata v1.9.1` | MTP 3, `--arena --kv q4 --chunk 2048` |
| `qwen4_fast` (`sm_89`) | DFlash2, hybrid, `--kv int4 --ple-io direct`, no VRAM reserve |
| `Betelgeuse v0.10.0` | DFlash2 batched, n_max 7, MoE cache 2816 MiB, `--load-mode none` |
| `llama.cpp` `upstream@b13735` | MTP n=2, MoE cache 3072 MiB, ubatch 512 |

## Method

- `/v1/chat/completions` over SSE, thinking off, 256 tokens. Decode TPS is `(tokens - 1) / (last chunk - first chunk)` measured by the client, not reported by the engine.
- The v2 code, prose and JSON prompts after an unmeasured pass over each. Two sampled (temp 0.99, top-p 0.95, top-k 20) and two greedy repetitions per visit. Temperature 1.0 was avoided because the `qwen4_fast` server can replace it with 0.7.
- One load per visit, ten visits in mirrored order: `qwen4_fast`, Strata, Betelgeuse, RustingStrata, `llama.cpp`, then the reverse. At least 19 GB of RAM was free before each load.
- Score: harmonic mean of per-workload medians. Prefill: one uncached prompt of about 8,626 tokens per visit.

## Results

| Engine | Code | Prose | JSON | **Sampled TPS** | Per visit | Greedy TPS | 8.6K prompt TTFT |
|---|---:|---:|---:|---:|---|---:|---:|
| **Strata** | 104.9 | 94.9 | 106.0 | **101.7** | 102.8 / 99.7 | 106.3 | **4.75 / 4.92 s** |
| RustingStrata | 68.6 | 57.0 | 61.1 | 61.8 | 61.1 / 63.1 | 64.1 | 8.15 / 8.13 s |
| `qwen4_fast` | 69.5 | 49.4 | 57.3 | 57.6 | **66.3 / 37.2** | 53.4 | 16.89 / 18.68 s |
| Betelgeuse | 60.8 | 46.1 | 61.2 | 55.1 | 55.6 / 53.1 | 59.1 | 6.03 / 5.98 s |
| `llama.cpp` | 58.7 | 48.6 | 57.6 | 54.6 | 53.4 / 55.9 | 57.5 | 18.36 / 18.05 s |

Integer-sequence greedy TPS, for contrast: Strata 144.7, Betelgeuse 114.5, `qwen4_fast` 142.1 / 48.7, RustingStrata 87.5, `llama.cpp` 79.4.

## The discarded first run

An earlier mirrored run started with about 18.8 GB free and is not used for ranking. Strata measured 19.3 TPS in one visit and 102.0 in the other. Its log explains the slow visit: the expert arena needed 18.28 GiB available, 13.79 GiB was, so it read experts from the SSD. Our RAM watchdog also ended the `llama.cpp` visit at 766 MB available.

## Findings

- Strata was about 1.6x the next engine in decode and had the lowest long-prompt TTFT. Its slowest clean sample (89.1 TPS) beat every code, prose and JSON sample from the others.
- Strata needs about 18.3 GiB available at start. Below that it still serves, at roughly a fifth of the speed.
- `qwen4_fast` was unstable in both runs, with samples from 2.8 to 83.8 TPS on real text. Its bad visit here peaked at 7,685 MiB of VRAM against 7,331 in the good one. Spill is plausible but was not measured. Even its better visit stayed below Strata.
- The integer sequence misranks engines: in its good visit `qwen4_fast` tied Strata there, and was about 35% slower on sampled text.

## Limits

- The operator later reported that a desktop automation opened a code editor and a screen recorder during testing. The time is unknown, so no sample can be attributed to it. It may have caused some slow visits, including those of `qwen4_fast`, whose instability should not be treated as an engine property without a repeat.
- Speed only. Engines generated different text, and output quality and numerical parity were not checked.
- Existing recipes were used; no engine was re-tuned here. `qwen4_fast` with a VRAM reserve was not tested.
- Short prompts for decode, one stream, one host, base model only. Cached-prefix reuse and the Swift fine-tune were not measured.
- Both runs are in `results.db`: `speed_runs` `2027-01-01-engines-2` (used here) and `2027-01-01-engines-1` (`status = 'discarded'`), with samples in `speed_samples`. Generated text, logs and the client are in the ignored `tuning-artifacts/`.
