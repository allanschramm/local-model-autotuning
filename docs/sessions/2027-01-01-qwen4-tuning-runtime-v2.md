# 2027-01-01 — Qwen4-35B-A3B GSQ-RCO on `tuning-runtime-v2`

## Goal

Re-measure the `llama.cpp` Qwen4 recipe on code, prose and JSON, after [the v2 validation](2027-01-01-tuning-runtime-v2-validation.md) showed that the v1 prompt overstates MTP.

## Setup

- 8 GB-class discrete NVIDIA GPU, Windows WDDM, 32 GB-class RAM (about 21 GB free before the first load); `upstream@b13735`.
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, context 102400, KV `q4_0`, batch 512 / ubatch 512, `-ngl 99`, `--n-cpu-moe 41`, threads 8 / 8.
- `LLAMA_ARG_MOE_CACHE_MIB=3072` came from the environment. The harness does not store it in the Trial configuration.

## 1. MTP on/off by text

A/B/B/A server loads, 256 tokens, one sample per load, after a 128-token warm-up. TPS lists both loads. Samples are in `results.db` as `speed_runs` `2027-01-01-mtp-probe-qwen4`.

| Text | Sampler | MTP n=2 | Off | Acceptance |
|---|---|---:|---:|---:|
| v1 integer sequence | temp 1.0 | 41.7 / 73.6 | 45.0 / 50.8 | 100% |
| Code | temp 1.0 | 31.2 / 51.4 | 40.1 / 41.9 | 80% |
| Prose | temp 1.0 | 40.1 / 45.8 | 42.5 / 44.6 | 50% |
| JSON | temp 1.0 | 48.7 / 56.7 | 42.3 / 43.0 | 91% |
| v1 integer sequence | greedy | 78.0 / 81.6 | 53.2 / 52.3 | 100% |
| Code | greedy | 17.1 / 39.5 | 42.7 / 43.7 | 90% |
| Prose | greedy | 22.2 / 19.6 | 44.3 / 42.0 | 60% |
| JSON | greedy | 52.8 / 48.0 | 42.2 / 42.6 | 92% |

Single MTP samples swung by more than 2x with identical tokens. MTP-off samples stayed within about 13%. These rows show instability, not a reliable gain per text.

## 2. Bounded Search in `results.db`

Run `8d9615eac4cd4ed3ab612d34c4846c87`: three Trials over `SPEC_DRAFT_N_MAX` [0, 2, 4], `TPS_REPS` 3. PPL 4.9613 for every point.

| Point | Code | Prose | JSON | TPS | Prefill TPS |
|---|---:|---:|---:|---:|---:|
| **MTP n=2 (Baseline)** | 55.2 | 44.7 | 57.3 | **51.8** | 406.5 |
| MTP n=4 | 47.8 | 35.7 | 51.3 | 43.9 | 328.8 |
| MTP off | 37.1 | 39.2 | 35.7 | 37.3 | 467.7 |

Raw n=2 repetitions: code 20.4, 55.8, 55.2; prose 26.6, 44.7, 46.2; JSON 54.0, 57.3, 57.9. The first code and prose repetitions were less than half to 60% of the later ones.

The frontier kept only the Baseline, so no confirmation ran.

## Findings

- Keep MTP n=2 for sampled use: in the Search it had the highest median on every workload. This does not extend to greedy decoding. Both greedy prose samples were slower with MTP (22.2 / 19.6 against 44.3 / 42.0 TPS), so MTP off is worth testing there; two samples do not establish a winner.
- Expect about 52 TPS for mixed text from this `llama.cpp` recipe, not the 86.19 TPS recorded by v1. The engine build, generation length and host load also changed, so the whole difference cannot be attributed to the prompt.
- Early MTP generations can be much slower. Warming of the expert cache and memory-mapped pages is a plausible cause, not a tested one.

## Limits

`llama.cpp` only: the bounded harness does not drive Strata, RustingStrata or `qwen4_fast`, which earlier sessions measured as faster on this model. These results do not rank engines or describe serving on them.

The Baseline ran first and was not re-timed, so its margin over the other points is not drift-checked: v2 confirmation covers finalists that displace the Baseline, not a Baseline that wins. Section 1 and the Search disagree on the size of the MTP gain.
