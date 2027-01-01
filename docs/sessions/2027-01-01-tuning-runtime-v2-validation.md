# 2027-01-01 — `tuning-runtime-v2` validation

## Goal

Test whether the v1 integer-sequence prompt overstates speculative decoding, then run one real Search with the v2 protocol ([ADR 0022](../adr/0022-multi-workload-tps-and-mirrored-confirmation.md)).

## Setup

- 8 GB-class discrete NVIDIA GPU, Windows WDDM, 32 GB-class RAM, normal desktop load; `upstream@b13735`.
- `unsloth/Qwen3.5-4B-MTP-GGUF`, `Qwen3.5-4B-UD-Q4_K_XL.gguf`, SHA-256 `d2bfbee4de17c74e6308a4dc750be4c2271f92ae2df1e28f5c5afa0dcdb6fccc`; embedded MTP.
- Context 65536, KV `q4_0`, batch 512 / ubatch 128, `-ngl 99`, threads 8.
- The Qwen4-35B-A3B Baseline was not measured: RAM preflight refused it (10,612 MB free, 13,516 MB needed). The guard was not bypassed.

## 1. MTP on/off by text

Four server loads in A/B/B/A order, 256 tokens, seed 1234, one sample per load. Sampled rows use temp 1.0, top-p 0.95, top-k 20. TPS lists both loads.

| Text | MTP n=2 | Off | Gain | Draft acceptance |
|---|---:|---:|---:|---:|
| v1 integer sequence | 132.4 / 131.5 | 66.9 / 69.6 | 1.93x | 100% |
| JSON | 112.9 / 116.2 | 65.4 / 72.5 | 1.66x | 81% |
| Code | 104.5 / 105.8 | 71.4 / 62.4 | 1.57x | 68% |
| Prose | 79.8 / 77.3 | 70.4 / 72.2 | 1.10x | 36% |

Greedy output was identical across reloads of the same configuration. MTP on versus off diverged at token 47 (code), 61 (prose) and 36 (JSON), but not on the sequence. Greedy MTP code ran at 110.3 and then 71.1 TPS with identical tokens, so single samples on this host can be far off.

## 2. Bounded v2 Search

Three Trials over `SPEC_DRAFT_N_MAX` [0, 2, 4], `TPS_REPS` 3, two confirmation passes. Wall time 8 min 54 s. PPL was 6.8822 for every point, as expected with PPL excluding speculation.

| Point | Code | Prose | JSON | Search TPS | Confirmation passes |
|---|---:|---:|---:|---:|---:|
| MTP n=2 (Baseline) | 98.8 | 75.0 | 110.2 | 92.2 | 96.8 / 95.6 |
| MTP off | 71.7 | 68.3 | 70.5 | 70.1 | — |
| MTP n=4 | 100.0 | 82.5 | 128.5 | 100.3 | 96.1 / 96.1 |

The Search ranked n=4 8.8% above the Baseline. Mirrored confirmation measured both at about 96 TPS: `not_confirmed`.

## Findings

- v1 overstates MTP on this model. Earlier v1 speculative results for other models need v2 measurement before comparison; the size of the effect there is unknown.
- One Baseline measurement can produce a false gain of the size tuning decisions use.
- Greedy divergence is repeatable, so it is informative, but it says nothing about quality. It stays a diagnostic.

## Limits

One small dense model, one host, two confirmation passes. The Search is in `results.db` as run `7833e388234a417bb333aa27fbc7d5b0`, and the section 1 samples as `speed_runs` `2027-01-01-mtp-probe-4b`. Both were imported after the session; JSON artifacts are in the ignored `tuning-artifacts/`.
