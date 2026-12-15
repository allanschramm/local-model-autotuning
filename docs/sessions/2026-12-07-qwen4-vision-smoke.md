# 2026-12-07 — GSQ-RCO IQ3_XXS vision smoke test

## Goal

Add image input to the measured IQ3_XXS text recipe **without changing the
text alias or its Fingerprint**, and verify it works. Runtime behavior only;
task quality is out of scope.

## Why this is not a tuning Trial

`tuning-runtime-v1` has no `MMPROJ` engine key and its TPS protocol sends a
fixed 32-token text prompt, so a bounded Trial cannot express `--mmproj` or
exercise an image. `model-up` also cannot: the Fingerprint's
`SERVER_ENGINE_KEYS` has no projector keys and `model_up.py` ignores YAML
`flags:` (ADR 0014). The validation here is therefore a direct server smoke
test of the exact measured command plus the projector flags.

## Setup

- Downloaded `mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB) beside the existing
  IQ3_XXS shards.
- Local-only wrapper (`vision_up.py` + `vision-up.cmd`) calls
  `scripts.model_up.build_command` to obtain the measured Fingerprint flags,
  then appends `--mmproj <path> --no-mmproj-offload --image-min-tokens 1024`,
  changes the served model id, sets `LLAMA_ARG_MOE_CACHE_MIB=2048`, clears
  `LLAMA_ARG_MOE_CACHE_CPU_SHARE`, and launches with `cwd` at the binary's
  `build-cuda/bin` (Windows DLL requirement).
- `--no-mmproj-offload` keeps the projector in host RAM so the GPU MoE expert
  cache is untouched. `--image-min-tokens 1024` follows the Qwen-VL warning in
  the server log.

## Result

Server started as a multimodal model with one 102400-token slot. A 64×64 red
PNG was sent as a base64 data URL in `/v1/chat/completions`:

| Field | Value |
|---|---|
| Answer | `Red` |
| prompt / completion tokens | 1059 / 38 |
| prompt eval | 19.7 s, ~53.8 tok/s |
| generation eval | 0.93 s for 38 tokens, ~40.0 tok/s |
| draft acceptance | 0.656 (21 of 32) |
| total | 20.6 s |

These are single-request server timings, **not** `tuning-runtime-v1` TPS, so
they are not comparable with the 76.584 tok/s text point. Server warnings:
`cache_reuse is not supported by multimodal, it will be disabled`; CPU tensor
overrides with mmap; reasoning preservation enabled by the chat template; no
API key set with CORS allowing all origins.

## Incidents

The first request returned `image input is not supported - hint: ... provide
the mmproj`. A leftover text-alias server from an earlier benchmark was still
bound to port 18080 and answered instead of the vision server. Both servers
were stopped before a clean restart; the second attempt succeeded. **Drop the
running model before loading another one on the same port.** No model server
was left running after the test.

## Decision

- Text alias and its 76.584-point Fingerprint remain unchanged.
- Vision is served through the separate local wrapper; no code change was
  needed in the tracked runtime.
- Vision-specific text-decode TPS was not measured with the projector loaded.

## Sources

- [2026-12-07 MTP patch validation](2026-12-07-qwen4-mtp-patch-validation.md) ·
  [GSQ-RCO card](../models/qwen4-35b-a3b-gsq-rco.md) ·
  [measurement protocol](../../autoresearch/TUNING.md).
