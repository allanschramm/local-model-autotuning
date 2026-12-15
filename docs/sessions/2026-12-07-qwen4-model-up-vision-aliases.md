# 2026-12-07 — model-up vision aliases and no-reasoning measurement

## Goal

Make the standard launcher serve all three launch variants correctly (text
only + reasoning, vision + reasoning, vision + no reasoning), and finish the
TPS/VRAM measurement that was skipped for the no-reasoning variant.

## Problem

`model-up` served the text-only Fingerprint under a vision alias name: no
`--mmproj`, no `--no-mmproj-offload`, no `--reasoning off`. ADR 0014 makes the
Fingerprint the engine source of truth and `model_up.py` ignores alias `flags:`
precisely to avoid stale engine-flag soup, so a plain alias could not express a
projector. Local wrappers worked, but the standard launcher silently produced
the wrong configuration.

## Change

- `scripts/model_up.py` now accepts two alias keys:
  - `extra_flags:` — a whitelisted set of modality/reasoning switches
    (`--mmproj`, `--no-mmproj-offload`, `--image-min-tokens`, `--reasoning`,
    ...). `models/...` paths resolve against the repo root; the tokens are
    appended **after** the Fingerprint flags and checked by
    `assert_flags_supported`.
  - `env:` — only `LLAMA_ARG_*` keys, applied to the spawned process. This
    carries the measured 2048 MiB expert cache and explicit reasoning state
    without turning engine tuning knobs into alias flag soup.
- Both fail closed: unknown extra flags, unresolvable files, non-`LLAMA_ARG_`
  env keys and dropped upstream flags raise before spawn.
- `scripts/AGENTS.md` records the contract. Engine and sampler flags still come
  only from the Fingerprint.

## Verification (no model server started during the checks)

- `build_command` for all three aliases: text alias has no projector switches;
  both vision aliases carry `--mmproj`, `--no-mmproj-offload` and
  `--image-min-tokens 1024`; only the no-reasoning alias carries
  `--reasoning off`. All three carry `LLAMA_ARG_MOE_CACHE_MIB=2048` in `env`.
- One launch failure surfaced during verification: an empty
  `LLAMA_ARG_MOE_CACHE_CPU_SHARE` env value is parsed as `stof` and rejected by
  llama.cpp. Empty alias env values are now treated as **unset** (popped from
  the child environment) instead of passed through.
- End-to-end `model-up <alias>` launches for all three: text alias answered
  `391` with a reasoning trace and correctly rejected an image; vision +
  reasoning answered `391` / `Red` with a reasoning trace; vision + no
  reasoning answered `391` / `Red` with no `reasoning_content` (4 / 2 tokens).
  Each server was dropped before the next launch and stopped afterwards.
- `ruff check` / `ruff format --check` on `scripts/model_up.py`: clean.
- `python -m pytest tests/`: 145 passed, 2 skipped (cache-path warning only).

## No-reasoning TPS/VRAM measurement

Same direct probe as [the earlier session](2026-12-07-qwen4-vision-tps-vram.md):
three native `/completion` samples, 512 tokens, seed 1234, cache off, 100K
slot, VRAM sampled during generation. The server was dropped before starting
and stopped afterwards.

| Variant | TPS samples | TPS median | Idle / peak dedicated VRAM | Peak Shared |
|---|---|---:|---:|---:|
| Text only | 65.635 / 76.146 / 76.684 | 76.146 | 6510 / 6624 MB | 78 MB |
| Vision + reasoning | 67.435 / 70.561 / 76.951 | 70.561 | 6510 / 6624 MB | 130 MB |
| Vision, no reasoning | 66.039 / 77.055 / 75.324 | **75.324** | 6554 / 6668 MB | 130 MB |

Total VRAM 8188 MB. Evidence:
[`tuning-artifacts/qwen4-vision-vram/`](../../tuning-artifacts/qwen4-vision-vram/)
(`measure_text.json`, `measure_vision.json`, `measure_noreason.json`).

The no-reasoning variant matches text-only TPS within variance and adds only
44 MB of dedicated VRAM. The earlier 70.561 vision+reasoning median is best
read as three-sample variance, not a projector cost. These are direct probes,
not `tuning-runtime-v1` Trials (no PPL gate, thermal wait or `results.db` row).

## Decision

All three variants now launch through the standard `model-up <alias>` path.
The earlier local wrappers remain as shortcuts. No model server was left
running. Tracked code/docs changes are uncommitted.

## Sources

- [Vision smoke test](2026-12-07-qwen4-vision-smoke.md) ·
  [vision TPS/VRAM session](2026-12-07-qwen4-vision-tps-vram.md) ·
  [card](../models/qwen4-35b-a3b-gsq-rco.md) ·
  [launcher contract](../../scripts/AGENTS.md).
