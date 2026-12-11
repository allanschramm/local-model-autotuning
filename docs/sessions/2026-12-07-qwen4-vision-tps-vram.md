# 2026-12-07 — GSQ-RCO vision TPS and VRAM measurement

## Goal

Measure text-decode TPS and VRAM with the BF16 projector loaded, against the
same text-only recipe, using the harness's exact generation payload. Follow-up
to [the vision smoke test](2026-12-07-qwen4-vision-smoke.md).

## Method

- Two clean server starts on `upstream@b12994`, each after stopping the
  previous model (no concurrent loads on port 18080): text alias via
  `serve.cmd`, vision variant via the local wrapper adding `--mmproj`,
  `--no-mmproj-offload`, `--image-min-tokens 1024`.
- Both set `LLAMA_ARG_MOE_CACHE_MIB=2048`, no `cpu-share`. Engine: 102400 ctx,
  KV `q4_0`, `--n-cpu-moe 41`, `draft-mtp` n=2, publisher samplers.
- Generation identical to `tuning-runtime-v1`: native `/completion`, fixed
  32-token prompt, `n_predict=512`, `ignore_eos=true`, `seed=1234`,
  `cache_prompt=false`, three samples; `/slots` confirmed `n_ctx=102400`.
- VRAM: `nvidia-smi` sampled every 0.2 s (peak dedicated `used`), WDDM Shared
  GPU memory sampled via `typeperf` for the server PID. This is a direct
  probe, **not** a `tuning-runtime-v1` Trial (no thermal wait, PPL gate,
  watchdog or `results.db` row).

## Results

| Variant | TPS samples | TPS median | Idle / peak dedicated VRAM | Peak Shared |
|---|---|---:|---:|---:|
| Text only | 65.635 / 76.146 / 76.684 | **76.146** | 6510 / 6624 MB | 78 MB |
| Vision loaded | 67.435 / 70.561 / 76.951 | **70.561** | 6510 / 6624 MB | 130 MB |

Total VRAM 8188 MB. Evidence:
[`tuning-artifacts/qwen4-vision-vram/`](../../tuning-artifacts/qwen4-vision-vram/)
(`measure_text.json`, `measure_vision.json`).

## Findings

- **No dedicated VRAM cost**: idle and peak are identical (6510 → 6624 MB).
  `--no-mmproj-offload` keeps the 0.90 GB projector in host RAM; the GPU MoE
  expert cache is untouched. Shared GPU memory rises 78 → 130 MB (+52 MB),
  far below the 2048 MB Shared kill.
- TPS medians differ by −5.59 tok/s (−7.3%), but the warm samples overlap
  (76.68 text vs 76.95 vision) and both first samples are cold. With only
  three samples the difference is not a consistent regression; more reps are
  needed to claim parity or a real loss.
- The text-only median 76.146 is close to the Trial's 76.584, which sanity
  checks the direct probe against the measured `tuning-runtime-v1` point.
- Multimodal input still disables `cache_reuse` (server warning).

## Decision

Keep the vision wrapper with `--no-mmproj-offload`: vision works with no extra
dedicated VRAM. The text alias and its 76.584-point Fingerprint are unchanged.
No model server was left running after the measurements.

## Sources

- [Vision smoke test](2026-12-07-qwen4-vision-smoke.md) ·
  [MTP patch validation](2026-12-07-qwen4-mtp-patch-validation.md) ·
  [card](../models/qwen4-35b-a3b-gsq-rco.md) ·
  [protocol](../../autoresearch/TUNING.md).
