# 2026-12-07 — GSQ-RCO IQ3_XXS E3 rerun with cpu-share

## Goal

Repeat the L3 point of the [same-day ladder](2026-12-07-qwen4-gsq-rco-tps-ladder.md)
(`--moe-cache-mib 2048` + `draft-mtp` n=2 + `moe-cache-cpu-share 0.5`) to check
whether its regression was caused by concurrent host usage during the first run.

## Method

One finite one-Trial plan (`minimum_context=102400`, `max_trials=1`,
`BATCH_SIZE=[512]`), identical configuration and engine `upstream@b12994` to
L3; only the host workload differed. run_id `95bdf4d1f3c742039c85555f67faa482`,
trial_id `c981b1aa19d4420eaf7102e128ccae64`.

## Result

| Run | TPS samples | TPS median |
|---|---|---:|
| L3, first run | 62.9193 / 49.6281 / 50.7005 | 50.7005 |
| L3, rerun | 65.9099 / 57.1854 / 58.1971 | **58.1971** |
| L2 (no cpu-share) | 60.3285 / 66.6564 / 66.3624 | 66.3624 |

The rerun is 7.5 tok/s faster than the first L3 point, consistent with some
contention during the original measurement, but still 8.2 tok/s below L2.
Both L3 runs share the same shape: a fast first sample followed by a drop,
which fits cache saturation and CPU handling of misses once the GPU cache is
full. No VRAM/Shared kill, `outcome=OK`, PPL 4.9758, configured/observed ctx
102400, empty diagnostic, elapsed 156.4 s.

## Decision

L2 (`66.3624` tok/s, cache 2048 + MTP, no cpu-share) remains the best accepted
point for this quant. Baseline was restored byte-for-byte; no config applied,
nothing committed or pushed.

## Sources

- [2026-12-07 TPS ladder](2026-12-07-qwen4-gsq-rco-tps-ladder.md) ·
  [measurement protocol](../../autoresearch/TUNING.md).
