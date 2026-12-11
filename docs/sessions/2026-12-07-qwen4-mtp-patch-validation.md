# 2026-12-07 — GSQ-RCO IQ3_XXS Dec 07 MTP head validation

## Goal

Check how the December 7 MTP revision changes the best measured point from the
[same-day ladder](2026-12-07-qwen4-gsq-rco-tps-ladder.md). Runtime behavior
only; task quality is out of scope.

## Artifact change

- The publisher updated only the embedded MTP layer (30 tensors, 0.49 GB) in
  the four GGUFs on 2026-12-07. The shipped `mtp-patch/patch_mtp.py` was run on
  the local `IQ3_XXS` shard 1: SHA-256 verified before, 30 tensors replaced in
  place, SHA-256 verified after against the Hub value
  `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`.
- RCO weights, token embedding, n-gram table and projector are byte-identical
  to the December 6 revision. No re-download was needed.

## Method

One finite one-Trial plan (`minimum_context=102400`, `max_trials=1`,
`BATCH_SIZE=[512]`), identical to the ladder's L2 point: `upstream@b12994`,
`LLAMA_ARG_MOE_CACHE_MIB=2048`, `draft-mtp` n=2, KV `q4_0`, batch 512 /
ubatch 128, threads 8 / 8, mmap, `--n-cpu-moe 41`, publisher samplers.
run_id `f65b246c5d634a5c8815d3b1525d9e55`,
trial_id `b9897a13f8934e0d87d1d570bd0413c8`.

## Result

| MTP head | TPS samples | TPS median | PPL |
|---|---|---:|---:|
| December 6 (previous L2) | 60.3285 / 66.6564 / 66.3624 | 66.3624 | 4.9758 |
| December 7 (this run) | 68.0504 / 76.5841 / 76.6986 | **76.5841** | 4.9758 |

+10.22 tok/s (+15.4%) over the same configuration with the older draft head.
`outcome=OK`, `accepted=1`, empty diagnostic, configured/observed context
102400, no VRAM/Shared kill, elapsed 148.6 s, fixed-reference PPL unchanged.
Evidence: `tuning-artifacts/f65b246c5d634a5c8815d3b1525d9e55/b9897a13f8934e0d87d1d570bd0413c8.json`
and its sibling Fingerprint; canonical rows in `results.db`.

The publisher's short H200 test reported 42–76% draft acceptance and 0.9–1.5×
speed with the new head; this Trial did not measure acceptance rate, so the
gain is attributed only to the head change, not to a measured acceptance delta.

## Decision

The aliased IQ3_XXS GGUF now carries the December 7 MTP revision and its
recorded TPS is updated to 76.5841. The config Fingerprint is unchanged (the
engine/sampler values are identical); the Baseline was restored byte-for-byte,
nothing committed or pushed. Prompt occupancy remained 32 tokens, so this is
not long-context retrieval evidence.

## Sources

- [2026-12-07 ladder](2026-12-07-qwen4-gsq-rco-tps-ladder.md) ·
  [GSQ-RCO card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (speculative decoding section, accessed 2026-12-07) ·
  [measurement protocol](../../autoresearch/TUNING.md).
