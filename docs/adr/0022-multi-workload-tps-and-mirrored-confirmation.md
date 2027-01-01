# ADR 0022: Multi-workload TPS and mirrored confirmation

**Status:** Accepted
**Date:** 2027-01-01
**Supersedes in part:** ADR 0020, for the single protocol the dashboard reads.

## Context

`tuning-runtime-v1` timed one prompt, an integer sequence. Draft acceptance depends on how predictable the text is: in a real A/B/B/A run, embedded MTP accepted 100% of drafts and gained 1.93x on that prompt, but 36% and 1.10x on prose ([evidence](../sessions/2027-01-01-tuning-runtime-v2-validation.md)). v1 therefore overstates speculative settings.

The Search also times the Baseline once, first, and each candidate later, so host drift can look like a gain. PPL runs without speculative decoding and cannot see its effect on output.

The paired ordering and exact-token ideas come from reviewing [FrontierRSI](https://github.com/abundant-ai/frontier-rsi). That repository publishes no license; no code was copied.

## Decision

1. `tuning-runtime-v2` times fixed code, prose and JSON prompts. The score is the harmonic mean of per-workload medians: total tokens over total time.
2. After the Search, Baseline and finalists are re-timed in mirrored order. A same-context gain is `confirmed` only when every finalist pass beats every Baseline pass. Search samples are not reused, since finalists were selected on them.
3. Greedy tokens are compared with the Baseline's as a diagnostic, never a gate. Speculation, batching, offload and KV type may legitimately change them.
4. Confirmation annotates the frontier; it does not remove points or apply a Fingerprint.
5. v1 rows stay untouched. The dashboard shows both protocols, labelled.

## Consequences

- **Positive:** speculative settings are ranked on text closer to real use, and drift is exposed.
- **Negative:** v1 and v2 TPS are not comparable; earlier speculative results need re-measurement. Confirmation adds up to `passes × (finalists + 1)` server loads beyond `max_trials`.
- **Limit:** two passes are a screen, not a significance test. With no real difference, a finalist still passes about 1 time in 6; raise `confirmation_passes` for close calls.
