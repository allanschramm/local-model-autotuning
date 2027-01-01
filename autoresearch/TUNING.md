# Independent Auto tuning

The bounded tuning entrypoint is `python -m autoresearch.tuning`. It imports no quality benchmark, Pi SDK, or legacy evaluation runner. Baseline remains in ignored `core/config.py`; the model, engine, and frozen sampler settings come from that file.

## Run a bounded Search

After a fresh clone, install root `requirements.txt` in the repository venv and seed the local Baseline before importing this module, including `--help`:

```powershell
Copy-Item autoresearch/core/config.py.example autoresearch/core/config.py
.\venv\Scripts\python.exe -m autoresearch.tuning --help
```

On POSIX use `cp` and `./venv/bin/python`. Keep an existing `config.py`; the seed command is for a fresh clone only. Configure its model and engine before executing a Search.

The default requirements contain tuning/runtime and local model tools only. Developer tools are in `requirements-dev.txt` and are not required for this bounded Search or its simulated E2E.

Review the portable [example plan](tuning-plan.example.json) and select the intended harness's minimum context, reachable engine values, and finite Trial budget. Context candidates must be at least the greater of the plan's minimum and the existing Baseline context. Plans cannot change the model, tune sampler settings, or optimize hardware-safety budgets/measurement policy.

```powershell
$env:AUTORESEARCH_LLAMA_CPP_ROOT = (Resolve-Path .\llama.cpp-releases\upstream\<build-mais-recente>).Path
.\venv\Scripts\python.exe -m autoresearch.tuning --plan autoresearch/tuning-plan.example.json
```

The example starts at 65536 tokens. If your Baseline targets a larger context, edit the plan to preserve that target. The command is a finite, sequential Neighbor Search; it never starts `autoloop.py`. `--db` selects the canonical SQLite file, defaulting to repo-root `results.db`. No model download, engine rebuild, automatic model selection, or cloud call occurs.

## Measurement protocol: tuning-runtime-v2

- **PPL:** fixed `data/perplexity_val.txt`, one 2048-token chunk, target model without speculative decoding. Placement/KV/load flags remain explicit and checked against the resolved perplexity binary's help. PPL is a quality guard, not a target-context throughput measurement.
- **TPS:** a monitored llama-server reserves the full candidate `CTX_SIZE` with one slot. `/props` confirms the allocation; after each native `/completion`, `/slots` must confirm the response's `id_slot` and full context. Each of the Baseline `TPS_REPS` runs fixed code, prose and JSON prompts, 256 tokens each, with EOS ignored, cache reuse disabled, and seed 1234. TPS is the harmonic mean of the per-workload medians of server-reported `predicted_per_second`, not total-token wall time. Per-workload values are kept in `workload_tps_json`: speculative gains vary strongly with the text.
- **Greedy diagnostic:** 128 temperature-0 tokens per workload are compared with the Baseline's. `greedy_match_json` stores the first different index, or `null` when identical. It never admits or rejects a point.
- **Confirmation:** after the Search, Baseline and finalists are re-timed in mirrored order (B F1 F2, F2 F1 B). Verdicts: `confirmed` (same context, every pass above every Baseline pass), `not_confirmed` (keep the Baseline unless re-measured), `context_tradeoff` (larger context, no speed claim), `not_measured` (a pass failed). Plan key `confirmation_passes` defaults to 2; `0` disables it. It covers only finalists other than the Baseline; a winning Baseline is not re-timed. This costs up to `passes × (finalists + 1)` server loads beyond `max_trials`.
- **Protocol history:** v1 timed one 512-token integer sequence. Its TPS is not comparable with v2 ([ADR 0022](../docs/adr/0022-multi-workload-tps-and-mirrored-confirmation.md)).
- **Prefill:** on the same live full-context server, one fixed prompt (`data/perplexity_val.txt[:8192]`, ~2048 tokens) runs with `n_predict=1`, `cache_prompt=False`, and slot verification. Records `prefill_tps` (`prompt_per_second`), `prefill_ms` (TTFT in ms), and `prefill_tokens` (`prompt_n`) in `tuning_trials` and `frontier_json` (additive columns; historical rows remain intact with `NULL`).
- **Context evidence:** records full configured allocation and observed prompt occupancy separately. A short prompt at a large allocation does not prove long-context retrieval or quality; that belongs to quality Benchmark tasks.
- **PPL ceiling:** the first successful Baseline measurement is the fixed reference for this Search. Every point must have finite positive measurements and PPL no more than 1% above that reference. Accepted degradation cannot compound across Neighbors.
- **Selection:** retain non-dominated TPS × context alternatives. No single scalar winner and no cross-model competition. Exploration is bounded by the supplied Search Space and Trial budget; it is not proof of a global optimum. Equal TPS/context points do not expand the frontier.

RAM, CUDA-free, dedicated/Shared VRAM, single-load, native parent lifetime, DLL environment, and teardown use the same model-process implementation as the server. PPL completes before the full-context server starts. A watchdog kill is recorded separately from a model score. Missing/nonfinite timing, context drift, or incomplete generation produces no TPS value.

## Results and selection

`tuning_runs` stores protocol, plan, reference PPL, status, the checkpointed frontier and `confirmation_json`. `tuning_trials` stores every attempted configuration, outcomes and evidence. `accepted` means admitted by the measurement/PPL constraints; the final frontier is in `tuning_runs.frontier_json`, not every admitted row.

Each Trial writes JSON under ignored `tuning-artifacts/<run-id>/`, and each final frontier point gets a portable Fingerprint file beside that evidence. The command prints every alternative and its file path. Baseline, aliases, and the existing per-model launcher Fingerprint are not automatically replaced: select the alternative appropriate for your harness before applying it with the existing Fingerprint tooling.

Infrastructure/configuration failures stop the Search after checkpointing; unfinished runs remain `running`. No row is fabricated as zero quality or merged into legacy Claw/Coding rankings. The dashboard reads tuning attempts, PPL reference and current frontier membership. Historical quality tables remain untouched and are not displayed. Quality evaluators and old autonomous/Trial entrypoints are archived outside this distribution.

## Repeatable verification

```powershell
.\venv\Scripts\python.exe scripts/test_tuning_e2e.py
```

The E2E copies only the tuning/runtime source, a public Baseline template, and fixed PPL text into a fresh directory. No Benchmark or legacy runner directories are present, and an import guard rejects them. Real HTTP, SQLite, and guarded Python child processes exercise the pipeline with simulated model/hardware adapters. The printed artifact directory retains `results.db`, trajectories, native logs and `verification.json`. This verifies software behavior, not real GPU throughput.

For a future independent repository, retain `autoresearch/core/`, `autoresearch/tuning.py`, its package initializer, fixed PPL text, public configuration template, declared Python dependencies, and locally provisioned models/runtime. Pi and benchmark datasets are not required.
