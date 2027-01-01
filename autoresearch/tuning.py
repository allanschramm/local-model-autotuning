"""Bounded TPS x configured-context Search, independent of quality benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import statistics
import time
import urllib.request
import uuid
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

from autoresearch.core import config, fingerprint
from autoresearch.core.hardware import detect_gpu_temp_c, wait_gpu_near_idle
from autoresearch.core.llama_client import GenerationParams
from autoresearch.core.llama_runner import (
    ConfigError,
    FlagDriftError,
    LlamaServerRunner,
    NativeModelProcess,
    ServerIntent,
    assert_flags_supported,
    engine_version_tag,
    load_mode_flag,
    preflight_host_memory_for_intent,
    preflight_vram_for_intent,
    resolve_llama_perplexity,
)
from autoresearch.core.model_arch import default_models_dir
from autoresearch.core.search import SearchStrategy

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "tuning-runtime-v2"
PPL_CONTEXT = 2048
GENERATION_TOKENS = 256
GREEDY_TOKENS = 128
PREFILL_CHARS = 8192
PREFILL_GENERATION_TOKENS = 1
# Speculative acceptance depends on how predictable the text is, so one prompt
# cannot rank speculative settings. Changing any of these needs a new PROTOCOL.
WORKLOADS = {
    "code": (
        "Write a complete Python module implementing an LRU cache with per-entry expiry, "
        "followed by an A* pathfinder on a weighted grid. Include type hints and docstrings."
        "\n\n```python\n"
    ),
    "prose": (
        "Write a detailed technical essay explaining how mixture-of-experts language models "
        "trade memory bandwidth for compute, and what this means for consumer hardware."
        "\n\nEssay:\n"
    ),
    "json": (
        "Produce a JSON array of 20 fictional warehouse orders. Each object has id, customer, "
        "city, items (sku, quantity, unit_price), status and notes.\n\n```json\n"
    ),
}
DEFAULT_CONFIRMATION_PASSES = 2


def _load_prefill_prompt() -> str:
    """Fixed ~2048-token prompt from perplexity_val.txt for batched prefill timing."""
    text_file = ROOT / "data/perplexity_val.txt"
    if not text_file.is_file():
        raise FileNotFoundError(f"Missing fixed prefill text: {text_file}")
    text = text_file.read_text(encoding="utf-8")[:PREFILL_CHARS].strip()
    if not text:
        raise ValueError(f"Empty fixed prefill text: {text_file}")
    return text


def _ensure_tuning_schema(db: sqlite3.Connection) -> None:
    """Create tuning tables and idempotently add prefill columns to existing DBs."""
    db.execute(
        "CREATE TABLE IF NOT EXISTS tuning_runs (run_id TEXT PRIMARY KEY, protocol TEXT NOT NULL, plan_json TEXT NOT NULL, status TEXT NOT NULL, reference_ppl REAL, frontier_json TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS tuning_trials (trial_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, config_json TEXT NOT NULL, ctx INTEGER, tps REAL, ppl REAL, outcome TEXT NOT NULL, accepted INTEGER NOT NULL, artifact TEXT NOT NULL, prefill_tps REAL, prefill_ms REAL, prefill_tokens INTEGER)"
    )
    existing = {row[1] for row in db.execute("PRAGMA table_info(tuning_trials)")}
    for col, col_type in (
        ("prefill_tps", "REAL"),
        ("prefill_ms", "REAL"),
        ("prefill_tokens", "INTEGER"),
        ("workload_tps_json", "TEXT"),
        ("greedy_match_json", "TEXT"),
    ):
        if col not in existing:
            db.execute(f"ALTER TABLE tuning_trials ADD COLUMN {col} {col_type}")
    if "confirmation_json" not in {row[1] for row in db.execute("PRAGMA table_info(tuning_runs)")}:
        db.execute("ALTER TABLE tuning_runs ADD COLUMN confirmation_json TEXT")


def compare_greedy(reference: dict[str, list[int]], tokens: dict[str, list[int]]) -> dict:
    """Index of the first different token per workload; None means identical."""
    return {
        name: next(
            (
                i
                for i, pair in enumerate(zip(expected, tokens[name], strict=True))
                if len(set(pair)) > 1
            ),
            None,
        )
        for name, expected in reference.items()
    }


def confirmation_verdict(
    baseline_tps: list[float], candidate_tps: list[float], *, same_context: bool
) -> str:
    """A same-context gain counts only when every pass beats every Baseline pass."""
    if not same_context:
        return "context_tradeoff"
    return "confirmed" if min(candidate_tps) > max(baseline_tps) else "not_confirmed"


def measure_perplexity(intent: ServerIntent, *, log_path: Path) -> float:
    """Fixed-text PPL, with the same model-process protection as llama-server."""
    text_file = ROOT / "data/perplexity_val.txt"
    if not text_file.is_file():
        raise FileNotFoundError(f"Missing fixed PPL text: {text_file}")
    ppl_intent = replace(
        intent,
        ctx_size=PPL_CONTEXT,
        parallel=1,
        spec_type=None,
        spec_draft_n_max=0,
        spec_draft_model=None,
    )
    binary = resolve_llama_perplexity()
    cmd = [
        str(binary),
        "-m",
        str(intent.model_path),
        "-f",
        str(text_file),
        "-c",
        str(PPL_CONTEXT),
        "--chunks",
        "1",
        "-ngl",
        str(intent.ngl),
        "-t",
        str(intent.threads),
        "-b",
        str(intent.batch_size),
        "-ub",
        str(intent.ubatch_size),
        "-fa",
        intent.flash_attn,
        "-ctk",
        intent.kv_cache_k or intent.kv_cache,
        "-ctv",
        intent.kv_cache_v or intent.kv_cache,
    ]
    cmd += load_mode_flag(intent.no_mmap, intent.mlock)
    cmd += ["--no-warmup"]
    if intent.n_cpu_moe is not None:
        cmd += ["--n-cpu-moe", str(intent.n_cpu_moe)]
    if intent.threads_batch is not None:
        cmd += ["--threads-batch", str(intent.threads_batch)]
    if intent.numa is not None:
        cmd += ["--numa", intent.numa]
    assert_flags_supported(cmd, binary)
    with NativeModelProcess(ppl_intent, cmd, log_path) as child:
        code = child.wait()
        output = child.output()
        if code:
            raise RuntimeError(f"perplexity exited {code}; see {log_path}")
    final = re.search(r"Final estimate:\s*PPL\s*=\s*([^\s,]+)", output)
    chunks = re.findall(r"\[\d+\]\s*([^\s,]+)", output)
    if not final and not chunks:
        raise ValueError(f"Missing PPL estimate; see {log_path}")
    value = float(final.group(1) if final else chunks[-1])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid PPL measurement")
    return value


class TuningRunner:
    """One configuration: guarded PPL, then guarded full-context generation."""

    def __init__(
        self,
        models_dir: Path,
        *,
        logs_dir: Path | None = None,
        server_factory=LlamaServerRunner,
        perplexity=measure_perplexity,
        thermal_wait: bool = True,
    ):
        self.models_dir = Path(models_dir).resolve()
        self.logs_dir = logs_dir or ROOT / "tuning-artifacts"
        self.server_factory = server_factory
        self.perplexity = perplexity
        self.thermal_wait = thermal_wait
        self.idle = detect_gpu_temp_c() if thermal_wait else None

    def run_trial(
        self, cfg: dict[str, Any], *, minimum_context: int, tps_only: bool = False
    ) -> dict[str, Any]:
        """Measure one configuration; tps_only re-times a point already admitted by PPL."""
        started = time.monotonic()
        result = {
            "protocol": PROTOCOL,
            "outcome": "INFRA_ERROR",
            "tps": None,
            "prefill_tps": None,
            "prefill_ms": None,
            "prefill_tokens": None,
            "ppl": None,
            "ctx": cfg.get("CTX_SIZE"),
            "observed_context": None,
            "diagnostic": "",
            "samples": [],
            "workload_tps": None,
            "greedy_tokens": None,
            "prefill_sample": None,
            "config": cfg,
        }
        server = None
        try:
            intent, norm = ServerIntent.from_config(cfg, self.models_dir)
            if intent.ctx_size < minimum_context or intent.parallel != 1:
                raise ConfigError("Tuning requires CTX_SIZE >= minimum_context and PARALLEL=1")
            if intent.model_path.is_dir():
                raise ConfigError("This tuning protocol requires a GGUF/llama.cpp runtime")
            reps = int(cfg.get("TPS_REPS", 3))
            if reps < 1:
                raise ConfigError("TPS_REPS must be positive")
            ok, _, reason = preflight_vram_for_intent(intent, norm.get("vram_limit_mb"))
            if not ok:
                result.update(outcome="MODEL_REJECTED", diagnostic=reason)
                return result
            ok, _, _, reason = preflight_host_memory_for_intent(intent)
            if not ok:
                result.update(outcome="MODEL_REJECTED", diagnostic=reason)
                return result
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            tag = uuid.uuid4().hex
            wait_gpu_near_idle(idle_c=self.idle, enabled=self.thermal_wait)
            if not tps_only:
                result["ppl"] = self.perplexity(intent, log_path=self.logs_dir / f"{tag}-ppl.log")
                if not math.isfinite(result["ppl"]) or result["ppl"] <= 0:
                    raise ValueError("Missing or invalid PPL measurement")
                result["ppl_context"] = PPL_CONTEXT
                result["ppl_text_sha256"] = hashlib.sha256(
                    (ROOT / "data/perplexity_val.txt").read_bytes()
                ).hexdigest()
            with self.server_factory(
                intent,
                log_path=self.logs_dir / f"{tag}-server.log",
                vram_limit_mb=norm.get("vram_limit_mb"),
            ) as server:
                if getattr(server, "llama_server", None):
                    result["engine_build"] = engine_version_tag(server.llama_server)
                base = f"http://{intent.host}:{server.port}"

                def request(path, payload=None):
                    data = json.dumps(payload).encode() if payload is not None else None
                    req = urllib.request.Request(
                        base + path, data=data, headers={"Content-Type": "application/json"}
                    )
                    with urllib.request.urlopen(req, timeout=420) as response:
                        return json.loads(response.read())

                props = request("/props")
                observed = props.get("default_generation_settings", {}).get("n_ctx")
                if observed != intent.ctx_size or props.get("total_slots") != 1:
                    raise ValueError("Server reported a different per-slot context or slot count")
                result["observed_context"] = observed
                generation = GenerationParams(
                    temp=norm.get("temp", 0.1),
                    top_p=norm.get("top_p"),
                    top_k=norm.get("top_k"),
                    min_p=norm.get("min_p"),
                    repeat_penalty=norm.get("repeat_penalty"),
                    presence_penalty=norm.get("presence_penalty"),
                    frequency_penalty=norm.get("frequency_penalty"),
                ).to_payload()
                generation.pop("max_tokens")

                def complete(prompt: str, n_predict: int, **overrides) -> dict[str, Any]:
                    """One generation whose slot, context and completeness are verified."""
                    sample = request(
                        "/completion",
                        {
                            **generation,
                            "prompt": prompt,
                            "n_predict": n_predict,
                            "ignore_eos": True,
                            "seed": 1234,
                            "cache_prompt": False,
                            "stream": False,
                            **overrides,
                        },
                    )
                    slots = request("/slots")
                    if (
                        not isinstance(slots, list)
                        or len(slots) != 1
                        or not isinstance(slots[0], dict)
                        or type(sample.get("id_slot")) is not int
                        or slots[0].get("id") != sample.get("id_slot")
                        or slots[0].get("n_ctx") != intent.ctx_size
                    ):
                        raise ValueError("Generation slot reported a different context or slot ID")
                    if (
                        sample.get("timings", {}).get("predicted_n") != n_predict
                        or sample.get("truncated") is not False
                    ):
                        raise ValueError("Incomplete generation or context mismatch")
                    sample["observed_slot"] = {"id": slots[0]["id"], "n_ctx": slots[0]["n_ctx"]}
                    return sample

                for _ in range(reps):
                    wait_gpu_near_idle(idle_c=self.idle, enabled=self.thermal_wait)
                    for name, prompt in WORKLOADS.items():
                        sample = complete(prompt, GENERATION_TOKENS)
                        rate = sample["timings"].get("predicted_per_second")
                        if (
                            not isinstance(rate, (int, float))
                            or not math.isfinite(rate)
                            or rate <= 0
                        ):
                            raise ValueError("Invalid generation timing")
                        sample["workload"] = name
                        result["samples"].append(sample)
                result["workload_tps"] = {
                    name: statistics.median(
                        s["timings"]["predicted_per_second"]
                        for s in result["samples"]
                        if s["workload"] == name
                    )
                    for name in WORKLOADS
                }
                # Equal token counts per workload: the harmonic mean is total tokens / total time.
                result["tps"] = statistics.harmonic_mean(result["workload_tps"].values())
                if tps_only:
                    result["outcome"] = "OK"
                    return result
                greedy_tokens = {}
                for name, prompt in WORKLOADS.items():
                    tokens = complete(prompt, GREEDY_TOKENS, temperature=0, return_tokens=True).get(
                        "tokens"
                    )
                    if not isinstance(tokens, list) or len(tokens) != GREEDY_TOKENS:
                        raise ValueError("Greedy generation returned no complete token list")
                    greedy_tokens[name] = tokens
                result["greedy_tokens"] = greedy_tokens
                wait_gpu_near_idle(idle_c=self.idle, enabled=self.thermal_wait)
                prefill_sample = complete(_load_prefill_prompt(), PREFILL_GENERATION_TOKENS)
                p_timings = prefill_sample.get("timings", {})
                p_rate = p_timings.get("prompt_per_second")
                p_ms = p_timings.get("prompt_ms")
                p_tokens = p_timings.get("prompt_n")
                if (
                    not isinstance(p_rate, (int, float))
                    or not math.isfinite(p_rate)
                    or p_rate <= 0
                    or not isinstance(p_ms, (int, float))
                    or not math.isfinite(p_ms)
                    or p_ms <= 0
                    or type(p_tokens) is not int
                    or p_tokens <= 0
                ):
                    raise ValueError("Incomplete prefill, invalid timing, or context mismatch")
                result["prefill_tps"] = float(p_rate)
                result["prefill_ms"] = float(p_ms)
                result["prefill_tokens"] = p_tokens
                result["prefill_sample"] = prefill_sample
                result["outcome"] = "OK"
        except ConfigError as exc:
            result.update(
                outcome="INVALID_CONFIG",
                diagnostic=str(exc),
                tps=None,
                prefill_tps=None,
                prefill_ms=None,
                prefill_tokens=None,
            )
        except (OSError, RuntimeError, ValueError, FlagDriftError) as exc:
            outcome = (
                "WATCHDOG_KILL"
                if "WATCHDOG_KILL" in str(exc) or "RAM_CIRCUIT_BREAKER" in str(exc)
                else "INFRA_ERROR"
            )
            result.update(
                outcome=outcome,
                diagnostic=str(exc),
                tps=None,
                prefill_tps=None,
                prefill_ms=None,
                prefill_tokens=None,
            )
        finally:
            if server is not None and (server.vram_killed or server.ram_killed):
                result.update(
                    outcome="WATCHDOG_KILL",
                    diagnostic=server.vram_kill_reason or "RAM_CIRCUIT_BREAKER",
                    tps=None,
                    prefill_tps=None,
                    prefill_ms=None,
                    prefill_tokens=None,
                )
            if result["outcome"] != "OK":
                result["workload_tps"] = None
            result["elapsed_sec"] = time.monotonic() - started
        return result


def confirm_frontier(
    baseline: dict[str, Any],
    finalists: list[dict[str, Any]],
    runner: TuningRunner,
    *,
    minimum_context: int,
    passes: int,
    directory: Path,
) -> dict[str, Any]:
    """Re-time Baseline and finalists in mirrored order (B F1 F2, F2 F1 B, ...).

    The Search times the Baseline once, first, and every candidate later, so host
    drift can look like a gain. Mirroring cancels linear drift. Search samples are
    not reused: the finalists were selected for having been fast in them.
    """
    points = [("baseline", baseline)] + [(p["trial_id"], p["config"]) for p in finalists]
    report: dict[str, Any] = {"passes": passes, "order": [], "tps": {}, "verdicts": {}}
    if not finalists or not passes:
        return report
    failures = {}
    for index in range(passes):
        for name, cfg in points if index % 2 == 0 else points[::-1]:
            if name in failures:
                continue
            trial = runner.run_trial(cfg, minimum_context=minimum_context, tps_only=True)
            (directory / f"confirm-{index}-{name}.json").write_text(
                json.dumps(trial, indent=2), encoding="utf-8"
            )
            report["order"].append(name)
            if trial["outcome"] == "OK":
                report["tps"].setdefault(name, []).append(trial["tps"])
            else:
                failures[name] = f"{trial['outcome']}: {trial['diagnostic']}"
    report["failures"] = failures
    for point in finalists:
        name = point["trial_id"]
        report["verdicts"][name] = (
            "not_measured"
            if name in failures or "baseline" in failures
            else confirmation_verdict(
                report["tps"]["baseline"],
                report["tps"][name],
                same_context=point["ctx"] == baseline["CTX_SIZE"],
            )
        )
    return report


def run_search(
    baseline: dict[str, Any], plan: dict[str, Any], runner: TuningRunner, database: Path
) -> dict[str, Any]:
    """Finite Neighbor Search; every admitted point uses one fixed PPL reference."""
    minimum = plan.get("minimum_context")
    maximum = plan.get("max_trials")
    space = plan.get("search_space")
    if (
        type(minimum) is not int
        or minimum < 1
        or type(maximum) is not int
        or maximum < 1
        or not isinstance(space, dict)
        or not space
    ):
        raise ValueError("Plan requires positive minimum_context/max_trials and a search_space")
    floor = max(minimum, int(baseline["CTX_SIZE"]))
    for name, values in space.items():
        if (
            name not in config.ENGINE_DEFAULTS
            or name not in fingerprint.SERVER_ENGINE_KEYS
            or not isinstance(values, list)
            or not values
        ):
            raise ValueError(f"Invalid engine Search Space: {name}")
        if name == "CTX_SIZE" and any(type(v) is not int or v < floor for v in values):
            raise ValueError("Search Space cannot reduce the Baseline or minimum context")
    passes = plan.get("confirmation_passes", DEFAULT_CONFIRMATION_PASSES)
    if type(passes) is not int or passes == 1 or passes < 0:
        raise ValueError("confirmation_passes must be 0 (off) or an integer >= 2")
    strategy = SearchStrategy(space)
    pending = deque([dict(baseline)])
    visited = set()
    front = []
    reference = None
    greedy_reference = None
    baseline_trial_id = None
    run_id = uuid.uuid4().hex
    directory = Path(database).resolve().parent / "tuning-artifacts" / run_id
    directory.mkdir(parents=True)
    with sqlite3.connect(database) as db:
        _ensure_tuning_schema(db)
        db.execute(
            "INSERT INTO tuning_runs (run_id, protocol, plan_json, status, reference_ppl, frontier_json) VALUES (?,?,?,?,?,?)",
            (run_id, PROTOCOL, json.dumps(plan), "running", None, None),
        )
        db.commit()
        while pending and len(visited) < maximum:
            cfg = pending.popleft()
            key = strategy.get_config_key(cfg)
            if key in visited:
                continue
            visited.add(key)
            trial = runner.run_trial(cfg, minimum_context=floor)
            trial_id = uuid.uuid4().hex
            if reference is None and trial["outcome"] == "OK":
                reference = trial["ppl"]
                greedy_reference = trial["greedy_tokens"]
                baseline_trial_id = trial_id
            if trial["outcome"] == "OK":
                trial["greedy_match"] = compare_greedy(greedy_reference, trial["greedy_tokens"])
            eligible = (
                trial["outcome"] == "OK"
                and reference is not None
                and trial["ppl"] <= reference * 1.01
            )
            entry = {
                "trial_id": trial_id,
                "config": cfg,
                "ctx": cfg["CTX_SIZE"],
                "tps": trial["tps"],
                "workload_tps": trial["workload_tps"],
                "greedy_match": trial.get("greedy_match"),
                "prefill_tps": trial["prefill_tps"],
                "prefill_ms": trial["prefill_ms"],
                "prefill_tokens": trial["prefill_tokens"],
                "ppl": trial["ppl"],
            }

            def dominates(a, b):
                return (
                    a["ctx"] >= b["ctx"]
                    and a["tps"] >= b["tps"]
                    and (a["ctx"] > b["ctx"] or a["tps"] > b["tps"])
                )

            joins = eligible and not any(
                dominates(p, entry) or (p["ctx"], p["tps"]) == (entry["ctx"], entry["tps"])
                for p in front
            )
            if joins:
                front = [p for p in front if not dominates(entry, p)] + [entry]
                pending.extend(
                    n.config
                    for n in sorted(
                        strategy.get_neighbors(cfg), key=lambda n: (n.changed, repr(n.new))
                    )
                )
            trial["ppl_reference"] = reference
            trial["quality_admitted"] = eligible
            artifact = directory / f"{trial_id}.json"
            artifact.write_text(json.dumps(trial, indent=2), encoding="utf-8")
            db.execute(
                "INSERT INTO tuning_trials (trial_id, run_id, config_json, ctx, tps, ppl, outcome, accepted, artifact, prefill_tps, prefill_ms, prefill_tokens, workload_tps_json, greedy_match_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    trial_id,
                    run_id,
                    json.dumps(cfg),
                    cfg["CTX_SIZE"],
                    trial["tps"],
                    trial["ppl"],
                    trial["outcome"],
                    int(eligible),
                    str(artifact),
                    trial["prefill_tps"],
                    trial["prefill_ms"],
                    trial["prefill_tokens"],
                    json.dumps(trial["workload_tps"]),
                    json.dumps(trial.get("greedy_match")),
                ),
            )
            db.execute(
                "UPDATE tuning_runs SET reference_ppl=?,frontier_json=? WHERE run_id=?",
                (reference, json.dumps(front), run_id),
            )
            db.commit()
            if trial["outcome"] in ("INFRA_ERROR", "INVALID_CONFIG") or reference is None:
                raise RuntimeError(
                    f"Tuning stopped: {trial['diagnostic'] or trial['outcome']}; evidence: {artifact}"
                )
        confirmation = confirm_frontier(
            baseline,
            [p for p in front if p["trial_id"] != baseline_trial_id],
            runner,
            minimum_context=floor,
            passes=passes,
            directory=directory,
        )
        for entry in front:
            entry["confirmation"] = (
                "baseline"
                if entry["trial_id"] == baseline_trial_id
                else confirmation["verdicts"].get(entry["trial_id"], "not_run")
            )
            selected = entry["config"]
            target = directory / f"fingerprint-{entry['trial_id']}.json"
            fingerprint.dump(
                target,
                model=selected["MODEL"],
                engine={k: v for k, v in selected.items() if k in config.ENGINE_DEFAULTS},
                sampler={k: v for k, v in selected.items() if k in config.SAMPLER_DEFAULTS},
            )
            entry["fingerprint"] = str(target)
        db.execute(
            "UPDATE tuning_runs SET status='complete',frontier_json=?,confirmation_json=? WHERE run_id=?",
            (json.dumps(front), json.dumps(confirmation), run_id),
        )
    return {
        "run_id": run_id,
        "reference_ppl": reference,
        "frontier": sorted(front, key=lambda p: p["ctx"]),
        "confirmation": confirmation,
        "trials": len(visited),
        "termination": "trial_budget"
        if any(strategy.get_config_key(c) not in visited for c in pending)
        else "neighbors_exhausted",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, required=True, help="JSON Search Space and finite Trial budget"
    )
    parser.add_argument("--db", type=Path, default=ROOT / "results.db")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    runner = TuningRunner(default_models_dir())
    print(json.dumps(run_search(config.load_config(), plan, runner, args.db), indent=2))


if __name__ == "__main__":
    main()
