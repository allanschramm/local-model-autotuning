"""Bounded tuning E2E: real HTTP/SQLite, simulated model and hardware; no GPU load.

Failure modes: short-context TPS accepted as target-context TPS; non-finite or
missing timings; PPL drift accumulated across Neighbors; inferior points kept;
below-floor context; benchmark imports; simultaneous PPL/server model loads;
watchdog failures scored as success; broken native process cleanup; native CPU
commands depending on server-only attributes while selecting memory monitoring.
Runtime responses omit generation_settings.n_ctx; a mismatched actual slot must
still fail even when /props reports the requested context.
tuning-runtime-v2: predictable text hiding a slow workload in the score; a mean
or the first repetition used in place of the per-workload median; a
workload skipped or mislabelled; host drift reported as a confirmed gain; a real
gain not confirmed; a larger context judged as a speed gain; confirmation
re-running PPL or overlapping servers; a failed confirmation pass reported as a
verdict; divergent greedy output unreported; additive columns breaking an
existing v1 store.
"""

from __future__ import annotations

import importlib.abc
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get("TUNING_E2E_ISOLATED"):
    standalone = Path(tempfile.mkdtemp(prefix="tuning-standalone-"))
    shutil.copytree(
        ROOT / "autoresearch/core",
        standalone / "autoresearch/core",
        ignore=shutil.ignore_patterns("config.py", "__pycache__"),
    )
    shutil.copyfile(
        ROOT / "autoresearch/core/config.py.example", standalone / "autoresearch/core/config.py"
    )
    shutil.copyfile(ROOT / "autoresearch/__init__.py", standalone / "autoresearch/__init__.py")
    shutil.copyfile(ROOT / "autoresearch/tuning.py", standalone / "autoresearch/tuning.py")
    (standalone / "scripts").mkdir()
    shutil.copyfile(Path(__file__), standalone / "scripts/test_tuning_e2e.py")
    (standalone / "data").mkdir()
    shutil.copyfile(ROOT / "data/perplexity_val.txt", standalone / "data/perplexity_val.txt")
    completed = subprocess.run(
        [sys.executable, str(standalone / "scripts/test_tuning_e2e.py")],
        cwd=standalone,
        check=True,
        env={**os.environ, "TUNING_E2E_ISOLATED": "1"},
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        capture_output=True,
        text=True,
    )
    print(completed.stdout, end="")
    assert "Tuning E2E passed:" in completed.stdout, completed.stderr
    print(f"Standalone tuning source: {standalone}")
    raise SystemExit(0)
sys.path.insert(0, str(ROOT))


class NoBenchmarks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(("autoresearch.benchmarks", "autoresearch.runners")):
            raise AssertionError(f"Tuning imported legacy benchmark code: {fullname}")


sys.meta_path.insert(0, NoBenchmarks())
from autoresearch.core.llama_runner import NativeModelProcess, ServerIntent  # noqa: E402
from autoresearch.tuning import (  # noqa: E402
    WORKLOADS,
    TuningRunner,
    measure_perplexity,
    run_search,
)


def main() -> None:
    artifact = (
        Path(os.environ["TUNING_E2E_DIR"])
        if os.environ.get("TUNING_E2E_DIR")
        else Path(tempfile.mkdtemp(prefix="tuning-e2e-"))
    )
    artifact.mkdir(parents=True, exist_ok=True)
    if (artifact / "results.db").exists():
        raise ValueError("TUNING_E2E_DIR must be a fresh evidence directory")
    active = []
    contexts = []
    loads = []
    ppl_calls = []
    uneven_reps = dict.fromkeys(WORKLOADS, 0)
    drift = {"per_load": 0.0, "fail_from_load": None}

    class Server:
        def __init__(self, intent, **kwargs):
            self.intent = intent
            self.vram_killed = self.ram_killed = False
            self.vram_kill_reason = ""
            self.peak_vram_mb = 1024

        def __enter__(self):
            assert not active
            active.append(self)
            intent = self.intent
            loads.append(intent.batch_size)
            load = len(loads)
            if drift["fail_from_load"] is not None and load >= drift["fail_from_load"]:
                active.remove(self)
                raise RuntimeError("fixture load failure")

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/slots":
                        self.respond(
                            [
                                {
                                    "id": 0,
                                    "n_ctx": 4096 if intent.batch_size == 8192 else intent.ctx_size,
                                }
                            ]
                        )
                        return
                    body = {
                        "default_generation_settings": {"n_ctx": intent.ctx_size},
                        "total_slots": 1,
                    }
                    if intent.batch_size == 2048:
                        body["default_generation_settings"]["n_ctx"] = 4096
                    self.respond(body)

                def do_POST(self):
                    request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    assert request["n_predict"] in (256, 128, 1)
                    assert request["cache_prompt"] is False
                    contexts.append(intent.ctx_size)
                    if request["n_predict"] == 1:
                        p_rate = 320.0 + (40.0 if intent.batch_size == 256 else 0.0)
                        if intent.batch_size == 16384:
                            p_rate = math.nan
                        self.respond(
                            {
                                "generation_settings": {},
                                "id_slot": 0,
                                "timings": {
                                    "prompt_per_second": p_rate,
                                    "prompt_ms": 6400.0,
                                    "prompt_n": 2048,
                                    "predicted_per_second": 50.0,
                                    "predicted_n": 1,
                                },
                                "tokens_evaluated": 2048,
                                "truncated": False,
                            }
                        )
                        return
                    workload = next(k for k, v in WORKLOADS.items() if v == request["prompt"])
                    if request["n_predict"] == 128:
                        assert request["temperature"] == 0 and request["return_tokens"] is True
                        tokens = list(range(128))
                        if intent.batch_size == 256 and workload == "prose":
                            tokens[5] = 999
                        self.respond(
                            {
                                "id_slot": 0,
                                "timings": {"predicted_per_second": 50.0, "predicted_n": 128},
                                "tokens": tokens,
                                "truncated": False,
                            }
                        )
                        return
                    rate = (60 if intent.ctx_size == 65536 else 45) + (
                        10 if intent.batch_size == 256 else 0
                    )
                    if intent.batch_size == 4096:
                        rate = math.nan
                    if drift["per_load"]:
                        rate = 50 + drift["per_load"] * load
                    if intent.batch_size == 128:
                        rate = {"code": 120.0, "prose": 30.0, "json": 60.0}[workload]
                        rate *= (0.5, 1, 5)[uneven_reps[workload]]
                        uneven_reps[workload] += 1
                    self.respond(
                        {
                            "generation_settings": {},
                            "id_slot": 0,
                            "timings": {"predicted_per_second": rate, "predicted_n": 256},
                            "tokens_evaluated": 16,
                            "truncated": False,
                        }
                    )

                def respond(self, body):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(body).encode())

                def log_message(self, *args):
                    pass

            self.http = HTTPServer(("127.0.0.1", 0), Handler)
            self.port = self.http.server_port
            self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
            self.thread.start()
            return self

        def __exit__(self, *args):
            self.http.shutdown()
            self.http.server_close()
            self.thread.join()
            active.remove(self)

    def perplexity(intent, **kwargs):
        assert not active, "PPL and server loaded simultaneously"
        ppl_calls.append(intent.batch_size)
        return 10.11 if intent.batch_size == 1024 else 10.05 if intent.batch_size == 256 else 10.0

    baseline = {
        "MODEL": "fixture.gguf",
        "CTX_SIZE": 65536,
        "N_CPU_MOE": None,
        "N_GPU_LAYERS": 0,
        "BATCH_SIZE": 512,
        "UBATCH_SIZE": 128,
        "SPEC_DRAFT_N_MAX": 0,
        "TPS_REPS": 1,
    }
    plan = {
        "minimum_context": 65536,
        "max_trials": 20,
        "search_space": {"CTX_SIZE": [65536, 131072], "BATCH_SIZE": [256, 512, 1024]},
    }
    with (
        patch("autoresearch.tuning.preflight_vram_for_intent", return_value=(True, 1000, "")),
        patch(
            "autoresearch.tuning.preflight_host_memory_for_intent",
            return_value=(True, 1000, 2000, ""),
        ),
    ):
        runner = TuningRunner(
            artifact, server_factory=Server, perplexity=perplexity, thermal_wait=False
        )
        for unsafe_key in ("VRAM_LIMIT_MB", "RAM_WATCHDOG_RESERVE_MB"):
            try:
                run_search(
                    baseline,
                    {**plan, "search_space": {unsafe_key: [1]}},
                    runner,
                    artifact / "forbidden.db",
                )
            except ValueError:
                pass
            else:
                raise AssertionError("Search Space must not optimize hardware safety budgets")
        with sqlite3.connect(artifact / "results.db") as db:  # a populated v1 store
            db.executescript("""
                CREATE TABLE tuning_runs (run_id TEXT PRIMARY KEY, protocol TEXT NOT NULL,
                    plan_json TEXT NOT NULL, status TEXT NOT NULL, reference_ppl REAL,
                    frontier_json TEXT);
                INSERT INTO tuning_runs VALUES ('old','tuning-runtime-v1','{}','complete',9.0,'[]');
            """)
        result = run_search(baseline, plan, runner, artifact / "results.db")
        front = {(p["ctx"], p["tps"]) for p in result["frontier"]}
        assert {(c, round(t, 6)) for c, t in front} == {(65536, 70.0), (131072, 55.0)}, front
        assert all(
            p["prefill_tps"] and p["prefill_tps"] > 0 and p["prefill_tokens"] == 2048
            for p in result["frontier"]
        ), result["frontier"]
        assert result["reference_ppl"] == 10.0
        by_ctx = {p["ctx"]: p for p in result["frontier"]}
        assert by_ctx[65536]["confirmation"] == "confirmed", by_ctx[65536]
        assert by_ctx[131072]["confirmation"] == "context_tradeoff", by_ctx[131072]
        order = result["confirmation"]["order"]
        assert len(order) == 6 and order == order[::-1] and order[0] == "baseline", order
        assert len(ppl_calls) == result["trials"], "Confirmation must not re-measure PPL"
        assert by_ctx[65536]["greedy_match"] == {"code": None, "prose": 5, "json": None}

        # Slow prose must pull the score below the arithmetic mean (70) and the median (60).
        # Each workload repeats at 0.5x, 1x and 5x, so its mean and first sample are wrong.
        uneven = runner.run_trial(
            {**baseline, "BATCH_SIZE": 128, "TPS_REPS": 3}, minimum_context=65536
        )
        assert uneven["workload_tps"] == {"code": 120.0, "prose": 30.0, "json": 60.0}, uneven
        assert abs(uneven["tps"] - 360 / 7) < 1e-9, uneven["tps"]
        assert [s["workload"] for s in uneven["samples"]] == list(WORKLOADS) * 3

        # Identical configurations on a host that only gets faster over time.
        pair = {
            "minimum_context": 65536,
            "max_trials": 2,
            "search_space": {"BATCH_SIZE": [256, 512]},
        }
        drift["per_load"] = 1.0
        drifted = run_search(baseline, pair, runner, artifact / "drift.db")
        assert [p["confirmation"] for p in drifted["frontier"]] == ["not_confirmed"], drifted
        drift["fail_from_load"] = len(loads) + 4  # two Search loads, then the second confirmation
        failed = run_search(baseline, pair, runner, artifact / "failed.db")
        assert [p["confirmation"] for p in failed["frontier"]] == ["not_measured"], failed
        drift.update(per_load=0.0, fail_from_load=None)
        try:
            run_search(
                baseline, {**pair, "confirmation_passes": 1}, runner, artifact / "forbidden.db"
            )
        except ValueError:
            pass
        else:
            raise AssertionError("A single confirmation pass has no mirrored order")
        for batch in (2048, 4096, 8192, 16384):
            measurement = runner.run_trial({**baseline, "BATCH_SIZE": batch}, minimum_context=65536)
            assert measurement["outcome"] == "INFRA_ERROR", measurement
            assert measurement["tps"] is None
            assert measurement["prefill_tps"] is None
        before = len(contexts)
        rejected = runner.run_trial({**baseline, "CTX_SIZE": 4096}, minimum_context=65536)
        assert rejected["outcome"] == "INVALID_CONFIG"
        assert len(contexts) == before
    assert min(contexts) >= 65536
    assert not active
    with sqlite3.connect(artifact / "results.db") as db:
        rows = db.execute(
            "SELECT ctx,tps,ppl,accepted,prefill_tps,prefill_ms,prefill_tokens FROM tuning_trials"
        ).fetchall()
        assert db.execute(
            "SELECT protocol,reference_ppl FROM tuning_runs WHERE run_id='old'"
        ).fetchone() == ("tuning-runtime-v1", 9.0)
        assert (
            json.loads(
                db.execute(
                    "SELECT confirmation_json FROM tuning_runs WHERE run_id=?", (result["run_id"],)
                ).fetchone()[0]
            )
            == result["confirmation"]
        )
        assert all(
            set(json.loads(w)) == set(WORKLOADS) and set(json.loads(g)) == set(WORKLOADS)
            for w, g in db.execute("SELECT workload_tps_json,greedy_match_json FROM tuning_trials")
        )
        assert any(ppl > 10.1 and not accepted for _, _, ppl, accepted, *_ in rows)
        assert all(ctx >= 65536 for ctx, *_ in rows)
        assert all(
            ptps is not None and ptps > 0 and pms > 0 and ptok == 2048
            for _, _, _, _, ptps, pms, ptok in rows
        )
    # Native model lifecycle uses a tiny Python child, not an inference binary.
    intent = ServerIntent(Path("fixture.gguf"), 2048, "q4_0", "on", ngl=0)
    with (
        patch(
            "autoresearch.core.llama_runner.preflight_vram_for_intent", return_value=(True, 0, "")
        ),
        patch(
            "autoresearch.core.llama_runner.preflight_host_memory_for_intent",
            return_value=(True, 0, 1, ""),
        ),
        patch("autoresearch.core.llama_runner.resolve_vram_limit_mb", return_value=10000.0),
        patch("autoresearch.core.llama_runner.enforce_single_load"),
        patch("autoresearch.core.llama_runner.sweep_leftover_processes"),
        patch("autoresearch.core.llama_runner.ram_resident_bytes_mb", return_value=(0, "fixture")),
        patch("autoresearch.core.llama_runner.circuit_breaker.preflight_ram"),
        patch("autoresearch.core.llama_runner.circuit_breaker.start_ram_watchdog"),
    ):
        with NativeModelProcess(
            intent, [sys.executable, "-c", "print('native-child-ok')"], artifact / "native.log"
        ) as child:
            child.wait()
            assert "native-child-ok" in child.output()
        assert child._server_proc is None
        for index, output in enumerate(
            ("Final estimate: PPL = 10.05", "[1]10.0,\nFinal estimate: PPL = nan")
        ):

            def native_fixture(actual_intent, command, log_path, _output=output):
                assert "--load-mode" in command
                assert actual_intent.ctx_size == 2048
                return NativeModelProcess(
                    actual_intent, [sys.executable, "-c", f"print({_output!r})"], log_path
                )

            with (
                patch(
                    "autoresearch.tuning.resolve_llama_perplexity",
                    return_value=Path(sys.executable),
                ),
                patch("autoresearch.tuning.assert_flags_supported"),
                patch("autoresearch.tuning.NativeModelProcess", side_effect=native_fixture),
            ):
                try:
                    value = measure_perplexity(intent, log_path=artifact / f"ppl-{index}.log")
                except ValueError:
                    assert index == 1
                else:
                    assert index == 0 and value == 10.05
    with sqlite3.connect(artifact / "results.db") as db:
        assert db.execute("SELECT count(*) FROM tuning_trials").fetchone()[0] > 0
    assert not any(
        name.startswith(("autoresearch.benchmarks", "autoresearch.runners")) for name in sys.modules
    )
    summary = {
        "status": "passed",
        "cases": [
            "tuning_sqlite_store",
            "native_ppl_finite_estimate",
            "pareto",
            "fixed_ppl_reference",
            "full_context_http",
            "context_mismatch",
            "invalid_timing",
            "minimum_context",
            "native_lifecycle",
            "no_benchmark_imports",
            "workload_harmonic_mean",
            "mirrored_confirmation",
            "host_drift_not_confirmed",
            "failed_confirmation_not_measured",
            "greedy_divergence",
            "additive_v1_store",
        ],
        "result": result,
        "measured_contexts": contexts,
    }
    (artifact / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Tuning E2E passed: {artifact / 'verification.json'}")


if __name__ == "__main__":
    main()
