#!/usr/bin/env python3
"""serve-config.py — Start llama-server using autoresearch/core/config.py.

Reads MODEL + key llama-server flags from the mutable Baseline in config.py
and starts the server detached (survives terminal close). After explicit Fingerprint application
finishes, this is how a user (or an agent) gets the tuned model back up
for live use.

Usage:
    python3 scripts/serve-config.py                # start with current config.py
    python3 scripts/serve-config.py stop           # kill running server
    python3 scripts/serve-config.py status         # show running state
    python3 scripts/serve-config.py print-cmd     # show the resolved command (don't start)
    python3 scripts/serve-config.py print-config  # show parsed config

Exit codes:
    0 — server up (or cmd completed successfully)
    1 — server not running / not found
    2 — invalid config or missing dependency
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Repo-rooted paths (relative — never absolute).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IS_WINDOWS = os.name == "nt"
CONFIG = REPO_ROOT / "autoresearch" / "core" / "config.py"
MODELS_DIR = REPO_ROOT / "models"
STATE_DIR = (
    Path(os.environ["LOCALAPPDATA"]) / "local-model-autoresearch"
    if IS_WINDOWS and os.environ.get("LOCALAPPDATA")
    else Path.home() / ".local" / "share"
)
LOG = STATE_DIR / "serve-config.log"
PIDFILE = STATE_DIR / "serve-config.pid"

# Defaults for llama-server-only fields not in config.py.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18080
DEFAULT_ALIAS = "local-model-autoresearch"


# ────────────────────────────────────────────────────────────────────
# Config parsing
# ────────────────────────────────────────────────────────────────────


def parse_config(path: Path) -> dict:
    """Load Baseline from config.py (ENGINE_DEFAULTS + SAMPLER_DEFAULTS)."""
    if not path.exists():
        print(
            f"ERROR: {path} not found. Copy config.py.example to config.py in autoresearch/core.",
            file=sys.stderr,
        )
        sys.exit(2)

    from autoresearch.core.config import load_config

    return load_config()


def derive_alias(cfg: dict) -> str:
    """Derive the OpenAI-compatible model name from the GGUF filename.

    Convention: strip `.gguf` and replace path separators. So
    'gemma-4-26B-A4B-it-UD-Q4_K_M.gguf' → 'gemma-4-26B-A4B-it-UD-Q4_K_M'.
    """
    model = cfg.get("MODEL", "")
    name = Path(str(model)).stem  # strip directory + .gguf
    return name or DEFAULT_ALIAS


def _resolve_baseline_model(model: str) -> Path:
    ref = Path(model)
    repo_candidate = REPO_ROOT / ref
    if not ref.is_absolute() and not (MODELS_DIR / ref).exists() and repo_candidate.exists():
        return repo_candidate
    from autoresearch.core.llama_runner import resolve_model_path

    return resolve_model_path(MODELS_DIR, ref)


def build_args(cfg: dict) -> tuple[list[str], str, int, str]:
    """Build llama-server CLI args from config constants.

    Returns: (args, host, port, alias)
    """
    from autoresearch.core.llama_runner import load_mode_flag

    args: list[str] = []

    # --- required ---
    model = cfg.get("MODEL")
    if not model:
        print(f"ERROR: MODEL is not set in {CONFIG}", file=sys.stderr)
        sys.exit(2)
    model_path = _resolve_baseline_model(str(model))
    args += ["--model", str(model_path)]

    alias = derive_alias(cfg)
    host = DEFAULT_HOST
    port = DEFAULT_PORT
    args += ["--alias", alias, "--host", host, "--port", str(port)]

    # --- speculative / MTP ---
    spec_type = cfg.get("SPEC_TYPE")
    if spec_type and str(spec_type).lower() != "none":
        args += ["--spec-type", str(spec_type)]
        draft_n = cfg.get("SPEC_DRAFT_N_MAX", 0)
        if draft_n and int(draft_n) > 0:
            args += ["--spec-draft-n-max", str(int(draft_n))]

    # --- KV cache ---
    # KV_CACHE_K / KV_CACHE_V override KV_CACHE if both set.
    kv_k = cfg.get("KV_CACHE_K") or cfg.get("KV_CACHE")
    kv_v = cfg.get("KV_CACHE_V") or cfg.get("KV_CACHE")
    if kv_k:
        args += ["--cache-type-k", str(kv_k)]
    if kv_v:
        args += ["--cache-type-v", str(kv_v)]

    # --- context ---
    if cfg.get("CTX_SIZE"):
        args += ["--ctx-size", str(int(cfg["CTX_SIZE"]))]

    # --- GPU/CPU split ---
    if cfg.get("N_GPU_LAYERS") is not None:
        args += ["--n-gpu-layers", str(int(cfg["N_GPU_LAYERS"]))]
    if cfg.get("N_CPU_MOE") is not None:
        args += ["--n-cpu-moe", str(int(cfg["N_CPU_MOE"]))]

    # --- threads + batching ---
    if cfg.get("THREADS"):
        args += ["--threads", str(int(cfg["THREADS"]))]
    if cfg.get("THREADS_BATCH"):
        args += ["--threads-batch", str(int(cfg["THREADS_BATCH"]))]
    if cfg.get("BATCH_SIZE"):
        args += ["--batch-size", str(int(cfg["BATCH_SIZE"]))]
    if cfg.get("UBATCH_SIZE"):
        args += ["--ubatch-size", str(int(cfg["UBATCH_SIZE"]))]

    # --- flash attention ---
    flash = cfg.get("FLASH_ATTN")
    if flash and str(flash).lower() != "off":
        args += ["--flash-attn", str(flash)]

    # --- model loading mode (NO_MMAP/MLOCK -> --load-mode) ---
    args += load_mode_flag(bool(cfg.get("NO_MMAP")), bool(cfg.get("MLOCK")))

    # --- prefix cache reuse (prompt KV shifting) ---
    cache_reuse = cfg.get("CACHE_REUSE", cfg.get("cache_reuse"))
    if cache_reuse is not None and int(cache_reuse) > 0:
        args += ["--cache-reuse", str(int(cache_reuse))]

    # --- single slot & hardware tuning ---
    args += ["--parallel", "1"]

    return args, host, port, alias


# ────────────────────────────────────────────────────────────────────
# llama-server discovery
# ────────────────────────────────────────────────────────────────────


def find_llama_server() -> Path | None:
    """Locate llama-server binary through the shared cross-platform resolver."""
    from autoresearch.core.llama_runner import _binary_candidates

    for candidate in _binary_candidates("llama-server"):
        try:
            if candidate.is_file() and (IS_WINDOWS or os.access(candidate, os.X_OK)):
                return candidate.resolve()
        except OSError:
            continue
    return None


def _pid_exists(pid: int) -> bool:
    if IS_WINDOWS:
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_process_tree(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    time.sleep(2)
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def _server_popen_kwargs() -> dict:
    if IS_WINDOWS:
        return {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NO_WINDOW
        }
    return {"start_new_session": True}


def is_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def is_healthy(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


# ────────────────────────────────────────────────────────────────────
# Subcommands
# ────────────────────────────────────────────────────────────────────


def cmd_status() -> int:
    if not PIDFILE.exists():
        print("Not running (no PID file at", PIDFILE, ").")
        return 1
    pid = int(PIDFILE.read_text().strip())
    if not _pid_exists(pid):
        print(f"PID {pid} not found, cleaning up stale PID file.")
        PIDFILE.unlink(missing_ok=True)
        return 1

    cfg = parse_config(CONFIG)
    _, host, port, alias = build_args(cfg)
    print(f"Running: PID={pid} alias={alias} port={port} host={host}")
    if is_listening(host, port):
        ok = is_healthy(host, port)
        print(f"  Health: {'OK' if ok else 'NOT READY'}")
        print(f"  Endpoint:    http://{host}:{port}/v1")
        print(f"  Model name:  {alias}")
        print()
        print("Plug into Pi Agent / Hermes Agent / Claude Code:")
        print(f"  base_url: http://{host}:{port}/v1")
        print(f"  model:    {alias}")
    return 0


def cmd_stop() -> int:
    if not PIDFILE.exists():
        print("Not running.")
        return 1
    pid = int(PIDFILE.read_text().strip())
    try:
        if _pid_exists(pid):
            _kill_process_tree(pid)
            print(f"Killed PID {pid}")
        else:
            print(f"PID {pid} not found.")
    finally:
        PIDFILE.unlink(missing_ok=True)
    return 0


def _preflight_or_exit(cfg: dict) -> None:
    """Reject oversized Baseline before spawning llama-server."""
    from autoresearch.core.llama_runner import (
        preflight_host_memory,
        preflight_vram,
        resolve_model_path,
        resolve_vram_limit_mb,
    )
    from autoresearch.core.model_arch import resolve_n_cpu_moe

    model = cfg.get("MODEL")
    if not model:
        return
    model_path = _resolve_baseline_model(str(model))
    ctx = int(cfg.get("CTX_SIZE", 131072))
    kv_k = cfg.get("KV_CACHE_K") or cfg.get("KV_CACHE", "q4_0")
    kv_v = cfg.get("KV_CACHE_V") or cfg.get("KV_CACHE", "q4_0")
    draft = cfg.get("SPEC_DRAFT_MODEL")
    draft_path = resolve_model_path(MODELS_DIR, draft) if draft else None
    n_cpu_moe, _ = resolve_n_cpu_moe(model_path, cfg.get("N_CPU_MOE"))
    vram_limit = resolve_vram_limit_mb(cfg.get("VRAM_LIMIT_MB"))

    ok_v, est_v, reason_v = preflight_vram(
        model_path,
        ctx,
        kv_cache_k=kv_k,
        kv_cache_v=kv_v,
        draft_path=draft_path,
        vram_limit_mb=vram_limit,
        n_cpu_moe=n_cpu_moe,
    )
    if not ok_v:
        print(f"ERROR: {reason_v}", file=sys.stderr)
        print(
            f"  est={est_v:.0f}MB limit={vram_limit:.0f}MB — cut CTX/KV/model or raise VRAM_LIMIT_MB",
            file=sys.stderr,
        )
        sys.exit(2)

    ok_h, est_h, budget_h, reason_h = preflight_host_memory(
        model_path,
        ctx,
        kv_cache_k=kv_k,
        kv_cache_v=kv_v,
        draft_path=draft_path,
        headroom_mb=cfg.get("HOST_MEMORY_HEADROOM_MB"),
    )
    if not ok_h:
        print(f"ERROR: {reason_h}", file=sys.stderr)
        print(
            f"  est={est_h:.0f}MB budget={budget_h:.0f}MB — pick a smaller GGUF or lower CTX_SIZE",
            file=sys.stderr,
        )
        sys.exit(2)


def cmd_serve() -> int:
    cfg = parse_config(CONFIG)
    from autoresearch.core.llama_runner import (
        FlagDriftError,
        _binary_candidates,
        assert_flags_supported,
    )

    _preflight_or_exit(cfg)
    args, host, port, alias = build_args(cfg)

    if is_listening(host, port):
        if is_healthy(host, port):
            print(f"Already up: alias={alias} port={port}")
            print(f"  Endpoint: http://{host}:{port}/v1")
            print(f"  Model name (OpenAI-compat API): {alias}")
            return 0
        else:
            print(f"Port {port} in use but server not healthy.")
            print("Stop first: python3 scripts/serve-config.py stop")
            return 1

    binary = find_llama_server()
    if not binary:
        print("ERROR: llama-server binary not found.")
        print()
        print("Resolution order checked:")
        for idx, candidate in enumerate(_binary_candidates("llama-server"), 1):
            print(f"  {idx}. {candidate}")
        print()
        print("Either clone llama.cpp (or a fork) into the repo root, or set")
        print(
            "AUTORESEARCH_LLAMA_CPP_ROOT to the root llama.cpp directory (containing build-cuda/ or build-cpu/)."
        )
        return 2

    try:
        assert_flags_supported([str(binary)] + args, binary)
    except FlagDriftError as exc:
        print(f"ERROR: {exc}")
        return 2

    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "w")
    server_env = os.environ.copy()
    server_env.setdefault("GGML_CUDA_NO_PINNED", "1")
    proc = subprocess.Popen(
        [str(binary)] + args,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=server_env,
        **_server_popen_kwargs(),
        close_fds=True,
    )
    PIDFILE.write_text(str(proc.pid))
    print(f"Starting {alias} (PID {proc.pid})...")

    for _ in range(180):
        if is_healthy(host, port):
            print(f"OK {alias} ready at http://{host}:{port} (PID {proc.pid})")
            print(f"  Endpoint: http://{host}:{port}/v1")
            print(f"  Model name (OpenAI-compat API): {alias}")
            print()
            print("Plug into Pi Agent / Hermes Agent / Claude Code:")
            print(f"  base_url: http://{host}:{port}/v1")
            print(f"  model:    {alias}")
            return 0
        if proc.poll() is not None:
            print(f"FAIL: process exited code {proc.returncode}. Log: {LOG}")
            return 1
        time.sleep(1)

    print(f"WARN: server didn't become healthy in 180s. Check log: {LOG}")
    return 1


def cmd_print_cmd() -> int:
    cfg = parse_config(CONFIG)
    args, host, port, alias = build_args(cfg)
    binary = find_llama_server()
    from autoresearch.core.llama_runner import FlagDriftError, assert_flags_supported

    print(f"# Binary: {binary or 'NOT FOUND — see scripts/setup-check.sh'}")
    print(f"# Endpoint: http://{host}:{port}/v1")
    print(f"# Alias (model name for OpenAI-compat clients): {alias}")
    print()
    if binary:
        try:
            assert_flags_supported([str(binary)] + args, binary)
        except FlagDriftError as exc:
            print(f"ERROR: {exc}")
            return 2
        parts = [str(binary)] + [repr(a) if " " in a else a for a in args]
        print(" ".join(parts))
    return 0


def cmd_print_config() -> int:
    cfg = parse_config(CONFIG)
    print(f"# Parsed from: {CONFIG}")
    print()
    for k, v in cfg.items():
        print(f"{k} = {v!r}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("serve", help="start llama-server with current config.py")
    sub.add_parser("stop", help="kill running llama-server")
    sub.add_parser("status", help="show running state + connection info")
    sub.add_parser("print-cmd", help="print the resolved llama-server command (don't start)")
    sub.add_parser("print-config", help="print parsed config.py constants")

    args = parser.parse_args()
    if args.cmd == "stop":
        return cmd_stop()
    if args.cmd == "status":
        return cmd_status()
    if args.cmd == "print-cmd":
        return cmd_print_cmd()
    if args.cmd == "print-config":
        return cmd_print_config()
    return cmd_serve()


if __name__ == "__main__":
    sys.exit(main() or 0)
