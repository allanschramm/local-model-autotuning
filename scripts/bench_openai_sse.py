"""Lightweight native Windows OpenAI-compatible SSE benchmark (GuideLLM-equivalent metrics).

Measures:
  1. Prefill ladder (2K -> 64K prompt tokens): TTFT, effective prefill tok/s, decode tok/s, ITL p50/p95/p99.
  2. Concurrency (streams=1,2,4): queueing TTFT p50/p95/p99, per-stream ITL, aggregate decode tok/s.
  3. Optional shared-prefix mode to test KV prefix caching under multi-agent load.

Uses only Python stdlib (+ optional local tokenizer.json via `tokenizers` if installed) so there is
zero Docker/WSL2 RAM overhead on 32 GB Windows rigs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import statistics
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any


def _load_tokenizer(tokenizer_dir: str | None) -> Any:
    if not tokenizer_dir:
        return None
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_json.exists():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(str(tok_json))
    except Exception:
        return None


def _count_tokens(text: str, tok: Any) -> int:
    if tok is not None:
        return len(tok.encode(text).ids)
    # Fallback heuristic (~3.8 chars/token for mixed English/code)
    return max(1, int(len(text) / 3.8))


def _build_prompt(
    target_tokens: int, seed_id: int, base_corpus: str, tok: Any, shared_prefix: str = ""
) -> tuple[str, int]:
    """Build a prompt near `target_tokens` with a unique salt (unless shared_prefix dominates)."""
    salt = f"[REQ-{seed_id:04d}-{int(time.time() * 1000) % 100000}]\n"
    header = (shared_prefix + "\n" + salt) if shared_prefix else salt
    footer = (
        "\n\nSummarize the key technical mechanisms above in bullet points with exact formulas."
    )

    fixed_tokens = _count_tokens(header + footer, tok)
    need = max(16, target_tokens - fixed_tokens)

    # Rotate corpus offset per request so requests do not share prefix unless shared_prefix is set
    words = base_corpus.split()
    if not words:
        words = [
            "inference",
            "memory",
            "bandwidth",
            "quantization",
            "attention",
            "cache",
            "expert",
            "routing",
        ]
    offset = (seed_id * 997) % len(words)
    rotated = words[offset:] + words[:offset]

    # Repeat enough times to exceed need
    chunks: list[str] = []
    est_tokens = 0
    block = " ".join(rotated)
    block_tokens = max(1, _count_tokens(block, tok))
    while est_tokens < need + 128:
        chunks.append(block)
        est_tokens += block_tokens
    body = " ".join(chunks)

    if tok is not None:
        ids = tok.encode(body).ids[:need]
        body = tok.decode(ids)
    else:
        body_words = body.split()
        # ~1.3 tokens/word
        body = " ".join(body_words[: max(1, int(need / 1.3))])

    full = header + body + footer
    return full, _count_tokens(full, tok)


def _nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def _run_one_sse_request(
    base_url: str,
    model: str,
    prompt: str,
    est_prompt_tokens: int,
    max_tokens: int,
    api_key: str | None,
    disable_thinking: bool,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (
        (parsed.path.rstrip("/") + "/v1/chat/completions")
        if not parsed.path.endswith("/v1")
        else (parsed.path + "/chat/completions")
    )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 1234,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)

    t0 = time.perf_counter()
    first_token_t: float | None = None
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    output_chars = 0
    status = 0
    error_msg: str | None = None

    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            error_msg = f"HTTP {status}: {resp.read(512).decode('utf-8', 'replace')}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        now = time.perf_counter()
                        if first_token_t is None:
                            first_token_t = now
                        chunk_times.append(now)
                        output_chars += len(piece)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()

    t_end = time.perf_counter()
    prompt_tokens = int(usage.get("prompt_tokens") or est_prompt_tokens)
    completion_tokens = int(usage.get("completion_tokens") or len(chunk_times))

    ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else None
    total_s = t_end - t0
    gen_s = (
        (t_end - first_token_t) if (first_token_t is not None and t_end > first_token_t) else None
    )

    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    prefill_tps = (prompt_tokens / (ttft_ms / 1000.0)) if (ttft_ms and ttft_ms > 0) else None
    decode_tps = (
        ((completion_tokens - 1) / gen_s)
        if (gen_s and gen_s > 0 and completion_tokens > 1)
        else None
    )

    return {
        "ok": error_msg is None and first_token_t is not None,
        "status": status,
        "error": error_msg,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "output_chars": output_chars,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_s": round(total_s, 3),
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "itl_p50_ms": round(_percentile(itls_ms, 50), 2) if itls_ms else None,
        "itl_p95_ms": round(_percentile(itls_ms, 95), 2) if itls_ms else None,
        "itl_p99_ms": round(_percentile(itls_ms, 99), 2) if itls_ms else None,
        "vram_mib": _nvidia_smi_used_mib(),
    }


def _detect_model(base_url: str, api_key: str | None) -> str:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (
        (parsed.path.rstrip("/") + "/v1/models")
        if not parsed.path.endswith("/v1")
        else (parsed.path + "/models")
    )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=15)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8", "replace"))
        models = data.get("data") or []
        if models:
            return str(models[0].get("id") or "default")
    except Exception:
        pass
    finally:
        conn.close()
    return "default"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="OpenAI-compatible SSE prefill ladder & concurrency benchmark."
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--tokenizer-dir", default="models/aliases/bin/qwen4-fast/tokenizer-compat")
    ap.add_argument("--corpus", default="data/perplexity_val.txt")
    ap.add_argument("--mode", choices=["prefill", "concurrent", "both"], default="both")
    ap.add_argument("--prompt-lengths", default="2048,8192,16384,32768,65536")
    ap.add_argument("--prefill-reps", type=int, default=2)
    ap.add_argument("--prefill-max-tokens", type=int, default=64)
    ap.add_argument("--streams", default="1,2,4")
    ap.add_argument("--concurrent-prompt-tokens", type=int, default=4096)
    ap.add_argument("--concurrent-max-tokens", type=int, default=128)
    ap.add_argument("--shared-prefix-tokens", type=int, default=0)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    model = args.model or _detect_model(args.base_url, args.api_key or None)
    tok = _load_tokenizer(args.tokenizer_dir)
    corpus = (
        Path(args.corpus).read_text(encoding="utf-8", errors="ignore")
        if Path(args.corpus).exists()
        else ""
    )

    results: dict[str, Any] = {
        "base_url": args.base_url,
        "model": model,
        "tokenizer_loaded": tok is not None,
        "prefill_ladder": [],
        "concurrency": [],
    }
    print(
        f"Target: {args.base_url} | Model: {model} | Tokenizer: {'HF local' if tok else 'heuristic'}"
    )

    if args.mode in ("prefill", "both"):
        print("\n=== PREFILL LADDER ===")
        print(
            "| Target ctx | Actual prompt | TTFT med (ms) | Prefill med (tok/s) | Decode med (tok/s) | ITL p95 (ms) | Peak VRAM (MiB) | OK |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for plen in [int(x) for x in args.prompt_lengths.split(",") if x.strip()]:
            runs = []
            for r in range(args.prefill_reps):
                prompt, est = _build_prompt(
                    plen, seed_id=plen + r * 31, base_corpus=corpus, tok=tok
                )
                res = _run_one_sse_request(
                    args.base_url,
                    model,
                    prompt,
                    est,
                    args.prefill_max_tokens,
                    args.api_key or None,
                    args.disable_thinking,
                )
                runs.append(res)
            ok_runs = [x for x in runs if x["ok"]]
            summary = {
                "target_prompt_tokens": plen,
                "actual_prompt_tokens": ok_runs[0]["prompt_tokens"] if ok_runs else None,
                "ok_count": len(ok_runs),
                "total_reps": len(runs),
                "ttft_med_ms": round(
                    statistics.median([x["ttft_ms"] for x in ok_runs if x["ttft_ms"] is not None]),
                    2,
                )
                if ok_runs
                else None,
                "prefill_med_tps": round(
                    statistics.median(
                        [x["prefill_tps"] for x in ok_runs if x["prefill_tps"] is not None]
                    ),
                    2,
                )
                if ok_runs
                else None,
                "decode_med_tps": round(
                    statistics.median(
                        [x["decode_tps"] for x in ok_runs if x["decode_tps"] is not None]
                    ),
                    2,
                )
                if ok_runs
                else None,
                "itl_p95_med_ms": round(
                    statistics.median(
                        [x["itl_p95_ms"] for x in ok_runs if x["itl_p95_ms"] is not None]
                    ),
                    2,
                )
                if ok_runs
                else None,
                "peak_vram_mib": max(
                    [x["vram_mib"] for x in runs if x["vram_mib"] is not None], default=None
                ),
                "runs": runs,
            }
            results["prefill_ladder"].append(summary)
            print(
                f"| {plen} | {summary['actual_prompt_tokens']} | {summary['ttft_med_ms']} | "
                f"{summary['prefill_med_tps']} | {summary['decode_med_tps']} | {summary['itl_p95_med_ms']} | "
                f"{summary['peak_vram_mib']} | {summary['ok_count']}/{summary['total_reps']} |"
            )

    if args.mode in ("concurrent", "both"):
        shared_prefix = ""
        if args.shared_prefix_tokens > 0:
            shared_prefix, _ = _build_prompt(
                args.shared_prefix_tokens, seed_id=777, base_corpus=corpus, tok=tok
            )
        print(
            f"\n=== CONCURRENCY (prompt={args.concurrent_prompt_tokens}, max_tokens={args.concurrent_max_tokens}, shared_prefix={args.shared_prefix_tokens}) ==="
        )
        print(
            "| Streams | OK | Wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | Decode/stream med (tok/s) | Agg decode (tok/s) | ITL p95 (ms) | Peak VRAM |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for n_streams in [int(x) for x in args.streams.split(",") if x.strip()]:
            prompts = [
                _build_prompt(
                    args.concurrent_prompt_tokens,
                    seed_id=5000 + n_streams * 100 + i,
                    base_corpus=corpus,
                    tok=tok,
                    shared_prefix=shared_prefix,
                )
                for i in range(n_streams)
            ]
            t_wall0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as pool:
                futs = [
                    pool.submit(
                        _run_one_sse_request,
                        args.base_url,
                        model,
                        p_text,
                        p_est,
                        args.concurrent_max_tokens,
                        args.api_key or None,
                        args.disable_thinking,
                    )
                    for p_text, p_est in prompts
                ]
                runs = [f.result() for f in futs]
            wall_s = time.perf_counter() - t_wall0
            ok_runs = [x for x in runs if x["ok"]]
            ttfts = [x["ttft_ms"] for x in ok_runs if x["ttft_ms"] is not None]
            decs = [x["decode_tps"] for x in ok_runs if x["decode_tps"] is not None]
            itls = [x["itl_p95_ms"] for x in ok_runs if x["itl_p95_ms"] is not None]
            total_comp = sum(x["completion_tokens"] for x in ok_runs)
            agg_tps = round(total_comp / wall_s, 2) if wall_s > 0 else 0.0
            summary = {
                "streams": n_streams,
                "ok_count": len(ok_runs),
                "wall_s": round(wall_s, 3),
                "ttft_p50_ms": round(_percentile(ttfts, 50), 2) if ttfts else None,
                "ttft_p95_ms": round(_percentile(ttfts, 95), 2) if ttfts else None,
                "decode_stream_med_tps": round(statistics.median(decs), 2) if decs else None,
                "agg_decode_tps": agg_tps,
                "itl_p95_med_ms": round(statistics.median(itls), 2) if itls else None,
                "peak_vram_mib": max(
                    [x["vram_mib"] for x in runs if x["vram_mib"] is not None], default=None
                ),
                "runs": runs,
            }
            results["concurrency"].append(summary)
            print(
                f"| {n_streams} | {summary['ok_count']}/{n_streams} | {summary['wall_s']} | "
                f"{summary['ttft_p50_ms']} | {summary['ttft_p95_ms']} | {summary['decode_stream_med_tps']} | "
                f"{summary['agg_decode_tps']} | {summary['itl_p95_med_ms']} | {summary['peak_vram_mib']} |"
            )

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON -> {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
