# 2026-12-12 — Qwen4-35B-A3B `Betelgeuse v0.10.0` (`Sagittarius-A` DFlash2) vs `RustingStrata v1.8.2`

## Goal

Evaluate whether `Betelgeuse-AI/Betelgeuse` `v0.10.0` paired with the
`Betelgeuse-AI/sagittarius-a` MXFP4 DFlash2 draft checkpoint (`--spec-verify
batched`) can push `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, Dec 07
MTP revision) toward 200 tok/s at **102,400 configured context** on an
8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM) and 32 GB system RAM,
compared apples-to-apples against `RustingStrata v1.8.2` (`--chunk 2048 --mtp 3
--arena`) and `llama.cpp` `upstream@b12994`.

## Hardware and engines (class-only)

- 8 GB-class discrete NVIDIA GPU (Ada SM89, Windows WDDM, CUDA 13.5 driver),
  32 GB system RAM, 8 threads.
- Target artifact: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
  (14.47 GiB, SHA-256
  `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`) + BF16
  n-gram shard.
- Draft artifact: `Betelgeuse-AI/sagittarius-a`
  `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (211.0 MiB, 5-block DFlash2 MXFP4,
  SHA-256 `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`).
- Engines tested locally:
  - Prebuilt `Betelgeuse v0.10.0` (`betelgeuse-0.10.0-windows-x86_64-cuda13.zip`,
    commit `c4a4d2fb`, compiled for `sm_86`, GGUF-only Windows package).
  - Prebuilt `RustingStrata v1.8.2` (`RustingStudio/RustingStrata`, Windows
    x86_64 CUDA NVRTC 13.5 targeting `sm_89`).
  - Baseline reference from prior sessions: `llama.cpp` `upstream@b12994`
    ([`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md),
    [`2026-12-11-qwen4-prefill-tuning.md`](2026-12-11-qwen4-prefill-tuning.md)).

## Method

- **`Betelgeuse v0.10.0` (`bel-server.exe`, external to harness):** `-np 1
  -c 102400 -ngl 99 -ncmoe 41 -fa on -b 512 -ub 512 -t 8 -tb 8`, `/slots`
  verified at `n_ctx=102400`, `cache_prompt=False`, greedy (`temperature=0.0`),
  `seed=1234`, `n_predict=512`, `reps=3`. Swept `--moe-cache-mib` (`1536`,
  `2304`, `2816`, `3072`), `--load-mode` (`mmap` vs `none`), `-ctk/-ctv`
  (`nvfp4` vs `q4_0`), `-ctkd/-ctvd q4_0`, `-ngld 99`, and
  `--spec-draft-n-ubatch 64` with `--spec-type draft-dflash2 --spec-verify
  batched --spec-draft-n-max 7`.
- **Matched prompts:**
  - `seq`: fixed 32-token integer sequence (`ignore_eos=True`, same as
    `tuning-runtime-v1`).
  - `code`: 61-token Python LRU cache + A* pathfinder implementation prompt.
  - `prose`: 44-token technical MoE / speculative decoding explanation prompt.
  - `prefill_2k`: fixed `data/perplexity_val.txt[:8192]` (`2,100` tokens,
    `n_predict=1`).
- **`RustingStrata v1.8.2` (`rustingstrata bench`):** `--gpu --backend cuda
  --arena --ctx 102400 --kv q4 --mmproj none --chunk 2048 --mtp 3 --tg 512
  --reps 3` on the exact same `code` (`--pp 61`) and `prose` (`--pp 44`) prompt
  files; `seq` and `prefill_2k` figures from the 2026-12-11 sessions on the
  identical artifact and config.

## Results

### 1. `Betelgeuse v0.10.0` Windows compatibility & MoE cache ladder (`102,400 ctx`, `DFlash2 batched`, `n_max=7`)

- **BasinKV (`-ctk nvfp4 -ctv nvfp4`) blocked on Windows build:** `bel-server`
  exited during context creation with
  `BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support`. Host-backed
  NVFP4 KV offloading is not enabled in the Windows CUDA 13 package; all
  subsequent runs used `-ctk q4_0 -ctv q4_0`.
- **Draft KV & ubatch tuning required to avoid WDDM spill:** `v0.10.0` defaults
  draft KV to `bf16` and draft ubatch to `512`, which pushed `3072 MiB` into
  WDDM Shared spill (`draft_ms=44.97 ms/round` vs `1.69–5.95 ms/round` when
  resident). Setting `-ctkd q4_0 -ctvd q4_0 -ngld 99 --spec-draft-n-ubatch 64`
  and `--load-mode none` eliminated draft spill and lifted throughput sharply.

| `--moe-cache-mib` | `--load-mode` | Draft KV / ubatch | Peak VRAM | `draft_ms` | `seq` med (peak) | `code` med (peak) | `prose` med (peak) | `prefill_2k` | Notes |
|---:|---|---|---:|---|---:|---:|---:|---:|---|
| 1536 | `mmap` | `q4_0` / 512 | 6,773 MiB | 1.7–5.6 ms | 67.15 (67.15) | 41.18 (41.18) | 27.90 (27.90) | — | Under-cached (`rem_ms` 108 ms) |
| 2304 | `mmap` | `q4_0` / 64 | 7,092 MiB | ~4 ms | 87.85 (90.45) | 48.53 (51.53) | 33.44 (36.56) | — | 904 MiB free VRAM |
| **2816** | **`none`** | **`q4_0` / 64** | **7,425 MiB** | **2.4–5.9 ms** | **102.18 (102.76)** | **63.51 (65.53)** | **36.88 (39.72)** | **877.11 tok/s (2.39 s)** | **Clean 8 GB peak** (`rem_ms` 68 ms) |
| 3072 | `none` | `q4_0` / 64 | 7,426 MiB | spill | 76.21 (83.89) | 43.64 (43.82) | 27.48 (27.75) | 850.69 tok/s (2.47 s) | WDDM Shared spill cliff (+1 MiB dedicated) |

### 2. Head-to-head comparison at `102,400 ctx` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`)

| Workload (`512` tok decode) | `llama.cpp b12994` (`MTP n=2`, `3584 MiB`) | `Betelgeuse v0.10.0` (`DFlash2 batched`, `2816 MiB`, `--load-mode none`) | `RustingStrata v1.8.2` (`MTP n=3`, `--chunk 2048 --arena`) | `RustingStrata` vs `Betelgeuse` |
|---|---:|---:|---:|---:|
| **`seq`** (32→512) | 90.46 med (92.06 peak) | 102.18 med (102.76 peak) | **139.5 mean (150.5 peak)** | **+36.5%** |
| **`code`** (61→512) | — | 63.51 med (65.53 peak) | **88.7 mean (97.7 peak)** | **+39.7%** |
| **`prose`** (44→512) | — | 36.88 med (39.72 peak) | **63.9 mean (67.9 peak)** | **+73.3%** |
| **`prefill_2k`** (~2,100 tok) | 345.64 tok/s (6.07 s) | 877.11 tok/s (2.39 s) | **1,647.0 tok/s (1.24 s)** | **+87.8%** |

- On `RustingStrata v1.8.2` (`--chunk 2048 --mtp 3 --arena`, 3,016 MB GPU expert
  pool = 2,642/10,496 experts), `code` achieved `86.7%` MTP acceptance
  (`1062/1225`) with `80.7%` expert hit rate, and `prose` achieved `65.2%` MTP
  acceptance (`578/887`) with `85.1%` expert hit rate.
- On `Betelgeuse v0.10.0` (`2816 MiB`), `seq` accepted `444/448` (`99.1%`),
  `code` accepted `402/539` (`74.6%`), and `prose` accepted `185/421` (`43.9%`).
  Even at `99.1%` 7-token block acceptance (`8` tokens/round), batched target
  verification took `68.25–70.71 ms` (`rem_ms`) + `5.0–5.9 ms` (`draft_ms`)
  = `~74 ms/round` (`~108 tok/s` ceiling), far from the `~40 ms/round` needed
  for `200 tok/s`.

### 3. Root cause of the 8 GB Windows gap vs external 12 GB Linux claims

- **External claim (*external / unverified on this rig*):** `Betelgeuse v0.10.0`
  reports `195.3 tok/s` peak on batched coding (`UD-IQ4_XS`, 12 GB-class Ampere
  SM86 GPU on Linux with `4096 MiB` expert cache).
- **Why 8 GB Windows caps out at `102.2` (`seq`) / `63.5` (`code`):**
  1. `BasinKV` host-backed NVFP4 KV is unsupported in the Windows CUDA 13 build
     (`BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support`).
  2. Co-hosting `q4_0` KV + `Sagittarius-A` (211 MiB + draft KV + DFlash2
     buffers) caps the MoE expert cache at `2816 MiB` before the Windows WDDM
     Shared cliff (`3072 MiB` spills).
  3. Verifying 8-token DFlash2 blocks activates more distinct experts per layer
     than `MTP n=3`, amplifying RAM miss latency when only ~24% of experts fit
     in VRAM.
  4. `RustingStrata v1.8.2` avoids a separate draft model by using embedded MTP,
     fits `3,016 MB` of experts with 512 MB margin, and JIT-compiles native
     `sm_89` kernels via NVRTC 13.5 (versus `Betelgeuse`'s `sm_86` binary).

## Decisions

- Keep **`RustingStrata v1.8.2`** (`--gpu --backend cuda --arena --ctx 102400
  --kv q4 --chunk 2048 --mtp 3`) as the primary fast local serving runtime for
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` on 8 GB Windows, and **`llama.cpp`
  `upstream@b12994`** for `tuning-runtime-v1` harness Trials.
- Do **not** adopt `Betelgeuse v0.10.0` as the primary runtime on 8 GB Windows:
  while it beats `llama.cpp b12994` (`102.2` vs `90.5 tok/s` `seq`, `877` vs
  `346 tok/s` 2K prefill), it loses to `RustingStrata v1.8.2` by 36–88% across
  every workload.
- Re-evaluate only if a future Windows release enables `BasinKV` tiled QSA host
  KV offload (reclaiming ~500+ MB VRAM for the MoE expert pool) or if running
  on a 12 GB+ GPU / Linux host.

## Open questions

- **TBD (2026-12-12):** re-test `Betelgeuse` on Windows only if a future build
  enables tiled QSA `BasinKV` (`-ctk nvfp4 -ctv nvfp4 --kv-host-mib`) on
  Windows CUDA, allowing `--moe-cache-mib >= 3328` alongside `Sagittarius-A`.
- **TBD (2026-12-11, carried forward):** verify `RustingStrata v1.8.2`
  logit/PPL parity against `llama.cpp b12994` on `data/perplexity_val.txt` via
  `rustingstrata perplexity --kld-base`.

## Sources

- [Betelgeuse-AI/Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse/releases/tag/v0.10.0)
  `v0.10.0` ("Beyond Inkling", commit `c4a4d2fb`, published 2026-12-10,
  accessed 2026-12-12).
- [Betelgeuse-AI/sagittarius-a](https://huggingface.co/Betelgeuse-AI/sagittarius-a)
  `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (accessed 2026-12-12).
- Prior local sessions:
  [`2026-12-11-qwen4-100tps-rustingstrata.md`](2026-12-11-qwen4-100tps-rustingstrata.md) ·
  [`2026-12-11-qwen4-prefill-tuning.md`](2026-12-11-qwen4-prefill-tuning.md) ·
  [`2026-08-12-qwen36-dflash-tps.md`](2026-08-12-qwen36-dflash-tps.md).
