# Terminal-Bench 2.1 benchmarks

`itsy` is benchmarked against Harbor's [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2) (`NovitaAI/tb21-code-debug`) using a local 9B model on Ollama with a 32k context window and sequential execution (`--n-concurrent 1`) so results reflect a single consumer GPU setup.

No task-specific prompts, command workarounds, or per-task tuning are used.

## Test environment

- Agent binary: static `itsy v0.2.7` (`x86_64-unknown-linux-musl`)
- Model: `mimo-v2.6:latest` (9.0B Q4_K_M GGUF, 5.8 GiB VRAM)
- Server: local Ollama (`OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `LLAMA_ARG_CACHE_RAM=0`)
- Hardware: AMD Radeon RX 9070 / 9070 XT (16 GB VRAM, ROCm)
- Container runtime: rootless Podman via Harbor (`--n-concurrent 1`)

## Fast regression suite (4m 57s)

Runs 3 tasks x 1 attempt (120s per-trial cap) to catch runtime, tool, or protocol regressions in under 5 minutes. Snapshot: [`.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.7/`](../.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.7/).

| Task | Difficulty | Result | Agent time |
| --- | --- | --- | --- |
| `fix-git` | Easy | Pass (`1.0`) | 30.2s |
| `git-leak-recovery` | Easy-Medium | Pass (`1.0`) | 100.2s |
| `pypi-server` | Medium | Pass (`1.0`) | 90.6s |
| **Total** | | **3/3 (100%)** | **4m 57s wall clock** |

## Release suite (5 difficulty tiers x 2 attempts)

Runs 5 tasks spanning Easy to Hard x 2 attempts = 10 sequential trials (210s per-trial cap, 24m 29s total wall clock, 0 exceptions). Snapshots: [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/) and [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/).

For context, the table includes published scores from [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (5 attempts per task on Terminal-Bench 2.0 using a 4x larger 35B MoE model, `Qwen3.6-35B-A3B` IQ2_XXS). Because the models, dataset revisions, and attempt counts differ, treat the reference column as directional context rather than an apples-to-apples comparison.

| Task | Difficulty | `itsy v0.2.0` (9B, 2x) | `itsy v0.2.7` (9B, 2x) | `v0.2.7` trial times | `smallcode` ref (35B, 5x) |
| --- | --- | --- | --- | --- | --- |
| `fix-git` | Easy | 1/2 (50%) | **2/2 (100%)** | 40.9s pass, 69.4s pass | 4/5 (80%) |
| `git-leak-recovery` | Easy-Medium | 2/2 (100%) | 1/2 (50%) | 185.5s pass, 210.1s timeout | 5/5 (100%) |
| `pypi-server` | Medium | 1/2 (50%) | **2/2 (100%)** | 58.8s pass, 88.5s pass | 5/5 (100%) |
| `cobol-modernization` | Medium-Hard | 0/2 (0%) | 0/2 (0%) | 210.1s timeout, 210.1s timeout | 4/5 (80%) |
| `kv-store-grpc` | Hard | 2/2 (100%) | **2/2 (100%)** | 80.6s pass, 129.2s pass | 2/5 (40%) |
| **Overall** | | **6/10 (60.0%), Pass@2 80.0%** (24m 51s) | **7/10 (70.0%), Pass@2 80.0%** (24m 29s) | **0 exceptions** | **20/25 (80.0%)** |

## Failure notes and variance

Across all 10 release trials in `v0.2.7`, there were zero crashes, zero Harbor exceptions, and zero harness-induced failures (no deadlocks, false-positive tool guards, or broken retries). All three remaining failures were 9B model capability or 210s wall-clock limits:

- `cobol-modernization` (0/2): `mimo-v2.6` compiled and ran the COBOL reference binary, inspected the fixed-width binary `.DAT` records, and tested byte layouts, hitting the 210s timeout before finishing a working Python port.
- `git-leak-recovery` (1/2): attempt 2 recovered the secret, cleaned the repository, and passed in 185.5s. Attempt 1 found the dangling commit right away, then tried to write a custom Perl zlib inspection script instead of running `git gc --prune=now` and hit the 210s cap.
- Run-to-run variance: a 9B model on small suites (3 or 10 trials) has real sampling variance. Across multiple clean `v0.2.7` runs, individual 10-trial runs landed as high as 7/10 (20m 10s and 24m 29s) and as low as 4/10 when the model made unforced errors (such as renaming `protoc` outputs or deleting `/app/dist` after verifying a running server).

## Changes between `v0.2.0` and `v0.2.7`

The main runtime and agent-loop fixes behind the `v0.2.7` baseline:

- Removed hidden secondary LLM calls from the default hot path (`features.error_diagnosis` now defaults to `false`, `read_file` uses a deterministic numbered head+tail preview over 400 lines, and bash failure decomposition uses deterministic heuristics unless opted in), preserving single-slot local KV caches.
- Fixed six `parking_lot::Mutex` re-entrant lock bugs in the tool loop and buffered mid-batch steering messages until after all tool replies in a batch are recorded.
- Added client-side SSE thinking guards with early contiguous-repetition detection (`>= 2,000` bytes), a 1,600-token non-looping ceiling (`compute_reasoning_char_cap`), per-chunk SSE stall recovery for server-buffered tool calls, and a 3-turn thinking cooldown after repeated overflows.
- Added multi-step period 1 to 4 cycle detection with constituent-command banning, recovery temperature bumping on loop or token-repeat retries, foreground server-loop detection in `bash`, and exact column-level diagnostics plus gutter stripping in `read_and_patch`.
- Fixed `FileStateTracker` so reading a freshly edited file in default mode always returns the updated content, and allowed `write_file` to overwrite files created earlier in the same session.

## Reproducing locally

Build the static Linux binary and run either tier sequentially:

```bash
# 1. Build static musl binary (portable across benchmark containers)
podman run --rm \
  -v "$PWD:/src:Z" -w /src \
  -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
  docker.io/library/rust:alpine \
  sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'

# 2. Fast regression suite (<= 5 min)
./.agents/skills/terminal-bench-2.1/run_fast_bench.sh

# 3. Release suite (5 tiers x 2 attempts)
./.agents/skills/terminal-bench-2.1/run_release_bench.sh
```

Note for Ollama users on 16 GB RAM hosts: set `LLAMA_ARG_CACHE_RAM=0` in `/etc/systemd/system/ollama.service.d/override.conf` so `llama-server` does not cache gigabytes of old prompt KV snapshots in host RAM between benchmark tasks.
