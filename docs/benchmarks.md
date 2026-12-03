# Terminal-Bench 2.1 Benchmarks

`itsy` is benchmarked against Harbor's [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2) (`NovitaAI/tb21-code-debug`) using a local 9B model on Ollama with a 32k context window and strictly sequential execution (`--n-concurrent 1`) so results reflect a single consumer GPU setup.

No task-specific prompts, command workarounds, or per-task tuning are used.

## Test environment

- **Agent binary:** static `itsy v0.2.0` (`x86_64-unknown-linux-musl`)
- **Model:** `mimo-v2.6:latest` (9.0B Q4_K_M GGUF, 5.8 GiB VRAM)
- **Server:** local Ollama (`OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `LLAMA_ARG_CACHE_RAM=0`)
- **Hardware:** AMD Radeon RX 9070 / 9070 XT (16 GB VRAM, ROCm)
- **Container runtime:** rootless Podman via Harbor (`--n-concurrent 1`)

## Fast regression suite (4m 20s)

Runs 3 tasks x 1 attempt (120s per-trial cap) to catch runtime, tool, or protocol regressions in under 5 minutes. Snapshot: [`.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.0/).

| Task | Difficulty | Result | Agent time |
| --- | --- | --- | --- |
| `fix-git` | Easy | Pass (`1.0`) | 26.2s |
| `git-leak-recovery` | Easy-Medium | Pass (`1.0`) | 93.1s |
| `pypi-server` | Medium | Pass (`1.0`) | 85.7s |
| **Total** | | **3/3 (100%)** | **4m 20s wall clock** |

## Release suite (5 difficulty tiers x 2 attempts)

Runs 5 tasks spanning Easy to Hard x 2 attempts = 10 sequential trials (210s per-trial cap, 24m 51s total wall clock, 0 exceptions). Snapshot: [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/).

For context, the table includes published scores from [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (5 attempts per task on Terminal-Bench 2.0 using a 4x larger 35B MoE model, `Qwen3.6-35B-A3B` IQ2_XXS). Because the models, dataset revisions, and attempt counts differ, treat the reference column as directional context rather than an apples-to-apples head-to-head.

| Task | Difficulty | `itsy v0.2.0` (`mimo-v2.6` 9B, 2x) | Trial times | `smallcode` ref (`Qwen3.6-35B` IQ2, 5x) |
| --- | --- | --- | --- | --- |
| `fix-git` | Easy | 1/2 (50%) | 33.4s pass, 210.1s timeout | 4/5 (80%) |
| `git-leak-recovery` | Easy-Medium | **2/2 (100%)** | 74.7s pass, 210.1s pass | 5/5 (100%) |
| `pypi-server` | Medium | 1/2 (50%) | 68.0s pass, 210.1s timeout | 5/5 (100%) |
| `cobol-modernization` | Medium-Hard | 0/2 (0%) | 210.1s timeout, 210.1s timeout | 4/5 (80%) |
| `kv-store-grpc` | Hard | **2/2 (100%)** | 38.7s pass, 42.8s pass | 2/5 (40%) |
| **Overall** | | **6/10 (60.0%) · Pass@2: 80.0% (4/5)** | **24m 51s total** | **20/25 (80.0%)** |

## Failure notes

Every failure across all 10 release trials was a 9B-model time or tool-usage limit under the 210s cap, with zero crashes or harness exceptions:

- `cobol-modernization` (0/2): `mimo-v2.6` spent the full 210s parsing COBOL fixed-width binary records and writing a 146-line Python port (`program.py`), hitting the wall-clock cap before finishing verification.
- `pypi-server` (1/2): attempt 1 started the server in the foreground inside a `bash` call, burning 60s until the bash command timeout killed it. Attempt 2 ran it in the background and passed in 68.0s.
- `fix-git` (1/2): attempt 1 passed in 33.4s; attempt 2 repeatedly sent mismatched `old_str` arguments to `read_and_patch`.
- `git-leak-recovery` (2/2): attempt 2 finished cleanly in 74.7s; attempt 1 solved the task and then spent remaining time re-checking `.git/logs` until the 210s cap.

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
