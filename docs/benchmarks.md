# Terminal-Bench 2.1 benchmarks

`itsy` is benchmarked against Harbor's [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2) (`NovitaAI/tb21-code-debug`) using a local 9B model on Ollama with a 32k context window and sequential execution (`--n-concurrent 1`) so results reflect a single consumer GPU setup.

No task-specific prompts, command workarounds, or per-task tuning are used.

## Test environment

- Agent binary: static `itsy v0.2.9` (`x86_64-unknown-linux-musl`; `v0.2.10` startup indexing bounds and `v0.2.11` Windows packaging and updater made no agent-loop changes)
- Model: `mimo-v2.6:latest` (9.0B Q4_K_M GGUF, 5.8 GiB VRAM)
- Server: local Ollama (`OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `LLAMA_ARG_CACHE_RAM=0`)
- Hardware: AMD Radeon RX 9070 / 9070 XT (16 GB VRAM, ROCm)
- Container runtime: rootless Podman via Harbor (`--n-concurrent 1`)

## Fast regression suite (3m 24s)

Runs 3 tasks x 1 attempt (120s per-trial cap) to catch runtime, tool, or protocol regressions in under 5 minutes. Snapshot: [`.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.9/`](../.agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.9/).

| Task | Difficulty | `v0.2.7` agent time | `v0.2.9` result | `v0.2.9` agent time |
| --- | --- | --- | --- | --- |
| `fix-git` | Easy | 30.2s | Pass (`1.0`) | 18.0s |
| `git-leak-recovery` | Easy-Medium | 100.2s | Pass (`1.0`) | 66.9s |
| `pypi-server` | Medium | 90.6s | Pass (`1.0`) | 68.1s |
| **Total** | | **3/3 (4m 57s wall clock)** | **3/3 (100%)** | **3m 24s wall clock** |

## Release suite (5 difficulty tiers x 2 attempts)

Runs 5 tasks spanning Easy to Hard x 2 attempts = 10 sequential trials (210s per-trial cap, 15m 44s total wall clock, 0 exceptions). Snapshots: [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.9/), [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.7/), and [`.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/`](../.agents/skills/benchmark-driven-development/baselines/tb21-release-v0.2.0/).

For context, the table includes published scores from [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (5 attempts per task on Terminal-Bench 2.0 using a 4x larger 35B MoE model, `Qwen3.6-35B-A3B` IQ2_XXS). Because the models, dataset revisions, and attempt counts differ, treat the reference column as directional context rather than an apples-to-apples comparison.

| Task | Difficulty | `itsy v0.2.0` (9B, 2x) | `itsy v0.2.7` (9B, 2x) | `itsy v0.2.9` (9B, 2x) | `v0.2.9` trial times | `smallcode` ref (35B, 5x) |
| --- | --- | --- | --- | --- | --- | --- |
| `fix-git` | Easy | 1/2 (50%) | **2/2 (100%)** | **2/2 (100%)** | 22.7s pass, 29.2s pass | 4/5 (80%) |
| `git-leak-recovery` | Easy-Medium | 2/2 (100%) | 1/2 (50%) | **2/2 (100%)** | 12.8s pass, 15.1s pass | 5/5 (100%) |
| `pypi-server` | Medium | 1/2 (50%) | **2/2 (100%)** | 1/2 (50%) | 81.5s pass, 210.1s timeout | 5/5 (100%) |
| `cobol-modernization` | Medium-Hard | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) | 116.5s fail, 210.1s timeout | 4/5 (80%) |
| `kv-store-grpc` | Hard | 2/2 (100%) | **2/2 (100%)** | **2/2 (100%)** | 22.3s pass, 42.2s pass | 2/5 (40%) |
| **Overall** | | **6/10 (60.0%), Pass@2 80.0%** (24m 51s) | **7/10 (70.0%), Pass@2 80.0%** (24m 29s) | **7/10 (70.0%), Pass@2 80.0%** (15m 44s) | **0 exceptions** | **20/25 (80.0%)** |

Total wall-clock time on the 10-trial release suite dropped from 24m 29s in `v0.2.7` to 15m 44s in `v0.2.9` (36% faster), with `git-leak-recovery` solving in 12.8s and 15.1s and `kv-store-grpc` solving in 22.3s and 42.2s.

## Broader 32-task sweep and timeout escalations

During the `v0.2.9` benchmark cycle, all 27 remaining unseen tasks in `NovitaAI/tb21-code-debug` were also run at 300s to 360s, with selected timeouts escalated to 450s, 600s, and 720s to separate harness bugs from 9B model capability limits:

- Additional unseen tasks passed on 9B `mimo-v2.6:latest`: `headless-terminal` (passed after loop and startup fixes), `build-pmars` (passed at 300s), and `prove-plus-comm` (passed in 218.7s when escalated from 300s to 450s).
- Confirmed 9B capability limits after escalating timeouts with zero crashes or harness errors: `cobol-modernization` (600s), `build-cython-ext` (479.1s at 720s cap), `overfull-hbox` (514.9s at 720s cap), `custom-memory-heap-crash` (669.8s at 720s cap), and `polyglot-rust-c` (720s), alongside hard compiler, ML-parallelism, and reverse-engineering tasks in the broader dataset.

## Failure notes and variance

Across all 10 trials in `tb21-release-v0.2.9`, there were zero crashes, zero Harbor exceptions, and zero harness-induced failures.

- `cobol-modernization` (0/2): `mimo-v2.6` compiles and runs GnuCOBOL and inspects the binary `.DAT` layout, but does not finish a byte-identical Python port even when given a 600s timeout.
- `pypi-server` (1/2 in `tb21-release-v0.2.9`, 2/2 in an earlier `v0.2.9` candidate run): attempt 2 passed in 81.5s, while attempt 1 timed out at 210.1s due to model CLI-flag confusion. In an earlier 10-trial run on the same `v0.2.9` branch, all four non-COBOL tiers scored 2/2 (8/9 scored = 88.9%, with 1 verifier timeout on `cobol-modernization`).
- Run-to-run variance: a 9B model on small suites (3 or 10 trials) has real sampling variance. Across clean `v0.2.9` fast runs, 3-task runs landed at both 3/3 (3m 24s) and 2/3 (4m 25s, 0 exceptions) depending on whether the model mixed up `pypiserver` CLI flags within the 120s cap.

## Changes between `v0.2.7` and `v0.2.9`

The main runtime, context, and tool fixes between `v0.2.7` and `v0.2.9`:

- Hardened SSE streaming and loop guards in `model_client` and `agent_loop`: cut prefix-by-prefix `reasoning_is_looping` false positives across 467 real traces from 4.07% to 0.21%, tightened `output_is_degenerating` against arrays, hex buffers, and Markdown tables, tracked output-loop retries separately so attempt 2 cannot drop the turn, and retained elevated `recovery_temp` across single probes.
- Wired server-reported `prompt_tokens` into `mid_turn_evict_with_tokens` to evict dense disassembly or code tool outputs before mid-turn compaction thrashes Ollama's KV cache, and fixed `compact_mid_turn` to preserve the active turn's user goal, keep large parallel `tool_calls` batches intact, summarize tool-only turns, and carry forward prior compressed summaries.
- Fixed tool execution, persistent shell, and dedup edge cases: preserved CRLF endings and box-drawing `│ ` lines in `read_and_patch`, masked heredocs and quotes in foreground-server and GNU `timeout` scans, handled multiline loops, `find -delete`, and `/tmp` heredocs in `dedup`, waited for draining stderr/stdout readers in `ShellSession`, and added per-call `run_with_timeout`.
- Anchored dynamic context retrieval to the latest real user message across `[SYSTEM]`, `[AUTO-]`, `[DECOMPOSE]`, and `[SEMANTIC-REVIEW]` steers for KV-cache stability, and fixed stale `patch` prompt references to `read_and_patch`.
- Hardened CLI, session, path, and MCP safety in `v0.2.8` (plus non-blocking fullscreen launch and bounded `code_graph` auto-indexing in `v0.2.10`).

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
./.agents/skills/terminal-bench-2-1/run_fast_bench.sh

# 3. Release suite (5 tiers x 2 attempts)
./.agents/skills/terminal-bench-2-1/run_release_bench.sh
```

Note for Ollama users on 16 GB RAM hosts: set `LLAMA_ARG_CACHE_RAM=0` in `/etc/systemd/system/ollama.service.d/override.conf` so `llama-server` does not cache gigabytes of old prompt KV snapshots in host RAM between benchmark tasks.
