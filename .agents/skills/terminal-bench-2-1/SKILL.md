---
name: terminal-bench-2-1
description: Run, profile, or debug itsy against Harbor's Terminal-Bench 2.1 dataset using local Ollama (mimo-v2.6:latest, 32k context) with a paired deterministic Tier-2 canary (~5 min/seed), a <=5 min fast suite, and a <20 min release suite, all strictly sequential.
---

# terminal-bench-2-1

VRAM-safe benchmark workflow for `itsy` on **Terminal-Bench 2.1** (`NovitaAI/tb21-code-debug`) using local Ollama (`mimo-v2.6:latest`, `32768` context) and rootless Podman (`--env podman`).

## Golden rules

1. **Always run sequentially (`--n-concurrent 1`)** — single-GPU VRAM cannot serve parallel inference cleanly; concurrent trials contend on KV cache and skew timings.
2. **Use the right tier for the job**:
   - **Tier-2 Paired Deterministic Canary (`run_canary_bench.sh`, ~5–6 min/seed)**: All 4 solvable tasks (`fix-git`, `git-leak-recovery`, `pypi-server`, `kv-store-grpc`; omits 0%-ceiling COBOL) × 1 attempt at fixed `ITSY_TEMPERATURE=0`, `ITSY_SEED=42` (`210s` cap). Supports `ITSY_SEEDS="42 101"` for multi-seed confirmation. Primary Harbor gate for everyday iteration.
   - **Fast smoke suite (`run_fast_bench.sh`, <= 5 min)**: 3 tasks × 1 attempt (`120s` cap, unseeded by default).
   - **Tier-3 Release suite (`run_release_bench.sh`, < 20 min)**: All 5 difficulty-tiered tasks × 2 attempts (10 sequential trials, `210s` cap, standard unseeded `temp=0.1`) for release verification.
3. **Pin `--set=detected_window=32768`** — Ollama's `/api/show` reports the GGUF architecture ceiling (262k) even when `OLLAMA_CONTEXT_LENGTH=32768` caps runtime context. The adapter pins `ITSY_CONTEXT_WINDOW=32768`.
4. **Use a static musl binary** — host glibc is newer than TB 2.1 Debian/Ubuntu container glibc. Build a static `x86_64-unknown-linux-musl` binary so `itsy` runs cleanly in every container.

## Suites (`NovitaAI/tb21-code-debug`)

All tasks overlap with `smallcode`'s published Terminal-Bench scoreboard for direct comparison:

| Tier | Task | Tier-2 Canary (~5m/seed) | Fast (<=5m) | Tier-3 Release (<20m) | `smallcode` ref |
|---|---|---|---|---|---|
| Easy | `fix-git` | yes | yes | yes | 4/5 (80%) |
| Easy-Med | `git-leak-recovery` | yes | yes | yes | 5/5 (100%) |
| Medium | `pypi-server` | yes | yes | yes | 5/5 (100%) |
| Med-Hard | `cobol-modernization` | — (0% 9B ceiling) | — | yes | 4/5 (80%) |
| Hard | `kv-store-grpc` | yes | — | yes | 2/5 (40%) |

## Prerequisites

1. **Ollama running locally** with `mimo-v2.6:latest` and `OLLAMA_CONTEXT_LENGTH=32768`:
   ```bash
   curl -s http://127.0.0.1:11434/api/tags | grep mimo-v2.6
   ```
2. **Rootless Podman socket active**:
   ```bash
   systemctl --user start podman.socket
   podman compose ls
   ```
3. **Static musl `itsy` binary built**:
   ```bash
   podman run --rm \
     -v "$PWD:/src:Z" -w /src \
     -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
     docker.io/library/rust:alpine \
     sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'
   ```

## Running the suites

### Tier-2 paired deterministic canary (~5–6 min/seed)

```bash
# Single fixed greedy seed (temp=0, seed=42 — regression floor, ~4.5 min)
./.agents/skills/terminal-bench-2-1/run_canary_bench.sh tb21-canary-feat-t0s42

# Seeded production-temp canary (temp=0.1, seed=42 — headroom check, ~5-9 min)
ITSY_TEMPERATURE=0.1 ITSY_SEED=42 ./.agents/skills/terminal-bench-2-1/run_canary_bench.sh tb21-canary-feat-t01s42
```

### Tier-3 Release suite (< 20 min)

```bash
./.agents/skills/terminal-bench-2-1/run_release_bench.sh tb21-release-vX.Y.Z
```

### Single-task smoke check (~30–60s)

```bash
ITSY_BINARY="$PWD/target/x86_64-unknown-linux-musl/release/itsy" \
ITSY_BASE_URL="http://127.0.0.1:11434/v1" \
ITSY_MODEL="mimo-v2.6:latest" \
ITSY_CONTEXT_WINDOW=32768 \
ITSY_TRIAL_TIMEOUT_SECS=120 \
ITSY_TEMPERATURE=0 \
ITSY_SEED=42 \
PYTHONPATH="$PWD/.agents/skills/terminal-bench-2-1" \
uv run --with harbor harbor run \
    --dataset NovitaAI/tb21-code-debug \
    --env podman \
    --agent itsy_agent:ItsyAgent \
    --model mimo-v2.6:latest \
    --include-task-name terminal-bench/fix-git \
    --n-attempts 1 \
    --n-concurrent 1 \
    --job-name smoke-fix-git \
    --jobs-dir "$PWD/jobs"
```

## Comparing results

`diff.py` compares mean reward, per-task pass counts, average agent duration (from `result.json`), total tool calls, and harness warnings (from `agent/itsy.txt`):

```bash
./.agents/skills/benchmark-driven-development/diff.py \
    .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t0s42 \
    jobs/tb21-canary-feat-s42
```

## Container hygiene

Check for leftover containers and available RAM before and after runs:

```bash
podman ps -a
free -h
```