---
name: terminal-bench-2.1
description: Run, profile, or debug itsy against Harbor's Terminal-Bench 2.1 dataset using local Ollama (mimo-v2.6:latest, 32k context) with a <=5 min fast regression suite and a <20 min release suite, both strictly sequential.
---

# terminal-bench-2.1

Two-tier, VRAM-safe benchmark workflow for `itsy` on **Terminal-Bench 2.1** (`NovitaAI/tb21-code-debug`) using local Ollama (`mimo-v2.6:latest`, `32768` context) and rootless Podman (`--env podman`).

## Golden rules

1. **Always run sequentially (`--n-concurrent 1`)** — single-GPU VRAM cannot serve parallel inference cleanly; concurrent trials contend on KV cache and skew timings.
2. **Use the right tier for the job**:
   - **Fast regression suite (`run_fast_bench.sh`, <= 5 min)**: 3 fast tasks × 1 attempt (3 sequential trials, `120s` cap) for everyday iteration and regression checks.
   - **Release suite (`run_release_bench.sh`, < 20 min)**: 5 difficulty-tiered tasks × 2 attempts (10 sequential trials, `210s` cap) spanning Easy to Hard for releases and major changes.
3. **Pin `--set=detected_window=32768`** — Ollama's `/api/show` reports the GGUF architecture ceiling (262k) even when `OLLAMA_CONTEXT_LENGTH=32768` caps runtime context. The adapter pins `ITSY_CONTEXT_WINDOW=32768`.
4. **Use a static musl binary** — host glibc is newer than TB 2.1 Debian/Ubuntu container glibc. Build a static `x86_64-unknown-linux-musl` binary so `itsy` runs cleanly in every container.

## Suites (`NovitaAI/tb21-code-debug`)

All tasks overlap with `smallcode`'s published Terminal-Bench scoreboard for direct comparison:

| Tier | Task | In Fast (<=5m) | In Release (<20m) | `smallcode` ref |
|---|---|---|---|---|
| Easy | `fix-git` | yes | yes | 4/5 (80%) |
| Easy-Med | `git-leak-recovery` | yes | yes | 5/5 (100%) |
| Medium | `pypi-server` | yes | yes | 5/5 (100%) |
| Med-Hard | `cobol-modernization` | — | yes | 4/5 (80%) |
| Hard | `kv-store-grpc` | — | yes | 2/5 (40%) |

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

### Fast regression baseline (<= 5 min)

```bash
./.agents/skills/terminal-bench-2.1/run_fast_bench.sh tb21-fast-baseline
```

### Release / full-iteration suite (< 20 min)

```bash
./.agents/skills/terminal-bench-2.1/run_release_bench.sh tb21-release-v0.2.0
```

### Single-task smoke check (~30-60s)

```bash
ITSY_BINARY="$PWD/target/x86_64-unknown-linux-musl/release/itsy" \
ITSY_BASE_URL="http://127.0.0.1:11434/v1" \
ITSY_MODEL="mimo-v2.6:latest" \
ITSY_CONTEXT_WINDOW=32768 \
ITSY_TRIAL_TIMEOUT_SECS=120 \
PYTHONPATH="$PWD/.agents/skills/terminal-bench-2.1" \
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

```bash
./.agents/skills/benchmark-driven-development/diff.py \
    .agents/skills/benchmark-driven-development/baselines/<baseline> \
    jobs/<new-run>
```

## Container hygiene

Check for leftover containers and available RAM before and after runs:

```bash
podman ps -a
free -h
```
