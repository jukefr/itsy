---
name: terminal-bench-2.1
description: Run, profile, or debug itsy against Harbor's Terminal-Bench 2.1 dataset using local Ollama (mimo-v2.6:latest, 32k context) in a fast, strictly sequential 5-task difficulty-tiered suite under 15 minutes.
---

# terminal-bench-2.1

Fast, VRAM-safe benchmark workflow for `itsy` on **Terminal-Bench 2.1** (`NovitaAI/tb21-code-debug`) using local Ollama (`mimo-v2.6:latest`, `32768` context) and rootless Podman (`--env podman`).

## Golden rules

1. **Always run sequentially (`--n-concurrent 1`)** — local GPU VRAM cannot serve parallel inference cleanly; concurrent trials contend on KV cache and corrupt timings.
2. **Keep iteration fast (< 15 min)** — run the curated **5-task × 2-attempt** suite (10 trials total) rather than the full 89-task dataset.
3. **Pass `--context-window=32768`** — Ollama's `/api/show` reports the GGUF architecture max (262k) even when `OLLAMA_CONTEXT_LENGTH=32768` caps runtime context. The adapter pins `ITSY_CONTEXT_WINDOW=32768` explicitly.
4. **Use a static musl binary** — host glibc (e.g. Arch 2.44) is newer than TB 2.1 Debian/Ubuntu container glibc. Build a static `x86_64-unknown-linux-musl` binary so `itsy` runs cleanly in every container.

## Fast 5-task difficulty suite (`NovitaAI/tb21-code-debug`)

Every task spans a distinct difficulty tier AND overlaps with `smallcode`'s published Terminal-Bench scoreboard for direct comparison:

| Tier | Task | Focus | `smallcode` ref |
|---|---|---|---|
| Easy | `fix-git` | Detached HEAD / lost commits recovery | 4/5 (80%) |
| Easy-Med | `git-leak-recovery` | Secret scan & git history rewrite | 5/5 (100%) |
| Medium | `pypi-server` | Local package index build + HTTP serve | 5/5 (100%) |
| Med-Hard | `cobol-modernization` | Cross-language COBOL -> Python port | 4/5 (80%) |
| Hard | `kv-store-grpc` | Multi-file gRPC server + live client test | 2/5 (40%) |

## Prerequisites

1. **Ollama running locally** with `mimo-v2.6:latest` and `OLLAMA_CONTEXT_LENGTH=32768`:
   ```bash
   curl -s http://127.0.0.1:11434/api/tags | grep mimo-v2.6
   ```
2. **Rootless Podman socket active** (required by `harbor --env podman`):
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
   Output: `target/x86_64-unknown-linux-musl/release/itsy` (fully static ELF).

## Running the suite

### Fast 5-task × 2-attempt baseline (~5-12 min)

```bash
./.agents/skills/terminal-bench-2.1/run_fast_bench.sh tb21-baseline-name
```

### Single-task smoke check (~30-60s)

```bash
ITSY_BINARY="$PWD/target/x86_64-unknown-linux-musl/release/itsy" \
ITSY_BASE_URL="http://127.0.0.1:11434/v1" \
ITSY_MODEL="mimo-v2.6:latest" \
ITSY_CONTEXT_WINDOW=32768 \
ITSY_TRIAL_TIMEOUT_SECS=150 \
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

Diff two runs (or a live `jobs/<name>` directory against a saved baseline):

```bash
./.agents/skills/benchmark-driven-development/diff.py \
    .agents/skills/benchmark-driven-development/baselines/<baseline> \
    jobs/<new-run>
```

Snapshot a good baseline:

```bash
cp -r jobs/<run> .agents/skills/benchmark-driven-development/baselines/<name>
```

## Container hygiene

Always check for leftover containers and available RAM before/after runs:

```bash
podman ps -a
free -h
```
