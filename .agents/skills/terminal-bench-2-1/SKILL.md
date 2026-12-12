---
name: terminal-bench-2-1
description: Run, profile, or debug itsy against Harbor's Terminal-Bench 2.1 datasets using local Ollama (mimo-v2.6:latest, 32k context) with a 4-task regression guardrail (~4.5m/seed), a 20-task multi-dataset capability eval suite (with 12-task fast subset), and a <20m release suite, all strictly sequential.
---

# terminal-bench-2-1

VRAM-safe benchmark workflow for `itsy` across all four Harbor **Terminal-Bench 2.1** datasets (`NovitaAI/tb21-code-debug`, `NovitaAI/tb21-systems-security`, `NovitaAI/tb21-file-recovery`, `NovitaAI/tb21-data-science`) using local Ollama (`mimo-v2.6:latest`, `32768` context) and rootless Podman (`--env podman`).

## Golden rules

1. **Always run sequentially (`--n-concurrent 1`)** — single-GPU VRAM cannot serve parallel inference cleanly; concurrent trials contend on KV cache and skew timings.
2. **Use the right suite for the job**:
   - **Tier-2R Regression Guardrail (`run_canary_bench.sh`, ~4.5 min/seed)**: 4 solvable `tb21-code-debug` tasks (`fix-git`, `git-leak-recovery`, `pypi-server`, `kv-store-grpc`) at `temp=0, seed=42` (`210s` cap). Saturated 100% floor to reject regressions quickly.
   - **Tier-2C Capability Eval Suite (`run_capability_bench.sh`, ~15–20m `--fast` / ~35–45m full 20)**: 20 tasks spanning all 4 datasets (`suites/capability-20.json`, 12-task strict subset via `--fast`) at `temp=0, seed=42` (`240s` cap; supports `ITSY_SEEDS="42 101"` for `pass@k` + `pass^k`). Unsaturated ~30–55% baseline so real capability & efficiency gains are measurable.
   - **Tier-3 Release Suite (`run_release_bench.sh`, < 20 min)**: Standard unseeded 5 difficulty-tiered tasks × 2 attempts (`210s` cap, `smallcode`-comparable) for final release verification.
3. **Pin `--set=detected_window=32768`** — Ollama's `/api/show` reports the GGUF ceiling (262k) even when `OLLAMA_CONTEXT_LENGTH=32768` caps runtime context. The adapter pins `ITSY_CONTEXT_WINDOW=32768`.
4. **Use a static musl binary** — build `x86_64-unknown-linux-musl` via `rust:alpine` so `itsy` runs cleanly inside every Debian/Ubuntu container.

## Suites

### Tier-2C Multi-Dataset Capability Suite (`suites/capability-20.json`)

| Dataset | Full 20 tasks (`6 + 6 + 4 + 4`) | Fast 12 subset (`--fast`, strict subset) |
| --- | --- | --- |
| `NovitaAI/tb21-code-debug` | `pypi-server`, `cancel-async-tasks`, `torch-pipeline-parallelism`, `headless-terminal`, `prove-plus-comm`, `build-pmars` | `pypi-server`, `cancel-async-tasks`, `torch-pipeline-parallelism` |
| `NovitaAI/tb21-systems-security` | `fix-code-vulnerability`, `openssl-selfsigned-cert`, `constraints-scheduling`, `sqlite-with-gcov`, `largest-eigenval`, `sanitize-git-repo` | `fix-code-vulnerability`, `openssl-selfsigned-cert`, `constraints-scheduling`, `sqlite-with-gcov` |
| `NovitaAI/tb21-file-recovery` | `log-summary-date-ranges`, `multi-source-data-merger`, `financial-document-processor`, `extract-elf` | `log-summary-date-ranges`, `multi-source-data-merger`, `financial-document-processor` |
| `NovitaAI/tb21-data-science` | `modernize-scientific-stack`, `pytorch-model-cli`, `portfolio-optimization`, `mteb-retrieve` | `modernize-scientific-stack`, `pytorch-model-cli` |

### Tier-2R Guardrail & Tier-3 Release (`NovitaAI/tb21-code-debug`)

| Tier | Task | Guardrail (`run_canary_bench.sh`) | Release (`run_release_bench.sh`) | `smallcode` ref |
| --- | --- | --- | --- | --- |
| Easy | `fix-git` | yes | yes (×2) | 4/5 (80%) |
| Easy-Med | `git-leak-recovery` | yes | yes (×2) | 5/5 (100%) |
| Medium | `pypi-server` | yes | yes (×2) | 5/5 (100%) |
| Med-Hard | `cobol-modernization` | — (0% 9B ceiling) | yes (×2) | 4/5 (80%) |
| Hard | `kv-store-grpc` | yes | yes (×2) | 2/5 (40%) |

## Prerequisites

1. **Ollama running locally** with `mimo-v2.6:latest` (`OLLAMA_CONTEXT_LENGTH=32768`):
   ```bash
   curl -s http://127.0.0.1:11434/api/tags | grep mimo-v2.6
   ```
2. **Rootless Podman socket active**:
   ```bash
   systemctl --user start podman.socket
   podman ps -a
   ```
3. **Static musl `itsy` binary built**:
   ```bash
   podman run --rm \
     -v "$PWD:/src:Z" -w /src \
     -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
     docker.io/library/rust:alpine \
     sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'
   ```

## Running & Comparing

```bash
# Tier-2R Regression Guardrail (~4.5 min)
./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-canary-s42

# Tier-2C Capability Suite (fast 12-task screen, ~15-20 min)
./.agents/skills/terminal-bench-2-1/run_capability_bench.sh --fast feat-<name>-cap12-s42

# Tier-2C Capability Suite (full 20 tasks, ~35-45 min; or ITSY_SEEDS="42 101" for pass@2 & pass^2)
./.agents/skills/terminal-bench-2-1/run_capability_bench.sh feat-<name>-cap20-s42

# Paired statistical + economics comparison (supports single-seed or multi-seed --base/--cand)
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
    .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
    jobs/feat-<name>-cap20-s42

# Standalone telemetry summary for any job dir
python3 .agents/skills/benchmark-driven-development/telemetry.py jobs/feat-<name>-cap20-s42

# Archive a verified job as a slim baseline (<200 KiB, full telemetry preserved)
python3 .agents/skills/benchmark-driven-development/archive_baseline.py jobs/feat-<name>-cap20-s42
```

## Container hygiene

Always verify no leftover containers exist before and after runs:

```bash
podman ps -a
free -h
```
