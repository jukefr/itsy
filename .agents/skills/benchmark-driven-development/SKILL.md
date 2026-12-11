---
name: benchmark-driven-development
description: Use when adding, tuning, or removing any agent-behaviour change in itsy — new tools, prompt edits, config flags, model-client tweaks, dedup heuristics, or anything else that could shift bench scores. Measure first, change second, measure again, ship only if the numbers moved the right way.
---

# benchmark-driven-development

## Overview

**No agent-behaviour change ships without passing Tiers 0 → 1 → 2 (and Tier 3 before release).**

Keep everyday iteration fast, reproducible, and strictly sequential (`--n-concurrent 1`) on local Ollama (`mimo-v2.6:latest`, 32k context):

1. **Tier 0 — Offline Trace Replay (`cargo test -p itsy --test tier0_trace_replay`, ~0.2s, 0 GPU)**: Replays archived passing traces for zero false positives and locks Call #1 prompt/tool KV-prefix invariance.
2. **Tier 1 — Containerless Host Micro-Bench (`micro_bench.py`, ~2–3 min, 0 Podman)**: 10 tasks (6 core + 4 bash/git/server/large-file stress) at `temp=0, seed=42`, Harbor-aligned flags, automatic exit-code regression gate.
3. **Tier 2 — Paired Deterministic Canary (`run_canary_bench.sh`, ~4–6 min/seed)**: All 4 solvable TB 2.1 tasks (`fix-git`, `git-leak-recovery`, `pypi-server`, `kv-store-grpc`; omits 0%-ceiling COBOL) at fixed `temp=0, seed=42` (or `ITSY_SEEDS="42 101"`). Run on every candidate that passes Tier 1.
4. **Tier 3 — Release Suite (`run_release_bench.sh`, ~16–20 min)**: Standard unseeded 5 difficulty-tiered tasks × 2 attempts (210s cap). Run before tagging a release.

## The iteration loop (1 hypothesis at a time)

1. **Confirm archived baselines** in `.agents/skills/benchmark-driven-development/baselines/`:
   - Tier 1: `tier1-micro-v0.2.16-t0s42.json` (and multi-seed `tier1-micro-v0.2.16-t0s42-101.json`)
   - Tier 2: `tb21-canary-v0.2.16-t0s42/` (`4/4`, `4m 33s`, `1` warn — greedy floor) and `tb21-canary-v0.2.16-t01s42/` (`3/4`, `9m 23s`, `7` warns — production-temp headroom)
   - Tier 3: `tb21-release-v0.2.13/` (`8/10`, `16m 00s`, 0 non-COBOL warnings — exact `v0.2.16` runtime)
2. **Make ONE general-purpose change** and run **Tier 0**:
   ```bash
   cargo test -p itsy --test tier0_trace_replay && cargo clippy --workspace --all-targets -- -D warnings
   ```
3. **Build host binary and run Tier 1** (must exit 0):
   ```bash
   cargo build --release
   python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
       --binary target/release/itsy \
       --compare .agents/skills/benchmark-driven-development/baselines/tier1-micro-v0.2.16-t0s42.json
   ```
4. **Build static musl binary and run Tier 2 paired canary** (`diff.py` checks reward, timing, tool calls, and harness warnings):
   ```bash
   ./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-s42
   ./.agents/skills/benchmark-driven-development/diff.py \
       .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t0s42 \
       jobs/feat-<name>-s42
   ```
   For borderline changes or headroom checks, also compare production-temp seeded run:
   ```bash
   ITSY_TEMPERATURE=0.1 ITSY_SEED=42 ./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-t01s42
   ./.agents/skills/benchmark-driven-development/diff.py \
       .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t01s42 \
       jobs/feat-<name>-t01s42
   ```
5. **Before cutting a release**, run `./.agents/skills/terminal-bench-2-1/run_release_bench.sh release-vX.Y.Z` (< 20 min).

## Non-negotiable rule: DO NOT OVERFIT TO THE BENCHMARK

Never game benchmark scores. Specifically, **NEVER** add:
- Task-specific system-prompt hints (for example mentioning a specific library, CLI flag, or algorithm to pass a single benchmark task).
- Hardcoded checks for benchmark paths, filenames, test commands, or container layouts.
- Per-task config profiles or tool-call limits tuned to a single task.

Every change must be a general, principled improvement to `itsy` (real bug fixes, cleaner tool behavior, better provider compatibility, better context hygiene) that helps everyday coding tasks across any repository.

## Decision bar

| Signal | Action |
|---|---|
| Tier 0 fails (false-positive interrupt or unintentional prompt/schema drift) | Fix or revert immediately (0 GPU spent) |
| Tier 1 `--compare` exits 1 (assertion drop, warning spike, or >15% call bloat) | Fix or revert immediately (no Harbor needed) |
| Tier 2 `diff.py` shows any task regression or `>+4` warning churn | Read trial `itsy.txt`, fix or revert before shipping |
| Tier 3 Release Suite holds or beats `8/10` (`16m 00s`, 0 non-COBOL warnings) | Ready to tag |