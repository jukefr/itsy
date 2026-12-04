---
name: benchmark-driven-development
description: Use when adding, tuning, or removing any agent-behaviour change in itsy — new tools, prompt edits, config flags, model-client tweaks, dedup heuristics, or anything else that could shift bench scores. Measure first, change second, measure again, ship only if the numbers moved the right way.
---

# benchmark-driven-development

## Overview

**No agent-behaviour change ships without a measured before/after on Terminal-Bench 2.1.**

Keep everyday iteration fast with two strictly sequential (`--n-concurrent 1`) suites on local Ollama (`mimo-v2.6:latest`, 32k context):

1. **Fast regression suite (`run_fast_bench.sh`, <= 5 min)**: 3 tasks × 1 attempt (`fix-git`, `git-leak-recovery`, `pypi-server`, 120s cap). Run on every agent-behavior edit.
2. **Release suite (`run_release_bench.sh`, < 20 min)**: 5 difficulty-tiered tasks × 2 attempts (adds `cobol-modernization` and `kv-store-grpc`, 210s cap). Run before tagging a release or shipping major agent-loop changes.

## The iteration loop

1. **Pin a baseline commit** (`git rev-parse --short HEAD`).
2. **Run the fast regression baseline** (`<= 5 min`):
   ```bash
   ./.agents/skills/terminal-bench-2-1/run_fast_bench.sh baseline-<sha>
   ```
   Snapshot `jobs/baseline-<sha>/` into `.agents/skills/benchmark-driven-development/baselines/`.
3. **Make your change and rebuild the static binary.**
4. **Re-run the fast regression suite** and compare with `./diff.py`:
   ```bash
   ./.agents/skills/terminal-bench-2-1/run_fast_bench.sh feat-<name>
   ./.agents/skills/benchmark-driven-development/diff.py \
       .agents/skills/benchmark-driven-development/baselines/baseline-<sha> \
       jobs/feat-<name>
   ```
5. **Before cutting a release**, run `./.agents/skills/terminal-bench-2-1/run_release_bench.sh release-vX.Y.Z` (< 20 min) to verify Medium-Hard and Hard tasks too.

## Non-negotiable rule: DO NOT OVERFIT TO THE BENCHMARK

Never game benchmark scores. Specifically, **NEVER** add:
- Task-specific system-prompt hints (for example mentioning a specific library, CLI flag, or algorithm to pass a single benchmark task).
- Hardcoded checks for benchmark paths, filenames, test commands, or container layouts.
- Per-task config profiles or tool-call limits tuned to a single task.

Every change must be a general, principled improvement to `itsy` (real bug fixes, cleaner tool behavior, better provider compatibility, better context hygiene) that helps everyday coding tasks across any repository.

## Decision bar

| Signal | Action |
|---|---|
| Fast regression stays 100% (or improves) and wall-clock is flat/faster | Proceed |
| Any Easy/Medium regression in the fast suite | Read the trial `itsy.txt` trace and fix or revert before shipping |
| Release suite improves or holds steady vs previous release & `smallcode` | Ready to tag |
