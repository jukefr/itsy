---
name: benchmark-driven-development
description: Use when adding, tuning, or removing any agent-behaviour change in itsy — new tools, prompt edits, config flags, model-client tweaks, dedup heuristics, or anything else that could shift bench scores. Measure first, change second, measure again, ship only if the numbers moved the right way.
---

# benchmark-driven-development

## Overview

**No agent-behaviour change ships without a measured before/after on Terminal-Bench 2.1.**

Vibes are not evidence. Keep iteration fast (< 15 minutes) by running the curated 5-task difficulty-tiered suite at 2 attempts per task, strictly sequentially (`--n-concurrent 1`) on local Ollama (`mimo-v2.6:latest`, 32k context).

## When to use

- Prompt edits, tool schema changes, tool-router tweaks, dedup/early-stop rules, context compaction changes, or model-client retry changes.
- Comparing a change against both the previous `itsy` baseline and `smallcode`'s published Terminal-Bench scores.

**Skip for:** doc edits, pure UI/theme changes, or unit-tested bugfixes with zero agent-loop impact.

## The fast iteration loop (< 15 min)

1. **Pin a baseline commit** (`git rev-parse --short HEAD`).
2. **Build the static binary** and run the 5-task × 2-attempt sequential baseline via [terminal-bench-2.1](../terminal-bench-2.1/SKILL.md):
   ```bash
   ./.agents/skills/terminal-bench-2.1/run_fast_bench.sh baseline-<sha>
   ```
   Snapshot `jobs/baseline-<sha>/` (result.json + trial summaries) into `.agents/skills/benchmark-driven-development/baselines/`.
3. **Make your change.**
4. **Rebuild and re-run the exact same 5-task × 2-attempt sequential suite:**
   ```bash
   ./.agents/skills/terminal-bench-2.1/run_fast_bench.sh feat-<name>
   ```
5. **Compare side-by-side:**
   ```bash
   ./.agents/skills/benchmark-driven-development/diff.py \
       .agents/skills/benchmark-driven-development/baselines/baseline-<sha> \
       jobs/feat-<name>
   ```
6. **Decide:** Keep changes that improve pass rate or cut wall-clock time without regressions. Revert changes that regress pass rate or inflate wall-clock time.

## Interpreting a 10-trial fast run (5 tasks × 2 attempts)

| Signal | Action |
|---|---|
| Pass rate up (≥ +10 pp) and wall-clock flat/faster | Ship it |
| Pass rate flat and wall-clock clearly faster | Ship it |
| Regression on any Easy/Medium task (`fix-git`, `git-leak-recovery`, `pypi-server`) | Investigate traces and revert/fix |
| Borderline ±1 trial swing on Hard task (`cobol-modernization` / `kv-store-grpc`) | Re-run just that task with `--n-attempts 4` to confirm |
