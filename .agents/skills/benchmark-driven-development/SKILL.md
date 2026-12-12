---
name: benchmark-driven-development
description: Use when adding, tuning, or removing any agent-behaviour change in itsy — new tools, prompt edits, config flags, model-client tweaks, dedup heuristics, or anything else that could shift bench scores. Measure first, change second, measure again, ship only if the numbers moved the right way.
---

# benchmark-driven-development

## Overview

**Split Regression Guardrails from Capability Evals, measure full economics & KV-cache telemetry, and validate one hypothesis at a time (including subtraction/unhobbling ablations).**

Keep everyday iteration fast, reproducible, and strictly sequential (`--n-concurrent 1`) on local Ollama (`mimo-v2.6:latest`, 32k context):

| Tier | Role | Suite & Command | Expected Baseline | Gate |
| --- | --- | --- | --- | --- |
| **Tier 0** | Offline replay & KV lock | `cargo test -p itsy --test tier0_trace_replay` (~0.2s, 0 GPU) | 100% (6/6) | 0 false positives on archived passing traces + Call #1 prompt/schema invariance |
| **Tier 1** | Fast host regression + economics | `micro_bench.py --compare baselines/tier1-micro-v0.2.16-t0s42.json` (~2–3 min, 0 Podman) | 100% (10/10, 40/40) | Exit 0: 0 assertion drops, warnings `<= base + 1`, KV drops `<= base + 1`, calls `<= 1.15x + 3` |
| **Tier 2R** | Harbor regression guardrail | `run_canary_bench.sh` (4 solvable `tb21-code-debug` tasks, ~4.5 min/seed) | 95–100% (`4/4` @ `t=0, s=42`) | Catch regressions quickly; **not** a capability meter (already saturated at 100%) |
| **Tier 2C** | **Multi-dataset Capability Eval Suite** | `run_capability_bench.sh` (20 tasks across all 4 TB 2.1 datasets; `--fast` for 12-task stratified subset) | **~30–55% (unsaturated)** | Measure real upward capability (`pass@k`), reliability (`pass^k`), partial pytest score, McNemar p-value, clustered 95% CI, KV-cache & token economics |
| **Tier 3** | Release + holdout confirmation | `run_release_bench.sh` (5 tiers × 2 attempts, ~16 min) + multi-seed Tier 2C (`k>=2`) | `8/10` Release + verified Capability win | Required before cutting a release tag |

## The iteration loop (1 hypothesis at a time)

1. **Inspect telemetry & autopsy first** (don't guess; prefer **unhobbling/subtraction** — removing dead rules, unused tools, noisy nudges — over adding new heuristics):
   ```bash
   python3 .agents/skills/benchmark-driven-development/telemetry.py \
       .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42
   python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/tb21-cap20-v0.2.16-t0s42
   ```
2. **Make ONE general-purpose change** and run **Tier 0** (+ Rust tests + eval tool unit tests):
   ```bash
   cargo test -p itsy --test tier0_trace_replay && cargo clippy --workspace --all-targets -- -D warnings
   ```
3. **Build host binary and run Tier 1 Regression + Economics** (must exit 0):
   ```bash
   cargo build --release
   python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
       --binary target/release/itsy \
       --compare .agents/skills/benchmark-driven-development/baselines/tier1-micro-v0.2.16-t0s42.json
   ```
4. **Build static musl binary and run Tier 2R Guardrail -> Tier 2C Capability Eval**:
   ```bash
   # Fast 4.5-min guardrail (kill bad changes early)
   ./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-canary-s42
   python3 .agents/skills/benchmark-driven-development/eval_compare.py \
       .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t0s42 \
       jobs/feat-<name>-canary-s42

   # Screen on stratified 12-task capability subset (~15-20 min) against the 20-task baseline
   ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh --fast feat-<name>-cap12-s42
   python3 .agents/skills/benchmark-driven-development/eval_compare.py \
       .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
       jobs/feat-<name>-cap12-s42

   # Full 20-task multi-seed confirmation (pass@k, pass^k, exact McNemar p, clustered 95% CI)
   ITSY_SEEDS="42 101" ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh feat-<name>-cap20
   python3 .agents/skills/benchmark-driven-development/eval_compare.py \
       --base .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
       --base .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s101 \
       --cand jobs/feat-<name>-cap20-s42 \
       --cand jobs/feat-<name>-cap20-s101
   ```
5. **Archive verified baselines cleanly** (writes compact `agent/telemetry.json` and omits multi-MB `itsy.log`):
   ```bash
   python3 .agents/skills/benchmark-driven-development/archive_baseline.py jobs/<job-name>
   ```
6. **Before cutting a release**, run Tier 3 (`run_release_bench.sh`) and confirm zero regressions across both Release (`>=8/10`) and Capability suites.

## Non-negotiable rule: DO NOT OVERFIT TO THE BENCHMARK

Never game benchmark scores. Specifically, **NEVER** add:
- Task-specific system-prompt hints (for example mentioning a specific library, CLI flag, or algorithm to pass a single benchmark task).
- Hardcoded checks for benchmark paths, filenames, test commands, or container layouts.
- Per-task config profiles or tool-call limits tuned to a single task.

Every change must be a general, principled improvement to `itsy` (real bug fixes, unhobbling/simplifying scaffolding, cleaner tool behavior, better KV-cache hygiene) that helps everyday coding tasks across any repository.

## Decision bar (`eval_compare.py`)

| Signal | Action |
| --- | --- |
| Tier 0 fails (false-positive interrupt or unintentional prompt/schema drift) | Fix or revert immediately (0 GPU spent) |
| Tier 1 `--compare` exits 1 (assertion drop, warning spike, KV-drop spike, or >15% call bloat) | Fix or revert immediately (no Harbor needed) |
| Tier 2R guardrail exits 1 (any task drop or warning/KV regression on 4-task floor) | Read trial `itsy.txt`/`telemetry.json`, fix or revert before spending Tier 2C GPU |
| Tier 2C `eval_compare.py` exits 1 (`REGRESSION`) | Revert immediately |
| Tier 2C `eval_compare.py` exits 2 (`FLAT_OR_NOISE`) | Add paired seed(s) if `Δpartial > 0` or discard complexity (prefer simpler code on ties) |
| Tier 2C `eval_compare.py` exits 0 (`IMPROVEMENT` or `EFFICIENCY_WIN`) | Keep; confirm multi-seed (`pass@k` & `pass^k`) + Tier 3 before release |
