---
name: fast-eval-loop
description: Generate high-signal agent improvement ideas from trace autopsies and validate itsy harness changes in seconds to minutes via a 4-tier eval pyramid (offline replay, containerless host micro-bench, paired deterministic Harbor guardrail + 20-task multi-dataset capability suite, release suite). Use when brainstorming, prioritizing, or A/B testing changes to itsy prompts, tools, KV-cache behavior, edit formats, loop guards, or verification logic without wasting hours on noisy benchmarks.
---

# Fast Eval Loop (Regression vs. Capability Eval Pyramid)

Stop guessing what to improve and stop evaluating capability changes on saturated 4-task guardrails. Mine telemetry and traces first, prioritize **subtraction/unhobbling ablations** alongside targeted fixes, enforce **one hypothesis per gate**, and validate through paired deterministic tiers with real statistics.

## Guardrail: Never Overfit

Every change must be general-purpose (never add task-specific prompt hints, benchmark filenames, or per-task tuning). Use `telemetry.py` and `trace_autopsy.py` to spot *classes* of harness friction (unused tool schema tax, KV-cache invalidations, edit mismatches, command thrashing, noisy nudges, premature stops), not task-specific workarounds.

## Phase 0: Find the #1 Bottleneck (Telemetry + Trace Autopsy)

Run both telemetry analysis and trace autopsy on the current `capability-20` baseline before writing code:

```bash
python3 .agents/skills/benchmark-driven-development/telemetry.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/tb21-cap20-*
```

Pick your next experiment from three evidence-backed signals:
1. **Subtraction / Unhobbling Candidates:** Unused tool schemas consuming Call #1 tokens (`tool_mix` at 0%), noisy harness nudges (`workspace_progress_nudge`, `stuck_recovery`, `cycle_blocked`), or prompt bloat hurting KV reuse.
2. **Economics & KV-Cache Friction:** Mid-turn `kv_cache_drops > 0`, low Call 2+ steady KV hit rate, high `uncached_prompt_tokens`, `command_thrash`, or `tool_errors` (`old_str` mismatches).
3. **Near-Miss Leaderboard:** Failed capability trials already passing >=50% of pytest assertions (`5/6`, `2/3`, `21/27`) where general harness friction caused timeout or early stop.

## The Validation Pyramid

| Tier | Role | Runtime | Command | Gate |
| --- | --- | --- | --- | --- |
| **Tier 0** | Offline replay & KV lock | **~0.2s** (0 GPU) | `cargo test -p itsy --test tier0_trace_replay` | 0 false positives on archived passing traces; Call #1 prompt/tool invariance; `trim_output` & compaction integrity |
| **Tier 1** | Host regression + economics | **~2–3 min** (0 Podman) | `micro_bench.py --compare baselines/tier1-micro-v0.2.16-t0s42.json` | 10/10 tasks, 40/40 assertions, warnings `<= base + 1`, KV drops `<= base + 1`, calls `<= 1.15x + 3`, tracks uncached tokens + prefill/decode ms |
| **Tier 2R** | Harbor regression guardrail | **~4.5 min/seed** | `run_canary_bench.sh` + `eval_compare.py` | 4 solvable `tb21-code-debug` tasks (`temp=0, seed=42`). Saturated 100% floor — kills regressions cheaply |
| **Tier 2C** | **Capability Eval Suite** | **~15–20m (`--fast` 12 tasks) / ~35–45m (full 20)** | `run_capability_bench.sh` + `eval_compare.py` | 20 tasks across all 4 TB 2.1 datasets (~30–55% baseline). Tracks `pass@k`, `pass^k`, partial pytest score, exact McNemar p, task-clustered 95% CI, KV-cache & token economics |
| **Tier 3** | Release suite | **~16–20 min** | `run_release_bench.sh` | 5 tiers × 2 attempts unseeded `temp=0.1` (`>=8/10`) before tagging a release |

## Running Tier 0 (Offline Replay)

```bash
cargo test -p itsy --test tier0_trace_replay
python3 .agents/skills/benchmark-driven-development/test_eval_tools.py -v
```

If an intentional unhobbling/prompt/tool-schema change fails `tier0_call1_prompt_and_tool_schema_invariance`, update that snapshot only after proving the change wins at Tiers 1 and 2C.

## Running Tier 1 (Host Micro-Bench with KV & Token Telemetry)

```bash
cargo build --release
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
  --binary target/release/itsy \
  --compare .agents/skills/benchmark-driven-development/baselines/tier1-micro-v0.2.16-t0s42.json \
  --save /tmp/micro-cand.json
```

Useful flags:
- `--suite core` (6 fast tasks), `--suite stress` (4 bash/git/server/large-file tasks), or `--suite full` (all 10, default).
- `--seeds 42,101` for paired multi-seed checks.
- `--set key=value` (repeatable) to A/B test config/feature flags without recompiling, and `--save-logs /tmp/micro-logs`.

## Running Tier 2R (Guardrail) & Tier 2C (Capability Suite)

After rebuilding the static `musl` binary:

```bash
# 1. Fast 4.5-min regression floor
./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-canary-s42
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t0s42 \
  jobs/feat-<name>-canary-s42

# 2. Stratified 12-task capability screen (strict subset of capability-20)
./.agents/skills/terminal-bench-2-1/run_capability_bench.sh --fast feat-<name>-cap12-s42
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
  jobs/feat-<name>-cap12-s42

# 3. Full 20-task capability confirmation (add seeds with ITSY_SEEDS="42 101" for pass@2 & pass^2)
./.agents/skills/terminal-bench-2-1/run_capability_bench.sh feat-<name>-cap20-s42
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
  jobs/feat-<name>-cap20-s42
```

## Decision Rules

- **One hypothesis per gate:** Never bundle multiple behavioral changes before passing Tiers 0 → 1 → 2R → 2C.
- **Prefer subtraction on ties:** If removing a rule, tool, or nudge matches pass rate while cutting uncached tokens or latency (or simplifying code), keep the simpler harness.
- **Never trust `n=4` binary deltas:** Use `capability-20` (and multi-seed `k>=2` for `pass@k` + `pass^k` + McNemar p + clustered 95% CI) before claiming a capability win.
- **Kill early on KV drops or warning churn:** Never ignore rising `kv_cache_drops`, `command_thrash`, or harness warnings.
