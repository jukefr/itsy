---
name: fast-eval-loop
description: Generate high-signal agent improvement ideas from trace autopsies and validate itsy harness changes in seconds to minutes via a 4-tier eval pyramid (offline replay, containerless host micro-bench, borderline Harbor canary, release suite). Use when brainstorming, prioritizing, or A/B testing changes to itsy prompts, tools, KV-cache behavior, edit formats, loop guards, or verification logic without wasting hours on full container benchmarks.
---

# Fast Eval Loop (4-Tier Iteration Pyramid)

Stop guessing what to improve and stop waiting 20+ minutes on noisy binary container runs to discover whether an idea helped. Mine existing traces for the top bottleneck first, then push every candidate change through four progressively heavier gates — killing regressions or no-ops in seconds.

## Guardrail: Never Overfit

Every change must be general-purpose (never add task-specific prompt hints, benchmark filenames, or per-task tuning). Use `trace_autopsy.py` to spot *classes* of harness friction (edit mismatches, KV-cache stalls, premature stops, wasted retries), not task-specific workarounds.

## Phase 0: Find the #1 Bottleneck (Trace Autopsy)

Run the bundled autopsy script across recent `jobs/` runs before writing code:

```bash
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/
# Or target specific jobs:
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/tb21-release-* jobs/tb21-fast-*
```

Pick your next experiment from the top two outputs:
1. **Waste / Failure Pareto:** Attack the single highest-frequency harness failure mode (e.g. `old_str` mismatch retries, thinking-budget overflows, cycle blocks, bash timeouts, premature stops).
2. **Near-Miss Leaderboard:** Failed trials that already passed >=50% of verifier assertions (e.g. `10/11`, `5/6`, `3/4`). The local model already understands the domain; removing one piece of harness friction flips `0 -> 1`.

## The 4-Tier Validation Pyramid

| Tier | Runtime | Command | Gate to Advance |
| --- | --- | --- | --- |
| **Tier 0: Offline Replay & Unit Checks** | **~2–5s** (0 LLM calls) | `cargo test --workspace` + trace replay / KV-prefix invariance tests | 100% unit tests pass, 0 clippy warnings, false-positive rate drops or stays 0% on replayed traces |
| **Tier 1: Containerless Host Micro-Bench** | **~60–90s** (0 Podman!) | `python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py --save /tmp/micro-base.json` then `--compare /tmp/micro-base.json` | Partial assertion score rises or holds while wall-clock, tool calls, or wasted retries drop |
| **Tier 2: Borderline Harbor Canary** | **~5–8 min** | `./.agents/skills/terminal-bench-2-1/run_fast_bench.sh feat-<name>` (+ 1–2 near-miss tasks via `harbor run --include-task-name ...`) | Fast suite passes cleanly and near-miss partial pytest counts improve without new harness errors |
| **Tier 3: Release Suite** | **~15–20 min** | `./.agents/skills/terminal-bench-2-1/run_release_bench.sh release-<name>` | Run **only** before cutting a release or landing major loop changes after Tiers 0–2 are green |

## Running Tier 1 (Host Micro-Bench)

`micro_bench.py` runs 6 self-contained coding tasks directly in host tempdirs (no Podman startup, no container builds) and measures continuous signals: partial assertion count, task pass count, total wall-clock seconds, tool calls, and wasted calls (thinking aborts, cycle blocks, patch errors, timeouts).

```bash
# 1. Build host binary and capture baseline (~60–90s)
cargo build --release
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
  --binary target/release/itsy \
  --save /tmp/micro-base.json

# 2. Apply your change, rebuild, and A/B compare
cargo build --release
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
  --binary target/release/itsy \
  --compare /tmp/micro-base.json \
  --save /tmp/micro-cand.json
```

Useful flags:
- `--model mimo-v2.6:latest` (default) or test a stronger local model such as `devstral-small-2` / `qwen3-coder:30b` to separate 9B ceilings from harness bottlenecks.
- `--tasks py_bugfix_tests,multi_hunk_patch` to iterate on a 20-second subset before running all 6 tasks.
- `--set key=value` (repeatable) to A/B test config/feature flags without recompiling, and `--save-logs /tmp/micro-logs` to inspect raw agent traces.
- `--timeout 60` per-task cap (default `60s`).

## Decision Rules

- **Kill early at Tier 0 or Tier 1:** If a change adds wasted calls, slows down Tier 1 wall-clock without improving partial assertions, or breaks KV-prefix stability, revert or adjust immediately without touching Harbor.
- **Inspect traces on every unexpected drop:** Never average away a single-task failure without reading its trace; single-attempt 9B variance looks identical to a real bug until you read the log.
- **Always run Tier 3 before tagging a release:** Pair with `.agents/skills/benchmark-driven-development/SKILL.md` and `diff.py` before updating `docs/benchmarks.md` or releasing.

## Verification

```bash
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/tb21-fast-v0.2.9 2>/dev/null || python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py --help
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py --list
cargo clippy --workspace --all-targets -- -D warnings
```
