---
name: fast-eval-loop
description: Generate high-signal agent improvement ideas from trace autopsies and validate itsy harness changes in seconds to minutes via a 4-tier eval pyramid (offline replay, containerless host micro-bench, paired deterministic Harbor canary, release suite). Use when brainstorming, prioritizing, or A/B testing changes to itsy prompts, tools, KV-cache behavior, edit formats, loop guards, or verification logic without wasting hours on full container benchmarks.
---

# Fast Eval Loop (4-Tier Iteration Pyramid)

Stop guessing what to improve and stop waiting 20+ minutes on noisy unseeded container runs to discover whether an idea helped. Mine existing traces for the top bottleneck first, enforce **one hypothesis per gate**, and push every candidate change through four progressively heavier deterministic gates.

## Guardrail: Never Overfit

Every change must be general-purpose (never add task-specific prompt hints, benchmark filenames, or per-task tuning). Use `trace_autopsy.py` to spot *classes* of harness friction (edit mismatches, KV-cache stalls, premature stops, wasted retries), not task-specific workarounds.

## Phase 0: Find the #1 Bottleneck (Trace Autopsy)

Run the bundled autopsy script across recent `jobs/` runs before writing code:

```bash
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/
# Or target specific jobs:
python3 .agents/skills/fast-eval-loop/scripts/trace_autopsy.py jobs/tb21-canary-* jobs/tb21-release-*
```

Pick your next experiment from the top two outputs:
1. **Waste / Failure Pareto:** Attack the single highest-frequency harness failure mode (e.g. `old_str` mismatch retries, thinking-budget overflows, cycle blocks, bash timeouts, premature stops).
2. **Near-Miss Leaderboard:** Failed trials that already passed >=50% of verifier assertions (e.g. `10/11`, `5/6`, `3/4`). The local model already understands the domain; removing one piece of harness friction flips `0 -> 1`.

## The 4-Tier Validation Pyramid

| Tier | Runtime | Command | Gate to Advance |
| --- | --- | --- | --- |
| **Tier 0: Offline Trace Replay & KV Lock** | **~0.2s** (0 GPU) | `cargo test -p itsy --test tier0_trace_replay` (+ `cargo test --workspace`) | 0 false positives on 25 archived `>=1500`-char passing reasoning traces & 8 passing trajectories (152 turns); Call #1 prompt & 14-tool `plan` schema invariant; `trim_output` preserves head+tail; compaction keeps goal + tool pairing |
| **Tier 1: Containerless Host Micro-Bench** | **~2–3 min/seed** (0 Podman!) | `python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py --compare .agents/skills/benchmark-driven-development/baselines/tier1-micro-v0.2.16-t0s42.json` | 10 tasks (6 core + 4 bash/git/server/large-file stress) at `temp=0, seed=42`, Harbor-aligned flags (`bash_timeout=60`, `code_graph` on). Exit 0 required: no assertion drop, no task drop, warnings `<= base + 1`, tool calls `<= 1.15x + 3` |
| **Tier 2: Paired Deterministic Canary** | **~5–9 min/seed** | `./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>` then `./.agents/skills/benchmark-driven-development/diff.py <baseline> jobs/feat-<name>` | 4 solvable TB21 tasks (`fix-git`, `git-leak-recovery`, `pypi-server`, `kv-store-grpc`; COBOL omitted) at fixed `temp=0, seed=42` (regression floor) and optionally `temp=0.1, seed=42` (headroom check). No reward regression and warnings `<= base + 4` |
| **Tier 3: Release Suite** | **~15–20 min** | `./.agents/skills/terminal-bench-2-1/run_release_bench.sh release-<name>` | Standard unseeded `temp=0.1` 5-tier × 2-attempt verification. Run **only** before cutting a release after Tiers 0–2 are green |

## Running Tier 0 (Offline Replay)

`crates/itsy/tests/tier0_trace_replay.rs` replays real archived `v0.2.13` passing traces from `crates/itsy/tests/fixtures/tier0_replay.json` directly against production `build_system_prompt`, `get_all_tools`, `reasoning_is_looping`, `output_is_degenerating`, `TurnState`, `trim_output`, `mid_turn_evict_with_tokens`, and `compact_mid_turn`.

```bash
cargo test -p itsy --test tier0_trace_replay
```

If an intentional prompt or tool-schema change fails `tier0_call1_prompt_and_tool_schema_invariance`, update that snapshot only after proving the change wins at Tiers 1 and 2.

## Running Tier 1 (Host Micro-Bench)

`micro_bench.py` runs 10 containerless host tasks (6 core edit/compile/refactor tasks + 4 stress tasks: `git_history_recovery`, `local_http_service`, `noisy_log_debug`, `large_file_targeted_edit`) at `temp=0, seed=42` by default, aligned with Harbor flags (`bash_timeout=60`, `thinking_budget=1024`, `features.clarifier=false`, `code_graph` enabled):

```bash
# 1. Build host binary and compare against archived v0.2.16 baseline (enforces exit-code gate)
cargo build --release
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py \
  --binary target/release/itsy \
  --compare .agents/skills/benchmark-driven-development/baselines/tier1-micro-v0.2.16-t0s42.json \
  --save /tmp/micro-cand.json
```

Useful flags:
- `--suite core` (6 fast tasks, ~60s) or `--suite stress` (4 harder bash/git/server/large-file tasks, ~90s) or `--suite full` (all 10, default).
- `--seeds 42,101` to run paired multi-seed verification against `tier1-micro-v0.2.16-t0s42-101.json`.
- `--tasks git_history_recovery,local_http_service` to iterate on a quick subset.
- `--set key=value` (repeatable) to A/B test config/feature flags without recompiling, and `--save-logs /tmp/micro-logs` to inspect raw agent traces.

## Running Tier 2 (Paired Deterministic Canary)

After rebuilding the static `musl` binary, run the COBOL-free paired canary on the same fixed seed(s) as the archived baseline:

```bash
./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-s42
./.agents/skills/benchmark-driven-development/diff.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t0s42 \
  jobs/feat-<name>-s42

# Optional production-temp paired confirmation before Tier 3 (tests headroom on temp=0.1):
ITSY_TEMPERATURE=0.1 ITSY_SEED=42 ./.agents/skills/terminal-bench-2-1/run_canary_bench.sh feat-<name>-t01s42
./.agents/skills/benchmark-driven-development/diff.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-canary-v0.2.16-t01s42 \
  jobs/feat-<name>-t01s42
```

## Decision Rules

- **One hypothesis per gate:** Never bundle multiple behavioral changes before passing Tiers 0 → 1 → 2.
- **Kill early on warning churn or call inflation:** Do not ignore rising `thinking_degen_loop`, `stuck_recovery`, `cycle_blocked`, or `workspace_progress_nudge` counts just because binary pass counts held. Both `micro_bench.py --compare` and `diff.py` enforce warning/regression gates automatically.
- **Always compare paired seeds on Tiers 1 and 2:** Unseeded 9B runs (`temp=0.1, seed=None`) swing ±20% on small suites; reserve unseeded runs for final Tier-3 release checks.
- **Always run Tier 3 before tagging a release:** Pair with `.agents/skills/benchmark-driven-development/SKILL.md` before updating `docs/benchmarks.md` or releasing.

## Verification

```bash
cargo test -p itsy --test tier0_trace_replay
python3 .agents/skills/fast-eval-loop/scripts/micro_bench.py --list
cargo clippy --workspace --all-targets -- -D warnings
```