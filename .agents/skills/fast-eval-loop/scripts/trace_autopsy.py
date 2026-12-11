#!/usr/bin/env python3
"""Trace autopsy for itsy Harbor benchmark jobs.

Scans one or more Harbor job directories (or a parent `jobs/` folder), aggregates
harness waste/failure modes into a Pareto table, surfaces "near-miss" failed
trials with high partial verifier pass rates, and lists slowest passing trials.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PYTEST_SUMMARY_RE = re.compile(
    r"(?:(?P<failed>\d+)\s+failed,\s*)?(?P<passed>\d+)\s+passed"
    r"|(?P<passed2>\d+)\s+passed,\s*(?P<failed2>\d+)\s+failed"
)

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("thinking_budget_overflow", re.compile(r"thinking exceeded budget")),
    ("thinking_degen_loop", re.compile(r"thinking degeneration loop detected")),
    ("thinking_cooldown", re.compile(r"pausing thinking for \d+ turns")),
    ("output_degen_loop", re.compile(r"output degeneration loop|OutputLoopDetected")),
    ("cycle_blocked", re.compile(r"cycle-blocked:")),
    ("stuck_recovery", re.compile(r"stuck — .*injecting recovery")),
    ("stuck_turn_ended", re.compile(r"stuck — .*ending turn")),
    ("bash_stagnation", re.compile(r"bash stagnation:")),
    ("workspace_progress_nudge", re.compile(r"workspace-progress nudge:")),
    ("unfinished_intent_nudge", re.compile(r"announced an action without calling a tool")),
    ("pre_completion_nudge", re.compile(r"pre-completion verification:")),
    ("auto_validate_retry", re.compile(r"AUTO-VALIDATE|improvement_loop|fix attempt")),
    ("bash_timeout_60s", re.compile(r"Timed out \(killed after \d+s\)")),
    ("trial_timeout", re.compile(r"\[itsy-bench\] trial timed out")),
    ("patch_or_tool_error", re.compile(r"✗ (?:Patch failed|old_str|Target not found|Missing|Invalid|Refused|read_and_patch rejected|write_file rejected)")),
    ("non_zero_exit", re.compile(r"✗ Exit code (?!(?:1)\b)\d+")),
]


def parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def discover_trial_dirs(paths: list[str]) -> list[Path]:
    trials: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        expanded = glob.glob(raw) or [raw]
        for item in expanded:
            p = Path(item)
            if not p.exists():
                continue
            # Direct trial directory
            if (p / "result.json").is_file() and (p / "agent").is_dir():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    trials.append(p)
                continue
            # Job directory containing trials, or parent jobs/ containing jobs
            for res in p.glob("*/result.json"):
                tdir = res.parent
                if (tdir / "agent").is_dir():
                    rp = tdir.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        trials.append(tdir)
            for res in p.glob("*/*/result.json"):
                tdir = res.parent
                if (tdir / "agent").is_dir():
                    rp = tdir.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        trials.append(tdir)
    return sorted(trials)


def parse_partial_pytest(verifier_out: Path) -> tuple[int, int] | None:
    if not verifier_out.is_file():
        return None
    text = verifier_out.read_text(errors="replace")
    matches = list(PYTEST_SUMMARY_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    if m.group("passed") is not None:
        passed = int(m.group("passed"))
        failed = int(m.group("failed") or 0)
    else:
        passed = int(m.group("passed2"))
        failed = int(m.group("failed2"))
    total = passed + failed
    return (passed, total) if total > 0 else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze itsy Harbor traces for top bottlenecks and near-misses.")
    ap.add_argument("paths", nargs="+", help="Job dir(s), trial dir(s), or parent jobs/ directory")
    ap.add_argument("--top", type=int, default=12, help="Max near-miss / slowest entries to display")
    ap.add_argument("--min-partial", type=float, default=0.5, help="Minimum partial pass ratio for near-misses (0..1)")
    args = ap.parse_args()

    trials = discover_trial_dirs(args.paths)
    if not trials:
        print("No trial directories found.", file=sys.stderr)
        return 1

    event_totals: Counter[str] = Counter()
    event_trials: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    near_misses: list[tuple[float, int, int, str, float, str]] = []
    slow_passes: list[tuple[float, int, str, str]] = []

    n_pass = 0
    n_fail = 0
    n_exc = 0
    total_tool_calls = 0

    for tdir in trials:
        try:
            td = json.loads((tdir / "result.json").read_text())
        except Exception:
            continue
        task = (td.get("task_name") or tdir.name).removeprefix("terminal-bench/")
        job_name = tdir.parent.name
        rew = ((td.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        exc = (td.get("exception_info") or {}).get("exception_type")
        ae = td.get("agent_execution") or {}
        t0, t1 = parse_ts(ae.get("started_at")), parse_ts(ae.get("finished_at"))
        dur = (t1 - t0).total_seconds() if t0 and t1 else 0.0

        if exc:
            n_exc += 1
        elif rew == 1.0:
            n_pass += 1
        else:
            n_fail += 1

        log_path = tdir / "agent" / "itsy.txt"
        clean = ""
        n_tools = 0
        if log_path.is_file():
            clean = ANSI_RE.sub("", log_path.read_text(errors="replace"))
            called = re.findall(r"⚙\s+(\S+)", clean)
            n_tools = len(called)
            total_tool_calls += n_tools
            tool_counts.update(called)
            for label, pat in PATTERNS:
                hits = len(pat.findall(clean))
                if hits:
                    event_totals[label] += hits
                    event_trials[label] += 1

        if rew == 1.0:
            slow_passes.append((dur, n_tools, task, job_name))
        else:
            partial = parse_partial_pytest(tdir / "verifier" / "test-stdout.txt")
            if partial:
                p_ok, p_tot = partial
                ratio = p_ok / p_tot
                if ratio >= args.min_partial:
                    near_misses.append((ratio, p_ok, p_tot, task, dur, job_name))

    total = len(trials)
    print(f"=== Trace Autopsy: {total} trials ({n_pass} pass, {n_fail} fail, {n_exc} exc; {total_tool_calls} tool calls) ===")

    print("\n1. Harness Waste & Failure Pareto (highest-leverage targets first):")
    if event_totals:
        print(f"   {'Signal':28s} {'Hits':>6s} {'Trials':>8s} {'%Trials':>8s}")
        for label, hits in event_totals.most_common():
            tr = event_trials[label]
            pct = 100.0 * tr / total
            print(f"   {label:28s} {hits:6d} {tr:8d} {pct:7.1f}%")
    else:
        print("   (none detected)")

    print("\n2. Tool Call Distribution (top 10):")
    for name, count in tool_counts.most_common(10):
        pct = 100.0 * count / max(total_tool_calls, 1)
        print(f"   {name:20s} {count:6d} ({pct:4.1f}%)")

    print(f"\n3. Near-Miss Failed Trials (partial verifier pass >= {int(args.min_partial * 100)}%):")
    # Keep best partial ratio per unique task for clarity
    best_near: dict[str, tuple[float, int, int, str, float, str]] = {}
    for item in near_misses:
        task = item[3]
        if task not in best_near or (item[0], item[1]) > (best_near[task][0], best_near[task][1]):
            best_near[task] = item
    ranked_near = sorted(best_near.values(), key=lambda x: (-x[0], -x[1], x[4]))[: args.top]
    if ranked_near:
        print(f"   {'Task':32s} {'Tests':>7s} {'Ratio':>7s} {'Dur':>7s}  Job")
        for ratio, ok, tot, task, dur, job in ranked_near:
            print(f"   {task:32s} {ok:3d}/{tot:<3d} {ratio*100:6.1f}% {dur:6.1f}s  {job}")
    else:
        print("   (none found)")

    print(f"\n4. Slowest Passing Trials (top {min(args.top, len(slow_passes))} speed targets):")
    slow_passes.sort(key=lambda x: -x[0])
    if slow_passes:
        print(f"   {'Task':32s} {'Dur':>7s} {'Calls':>6s}  Job")
        for dur, calls, task, job in slow_passes[: args.top]:
            print(f"   {task:32s} {dur:6.1f}s {calls:6d}  {job}")
    else:
        print("   (none)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
