#!/usr/bin/env python3
"""Compare two terminal-bench-2 job outputs side by side.

Usage:
    diff.py <baseline-job-dir> <feature-job-dir>

A job dir is whatever `harbor run --jobs-dir <X> --job-name <Y>` produces,
i.e. `<X>/<Y>/` containing `result.json` plus one subdir per trial. The
script reads:

    result.json                        for mean reward + trial counts
    <task>__<id>/result.json           for agent_execution duration
    <task>__<id>/verifier/reward.txt   for per-task pass counts
    <task>__<id>/agent/itsy.txt        for tool calls and harness warnings (if present)

Output: a tabular diff showing reward delta, per-task pass-count delta,
trials erred, average agent duration, tool calls, and harness warnings.
Exit code is 0 on improvement/pass, 1 on regression (accuracy drop or warning
churn spike without accuracy gain), 2 on noise/insufficient data.

Keep this script narrow — it lives next to its skill on purpose.
Don't grow it into a general-purpose CLI.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
WARN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"thinking exceeded budget"),
    re.compile(r"thinking degeneration loop"),
    re.compile(r"output degeneration loop|OutputLoopDetected"),
    re.compile(r"cycle-blocked:"),
    re.compile(r"stuck — .*injecting recovery"),
    re.compile(r"stuck — .*ending turn"),
    re.compile(r"bash stagnation:"),
    re.compile(r"workspace-progress nudge:"),
    re.compile(r"Timed out \(killed after \d+s\)"),
    re.compile(r"\[itsy-bench\] trial timed out"),
]


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def load_job(job_dir: Path) -> dict:
    """Read everything we need out of a single job dir."""
    result_path = job_dir / "result.json"
    if not result_path.exists():
        sys.exit(f"error: {result_path} does not exist")
    raw = json.loads(result_path.read_text())
    stats = raw.get("stats", {})
    evals = stats.get("evals", {})
    if not evals:
        sys.exit(f"error: {result_path} has no evals block")
    eval_block = next(iter(evals.values()))
    mean = eval_block.get("metrics", [{}])[0].get("mean")

    per_task: dict[str, dict] = defaultdict(
        lambda: {"passes": 0, "attempts": 0, "rewards": []}
    )
    total_wall = 0.0
    n_wall = 0
    total_calls = 0
    total_warns = 0
    n_with_logs = 0

    for trial in sorted(job_dir.glob("*__*")):
        if not trial.is_dir():
            continue
        m = re.match(r"^(.+)__[A-Za-z0-9]+$", trial.name)
        if not m:
            continue
        task = m.group(1)
        reward_file = trial / "verifier" / "reward.txt"
        if not reward_file.exists():
            continue
        try:
            r = float(reward_file.read_text().strip())
        except ValueError:
            continue
        per_task[task]["attempts"] += 1
        per_task[task]["rewards"].append(r)
        if r == 1.0:
            per_task[task]["passes"] += 1

        # Prefer authoritative agent_execution timestamps from trial result.json.
        trial_res = trial / "result.json"
        got_dur = False
        if trial_res.exists():
            try:
                td = json.loads(trial_res.read_text())
                ae = td.get("agent_execution") or {}
                t0 = _parse_iso(ae.get("started_at"))
                t1 = _parse_iso(ae.get("finished_at"))
                if t0 and t1:
                    total_wall += (t1 - t0).total_seconds()
                    n_wall += 1
                    got_dur = True
            except Exception:
                pass
        if not got_dur:
            log = trial / "trial.log"
            if log.exists():
                for line in log.read_text(errors="ignore").splitlines():
                    m2 = re.search(r"elapsed[:= ]+(\d+(?:\.\d+)?)\s*s", line)
                    if m2:
                        total_wall += float(m2.group(1))
                        n_wall += 1
                        break

        # Tool calls and harness warnings from agent/itsy.txt when archived.
        agent_txt = trial / "agent" / "itsy.txt"
        if agent_txt.is_file():
            clean = ANSI_RE.sub("", agent_txt.read_text(errors="replace"))
            total_calls += len(re.findall(r"⚙\s+\S+", clean))
            total_warns += sum(len(pat.findall(clean)) for pat in WARN_PATTERNS)
            n_with_logs += 1

    return {
        "label": job_dir.name,
        "path": str(job_dir),
        "mean_reward": mean,
        "n_total": raw.get("n_total_trials"),
        "n_completed": stats.get("n_completed_trials"),
        "n_errored": stats.get("n_errored_trials"),
        "per_task": dict(per_task),
        "wall_s_per_trial": (total_wall / n_wall) if n_wall else None,
        "n_with_wallclock": n_wall,
        "total_calls": total_calls if n_with_logs else None,
        "total_warns": total_warns if n_with_logs else None,
        "n_with_logs": n_with_logs,
    }


def fmt(x, w=8, fmt_spec=".3f"):
    if x is None:
        return f"{'—':>{w}}"
    if isinstance(x, float):
        return f"{x:>{w}{fmt_spec}}"
    return f"{x:>{w}}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path, help="baseline job dir")
    ap.add_argument("feature", type=Path, help="feature job dir")
    ap.add_argument("--threshold", type=float, default=0.02,
                    help="reward delta required to count as improvement (default 0.02)")
    ap.add_argument("--max-warn-increase", type=int, default=4,
                    help="max allowed warning increase when reward does not improve (default 4)")
    args = ap.parse_args()

    a = load_job(args.baseline)
    b = load_job(args.feature)

    print()
    print(f"{'metric':<22} {a['label'][:22]:>22} {b['label'][:22]:>22}   delta")
    print("─" * 80)
    delta_reward = (b["mean_reward"] or 0) - (a["mean_reward"] or 0)
    print(f"{'mean_reward':<22} {fmt(a['mean_reward']):>22} {fmt(b['mean_reward']):>22}   {delta_reward:+.3f}")
    print(f"{'completed':<22} {fmt(a['n_completed']):>22} {fmt(b['n_completed']):>22}   {(b['n_completed'] or 0)-(a['n_completed'] or 0):+d}")
    print(f"{'errored':<22} {fmt(a['n_errored']):>22} {fmt(b['n_errored']):>22}   {(b['n_errored'] or 0)-(a['n_errored'] or 0):+d}")
    if a["wall_s_per_trial"] is not None or b["wall_s_per_trial"] is not None:
        print(f"{'avg agent s / trial':<22} {fmt(a['wall_s_per_trial'], fmt_spec='.1f'):>22} {fmt(b['wall_s_per_trial'], fmt_spec='.1f'):>22}   ", end="")
        if a["wall_s_per_trial"] and b["wall_s_per_trial"]:
            print(f"{(b['wall_s_per_trial']-a['wall_s_per_trial'])/a['wall_s_per_trial']*100:+.1f}%")
        else:
            print("(missing)")
    if a["total_calls"] is not None or b["total_calls"] is not None:
        d_calls = (
            f"{b['total_calls'] - a['total_calls']:+d}"
            if a["total_calls"] is not None and b["total_calls"] is not None
            else "(partial)"
        )
        print(f"{'total tool calls':<22} {fmt(a['total_calls']):>22} {fmt(b['total_calls']):>22}   {d_calls}")
    if a["total_warns"] is not None or b["total_warns"] is not None:
        d_warns = (
            f"{b['total_warns'] - a['total_warns']:+d}"
            if a["total_warns"] is not None and b["total_warns"] is not None
            else "(partial)"
        )
        print(f"{'harness warnings':<22} {fmt(a['total_warns']):>22} {fmt(b['total_warns']):>22}   {d_warns}")

    # Per-task pass diff
    tasks = sorted(set(a["per_task"]) | set(b["per_task"]))
    regressed = []
    improved = []
    if tasks:
        print()
        print(f"{'task':<32} {'baseline':>10} {'feature':>10}   delta")
        print("─" * 80)
        for t in tasks:
            ap_ = a["per_task"].get(t, {"passes": 0, "attempts": 0})
            bp_ = b["per_task"].get(t, {"passes": 0, "attempts": 0})
            ap_s = f"{ap_['passes']}/{ap_['attempts']}"
            bp_s = f"{bp_['passes']}/{bp_['attempts']}"
            diff = bp_["passes"] - ap_["passes"]
            mark = "↑" if diff > 0 else ("↓" if diff < 0 else " ")
            print(f"{t:<32} {ap_s:>10} {bp_s:>10}   {mark} {diff:+d}")
            if diff < 0:
                regressed.append(t)
            elif diff > 0:
                improved.append(t)

        print()
        if regressed:
            print(f"REGRESSIONS: {', '.join(regressed)}")
        if improved:
            print(f"IMPROVEMENTS: {', '.join(improved)}")

    warn_regression = (
        a["total_warns"] is not None
        and b["total_warns"] is not None
        and (b["total_warns"] - a["total_warns"]) > args.max_warn_increase
        and delta_reward < args.threshold
    )

    print()
    print("─" * 80)
    if delta_reward <= -args.threshold:
        print(f"VERDICT: regression ({delta_reward:+.3f} ≤ -{args.threshold}) — revert or gate")
        return 1
    if warn_regression:
        print(
            f"VERDICT: warning-churn regression (+{b['total_warns'] - a['total_warns']} warnings > +{args.max_warn_increase}) — revert or investigate"
        )
        return 1
    if delta_reward >= args.threshold:
        print(f"VERDICT: improvement ({delta_reward:+.3f} ≥ {args.threshold})")
        return 0
    if not regressed and (a["mean_reward"] or 0) >= 0.999 and (b["mean_reward"] or 0) >= 0.999:
        print("VERDICT: hold at 100% (0 regressions)")
        return 0
    print(f"VERDICT: flat/noise ({delta_reward:+.3f} within ±{args.threshold}) — check speed/calls or add seeds")
    return 2


if __name__ == "__main__":
    sys.exit(main())
