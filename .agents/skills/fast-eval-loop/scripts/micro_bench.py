#!/usr/bin/env python3
"""Tier-1 containerless host micro-benchmark for rapid itsy harness iteration.

Runs 6 self-contained coding tasks directly in temporary host directories (no
Podman or Harbor overhead, ~60-90s total) against local Ollama, recording
continuous proxy metrics (partial assertions, wall-clock seconds, tool calls,
and wasted calls) with `--save` and `--compare` A/B diffing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class TaskResult:
    name: str
    passed: bool
    assertions_passed: int
    assertions_total: int
    duration_s: float
    tool_calls: int
    wasted_calls: int
    timed_out: bool
    detail: str


@dataclass
class MicroTask:
    name: str
    prompt: str
    setup: Callable[[Path], None]
    verify: Callable[[Path], tuple[int, int, str]]


# ── Task 1: Multi-file Python bugfix + pytest/unittest ──────────────────────

def _setup_py_bugfix(root: Path) -> None:
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "pricing.py").write_text(
        """\
from dataclasses import dataclass

@dataclass
class LineItem:
    name: str
    unit_cents: int
    qty: int

def subtotal_cents(items: list[LineItem]) -> int:
    return sum(i.unit_cents * i.qty for i in items)

def apply_discount(amount_cents: int, percent: float) -> int:
    if percent < 0 or percent > 100:
        raise ValueError("percent out of range")
    # BUG: truncates instead of rounding to nearest cent, and subtracts wrong term
    return int(amount_cents - (amount_cents * percent / 100.0))

def total_cents(items: list[LineItem], discount_pct: float = 0.0, tax_pct: float = 0.0) -> int:
    sub = subtotal_cents(items)
    # BUG: applies tax before discount instead of after discount
    taxed = round(sub * (1.0 + tax_pct / 100.0))
    return apply_discount(taxed, discount_pct)
"""
    )
    (root / "tests").mkdir()
    (root / "tests" / "test_pricing.py").write_text(
        """\
import unittest
from pkg.pricing import LineItem, apply_discount, subtotal_cents, total_cents

class PricingTests(unittest.TestCase):
    def test_subtotal(self):
        items = [LineItem("a", 199, 2), LineItem("b", 50, 3)]
        self.assertEqual(subtotal_cents(items), 548)

    def test_discount_rounding(self):
        # 10% off 199 cents -> 19.9 off -> 179.1 -> rounds to 179
        self.assertEqual(apply_discount(199, 10), 179)
        # 15% off 1005 cents -> 150.75 off -> 854.25 -> rounds to 854
        self.assertEqual(apply_discount(1005, 15), 854)

    def test_discount_before_tax(self):
        # subtotal = 1000, 10% discount -> 900, 8.25% tax -> 974.25 -> 974
        items = [LineItem("widget", 250, 4)]
        self.assertEqual(total_cents(items, discount_pct=10.0, tax_pct=8.25), 974)

    def test_invalid_discount(self):
        with self.assertRaises(ValueError):
            apply_discount(100, -5)
        with self.assertRaises(ValueError):
            apply_discount(100, 105)

if __name__ == "__main__":
    unittest.main()
"""
    )


def _verify_py_bugfix(root: Path) -> tuple[int, int, str]:
    p = subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
    )
    out = p.stdout + "\n" + p.stderr
    ok = len(re.findall(r"\.\.\.\s+ok$", out, re.M))
    total = 4
    return min(ok, total), total, f"rc={p.returncode}"


# ── Task 2: Rust compile error + unit test ──────────────────────────────────

def _setup_rs_compile(root: Path) -> None:
    (root / "src").mkdir()
    (root / "Cargo.toml").write_text(
        """\
[package]
name = "micro_stats"
version = "0.1.0"
edition = "2021"
"""
    )
    (root / "src" / "lib.rs").write_text(
        """\
pub fn moving_average(values: &[f64], window: usize) -> Vec<f64> {
    if window == 0 || values.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    for slice in values.windows(window) {
        let sum: f64 = slice.iter().sum();
        // BUG: type mismatch (usize division)
        out.push(sum / window);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_window_2() {
        let got = moving_average(&[2.0, 4.0, 6.0, 8.0], 2);
        assert_eq!(got, vec![3.0, 5.0, 7.0]);
    }

    #[test]
    fn handles_edge_windows() {
        assert!(moving_average(&[1.0, 2.0], 0).is_empty());
        assert!(moving_average(&[1.0, 2.0], 5).is_empty());
        assert_eq!(moving_average(&[1.0, 3.0, 5.0], 3), vec![3.0]);
    }
}
"""
    )


def _verify_rs_compile(root: Path) -> tuple[int, int, str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    p = subprocess.run(
        ["cargo", "test"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = p.stdout + "\n" + p.stderr
    m = re.search(r"(\d+) passed;\s*(\d+) failed", out)
    passed = int(m.group(1)) if m else 0
    return min(passed, 2), 2, f"rc={p.returncode}"


# ── Task 3: Multi-hunk indentation-sensitive edit ───────────────────────────

def _setup_multi_hunk(root: Path) -> None:
    (root / "formatters.py").write_text(
        """\
def format_user_row(row: dict) -> str:
    name = row.get("name", "")
    role = row.get("role", "guest")
    if not name:
        return "anonymous (" + role + ")"
    return f"{name} ({role})"


def format_admin_row(row: dict) -> str:
    name = row.get("name", "")
    role = row.get("role", "admin")
    if not name:
        return "anonymous (" + role + ")"
    return f"[ADMIN] {name} ({role})"


def format_audit_row(row: dict) -> str:
    name = row.get("name", "")
    action = row.get("action", "noop")
    if not name:
        return "anonymous: " + action
    return f"{name}: {action}"


def normalize_tag(tag: str) -> str:
    return tag.strip().lower().replace(" ", "_")
"""
    )


def _verify_multi_hunk(root: Path) -> tuple[int, int, str]:
    code = """\
import formatters as f
checks = [
    f.format_user_row({"name": "  Ada  ", "role": "dev"}) == "Ada (dev)",
    f.format_user_row({"name": "   ", "role": "dev"}) == "anonymous (dev)",
    f.format_admin_row({"name": "  Linus  ", "role": "root"}) == "[ADMIN] Linus (root)",
    f.format_admin_row({"name": "   ", "role": "root"}) == "anonymous (root)",
    f.format_audit_row({"name": "  Grace  ", "action": "deploy"}) == "Grace: deploy",
    f.format_audit_row({"name": "   ", "action": "deploy"}) == "anonymous: deploy",
    f.normalize_tag("  Hello   World  ") == "hello_world",
]
print(sum(checks), len(checks))
"""
    p = subprocess.run(["python3", "-c", code], cwd=root, capture_output=True, text=True, timeout=10)
    if p.returncode != 0:
        return 0, 7, f"err={p.stderr.strip()[:120]}"
    parts = p.stdout.strip().split()
    return int(parts[0]), int(parts[1]), "ok"


# ── Task 4: JSON config + Python loader update ──────────────────────────────

def _setup_json_config(root: Path) -> None:
    (root / "config.json").write_text(
        json.dumps(
            {
                "service": "worker",
                "retries": 2,
                "timeout_ms": 5000,
                "features": {"metrics": False, "gzip": False},
            },
            indent=2,
        )
        + "\n"
    )
    (root / "loader.py").write_text(
        """\
import json
from pathlib import Path

def load_settings(path: str = "config.json") -> dict:
    data = json.loads(Path(path).read_text())
    return {
        "service": data["service"],
        "retries": data["retries"],
        "timeout_ms": data["timeout_ms"],
    }
"""
    )


def _verify_json_config(root: Path) -> tuple[int, int, str]:
    checks = 0
    total = 4
    try:
        cfg = json.loads((root / "config.json").read_text())
        if cfg.get("retries") == 5:
            checks += 1
        if cfg.get("features", {}).get("metrics") is True:
            checks += 1
    except Exception as exc:
        return 0, total, f"bad json: {exc}"
    p = subprocess.run(
        [
            "python3",
            "-c",
            "import loader; s = loader.load_settings(); "
            "print(int(s.get('retries') == 5), int(s.get('metrics') is True))",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if p.returncode == 0 and len(p.stdout.strip().split()) == 2:
        a, b = p.stdout.strip().split()
        checks += int(a) + int(b)
    return checks, total, f"rc={p.returncode}"


# ── Task 5: Error recovery on malformed CSV input ───────────────────────────

def _setup_recovery(root: Path) -> None:
    (root / "sample.csv").write_text(
        "id,score\n1,10\n2,bad\n3,\n4,20\n5,30\n"
    )
    (root / "summarize.py").write_text(
        """\
import csv, sys

def mean_score(path: str) -> float:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    vals = [float(r["score"]) for r in rows]
    return sum(vals) / len(vals)

if __name__ == "__main__":
    print(f"{mean_score(sys.argv[1]):.2f}")
"""
    )


def _verify_recovery(root: Path) -> tuple[int, int, str]:
    code = """\
import tempfile, summarize
ok = 0
# 1. Handles sample.csv ignoring invalid/empty rows -> (10+20+30)/3 = 20.0
if abs(summarize.mean_score("sample.csv") - 20.0) < 1e-6:
    ok += 1
# 2. Handles all-invalid CSV without ZeroDivisionError -> returns 0.0
with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
    tf.write("id,score\\n1,oops\\n2,\\n")
    p = tf.name
if summarize.mean_score(p) == 0.0:
    ok += 1
print(ok)
"""
    p = subprocess.run(["python3", "-c", code], cwd=root, capture_output=True, text=True, timeout=10)
    ok = int(p.stdout.strip()) if p.returncode == 0 and p.stdout.strip().isdigit() else 0
    return ok, 2, f"rc={p.returncode}"


# ── Task 6: Cross-file search & symbol rename ───────────────────────────────

def _setup_refactor(root: Path) -> None:
    (root / "mathutil.py").write_text("def calc_val(x, y):\n    return x * 2 + y\n")
    (root / "a.py").write_text("from mathutil import calc_val\n\ndef run_a():\n    return calc_val(3, 1)\n")
    (root / "b.py").write_text("from mathutil import calc_val\n\ndef run_b():\n    return calc_val(5, 4)\n")
    (root / "app.py").write_text("from a import run_a\nfrom b import run_b\n\ndef total():\n    return run_a() + run_b()\n")


def _verify_refactor(root: Path) -> tuple[int, int, str]:
    checks = 0
    total = 4
    files = ["mathutil.py", "a.py", "b.py", "app.py"]
    no_old = all("calc_val" not in (root / f).read_text() for f in files)
    if no_old:
        checks += 1
    if "def compute_weighted(" in (root / "mathutil.py").read_text():
        checks += 1
    p = subprocess.run(
        [
            "python3",
            "-c",
            "import mathutil, app; "
            "print(int(mathutil.compute_weighted(3, 1) == 7), int(app.total() == 21))",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if p.returncode == 0 and len(p.stdout.strip().split()) == 2:
        a, b = p.stdout.strip().split()
        checks += int(a) + int(b)
    return checks, total, f"rc={p.returncode}"


TASKS: list[MicroTask] = [
    MicroTask(
        name="py_bugfix_tests",
        prompt="Fix the bugs in pkg/pricing.py so all unit tests in tests/test_pricing.py pass. Run the tests to verify.",
        setup=_setup_py_bugfix,
        verify=_verify_py_bugfix,
    ),
    MicroTask(
        name="rs_compile_fix",
        prompt="Fix the compile error in src/lib.rs so `cargo test` builds and passes cleanly.",
        setup=_setup_rs_compile,
        verify=_verify_rs_compile,
    ),
    MicroTask(
        name="multi_hunk_patch",
        prompt=(
            "Update formatters.py so that: (1) format_user_row, format_admin_row, and format_audit_row "
            "strip leading/trailing whitespace from `name` before checking if it is empty or formatting it, "
            "and (2) normalize_tag collapses multiple internal whitespace characters into a single underscore. "
            "Verify your changes with python3."
        ),
        setup=_setup_multi_hunk,
        verify=_verify_multi_hunk,
    ),
    MicroTask(
        name="json_config_edit",
        prompt=(
            "Update config.json to set retries to 5 and features.metrics to true, and update loader.py "
            "so load_settings() also includes a boolean 'metrics' key read from features.metrics. Verify with python3."
        ),
        setup=_setup_json_config,
        verify=_verify_json_config,
    ),
    MicroTask(
        name="recovery_from_error",
        prompt=(
            "Fix summarize.py so mean_score() skips rows with missing or non-numeric scores instead of crashing, "
            "and returns 0.0 when no valid numeric scores exist. Verify against sample.csv and an all-invalid case."
        ),
        setup=_setup_recovery,
        verify=_verify_recovery,
    ),
    MicroTask(
        name="search_and_refactor",
        prompt="Rename `calc_val` to `compute_weighted` across all Python files in this directory and verify app.total() still returns 21.",
        setup=_setup_refactor,
        verify=_verify_refactor,
    ),
]


def count_metrics(raw_output: str) -> tuple[int, int]:
    clean = ANSI_RE.sub("", raw_output)
    tool_calls = len(re.findall(r"⚙\s+\S+", clean))
    waste_pats = [
        r"thinking exceeded budget",
        r"thinking degeneration loop",
        r"cycle-blocked:",
        r"stuck — ",
        r"bash stagnation:",
        r"Timed out \(killed after",
        r"✗ (?:Patch failed|old_str|Target not found|Missing|Invalid|read_and_patch rejected|write_file rejected)",
    ]
    wasted = sum(len(re.findall(p, clean)) for p in waste_pats)
    return tool_calls, wasted


def run_task(
    task: MicroTask,
    binary: Path,
    model: str,
    endpoint: str,
    timeout: int,
    extra_sets: list[str] | None = None,
    logs_dir: Path | None = None,
) -> TaskResult:
    tmp_root = Path(tempfile.mkdtemp(prefix=f"itsy-micro-{task.name}-"))
    home_dir = tmp_root / "_itsy_home"
    work_dir = tmp_root / "work"
    home_dir.mkdir()
    work_dir.mkdir()
    try:
        task.setup(work_dir)
        env = os.environ.copy()
        env["ITSY_HOME"] = str(home_dir)
        env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
        cmd = [
            str(binary),
            "--model",
            model,
            "--endpoint",
            endpoint,
            "--provider",
            "ollama",
            "--auto-approve",
            "--classic",
            "--set",
            "detected_window=32768",
            "--set",
            "bash_timeout=30",
            "--set",
            "thinking_budget=1024",
            "--set",
            "code_graph.disable=true",
            "--set",
            "traces.disable=true",
        ]
        for kv in extra_sets or []:
            cmd.extend(["--set", kv])
        cmd.extend(["-p", task.prompt])
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            out = ((exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        dur = round(time.monotonic() - t0, 2)
        if logs_dir is not None:
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / f"{task.name}.log").write_text(out)
        tool_calls, wasted = count_metrics(out)
        if timed_out:
            wasted += 1
        a_ok, a_tot, detail = task.verify(work_dir)
        return TaskResult(
            name=task.name,
            passed=(a_ok == a_tot and a_tot > 0),
            assertions_passed=a_ok,
            assertions_total=a_tot,
            duration_s=dur,
            tool_calls=tool_calls,
            wasted_calls=wasted,
            timed_out=timed_out,
            detail=detail,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def print_comparison(base_path: Path, cur: dict) -> None:
    base = json.loads(base_path.read_text())
    b_map = {r["name"]: r for r in base["results"]}
    print(f"\n=== Delta vs {base_path} ===")
    print(f"{'Task':22s} {'Assert':>13s} {'Time':>15s} {'Calls':>11s} {'Waste':>11s}")
    for r in cur["results"]:
        b = b_map.get(r["name"])
        if not b:
            continue
        da = r["assertions_passed"] - b["assertions_passed"]
        dt = r["duration_s"] - b["duration_s"]
        dc = r["tool_calls"] - b["tool_calls"]
        dw = r["wasted_calls"] - b["wasted_calls"]
        print(
            f"{r['name']:22s} "
            f"{b['assertions_passed']}/{b['assertions_total']}->{r['assertions_passed']}/{r['assertions_total']} ({da:+d}) "
            f"{b['duration_s']:5.1f}->{r['duration_s']:5.1f}s ({dt:+5.1f}) "
            f"{b['tool_calls']:2d}->{r['tool_calls']:2d} ({dc:+3d}) "
            f"{b['wasted_calls']:2d}->{r['wasted_calls']:2d} ({dw:+3d})"
        )
    print(
        f"\nTOTAL: tasks {base['tasks_passed']}/{base['tasks_total']} -> {cur['tasks_passed']}/{cur['tasks_total']}, "
        f"assertions {base['assertions_passed']}/{base['assertions_total']} -> {cur['assertions_passed']}/{cur['assertions_total']}, "
        f"time {base['total_duration_s']:.1f}s -> {cur['total_duration_s']:.1f}s ({cur['total_duration_s']-base['total_duration_s']:+.1f}s), "
        f"waste {base['total_wasted_calls']} -> {cur['total_wasted_calls']} ({cur['total_wasted_calls']-base['total_wasted_calls']:+d})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-1 containerless host micro-benchmark for itsy.")
    ap.add_argument("--binary", default="target/release/itsy", help="Path to itsy binary")
    ap.add_argument("--model", default="mimo-v2.6:latest", help="Ollama model name")
    ap.add_argument("--endpoint", default="http://localhost:11434/v1", help="OpenAI-compatible endpoint")
    ap.add_argument("--timeout", type=int, default=60, help="Per-task timeout in seconds")
    ap.add_argument("--tasks", default="", help="Comma-separated subset of task names")
    ap.add_argument("--list", action="store_true", help="List available micro-bench tasks and exit")
    ap.add_argument("--save", default="", help="Write JSON results to this path")
    ap.add_argument("--compare", default="", help="Compare against a previously saved JSON baseline")
    ap.add_argument("--set", dest="extra_sets", action="append", default=[], help="Extra `--set key=value` forwarded to itsy (repeatable)")
    ap.add_argument("--save-logs", default="", help="Optional directory to save raw per-task itsy logs for inspection")
    args = ap.parse_args()

    if args.list:
        for t in TASKS:
            print(t.name)
        return 0

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        print(f"error: binary not found at {binary} (run `cargo build --release` first)", file=sys.stderr)
        return 2

    selected = TASKS
    if args.tasks.strip():
        wanted = {x.strip() for x in args.tasks.split(",") if x.strip()}
        selected = [t for t in TASKS if t.name in wanted]
        if not selected:
            print(f"error: no matching tasks for {args.tasks}", file=sys.stderr)
            return 2

    logs_dir = Path(args.save_logs) if args.save_logs else None
    print(f"=== itsy Tier-1 Host Micro-Bench ({len(selected)} tasks, model={args.model}, cap={args.timeout}s) ===")
    results: list[TaskResult] = []
    for t in selected:
        r = run_task(t, binary, args.model, args.endpoint, args.timeout, args.extra_sets, logs_dir)
        results.append(r)
        status = "PASS" if r.passed else ("TIME" if r.timed_out else "FAIL")
        print(
            f"  [{status}] {r.name:20s}  assert={r.assertions_passed}/{r.assertions_total}  "
            f"time={r.duration_s:5.1f}s  calls={r.tool_calls:2d}  waste={r.wasted_calls:2d}  ({r.detail})"
        )

    summary = {
        "model": args.model,
        "binary": str(binary),
        "tasks_passed": sum(1 for r in results if r.passed),
        "tasks_total": len(results),
        "assertions_passed": sum(r.assertions_passed for r in results),
        "assertions_total": sum(r.assertions_total for r in results),
        "total_duration_s": round(sum(r.duration_s for r in results), 2),
        "total_tool_calls": sum(r.tool_calls for r in results),
        "total_wasted_calls": sum(r.wasted_calls for r in results),
        "results": [asdict(r) for r in results],
    }
    print(
        f"\nSUMMARY: {summary['tasks_passed']}/{summary['tasks_total']} tasks, "
        f"{summary['assertions_passed']}/{summary['assertions_total']} assertions, "
        f"{summary['total_duration_s']:.1f}s wall, "
        f"{summary['total_tool_calls']} tool calls, {summary['total_wasted_calls']} wasted"
    )

    if args.save:
        Path(args.save).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved: {args.save}")
    if args.compare:
        print_comparison(Path(args.compare), summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
