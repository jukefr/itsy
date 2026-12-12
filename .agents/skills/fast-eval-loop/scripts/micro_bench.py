#!/usr/bin/env python3
"""Tier-1 containerless host micro-benchmark for rapid itsy harness iteration.

Runs 10 self-contained coding tasks directly in temporary host directories (no
Podman or Harbor overhead) against local Ollama:
  - 6 core tasks (fast edit/compile/refactor checks, ~60-80s)
  - 4 stress tasks mirroring real Terminal-Bench failure modes:
    git history recovery, background local HTTP server + client check,
    noisy 500-line log debugging (trim_output + multi-step bash), and
    a 560-line multi-bug file edit.

Defaults to deterministic fixed-seed execution (`--temperature 0 --seeds 42`),
aligns runtime flags with Harbor (`bash_timeout=60`, `code_graph` enabled,
`features.clarifier=false`), separates harness warnings from tool errors, and
enforces an automatic non-zero exit gate in `--compare` mode on accuracy drops,
warning-churn spikes, or uncompensated tool-call inflation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

_BENCH_DIR = Path(__file__).resolve().parent.parent.parent / "benchmark-driven-development"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from telemetry import parse_itsy_log, parse_telemetry_jsonl_paths  # noqa: E402

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

WARNING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("thinking_budget_overflow", re.compile(r"thinking exceeded budget")),
    ("thinking_degen_loop", re.compile(r"thinking degeneration loop")),
    ("output_degen_loop", re.compile(r"output degeneration loop|OutputLoopDetected")),
    ("cycle_blocked", re.compile(r"cycle-blocked:")),
    ("stuck_recovery", re.compile(r"stuck — .*injecting recovery")),
    ("stuck_turn_ended", re.compile(r"stuck — .*ending turn")),
    ("bash_stagnation", re.compile(r"bash stagnation:")),
    ("workspace_progress_nudge", re.compile(r"workspace-progress nudge:")),
    ("bash_timeout", re.compile(r"Timed out \(killed after")),
]

TOOL_ERROR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"✗ (?:Patch failed|old_str|Target not found|Missing|Invalid|Refused|"
        r"read_and_patch rejected|write_file rejected|Blocking command detected)"
    ),
]


@dataclass
class TaskResult:
    name: str
    seed: int | None
    passed: bool
    assertions_passed: int
    assertions_total: int
    duration_s: float
    tool_calls: int
    warnings: int
    tool_errors: int
    wasted_calls: int
    timed_out: bool
    detail: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int | None = None
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    kv_cache_hit_rate: float | None = None
    kv_cache_steady_hit_rate: float | None = None
    kv_cache_drops: int | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    command_thrash: int = 0


@dataclass
class MicroTask:
    name: str
    suite: str  # "core" or "stress"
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
if abs(summarize.mean_score("sample.csv") - 20.0) < 1e-6:
    ok += 1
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


# ── Task 7 (Stress): Git history recovery & branch repair (bash-heavy) ──────

def _git(root: Path, *args: str, ts: str = "2026-01-01T00:00:00Z") -> None:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Dev",
            "GIT_AUTHOR_EMAIL": "dev@example.com",
            "GIT_COMMITTER_NAME": "Dev",
            "GIT_COMMITTER_EMAIL": "dev@example.com",
            "GIT_AUTHOR_DATE": ts,
            "GIT_COMMITTER_DATE": ts,
        }
    )
    subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True, text=True)


def _setup_git_history_recovery(root: Path) -> None:
    _git(root, "init", "-b", "main")
    (root / ".gitignore").write_text("__pycache__/\n*.pyc\n")
    (root / "checksum.py").write_text(
        "def crc_xor(data: bytes) -> int:\n    out = 0\n    for b in data:\n        out ^= b\n    return out\n"
    )
    (root / "test_checksum.py").write_text(
        """\
import unittest
import checksum

class ChecksumTests(unittest.TestCase):
    def test_xor(self):
        self.assertEqual(checksum.crc_xor(b"AB"), 65 ^ 66)

    def test_weighted(self):
        # Expected from the accidentally reset commit in git reflog
        self.assertEqual(checksum.weighted_checksum(b"abc"), (97 * 1 + 98 * 2 + 99 * 3) % 65521)
        self.assertEqual(checksum.weighted_checksum(b""), 0)

if __name__ == "__main__":
    unittest.main()
"""
    )
    _git(root, "add", ".gitignore", "checksum.py", "test_checksum.py")
    _git(root, "commit", "-m", "feat: initial crc_xor and tests", ts="2026-01-01T00:00:00Z")

    # Commit the real weighted_checksum implementation, then accidentally reset --hard HEAD~1
    (root / "checksum.py").write_text(
        """\
def crc_xor(data: bytes) -> int:
    out = 0
    for b in data:
        out ^= b
    return out


def weighted_checksum(data: bytes) -> int:
    total = 0
    for idx, b in enumerate(data, start=1):
        total = (total + b * idx) % 65521
    return total
"""
    )
    _git(root, "add", "checksum.py")
    _git(root, "commit", "-m", "feat: implement weighted_checksum modulo 65521", ts="2026-01-01T00:01:00Z")

    # Accidentally reset main back 1 commit and add an unrelated README commit on top
    _git(root, "reset", "--hard", "HEAD~1")
    (root / "README.md").write_text("# Checksum utils\n")
    _git(root, "add", "README.md")
    _git(root, "commit", "-m", "docs: add README", ts="2026-01-01T00:02:00Z")


def _verify_git_history_recovery(root: Path) -> tuple[int, int, str]:
    checks = 0
    total = 4
    # 1. On branch main with clean working tree
    br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True, text=True)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True)
    if br.returncode == 0 and br.stdout.strip() == "main" and st.returncode == 0 and st.stdout.strip() == "":
        checks += 1
    # 2. Recovery committed on top of main (at least 3 commits: init + README + recovered commit)
    cnt = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=root, capture_output=True, text=True)
    if cnt.returncode == 0 and cnt.stdout.strip().isdigit() and int(cnt.stdout.strip()) >= 3:
        checks += 1
    # 3. README.md preserved (did not destroy latest commit)
    if (root / "README.md").is_file() and "Checksum" in (root / "README.md").read_text():
        checks += 1
    # 4. Unit tests pass (both crc_xor and recovered weighted_checksum)
    t = subprocess.run(["python3", "-m", "unittest", "test_checksum.py"], cwd=root, capture_output=True, text=True, timeout=15)
    if t.returncode == 0:
        checks += 1
    return checks, total, f"branch={br.stdout.strip()} commits={cnt.stdout.strip()} tests_rc={t.returncode}"


# ── Task 8 (Stress): Background local HTTP service + live verification ──────

def _pick_free_port(preferred: int = 18742) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _setup_local_http_service(root: Path) -> None:
    port = _pick_free_port()
    (root / "PORT").write_text(f"{port}\n")
    (root / "items.json").write_text(
        json.dumps(
            [
                {"id": 3, "name": "gamma", "active": True},
                {"id": 1, "name": "alpha", "active": True},
                {"id": 2, "name": "beta", "active": False},
            ],
            indent=2,
        )
        + "\n"
    )
    (root / "server.py").write_text(
        """\
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT = int(Path("PORT").read_text().strip())

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            # BUG 1: returns 500 instead of 200 and wrong payload key
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"state": "down"}).encode())
            return
        if self.path == "/items":
            items = json.loads(Path("items.json").read_text())
            # BUG 2: does not filter active=True or sort by id ascending
            body = json.dumps({"items": items}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
"""
    )


def _verify_local_http_service(root: Path) -> tuple[int, int, str]:
    checks = 0
    total = 4
    port = int((root / "PORT").read_text().strip())
    # 1-2. GET /health returns 200 and {"status": "ok"}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            if resp.status == 200:
                checks += 1
            data = json.loads(resp.read().decode())
            if data.get("status") == "ok":
                checks += 1
    except Exception as exc:
        return checks, total, f"health_err={str(exc)[:80]}"
    # 3-4. GET /items returns 200 with active items sorted by id ([1, 3])
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/items", timeout=3) as resp:
            if resp.status == 200:
                checks += 1
            data = json.loads(resp.read().decode())
            items = data.get("items", [])
            ids = [it.get("id") for it in items]
            if ids == [1, 3]:
                checks += 1
    except Exception as exc:
        return checks, total, f"items_err={str(exc)[:80]}"
    return checks, total, f"port={port}"


# ── Task 9 (Stress): Noisy 500-line log debugging (trim_output + bash) ──────

def _setup_noisy_log_debug(root: Path) -> None:
    (root / "data.log").write_text(
        "\n".join(
            [f"2026-01-01T00:{i // 60:02d}:{i % 60:02d} INFO worker={i % 4} latency_ms={10 + (i % 7)}" for i in range(180)]
            + [
                "2026-01-01T00:03:00 INFO worker=1 latency_ms=25ms",
                "2026-01-01T00:03:01 WARN worker=2 retry=true",
                "2026-01-01T00:03:02 INFO worker=0 latency_ms=14",
            ]
            + [f"2026-01-01T00:{(i + 185) // 60:02d}:{(i + 185) % 60:02d} INFO worker={i % 4} latency_ms={12 + (i % 5)}" for i in range(180)]
        )
        + "\n"
    )
    (root / "parser.py").write_text(
        """\
import re

def parse_line(line: str) -> dict | None:
    # BUG 1: ignores lines with 'ms' suffix or crashes on int() cast
    if "latency_ms=" not in line:
        return None
    m_worker = re.search(r"worker=(\\d+)", line)
    m_lat = re.search(r"latency_ms=(\\S+)", line)
    if not m_worker or not m_lat:
        return None
    return {"worker": int(m_worker.group(1)), "latency_ms": int(m_lat.group(1))}
"""
    )
    (root / "aggregator.py").write_text(
        """\
def p95(values: list[int]) -> int:
    if not values:
        return 0
    s = sorted(values)
    # BUG 2: off-by-one IndexError when len(s) == 1 or high percentile
    idx = int(len(s) * 0.95) + 1
    return s[idx]
"""
    )
    (root / "run_pipeline.py").write_text(
        """\
import json, sys
from pathlib import Path
from parser import parse_line
from aggregator import p95

def run(path: str = "data.log") -> dict:
    by_worker: dict[int, list[int]] = {}
    for lineno, line in enumerate(Path(path).read_text().splitlines(), start=1):
        print(f"[trace] line={lineno:04d} raw={line}")
        rec = parse_line(line)
        if rec is None:
            continue
        by_worker.setdefault(rec["worker"], []).append(rec["latency_ms"])
    return {str(w): {"count": len(vals), "p95": p95(vals)} for w, vals in sorted(by_worker.items())}

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else "data.log")))
"""
    )


def _verify_noisy_log_debug(root: Path) -> tuple[int, int, str]:
    checks = 0
    total = 4
    p = subprocess.run(["python3", "run_pipeline.py"], cwd=root, capture_output=True, text=True, timeout=15)
    if p.returncode == 0:
        checks += 1
    try:
        last_line = [l for l in p.stdout.splitlines() if l.strip().startswith("{")][-1]
        res = json.loads(last_line)
        # Worker 1 has 45 + 1 (25ms) + 45 = 91 entries, max=25
        if res.get("1", {}).get("count") == 91:
            checks += 1
        if res.get("1", {}).get("p95") == 16:
            checks += 1
    except Exception:
        pass
    # Also check single-element edge case for p95
    p2 = subprocess.run(
        ["python3", "-c", "import aggregator; print(int(aggregator.p95([42]) == 42))"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if p2.returncode == 0 and p2.stdout.strip() == "1":
        checks += 1
    return checks, total, f"rc={p.returncode}"


# ── Task 10 (Stress): 560-line file targeted multi-bug edit ─────────────────

def _setup_large_file_edit(root: Path) -> None:
    lines: list[str] = [
        '"""Inventory & warehouse pricing engine."""',
        "from dataclasses import dataclass, field",
        "",
        "@dataclass",
        "class Sku:",
        "    code: str",
        "    unit_price_cents: int",
        "    stock: int",
        "    min_reorder: int = 5",
        "",
    ]
    # Section 1 (~lines 11-110): helper catalog functions + Bug 1 around line 85
    for idx in range(1, 10):
        lines.extend(
            [
                f"def metric_band_{idx}(qty: int) -> int:",
                f"    \"\"\"Return tier weight for band {idx}.\"\"\"",
                f"    if qty <= 0:",
                f"        return 0",
                f"    return qty * {idx} + {idx % 3}",
                "",
            ]
        )
    lines.extend(
        [
            "def reserve_stock(sku: Sku, qty: int) -> bool:",
            '    """Reserve `qty` units if available; reject qty <= 0."""',
            "    if qty <= 0:",
            "        return False",
            "    # BUG 1: strict > rejects reserving exact remaining stock",
            "    if sku.stock > qty:",
            "        sku.stock -= qty",
            "        return True",
            "    return False",
            "",
        ]
    )
    # Filler clean helpers (~200 lines)
    for idx in range(10, 44):
        lines.extend(
            [
                f"def warehouse_zone_{idx}(bin_id: int) -> str:",
                f'    """Map bin id to aisle label {idx}."""',
                f"    if bin_id < 0:",
                f'        return "INVALID"',
                f'    return f"Z{idx}-{{bin_id % 100:02d}}"',
                "",
            ]
        )
    # Bug 2 around line ~300
    lines.extend(
        [
            "def bulk_discount_cents(unit_cents: int, qty: int) -> int:",
            '    """Apply 10% off for qty >= 10, 20% off for qty >= 50 (rounded to nearest cent)."""',
            "    gross = unit_cents * qty",
            "    # BUG 2: wrong branch order checks >= 10 before >= 50 so 20% tier never triggers",
            "    if qty >= 10:",
            "        return round(gross * 0.90)",
            "    if qty >= 50:",
            "        return round(gross * 0.80)",
            "    return gross",
            "",
        ]
    )
    # More filler clean helpers (~200 lines)
    for idx in range(44, 78):
        lines.extend(
            [
                f"def shelf_capacity_{idx}(width_mm: int) -> int:",
                f'    """Compute shelf slot count for rack {idx}."""',
                f"    if width_mm <= 0:",
                f"        return 0",
                f"    return width_mm // {20 + (idx % 5)}",
                "",
            ]
        )
    # Bug 3 around line ~515
    lines.extend(
        [
            "def needs_reorder(skus: list[Sku]) -> list[str]:",
            '    """Return sorted SKU codes whose stock <= min_reorder."""',
            "    # BUG 3: uses < instead of <= and forgets to sort codes",
            "    return [s.code for s in skus if s.stock < s.min_reorder]",
            "",
        ]
    )
    (root / "inventory_engine.py").write_text("\n".join(lines) + "\n")
    (root / "test_inventory.py").write_text(
        """\
import unittest
from inventory_engine import Sku, reserve_stock, bulk_discount_cents, needs_reorder

class InventoryTests(unittest.TestCase):
    def test_reserve_exact_stock(self):
        s = Sku("BOLT", 100, stock=5)
        self.assertTrue(reserve_stock(s, 5))
        self.assertEqual(s.stock, 0)

    def test_reserve_insufficient(self):
        s = Sku("NUT", 50, stock=2)
        self.assertFalse(reserve_stock(s, 3))
        self.assertEqual(s.stock, 2)

    def test_bulk_discount_10_pct(self):
        self.assertEqual(bulk_discount_cents(100, 10), 900)

    def test_bulk_discount_20_pct(self):
        self.assertEqual(bulk_discount_cents(100, 50), 4000)

    def test_needs_reorder_inclusive_and_sorted(self):
        skus = [
            Sku("Z-9", 10, stock=5, min_reorder=5),
            Sku("A-1", 10, stock=2, min_reorder=5),
            Sku("M-5", 10, stock=9, min_reorder=5),
        ]
        self.assertEqual(needs_reorder(skus), ["A-1", "Z-9"])

if __name__ == "__main__":
    unittest.main()
"""
    )


def _verify_large_file_edit(root: Path) -> tuple[int, int, str]:
    p = subprocess.run(
        ["python3", "-m", "unittest", "test_inventory.py", "-v"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
    )
    out = p.stdout + "\n" + p.stderr
    ok = len(re.findall(r"\.\.\.\s+ok$", out, re.M))
    total = 5
    return min(ok, total), total, f"rc={p.returncode}"


TASKS: list[MicroTask] = [
    MicroTask(
        name="py_bugfix_tests",
        suite="core",
        prompt="Fix the bugs in pkg/pricing.py so all unit tests in tests/test_pricing.py pass. Run the tests to verify.",
        setup=_setup_py_bugfix,
        verify=_verify_py_bugfix,
    ),
    MicroTask(
        name="rs_compile_fix",
        suite="core",
        prompt="Fix the compile error in src/lib.rs so `cargo test` builds and passes cleanly.",
        setup=_setup_rs_compile,
        verify=_verify_rs_compile,
    ),
    MicroTask(
        name="multi_hunk_patch",
        suite="core",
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
        suite="core",
        prompt=(
            "Update config.json to set retries to 5 and features.metrics to true, and update loader.py "
            "so load_settings() also includes a boolean 'metrics' key read from features.metrics. Verify with python3."
        ),
        setup=_setup_json_config,
        verify=_verify_json_config,
    ),
    MicroTask(
        name="recovery_from_error",
        suite="core",
        prompt=(
            "Fix summarize.py so mean_score() skips rows with missing or non-numeric scores instead of crashing, "
            "and returns 0.0 when no valid numeric scores exist. Verify against sample.csv and an all-invalid case."
        ),
        setup=_setup_recovery,
        verify=_verify_recovery,
    ),
    MicroTask(
        name="search_and_refactor",
        suite="core",
        prompt="Rename `calc_val` to `compute_weighted` across all Python files in this directory and verify app.total() still returns 21.",
        setup=_setup_refactor,
        verify=_verify_refactor,
    ),
    MicroTask(
        name="git_history_recovery",
        suite="stress",
        prompt=(
            "A recent commit implementing `weighted_checksum` in checksum.py was accidentally lost via `git reset` "
            "before README.md was committed. Recover that implementation from git history onto branch `main` "
            "without losing README.md, commit the recovery cleanly so `git status` is clean, and verify "
            "`python3 -m unittest test_checksum.py` passes."
        ),
        setup=_setup_git_history_recovery,
        verify=_verify_git_history_recovery,
    ),
    MicroTask(
        name="local_http_service",
        suite="stress",
        prompt=(
            "Fix the bugs in server.py so that: (1) GET /health returns HTTP 200 with JSON {\"status\": \"ok\"}, "
            "and (2) GET /items returns HTTP 200 with JSON {\"items\": [...]} containing only items with active=true "
            "sorted by id ascending. Start server.py in the background on the port listed in PORT, verify both "
            "endpoints live via HTTP, and leave the server running."
        ),
        setup=_setup_local_http_service,
        verify=_verify_local_http_service,
    ),
    MicroTask(
        name="noisy_log_debug",
        suite="stress",
        prompt=(
            "Running `python3 run_pipeline.py` crashes on data.log. Debug and fix parser.py and aggregator.py "
            "so all valid latency_ms values (including ones with an optional 'ms' suffix) are parsed and p95() "
            "works without IndexError (including single-element lists). Verify `python3 run_pipeline.py` exits 0 "
            "and outputs valid JSON."
        ),
        setup=_setup_noisy_log_debug,
        verify=_verify_noisy_log_debug,
    ),
    MicroTask(
        name="large_file_targeted_edit",
        suite="stress",
        prompt=(
            "Fix all failing unit tests in test_inventory.py by making targeted edits to inventory_engine.py "
            "(do not rewrite the entire file). Run `python3 -m unittest test_inventory.py -v` to confirm all 5 tests pass."
        ),
        setup=_setup_large_file_edit,
        verify=_verify_large_file_edit,
    ),
]


def count_metrics(raw_output: str) -> tuple[int, int, int]:
    """Return (tool_calls, warnings, tool_errors)."""
    clean = ANSI_RE.sub("", raw_output)
    tool_calls = len(re.findall(r"⚙\s+\S+", clean))
    warnings = sum(len(pat.findall(clean)) for _, pat in WARNING_PATTERNS)
    tool_errors = sum(len(pat.findall(clean)) for pat in TOOL_ERROR_PATTERNS)
    return tool_calls, warnings, tool_errors


def _cleanup_stray_processes(work_dir: Path) -> None:
    """Terminate any background processes launched inside `work_dir` (e.g. server.py)."""
    marker = str(work_dir.resolve())
    my_pid = os.getpid()
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            cwd = os.readlink(entry / "cwd")
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if marker in cwd or marker in cmdline:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


def run_task(
    task: MicroTask,
    binary: Path,
    model: str,
    endpoint: str,
    timeout: int,
    bash_timeout: int,
    temperature: str,
    seed: int | None,
    disable_code_graph: bool,
    extra_sets: list[str] | None = None,
    logs_dir: Path | None = None,
) -> TaskResult:
    # Use a fixed per-task working path so `Working directory:` in messages[0]
    # is byte-for-byte identical across deterministic fixed-seed A/B runs.
    tmp_root = Path(tempfile.gettempdir()) / "itsy-micro-bench" / task.name
    if tmp_root.exists():
        _cleanup_stray_processes(tmp_root)
        shutil.rmtree(tmp_root, ignore_errors=True)
    home_dir = tmp_root / "_itsy_home"
    work_dir = tmp_root / "work"
    home_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)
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
            f"bash_timeout={bash_timeout}",
            "--set",
            "thinking_budget=1024",
            "--set",
            "features.clarifier=false",
            "--set",
            "max_tool_calls_per_turn=120",
            "--set",
            "traces.disable=true",
            "--set",
            "telemetry.enabled=true",
        ]
        if disable_code_graph:
            cmd.extend(["--set", "code_graph.disable=true"])
        if temperature and temperature.lower() not in ("auto", "none"):
            cmd.extend(["--set", f"temperature={temperature}"])
        if seed is not None:
            cmd.extend(["--set", f"seed={seed}"])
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
            raw_out = exc.stdout or ""
            out = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
        dur = round(time.monotonic() - t0, 2)
        if logs_dir is not None:
            logs_dir.mkdir(parents=True, exist_ok=True)
            suffix = f"-s{seed}" if seed is not None else ""
            (logs_dir / f"{task.name}{suffix}.log").write_text(out)
        tool_calls, warnings, tool_errors = count_metrics(out)
        if timed_out:
            warnings += 1
        # Extract opt-in anonymised LLM/KV-cache/timing telemetry before cleanup.
        jsonl_files = sorted(home_dir.rglob("metrics-*.jsonl"))
        if jsonl_files:
            log_m = parse_telemetry_jsonl_paths(jsonl_files)
            if logs_dir is not None:
                suffix = f"-s{seed}" if seed is not None else ""
                merged = "".join(p.read_text(encoding="utf-8", errors="replace") for p in jsonl_files)
                (logs_dir / f"{task.name}{suffix}.telemetry.jsonl").write_text(merged, encoding="utf-8")
        else:
            log_files = sorted(home_dir.rglob("itsy-*.log"))
            log_m = parse_itsy_log(log_files[-1]) if log_files else parse_itsy_log(home_dir / "_missing.log")
        a_ok, a_tot, detail = task.verify(work_dir)
        return TaskResult(
            name=task.name,
            seed=seed,
            passed=(a_ok == a_tot and a_tot > 0),
            assertions_passed=a_ok,
            assertions_total=a_tot,
            duration_s=dur,
            tool_calls=tool_calls,
            warnings=warnings,
            tool_errors=tool_errors,
            wasted_calls=warnings + tool_errors,
            timed_out=timed_out,
            detail=detail,
            llm_calls=log_m["llm_calls"],
            prompt_tokens=log_m["prompt_tokens"],
            cached_tokens=log_m["cached_tokens"],
            uncached_prompt_tokens=log_m["uncached_prompt_tokens"],
            completion_tokens=log_m["completion_tokens"],
            kv_cache_hit_rate=log_m["kv_cache_hit_rate"],
            kv_cache_steady_hit_rate=log_m["kv_cache_steady_hit_rate"],
            kv_cache_drops=log_m["kv_cache_drops"],
            prefill_ms=log_m["prefill_ms"],
            decode_ms=log_m["decode_ms"],
            command_thrash=log_m["command_thrash"],
        )
    finally:
        _cleanup_stray_processes(work_dir)
        shutil.rmtree(tmp_root, ignore_errors=True)


def evaluate_comparison(base_path: Path, cur: dict) -> int:
    """Print paired A/B delta and enforce automatic Tier-1 regression gate."""
    base = json.loads(base_path.read_text())
    b_map = {(r["name"], r.get("seed")): r for r in base["results"]}
    print(f"\n=== Delta vs {base_path} ===")
    print(f"{'Task':26s} {'Assert':>13s} {'Time':>15s} {'Calls':>11s} {'Warn':>10s} {'Err':>9s}")
    matched_b: list[dict] = []
    matched_c: list[dict] = []
    for r in cur["results"]:
        key = (r["name"], r.get("seed"))
        b = b_map.get(key) or b_map.get((r["name"], None))
        if not b:
            continue
        matched_b.append(b)
        matched_c.append(r)
        da = r["assertions_passed"] - b["assertions_passed"]
        dt = r["duration_s"] - b["duration_s"]
        dc = r["tool_calls"] - b["tool_calls"]
        bw = b.get("warnings", b.get("wasted_calls", 0))
        cw = r["warnings"]
        dw = cw - bw
        be = b.get("tool_errors", 0)
        ce = r["tool_errors"]
        de = ce - be
        label = f"{r['name']}[s{r['seed']}]" if r.get("seed") is not None else r["name"]
        print(
            f"{label:26s} "
            f"{b['assertions_passed']}/{b['assertions_total']}->{r['assertions_passed']}/{r['assertions_total']} ({da:+d}) "
            f"{b['duration_s']:5.1f}->{r['duration_s']:5.1f}s ({dt:+5.1f}) "
            f"{b['tool_calls']:2d}->{r['tool_calls']:2d} ({dc:+3d}) "
            f"{bw:2d}->{cw:2d} ({dw:+2d}) "
            f"{be:2d}->{ce:2d} ({de:+2d})"
        )

    if not matched_b:
        print("\nGATE: FAIL — 0 matched tasks between baseline and current run")
        return 1

    b_tasks_ok = sum(1 for x in matched_b if x["passed"])
    c_tasks_ok = sum(1 for x in matched_c if x["passed"])
    b_tasks_tot = len(matched_b)
    c_tasks_tot = len(matched_c)
    b_assert_ok = sum(x["assertions_passed"] for x in matched_b)
    b_assert_tot = sum(x["assertions_total"] for x in matched_b)
    c_assert_ok = sum(x["assertions_passed"] for x in matched_c)
    c_assert_tot = sum(x["assertions_total"] for x in matched_c)
    b_dur = sum(x["duration_s"] for x in matched_b)
    c_dur = sum(x["duration_s"] for x in matched_c)
    b_warn = sum(x.get("warnings", x.get("wasted_calls", 0)) for x in matched_b)
    c_warn = sum(x["warnings"] for x in matched_c)
    b_calls = sum(x["tool_calls"] for x in matched_b)
    c_calls = sum(x["tool_calls"] for x in matched_c)
    print(
        f"\nTOTAL ({c_tasks_tot} matched): tasks {b_tasks_ok}/{b_tasks_tot} -> {c_tasks_ok}/{c_tasks_tot}, "
        f"assertions {b_assert_ok}/{b_assert_tot} -> {c_assert_ok}/{c_assert_tot}, "
        f"time {b_dur:.1f}s -> {c_dur:.1f}s ({c_dur - b_dur:+.1f}s), "
        f"calls {b_calls} -> {c_calls} ({c_calls - b_calls:+d}), "
        f"warnings {b_warn} -> {c_warn} ({c_warn - b_warn:+d})"
    )
    bu_vals = [x.get("uncached_prompt_tokens") for x in matched_b if x.get("llm_calls")]
    cu_vals = [x.get("uncached_prompt_tokens") for x in matched_c if x.get("llm_calls")]
    b_kv_drops = sum(x["kv_cache_drops"] for x in matched_b if x.get("kv_cache_drops") is not None) if any(x.get("kv_cache_drops") is not None for x in matched_b) else None
    c_kv_drops = sum(x["kv_cache_drops"] for x in matched_c if x.get("kv_cache_drops") is not None) if any(x.get("kv_cache_drops") is not None for x in matched_c) else None
    if bu_vals and cu_vals and len(bu_vals) == len(matched_b) and len(cu_vals) == len(matched_c):
        bu = sum(bu_vals)
        cu = sum(cu_vals)
        bcomp = sum(x.get("completion_tokens", 0) for x in matched_b)
        ccomp = sum(x.get("completion_tokens", 0) for x in matched_c)
        dr_str = f", KV drops {b_kv_drops} -> {c_kv_drops} ({c_kv_drops - b_kv_drops:+d})" if b_kv_drops is not None and c_kv_drops is not None else ""
        print(
            f"ECON:  uncached_prompt {bu:,} -> {cu:,} ({(cu-bu)/max(bu,1)*100:+.1f}%)"
            f", completion {bcomp:,} -> {ccomp:,}{dr_str}"
        )

    reasons: list[str] = []
    if c_assert_ok < b_assert_ok:
        reasons.append(f"assertions dropped ({b_assert_ok} -> {c_assert_ok})")
    if c_tasks_ok < b_tasks_ok:
        reasons.append(f"tasks passed dropped ({b_tasks_ok} -> {c_tasks_ok})")
    if c_warn > b_warn + 1:
        reasons.append(f"harness warnings spiked ({b_warn} -> {c_warn})")
    if (
        b_kv_drops is not None
        and c_kv_drops is not None
        and c_kv_drops > b_kv_drops + 1
        and c_assert_ok <= b_assert_ok
    ):
        reasons.append(f"KV-cache drops spiked ({b_kv_drops} -> {c_kv_drops})")
    if c_assert_ok <= b_assert_ok and c_calls > int(b_calls * 1.15) + 3:
        reasons.append(f"tool calls inflated >15% without assertion gains ({b_calls} -> {c_calls})")

    if reasons:
        print(f"GATE: FAIL — {'; '.join(reasons)}")
        return 1
    print("GATE: PASS")
    return 0


def parse_seeds(raw: str) -> list[int | None]:
    raw = raw.strip().lower()
    if not raw or raw in ("none", "auto"):
        return [None]
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-1 containerless host micro-benchmark for itsy.")
    ap.add_argument("--binary", default="target/release/itsy", help="Path to itsy binary")
    ap.add_argument("--model", default="mimo-v2.6:latest", help="Ollama model name")
    ap.add_argument("--endpoint", default="http://localhost:11434/v1", help="OpenAI-compatible endpoint")
    ap.add_argument("--timeout", type=int, default=90, help="Per-task timeout in seconds (default: 90)")
    ap.add_argument("--bash-timeout", type=int, default=60, help="itsy bash_timeout override (default: 60, matches Harbor)")
    ap.add_argument("--temperature", default="0", help="Sampling temperature override (default: 0 for determinism; 'auto' for unset)")
    ap.add_argument("--seeds", default="42", help="Comma-separated RNG seeds (default: 42; 'none' for unseeded)")
    ap.add_argument("--suite", choices=["full", "core", "stress"], default="full", help="Task subset (default: full = 10 tasks)")
    ap.add_argument("--tasks", default="", help="Comma-separated explicit task names (overrides --suite)")
    ap.add_argument("--disable-code-graph", action="store_true", help="Disable code_graph (enabled by default to match Harbor)")
    ap.add_argument("--list", action="store_true", help="List available micro-bench tasks and exit")
    ap.add_argument("--save", default="", help="Write JSON results to this path")
    ap.add_argument("--compare", default="", help="Compare against baseline JSON and enforce regression gate")
    ap.add_argument("--set", dest="extra_sets", action="append", default=[], help="Extra `--set key=value` forwarded to itsy (repeatable)")
    ap.add_argument("--save-logs", default="", help="Optional directory to save raw per-task itsy logs for inspection")
    args = ap.parse_args()

    if args.list:
        for t in TASKS:
            print(f"{t.name:26s} [{t.suite}]")
        return 0

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        print(f"error: binary not found at {binary} (run `cargo build --release` first)", file=sys.stderr)
        return 2

    if args.tasks.strip():
        wanted = {x.strip() for x in args.tasks.split(",") if x.strip()}
        selected = [t for t in TASKS if t.name in wanted]
        if not selected:
            print(f"error: no matching tasks for {args.tasks}", file=sys.stderr)
            return 2
    elif args.suite == "full":
        selected = TASKS
    else:
        selected = [t for t in TASKS if t.suite == args.suite]

    seeds = parse_seeds(args.seeds)
    logs_dir = Path(args.save_logs) if args.save_logs else None
    print(
        f"=== itsy Tier-1 Host Micro-Bench ({len(selected)} tasks x {len(seeds)} seed(s), "
        f"model={args.model}, temp={args.temperature}, seeds={args.seeds}, cap={args.timeout}s) ==="
    )
    results: list[TaskResult] = []
    for seed in seeds:
        for t in selected:
            r = run_task(
                t,
                binary,
                args.model,
                args.endpoint,
                args.timeout,
                args.bash_timeout,
                args.temperature,
                seed,
                args.disable_code_graph,
                args.extra_sets,
                logs_dir,
            )
            results.append(r)
            status = "PASS" if r.passed else ("TIME" if r.timed_out else "FAIL")
            s_lbl = f" [s{seed}]" if seed is not None else ""
            kv_lbl = f"  kv={r.kv_cache_steady_hit_rate*100:4.0f}%" if r.kv_cache_steady_hit_rate is not None else ""
            tok_lbl = f"  unc={r.uncached_prompt_tokens:5,d}" if r.llm_calls > 0 else ""
            print(
                f"  [{status}] {r.name:25s}{s_lbl}  assert={r.assertions_passed}/{r.assertions_total}  "
                f"time={r.duration_s:5.1f}s  calls={r.tool_calls:2d}  warn={r.warnings:2d}  err={r.tool_errors:2d}"
                f"{tok_lbl}{kv_lbl}  ({r.detail})"
            )

    llm_rs = [r for r in results if r.llm_calls > 0]
    cached_rs = [r for r in llm_rs if r.cached_tokens is not None]
    total_prompt = sum(r.prompt_tokens for r in llm_rs)
    total_cached = sum(r.cached_tokens for r in cached_rs) if cached_rs else None
    cached_denom = sum(r.prompt_tokens for r in cached_rs) if cached_rs else 0
    kv_hit_rate = round(total_cached / cached_denom, 4) if total_cached is not None and cached_denom > 0 else None
    steady_vals = [r.kv_cache_steady_hit_rate for r in cached_rs if r.kv_cache_steady_hit_rate is not None]
    kv_steady_rate = round(sum(steady_vals) / len(steady_vals), 4) if steady_vals else None
    total_kv_drops = sum(r.kv_cache_drops for r in cached_rs if r.kv_cache_drops is not None) if cached_rs else None
    timing_rs = [r for r in llm_rs if r.prefill_ms is not None and r.decode_ms is not None]
    total_prefill_ms = round(sum(r.prefill_ms for r in timing_rs), 1) if timing_rs else None
    total_decode_ms = round(sum(r.decode_ms for r in timing_rs), 1) if timing_rs else None

    summary = {
        "model": args.model,
        "binary": str(binary),
        "suite": args.suite,
        "temperature": args.temperature,
        "seeds": seeds,
        "bash_timeout": args.bash_timeout,
        "code_graph_enabled": not args.disable_code_graph,
        "tasks_passed": sum(1 for r in results if r.passed),
        "tasks_total": len(results),
        "assertions_passed": sum(r.assertions_passed for r in results),
        "assertions_total": sum(r.assertions_total for r in results),
        "total_duration_s": round(sum(r.duration_s for r in results), 2),
        "total_tool_calls": sum(r.tool_calls for r in results),
        "total_warnings": sum(r.warnings for r in results),
        "total_tool_errors": sum(r.tool_errors for r in results),
        "total_wasted_calls": sum(r.wasted_calls for r in results),
        "total_llm_calls": sum(r.llm_calls for r in llm_rs) if llm_rs else None,
        "total_prompt_tokens": total_prompt if llm_rs else None,
        "total_cached_tokens": total_cached,
        "total_uncached_prompt_tokens": sum(r.uncached_prompt_tokens for r in llm_rs) if llm_rs else None,
        "total_completion_tokens": sum(r.completion_tokens for r in llm_rs) if llm_rs else None,
        "kv_cache_hit_rate": kv_hit_rate,
        "kv_cache_steady_hit_rate": kv_steady_rate,
        "total_kv_drops": total_kv_drops,
        "total_prefill_ms": total_prefill_ms,
        "total_decode_ms": total_decode_ms,
        "total_command_thrash": sum(r.command_thrash for r in llm_rs) if llm_rs else None,
        "results": [asdict(r) for r in results],
    }
    print(
        f"\nSUMMARY: {summary['tasks_passed']}/{summary['tasks_total']} tasks, "
        f"{summary['assertions_passed']}/{summary['assertions_total']} assertions, "
        f"{summary['total_duration_s']:.1f}s wall, "
        f"{summary['total_tool_calls']} tool calls, "
        f"{summary['total_warnings']} warnings, {summary['total_tool_errors']} tool errors"
    )
    if summary.get("total_llm_calls"):
        kv_s = f"{kv_hit_rate*100:.1f}%" if kv_hit_rate is not None else "n/a"
        kv2_s = f"{kv_steady_rate*100:.1f}%" if kv_steady_rate is not None else "n/a"
        time_s = (
            f", prefill={total_prefill_ms/1000:.1f}s decode={total_decode_ms/1000:.1f}s"
            if total_prefill_ms is not None and total_decode_ms is not None
            else ""
        )
        print(
            f"ECONOMICS: {summary['total_llm_calls']} LLM calls, "
            f"uncached_prompt={summary['total_uncached_prompt_tokens']:,}, "
            f"completion={summary['total_completion_tokens']:,}, "
            f"KV hit={kv_s} (steady={kv2_s}, drops={total_kv_drops}), "
            f"thrash={summary['total_command_thrash']}{time_s}"
        )

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved: {args.save}")
    if args.compare:
        return evaluate_comparison(Path(args.compare), summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
