#!/usr/bin/env python3
"""Telemetry extractor for itsy Harbor trials and Tier-1 host micro-bench runs.

Extracts structured economics & harness-health telemetry from:
  - agent/telemetry.jsonl (opt-in, strictly anonymised JSONL emitted by itsy
                           when `--set telemetry.enabled=true` is passed)
  - agent/itsy.log        (fallback for historical pre-v0.2.17 runs)
  - agent/itsy.txt        (classic CLI stdout/stderr: tool calls, warnings, errors)
  - verifier/test-stdout.txt (pytest passed/failed/error breakdown)
  - result.json           (Harbor timing blocks, reward, exception_info)

Can also write compact `agent/telemetry.json` (~1-2 KB/trial) so archived git
baselines retain full KV-cache, token, timing, and thrashing metrics without
checking in multi-megabyte raw `itsy.log` files.

Usage:
    python3 telemetry.py <job-or-trial-dir> [--write] [--json <out.json>]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

WARNING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("thinking_budget_overflow", re.compile(r"thinking exceeded budget")),
    ("thinking_degen_loop", re.compile(r"thinking degeneration loop")),
    ("thinking_cooldown", re.compile(r"pausing thinking for \d+ turns")),
    ("output_degen_loop", re.compile(r"output degeneration loop|OutputLoopDetected")),
    ("cycle_blocked", re.compile(r"cycle-blocked:")),
    ("stuck_recovery", re.compile(r"stuck — .*injecting recovery")),
    ("stuck_turn_ended", re.compile(r"stuck — .*ending turn")),
    ("bash_stagnation", re.compile(r"bash stagnation:")),
    ("workspace_progress_nudge", re.compile(r"workspace-progress nudge:")),
    ("bash_timeout", re.compile(r"Timed out \(killed after \d+s\)")),
    ("trial_timeout", re.compile(r"\[itsy-bench\] trial timed out")),
]

# Warning subset counted toward the regression warning budget (excludes pure
# cooldown annotations that always pair with thinking_degen_loop / overflow).
BUDGET_WARNING_KEYS = {
    "thinking_budget_overflow",
    "thinking_degen_loop",
    "output_degen_loop",
    "cycle_blocked",
    "stuck_recovery",
    "stuck_turn_ended",
    "bash_stagnation",
    "workspace_progress_nudge",
    "bash_timeout",
    "trial_timeout",
}

TOOL_ERROR_RE = re.compile(
    r"✗ (?:Patch failed|old_str|Target not found|Missing|Invalid|Refused|"
    r"read_and_patch rejected|write_file rejected|read_file rejected|append_file rejected|"
    r"Blocking command detected|Failed to parse args|File not found|File already exists)"
)
NON_ZERO_EXIT_RE = re.compile(r"✗ Exit code \d+")
TOOL_LINE_RE = re.compile(r"⚙\s+(\S+)")

# Matches pytest summary lines such as:
#   "=== 1 failed, 5 passed in 1.20s ==="
#   "=== 6 passed in 0.42s ==="
#   "=== 2 passed, 1 failed, 1 error in 2.31s ==="
#   "=== 1 error in 0.12s ==="
PYTEST_LINE_RE = re.compile(r"=+\s+(?P<body>[^=\n]+?)\s+in\s+\d+(?:\.\d+)?s\b")
PYTEST_TOKEN_RE = re.compile(
    r"(?P<count>\d+)\s+(?P<kind>passed|failed|errors?|xfailed|xpassed)\b"
)


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _block_duration_s(block: dict[str, Any] | None) -> float | None:
    if not isinstance(block, dict):
        return None
    t0 = _parse_iso(block.get("started_at"))
    t1 = _parse_iso(block.get("finished_at"))
    if t0 and t1:
        return round(max(0.0, (t1 - t0).total_seconds()), 3)
    return None


def _normalize_tool_sig(tc: dict[str, Any]) -> tuple[str, str]:
    fn = tc.get("function") if isinstance(tc, dict) else None
    if not isinstance(fn, dict):
        return ("", "")
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            norm = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except Exception:
            norm = raw_args.strip()
    elif isinstance(raw_args, dict):
        norm = json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
    else:
        norm = str(raw_args or "")
    return (name, norm)


def parse_telemetry_jsonl_paths(jsonl_paths: list[Path]) -> dict[str, Any]:
    """Parse one or more opt-in anonymised `telemetry.jsonl` / `metrics-*.jsonl` files."""
    existing = [p for p in jsonl_paths if p.is_file()]
    if not existing:
        return _empty_log_metrics()

    llm_calls = 0
    retry_calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    cached_prompt_denom = 0
    steady_cached = 0
    steady_prompt = 0
    uncached_prompt_tokens = 0
    completion_tokens = 0
    peak_prompt_tokens = 0
    call1_prompt_tokens: int | None = None
    kv_cache_drops = 0
    has_cached_reporting = False

    prefill_ms = 0.0
    decode_ms = 0.0
    has_timings = False
    llm_wall_ms = 0
    tool_duration_ms = 0

    tool_mix: Counter[str] = Counter()
    tool_calls_log = 0
    tool_errors = 0
    non_zero_exits = 0
    tool_blocked = 0
    bash_timeouts = 0
    command_thrash = 0
    prev_batch_sigs: set[str] = set()
    cur_batch_sigs: set[str] = set()
    prev_prompt_tokens: int | None = None
    signals_by_type: Counter[str] = Counter()

    for jsonl_path in existing:
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue

                kind = ev.get("event")
                if kind == "llm_call":
                    if cur_batch_sigs:
                        prev_batch_sigs = cur_batch_sigs
                        cur_batch_sigs = set()
                    llm_calls += 1
                    attempt = ev.get("attempt", 1)
                    if isinstance(attempt, int) and attempt > 1:
                        retry_calls += 1
                    pt = int(ev.get("prompt_tokens") or 0)
                    ct = int(ev.get("completion_tokens") or 0)
                    prompt_tokens += pt
                    completion_tokens += ct
                    if pt > peak_prompt_tokens:
                        peak_prompt_tokens = pt
                    if call1_prompt_tokens is None and pt > 0:
                        call1_prompt_tokens = pt

                    cached_val = ev.get("cached_tokens")
                    if cached_val is not None:
                        has_cached_reporting = True
                        cached = int(cached_val)
                        cached_tokens += cached
                        cached_prompt_denom += pt
                        uncached_prompt_tokens += max(0, pt - cached)
                        if llm_calls >= 2:
                            steady_cached += cached
                            steady_prompt += pt
                            if prev_prompt_tokens and prev_prompt_tokens >= 500 and cached < 0.5 * prev_prompt_tokens:
                                kv_cache_drops += 1
                    else:
                        uncached_prompt_tokens += pt

                    if pt > 0:
                        prev_prompt_tokens = pt

                    pm = ev.get("prefill_ms")
                    dm = ev.get("decode_ms")
                    if pm is not None or dm is not None:
                        has_timings = True
                        if isinstance(pm, (int, float)):
                            prefill_ms += float(pm)
                        if isinstance(dm, (int, float)):
                            decode_ms += float(dm)
                    wm = ev.get("wall_ms")
                    if isinstance(wm, (int, float)):
                        llm_wall_ms += int(wm)

                elif kind == "tool_call":
                    tname = str(ev.get("tool") or "")
                    if tname:
                        tool_mix[tname] += 1
                        tool_calls_log += 1
                    dm_t = ev.get("duration_ms")
                    if isinstance(dm_t, (int, float)):
                        tool_duration_ms += int(dm_t)
                    outcome = ev.get("outcome")
                    if outcome == "tool_error":
                        tool_errors += 1
                    elif outcome == "exit_non_zero":
                        non_zero_exits += 1
                    elif outcome == "timeout":
                        bash_timeouts += 1
                    elif outcome == "blocked":
                        tool_blocked += 1
                    sig = ev.get("repeat_sig")
                    if isinstance(sig, str) and sig:
                        if sig in prev_batch_sigs or sig in cur_batch_sigs:
                            command_thrash += 1
                        cur_batch_sigs.add(sig)

                elif kind == "harness_signal":
                    sk = ev.get("kind")
                    if isinstance(sk, str) and sk:
                        signals_by_type[sk] += 1

    if bash_timeouts:
        signals_by_type["bash_timeout"] += bash_timeouts

    kv_hit_rate = (
        round(cached_tokens / cached_prompt_denom, 4)
        if has_cached_reporting and cached_prompt_denom > 0
        else None
    )
    kv_steady_rate = (
        round(steady_cached / steady_prompt, 4)
        if has_cached_reporting and steady_prompt > 0
        else None
    )

    return {
        "has_jsonl": True,
        "llm_calls": llm_calls,
        "retry_calls": retry_calls,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens if has_cached_reporting else None,
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "peak_prompt_tokens": peak_prompt_tokens,
        "call1_prompt_tokens": call1_prompt_tokens,
        "kv_cache_hit_rate": kv_hit_rate,
        "kv_cache_steady_hit_rate": kv_steady_rate,
        "kv_cache_drops": kv_cache_drops if has_cached_reporting else None,
        "prefill_ms": round(prefill_ms, 1) if has_timings else None,
        "decode_ms": round(decode_ms, 1) if has_timings else None,
        "llm_wall_ms": llm_wall_ms if llm_calls > 0 else None,
        "tool_duration_ms": tool_duration_ms if tool_calls_log > 0 else 0,
        "tool_calls_log": tool_calls_log,
        "tool_mix_log": dict(tool_mix),
        "command_thrash": command_thrash,
        "tool_errors_jsonl": tool_errors,
        "non_zero_exits_jsonl": non_zero_exits,
        "tool_blocked_jsonl": tool_blocked,
        "signals_by_type_jsonl": dict(signals_by_type),
    }


def parse_telemetry_jsonl(jsonl_path: Path) -> dict[str, Any]:
    """Parse opt-in anonymised `telemetry.jsonl` emitted by itsy (`--set telemetry.enabled=true`)."""
    return parse_telemetry_jsonl_paths([jsonl_path])


def parse_itsy_log(log_path: Path) -> dict[str, Any]:
    """Parse `[chat] {...}` entries from an itsy session log file."""
    llm_calls = 0
    retry_calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    cached_prompt_denom = 0
    steady_cached = 0
    steady_prompt = 0
    uncached_prompt_tokens = 0
    completion_tokens = 0
    peak_prompt_tokens = 0
    call1_prompt_tokens: int | None = None
    kv_cache_drops = 0
    has_cached_reporting = False

    prefill_ms = 0.0
    decode_ms = 0.0
    has_timings = False

    tool_mix: Counter[str] = Counter()
    tool_calls_log = 0
    command_thrash = 0
    prev_batch_sigs: set[tuple[str, str]] = set()
    prev_prompt_tokens: int | None = None

    if not log_path.is_file():
        return _empty_log_metrics()

    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            idx = line.find("[chat] ")
            if idx < 0:
                continue
            payload = line[idx + 7 :].strip()
            if not payload:
                continue
            try:
                entry = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue

            llm_calls += 1
            attempt = entry.get("attempt", 1)
            if isinstance(attempt, int) and attempt > 1:
                retry_calls += 1

            resp = entry.get("response") or {}
            if not isinstance(resp, dict):
                continue

            usage = resp.get("usage")
            pt = 0
            if isinstance(usage, dict):
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                prompt_tokens += pt
                completion_tokens += ct
                if pt > peak_prompt_tokens:
                    peak_prompt_tokens = pt
                if call1_prompt_tokens is None and pt > 0:
                    call1_prompt_tokens = pt

                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict) and "cached_tokens" in details and details["cached_tokens"] is not None:
                    has_cached_reporting = True
                    cached = int(details["cached_tokens"] or 0)
                    cached_tokens += cached
                    cached_prompt_denom += pt
                    uncached_prompt_tokens += max(0, pt - cached)
                    if llm_calls >= 2:
                        steady_cached += cached
                        steady_prompt += pt
                        if prev_prompt_tokens and prev_prompt_tokens >= 500 and cached < 0.5 * prev_prompt_tokens:
                            kv_cache_drops += 1
                else:
                    uncached_prompt_tokens += pt

            if pt > 0:
                prev_prompt_tokens = pt

            timings = resp.get("timings")
            if isinstance(timings, dict):
                pm = timings.get("prompt_ms")
                dm = timings.get("predicted_ms")
                if pm is not None or dm is not None:
                    has_timings = True
                    if isinstance(pm, (int, float)):
                        prefill_ms += float(pm)
                    if isinstance(dm, (int, float)):
                        decode_ms += float(dm)

            choices = resp.get("choices")
            cur_sigs: set[tuple[str, str]] = set()
            if isinstance(choices, list) and choices:
                msg = (choices[0] or {}).get("message") or {}
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        sig = _normalize_tool_sig(tc)
                        if sig[0]:
                            tool_mix[sig[0]] += 1
                            tool_calls_log += 1
                            cur_sigs.add(sig)
                            if sig in prev_batch_sigs:
                                command_thrash += 1
            if cur_sigs:
                prev_batch_sigs = cur_sigs

    kv_hit_rate = (
        round(cached_tokens / cached_prompt_denom, 4)
        if has_cached_reporting and cached_prompt_denom > 0
        else None
    )
    kv_steady_rate = (
        round(steady_cached / steady_prompt, 4)
        if has_cached_reporting and steady_prompt > 0
        else None
    )

    return {
        "llm_calls": llm_calls,
        "retry_calls": retry_calls,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens if has_cached_reporting else None,
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "peak_prompt_tokens": peak_prompt_tokens,
        "call1_prompt_tokens": call1_prompt_tokens,
        "kv_cache_hit_rate": kv_hit_rate,
        "kv_cache_steady_hit_rate": kv_steady_rate,
        "kv_cache_drops": kv_cache_drops if has_cached_reporting else None,
        "prefill_ms": round(prefill_ms, 1) if has_timings else None,
        "decode_ms": round(decode_ms, 1) if has_timings else None,
        "tool_calls_log": tool_calls_log,
        "tool_mix_log": dict(tool_mix),
        "command_thrash": command_thrash,
    }


def _empty_log_metrics() -> dict[str, Any]:
    return {
        "has_jsonl": False,
        "llm_calls": 0,
        "retry_calls": 0,
        "prompt_tokens": 0,
        "cached_tokens": None,
        "uncached_prompt_tokens": 0,
        "completion_tokens": 0,
        "peak_prompt_tokens": 0,
        "call1_prompt_tokens": None,
        "kv_cache_hit_rate": None,
        "kv_cache_steady_hit_rate": None,
        "kv_cache_drops": None,
        "prefill_ms": None,
        "decode_ms": None,
        "llm_wall_ms": None,
        "tool_duration_ms": None,
        "tool_calls_log": 0,
        "tool_mix_log": {},
        "command_thrash": 0,
    }


def parse_itsy_txt_content(raw_text: str) -> dict[str, Any]:
    """Parse classic stdout/stderr output from an itsy run."""
    clean = ANSI_RE.sub("", raw_text)
    called = TOOL_LINE_RE.findall(clean)
    tool_mix = Counter(called)

    by_type: dict[str, int] = {}
    budget_total = 0
    for label, pat in WARNING_PATTERNS:
        n = len(pat.findall(clean))
        if n > 0:
            by_type[label] = n
            if label in BUDGET_WARNING_KEYS:
                budget_total += n

    tool_errors = len(TOOL_ERROR_RE.findall(clean))
    non_zero_exits = len(NON_ZERO_EXIT_RE.findall(clean))
    timed_out = by_type.get("trial_timeout", 0) > 0

    return {
        "tool_calls_txt": len(called),
        "tool_mix_txt": dict(tool_mix),
        "warnings_total": budget_total,
        "warnings_by_type": by_type,
        "tool_errors": tool_errors,
        "non_zero_exits": non_zero_exits,
        "timed_out": timed_out,
    }


def parse_itsy_txt(txt_path: Path) -> dict[str, Any]:
    if not txt_path.is_file():
        return {
            "tool_calls_txt": 0,
            "tool_mix_txt": {},
            "warnings_total": 0,
            "warnings_by_type": {},
            "tool_errors": 0,
            "non_zero_exits": 0,
            "timed_out": False,
        }
    return parse_itsy_txt_content(txt_path.read_text(encoding="utf-8", errors="replace"))


def parse_partial_verifier(verifier_out: Path) -> dict[str, Any] | None:
    """Parse pytest summary counts from verifier/test-stdout.txt."""
    if not verifier_out.is_file():
        return None
    text = ANSI_RE.sub("", verifier_out.read_text(encoding="utf-8", errors="replace"))
    matches = list(PYTEST_LINE_RE.finditer(text))
    if not matches:
        return None

    for m in reversed(matches):
        body = m.group("body")
        passed = 0
        failed = 0
        errors = 0
        for tok in PYTEST_TOKEN_RE.finditer(body):
            cnt = int(tok.group("count"))
            kind = tok.group("kind")
            if kind in ("passed", "xpassed"):
                passed += cnt
            elif kind in ("failed", "xfailed"):
                failed += cnt
            elif kind.startswith("error"):
                errors += cnt
        total = passed + failed + errors
        if total > 0:
            return {
                "passed": passed,
                "failed": failed,
                "errors": errors,
                "total": total,
                "ratio": round(passed / total, 4),
            }
    return None


def _detect_dataset(trial_dir: Path) -> str:
    cfg = trial_dir / "config.json"
    if cfg.is_file():
        try:
            tc = json.loads(cfg.read_text())
            src = (tc.get("task") or {}).get("source")
            if src:
                return str(src)
        except Exception:
            pass
    # Fallback: match task in parent job config.json datasets list
    jcfg = trial_dir.parent / "config.json"
    if jcfg.is_file():
        try:
            jc = json.loads(jcfg.read_text())
            task_short = trial_dir.name.split("__")[0]
            ds_list = jc.get("datasets") or []
            for ds in ds_list:
                names = ds.get("task_names") or []
                for n in names:
                    if n.removeprefix("terminal-bench/") == task_short:
                        return str(ds.get("name") or "")
            if len(ds_list) == 1:
                return str(ds_list[0].get("name") or "")
        except Exception:
            pass
    return ""


def extract_trial_telemetry(trial_dir: Path, prefer_cached: bool = True) -> dict[str, Any]:
    """Extract normalized telemetry for a single Harbor trial directory.

    If `agent/itsy.log` is absent (for example in slimmed archived baselines)
    and `agent/telemetry.json` exists, reuses the cached LLM metrics seamlessly.
    """
    cached_path = trial_dir / "agent" / "telemetry.json"
    jsonl_path = trial_dir / "agent" / "telemetry.jsonl"
    log_path = trial_dir / "agent" / "itsy.log"
    if prefer_cached and cached_path.is_file() and not jsonl_path.is_file() and not log_path.is_file():
        try:
            cached = json.loads(cached_path.read_text())
            if isinstance(cached, dict) and cached.get("schema_version") == 1:
                return cached
        except Exception:
            pass

    td: dict[str, Any] = {}
    res_path = trial_dir / "result.json"
    if res_path.is_file():
        try:
            td = json.loads(res_path.read_text())
        except Exception:
            td = {}

    raw_name = td.get("task_name") or trial_dir.name.split("__")[0]
    task = str(raw_name).removeprefix("terminal-bench/")
    dataset = _detect_dataset(trial_dir)

    reward: float | None = None
    rew_from_res = ((td.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if rew_from_res is not None:
        try:
            reward = float(rew_from_res)
        except (TypeError, ValueError):
            reward = None
    if reward is None:
        rf = trial_dir / "verifier" / "reward.txt"
        if rf.is_file():
            try:
                reward = float(rf.read_text().strip())
            except ValueError:
                reward = None

    exc_type = (td.get("exception_info") or {}).get("exception_type")
    passed = bool(reward is not None and reward >= 0.999 and not exc_type)

    env_s = _block_duration_s(td.get("environment_setup"))
    agent_s = _block_duration_s(td.get("agent_execution"))
    verifier_s = _block_duration_s(td.get("verifier"))

    partial = parse_partial_verifier(trial_dir / "verifier" / "test-stdout.txt")
    if passed:
        partial_score = 1.0
    elif partial is not None:
        # Guard against rare harness verifier scripts where pytest passes but a
        # post-pytest shell check fails: never let a failed trial score 1.0.
        partial_score = min(float(partial["ratio"]), 0.999)
    else:
        partial_score = float(reward) if reward is not None else 0.0

    log_m = parse_telemetry_jsonl(jsonl_path) if jsonl_path.is_file() else parse_itsy_log(log_path)
    txt_path = trial_dir / "agent" / "itsy.txt"
    has_txt = txt_path.is_file()
    txt_m = parse_itsy_txt(txt_path)

    # Compute server vs tool/overhead time split when server timings exist.
    tool_and_overhead_ms: float | None = None
    if agent_s is not None and log_m["prefill_ms"] is not None and log_m["decode_ms"] is not None:
        tool_and_overhead_ms = round(
            max(0.0, agent_s * 1000.0 - log_m["prefill_ms"] - log_m["decode_ms"]),
            1,
        )

    tool_calls = txt_m["tool_calls_txt"] if txt_m["tool_calls_txt"] > 0 else log_m["tool_calls_log"]
    tool_mix = txt_m["tool_mix_txt"] if txt_m["tool_calls_txt"] > 0 else log_m["tool_mix_log"]

    # Prefer structured JSONL outcomes over fragile stdout regexes when telemetry.jsonl exists.
    if log_m.get("has_jsonl"):
        tool_errors = int(log_m.get("tool_errors_jsonl", 0))
        non_zero_exits = int(log_m.get("non_zero_exits_jsonl", 0))
        tool_blocked = int(log_m.get("tool_blocked_jsonl", 0))
        if has_txt:
            warnings_by_type = dict(txt_m["warnings_by_type"])
            # Backfill any structured signal not matched in txt (e.g. stream_stalled).
            for k, v in (log_m.get("signals_by_type_jsonl") or {}).items():
                if k in BUDGET_WARNING_KEYS and v > warnings_by_type.get(k, 0):
                    warnings_by_type[k] = v
            warnings_total = sum(v for k, v in warnings_by_type.items() if k in BUDGET_WARNING_KEYS)
        else:
            warnings_by_type = dict(log_m.get("signals_by_type_jsonl") or {})
            warnings_total = sum(v for k, v in warnings_by_type.items() if k in BUDGET_WARNING_KEYS)
    else:
        tool_errors = txt_m["tool_errors"]
        non_zero_exits = txt_m["non_zero_exits"]
        tool_blocked = None
        warnings_by_type = txt_m["warnings_by_type"]
        warnings_total = txt_m["warnings_total"]

    return {
        "schema_version": 1,
        "trial_id": trial_dir.name,
        "task": task,
        "dataset": dataset.replace("NovitaAI/", ""),
        "reward": reward,
        "passed": passed,
        "exception_type": exc_type,
        "partial": partial,
        "partial_score": round(partial_score, 4),
        "timing_s": {
            "env_setup": env_s,
            "agent": agent_s,
            "verifier": verifier_s,
        },
        "llm": {
            "calls": log_m["llm_calls"],
            "retry_calls": log_m["retry_calls"],
            "prompt_tokens": log_m["prompt_tokens"],
            "cached_tokens": log_m["cached_tokens"],
            "uncached_prompt_tokens": log_m["uncached_prompt_tokens"],
            "completion_tokens": log_m["completion_tokens"],
            "peak_prompt_tokens": log_m["peak_prompt_tokens"],
            "call1_prompt_tokens": log_m["call1_prompt_tokens"],
            "kv_cache_hit_rate": log_m["kv_cache_hit_rate"],
            "kv_cache_steady_hit_rate": log_m["kv_cache_steady_hit_rate"],
            "kv_cache_drops": log_m["kv_cache_drops"],
            "prefill_ms": log_m["prefill_ms"],
            "decode_ms": log_m["decode_ms"],
            "wall_ms": log_m.get("llm_wall_ms"),
            "tool_and_overhead_ms": tool_and_overhead_ms,
        },
        "tools": {
            "calls": tool_calls,
            "mix": tool_mix,
            "errors": tool_errors,
            "non_zero_exits": non_zero_exits,
            "blocked": tool_blocked,
            "duration_ms": log_m.get("tool_duration_ms"),
            "command_thrash": log_m["command_thrash"],
        },
        "warnings": {
            "total": warnings_total,
            "by_type": warnings_by_type,
        },
        "timed_out": txt_m["timed_out"],
    }


def discover_trials(path: Path) -> list[Path]:
    """Return sorted Harbor trial dirs under a job dir or single trial dir."""
    if (path / "result.json").is_file() and (
        (path / "agent").is_dir() or (path / "verifier").is_dir()
    ):
        return [path]
    trials: list[Path] = []
    for child in sorted(path.iterdir()):
        if not child.is_dir() or "__" not in child.name:
            continue
        if (child / "result.json").is_file() or (child / "verifier" / "reward.txt").is_file():
            trials.append(child)
    return trials


def aggregate_trials(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute job-level aggregate accuracy, partial score, and economics."""
    n = len(records)
    if n == 0:
        return {"n_trials": 0}

    passes = sum(1 for r in records if r["passed"])
    errored = sum(1 for r in records if r.get("exception_type"))
    timed_out = sum(1 for r in records if r.get("timed_out"))
    mean_partial = sum(float(r.get("partial_score", 0.0)) for r in records) / n

    agent_durs = [r["timing_s"]["agent"] for r in records if r["timing_s"].get("agent") is not None]
    total_agent_s = sum(agent_durs)

    llm_records = [r for r in records if (r.get("llm") or {}).get("calls", 0) > 0]
    n_llm = len(llm_records)
    total_llm_calls = sum(r["llm"]["calls"] for r in llm_records)
    total_retry_calls = sum(r["llm"]["retry_calls"] for r in llm_records)
    total_prompt = sum(r["llm"]["prompt_tokens"] for r in llm_records)
    total_uncached = sum(r["llm"]["uncached_prompt_tokens"] for r in llm_records)
    total_completion = sum(r["llm"]["completion_tokens"] for r in llm_records)

    cached_recs = [r for r in llm_records if r["llm"].get("cached_tokens") is not None]
    total_cached = sum(r["llm"]["cached_tokens"] for r in cached_recs) if cached_recs else None
    cached_denom = sum(r["llm"]["prompt_tokens"] for r in cached_recs) if cached_recs else 0
    kv_hit_rate = (
        round(total_cached / cached_denom, 4)
        if total_cached is not None and cached_denom > 0
        else None
    )
    steady_vals = [
        r["llm"]["kv_cache_steady_hit_rate"]
        for r in cached_recs
        if r["llm"].get("kv_cache_steady_hit_rate") is not None
    ]
    kv_steady_mean = round(sum(steady_vals) / len(steady_vals), 4) if steady_vals else None
    total_kv_drops = (
        sum(r["llm"]["kv_cache_drops"] for r in cached_recs if r["llm"].get("kv_cache_drops") is not None)
        if cached_recs
        else None
    )

    timing_recs = [
        r for r in llm_records
        if r["llm"].get("prefill_ms") is not None and r["llm"].get("decode_ms") is not None
    ]
    total_prefill_ms = round(sum(r["llm"]["prefill_ms"] for r in timing_recs), 1) if timing_recs else None
    total_decode_ms = round(sum(r["llm"]["decode_ms"] for r in timing_recs), 1) if timing_recs else None
    oh_vals = [
        r["llm"]["tool_and_overhead_ms"]
        for r in timing_recs
        if r["llm"].get("tool_and_overhead_ms") is not None
    ]
    total_overhead_ms = round(sum(oh_vals), 1) if oh_vals else None
    llm_wall_vals = [r["llm"]["wall_ms"] for r in llm_records if r["llm"].get("wall_ms") is not None]
    total_llm_wall_ms = sum(llm_wall_vals) if llm_wall_vals else None
    tool_dur_vals = [r["tools"]["duration_ms"] for r in records if r["tools"].get("duration_ms") is not None]
    total_tool_duration_ms = sum(tool_dur_vals) if tool_dur_vals else None

    total_tool_calls = sum(r["tools"]["calls"] for r in records)
    total_tool_errors = sum(r["tools"]["errors"] for r in records)
    total_nz_exits = sum(r["tools"]["non_zero_exits"] for r in records)
    total_thrash = sum(r["tools"]["command_thrash"] for r in records)
    tool_mix: Counter[str] = Counter()
    warn_mix: Counter[str] = Counter()
    for r in records:
        tool_mix.update(r["tools"].get("mix") or {})
        warn_mix.update((r.get("warnings") or {}).get("by_type") or {})
    total_warnings = sum((r.get("warnings") or {}).get("total", 0) for r in records)

    return {
        "n_trials": n,
        "n_passed": passes,
        "pass_rate": round(passes / n, 4),
        "mean_partial_score": round(mean_partial, 4),
        "n_errored": errored,
        "n_timed_out": timed_out,
        "total_agent_s": round(total_agent_s, 1),
        "avg_agent_s": round(total_agent_s / len(agent_durs), 2) if agent_durs else None,
        "n_with_llm_telemetry": n_llm,
        "total_llm_calls": total_llm_calls if n_llm else None,
        "total_retry_calls": total_retry_calls if n_llm else None,
        "total_prompt_tokens": total_prompt if n_llm else None,
        "total_cached_tokens": total_cached,
        "total_uncached_prompt_tokens": total_uncached if n_llm else None,
        "total_completion_tokens": total_completion if n_llm else None,
        "kv_cache_hit_rate": kv_hit_rate,
        "kv_cache_steady_hit_rate": kv_steady_mean,
        "total_kv_drops": total_kv_drops,
        "total_prefill_ms": total_prefill_ms,
        "total_decode_ms": total_decode_ms,
        "total_llm_wall_ms": total_llm_wall_ms,
        "total_tool_duration_ms": total_tool_duration_ms,
        "total_tool_overhead_ms": total_overhead_ms,
        "total_tool_calls": total_tool_calls,
        "total_tool_errors": total_tool_errors,
        "total_non_zero_exits": total_nz_exits,
        "total_command_thrash": total_thrash if n_llm else None,
        "tool_mix": dict(tool_mix.most_common()),
        "total_warnings": total_warnings,
        "warnings_by_type": dict(warn_mix.most_common()),
    }


def write_trial_telemetry(trial_dir: Path) -> dict[str, Any]:
    """Compute and write `agent/telemetry.json` for a trial directory."""
    rec = extract_trial_telemetry(trial_dir, prefer_cached=False)
    agent_dir = trial_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "telemetry.json").write_text(
        json.dumps(rec, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return rec


def print_summary(label: str, records: list[dict[str, Any]], agg: dict[str, Any]) -> None:
    print(f"=== Telemetry Summary: {label} ({agg['n_trials']} trials) ===")
    print(
        f"  Pass rate:   {agg['n_passed']}/{agg['n_trials']} ({agg['pass_rate']*100:.1f}%)  "
        f"| Partial score: {agg['mean_partial_score']*100:.1f}%  "
        f"| Timeouts: {agg['n_timed_out']}  | Errored: {agg['n_errored']}"
    )
    if agg.get("avg_agent_s") is not None:
        line = f"  Wall time:   {agg['total_agent_s']:.1f}s total ({agg['avg_agent_s']:.1f}s/trial)"
        if agg.get("total_prefill_ms") is not None:
            if agg.get("total_tool_duration_ms") is not None:
                unmeasured_ms = max(
                    0.0,
                    agg["total_agent_s"] * 1000.0
                    - agg["total_prefill_ms"]
                    - agg["total_decode_ms"]
                    - agg["total_tool_duration_ms"],
                )
                line += (
                    f"  [prefill {agg['total_prefill_ms']/1000:.1f}s, "
                    f"decode {agg['total_decode_ms']/1000:.1f}s, "
                    f"tools {agg['total_tool_duration_ms']/1000:.1f}s, "
                    f"retry/oh {unmeasured_ms/1000:.1f}s]"
                )
            else:
                line += (
                    f"  [prefill {agg['total_prefill_ms']/1000:.1f}s, "
                    f"decode {agg['total_decode_ms']/1000:.1f}s, "
                    f"tools/oh {(agg['total_tool_overhead_ms'] or 0)/1000:.1f}s]"
                )
        print(line)
    if agg.get("n_with_llm_telemetry"):
        kv_s = f"{agg['kv_cache_hit_rate']*100:.1f}%" if agg.get("kv_cache_hit_rate") is not None else "n/a"
        kv2_s = f"{agg['kv_cache_steady_hit_rate']*100:.1f}%" if agg.get("kv_cache_steady_hit_rate") is not None else "n/a"
        drops = agg.get("total_kv_drops")
        print(
            f"  LLM / KV:    {agg['total_llm_calls']} calls ({agg['total_retry_calls']} retries)  "
            f"| prompt={agg['total_prompt_tokens']:,} uncached={agg['total_uncached_prompt_tokens']:,} "
            f"comp={agg['total_completion_tokens']:,}"
        )
        print(
            f"  KV cache:    overall={kv_s}  steady(call 2+)={kv2_s}  drops={drops if drops is not None else 'n/a'}"
        )
    print(
        f"  Tools/Warn:  {agg['total_tool_calls']} calls  "
        f"| errs={agg['total_tool_errors']}  nz_exit={agg['total_non_zero_exits']}  "
        f"thrash={agg.get('total_command_thrash') if agg.get('total_command_thrash') is not None else 'n/a'}  "
        f"| warnings={agg['total_warnings']}"
    )
    if agg.get("tool_mix"):
        top_tools = ", ".join(f"{k}:{v}" for k, v in list(agg["tool_mix"].items())[:6])
        print(f"  Tool mix:    {top_tools}")
    if agg.get("warnings_by_type"):
        top_w = ", ".join(f"{k}:{v}" for k, v in list(agg["warnings_by_type"].items())[:6])
        print(f"  Warnings:    {top_w}")

    print()
    print(
        f"  {'Task':30s} {'Res':>4s} {'Part':>7s} {'Sec':>6s} {'Calls':>5s} "
        f"{'UncachTok':>9s} {'KV2+':>6s} {'Drop':>4s} {'Thr':>4s} {'Wrn':>4s}"
    )
    print("  " + "─" * 92)
    for r in records:
        res = "PASS" if r["passed"] else ("TIME" if r["timed_out"] else "FAIL")
        part = r.get("partial")
        p_str = f"{part['passed']}/{part['total']}" if part else ("1/1" if r["passed"] else "0/1")
        sec = r["timing_s"].get("agent")
        sec_s = f"{sec:5.1f}s" if sec is not None else "   n/a"
        llm = r["llm"]
        unc = f"{llm['uncached_prompt_tokens']:9,d}" if llm["calls"] > 0 else f"{'n/a':>9s}"
        kv2 = f"{llm['kv_cache_steady_hit_rate']*100:5.1f}%" if llm.get("kv_cache_steady_hit_rate") is not None else "   n/a"
        drp = f"{llm['kv_cache_drops']:4d}" if llm.get("kv_cache_drops") is not None else " n/a"
        thr = f"{r['tools']['command_thrash']:4d}" if llm["calls"] > 0 else " n/a"
        print(
            f"  {r['task'][:30]:30s} {res:>4s} {p_str:>7s} {sec_s:>6s} "
            f"{r['tools']['calls']:5d} {unc} {kv2:>6s} {drp} {thr} {r['warnings']['total']:4d}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract and summarize telemetry from itsy Harbor runs.")
    ap.add_argument("target", type=Path, help="Harbor job directory or single trial directory")
    ap.add_argument("--write", action="store_true", help="Write compact agent/telemetry.json inside each trial")
    ap.add_argument("--json", type=Path, default=None, help="Save aggregated report JSON to path")
    args = ap.parse_args()

    if not args.target.exists():
        print(f"error: {args.target} does not exist", file=sys.stderr)
        return 2

    trials = discover_trials(args.target)
    if not trials:
        print(f"error: no trial directories found under {args.target}", file=sys.stderr)
        return 2

    records = [
        write_trial_telemetry(t) if args.write else extract_trial_telemetry(t)
        for t in trials
    ]
    agg = aggregate_trials(records)
    print_summary(args.target.name, records, agg)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"label": args.target.name, "summary": agg, "trials": records}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved telemetry report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
