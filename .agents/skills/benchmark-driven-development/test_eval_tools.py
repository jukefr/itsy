#!/usr/bin/env python3
"""Unit tests for itsy's evaluation telemetry, statistical comparison, and baseline tools."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
TB21_DIR = BENCH_DIR.parent / "terminal-bench-2-1"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from archive_baseline import archive_job  # noqa: E402
from eval_compare import (  # noqa: E402
    clustered_paired_bootstrap_ci,
    compare_job_sets,
    compute_pass_at_and_pow_k,
    exact_mcnemar_pvalue,
)
from telemetry import (  # noqa: E402
    aggregate_trials,
    extract_trial_telemetry,
    parse_itsy_log,
    parse_itsy_txt_content,
    parse_partial_verifier,
    parse_telemetry_jsonl,
)


def _make_trial(
    job_dir: Path,
    task: str,
    tid: str,
    *,
    dataset: str = "NovitaAI/tb21-code-debug",
    reward: float = 1.0,
    agent_secs: float = 30.0,
    pytest_line: str = "=== 4 passed in 0.50s ===",
    chat_calls: list[dict] | None = None,
    itsy_txt: str = "  ⚙ bash \n  $ ls 2ms\n",
) -> Path:
    tdir = job_dir / f"{task}__{tid}"
    (tdir / "agent").mkdir(parents=True, exist_ok=True)
    (tdir / "verifier").mkdir(parents=True, exist_ok=True)
    end_sec = int(agent_secs)
    end_min, rem_s = divmod(end_sec, 60)
    (tdir / "result.json").write_text(
        json.dumps(
            {
                "task_name": f"terminal-bench/{task}",
                "verifier_result": {"rewards": {"reward": reward}},
                "agent_execution": {
                    "started_at": "2026-12-11T00:00:00Z",
                    "finished_at": f"2026-12-11T00:{end_min:02d}:{rem_s:02d}Z",
                },
            }
        )
    )
    (tdir / "config.json").write_text(json.dumps({"task": {"source": dataset}}))
    (tdir / "verifier" / "reward.txt").write_text(f"{reward}\n")
    if pytest_line:
        (tdir / "verifier" / "test-stdout.txt").write_text(pytest_line + "\n")
    (tdir / "agent" / "itsy.txt").write_text(itsy_txt)
    if chat_calls is not None:
        lines = [
            f"[2026-12-11 00:00:0{i}.000] [chat] {json.dumps(c)}"
            for i, c in enumerate(chat_calls)
        ]
        (tdir / "agent" / "itsy.log").write_text("\n".join(lines) + "\n")
    return tdir


def _chat_entry(
    n: int,
    pt: int,
    cached: int | None,
    ct: int,
    *,
    prompt_ms: float | None = 50.0,
    pred_ms: float | None = 200.0,
    attempt: int = 1,
    tool_calls: list[dict] | None = None,
) -> dict:
    usage: dict = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    msg: dict = {"role": "assistant", "content": ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    resp: dict = {"choices": [{"message": msg}], "usage": usage}
    if prompt_ms is not None and pred_ms is not None:
        resp["timings"] = {"prompt_ms": prompt_ms, "predicted_ms": pred_ms}
    return {"n": n, "attempt": attempt, "request": {}, "response": resp}


class TelemetryTests(unittest.TestCase):
    def test_parse_itsy_log_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "missing.log"
            m = parse_itsy_log(p)
            self.assertEqual(m["llm_calls"], 0)
            self.assertIsNone(m["kv_cache_hit_rate"])
            self.assertIsNone(m["prefill_ms"])

            p2 = Path(tmp) / "corrupt.log"
            p2.write_text("noise line\n[chat] {not valid json\n[chat] []\n")
            m2 = parse_itsy_log(p2)
            self.assertEqual(m2["llm_calls"], 0)

    def test_parse_itsy_log_kv_drops_timings_and_thrash(self):
        tc_a = {"function": {"name": "bash", "arguments": '{"command": "ls", "x": 1}'}}
        tc_a_reordered = {"function": {"name": "bash", "arguments": '{"x": 1, "command": "ls"}'}}
        calls = [
            _chat_entry(0, 2000, 0, 100, prompt_ms=120.0, pred_ms=500.0, tool_calls=[tc_a]),
            # Normal KV hit (1950 / 2200 >= 0.5 * 2000) + duplicate command -> thrash += 1
            _chat_entry(1, 2200, 1950, 80, prompt_ms=30.0, pred_ms=350.0, tool_calls=[tc_a_reordered]),
            # KV drop! cached 400 < 0.5 * 2200
            _chat_entry(2, 2600, 400, 90, prompt_ms=140.0, pred_ms=400.0, attempt=2),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "itsy.log"
            p.write_text("\n".join(f"[t] [chat] {json.dumps(c)}" for c in calls))
            m = parse_itsy_log(p)
        self.assertEqual(m["llm_calls"], 3)
        self.assertEqual(m["retry_calls"], 1)
        self.assertEqual(m["prompt_tokens"], 6800)
        self.assertEqual(m["cached_tokens"], 2350)
        self.assertEqual(m["uncached_prompt_tokens"], 2000 + 250 + 2200)
        self.assertEqual(m["completion_tokens"], 270)
        self.assertEqual(m["call1_prompt_tokens"], 2000)
        self.assertEqual(m["peak_prompt_tokens"], 2600)
        self.assertEqual(m["kv_cache_drops"], 1)
        self.assertAlmostEqual(m["kv_cache_steady_hit_rate"], (1950 + 400) / (2200 + 2600), places=4)
        self.assertAlmostEqual(m["prefill_ms"], 290.0)
        self.assertAlmostEqual(m["decode_ms"], 1250.0)
        self.assertEqual(m["command_thrash"], 1)

    def test_parse_itsy_log_without_cached_or_timings(self):
        calls = [_chat_entry(0, 1000, None, 50, prompt_ms=None, pred_ms=None)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "itsy.log"
            p.write_text(f"[t] [chat] {json.dumps(calls[0])}\n")
            m = parse_itsy_log(p)
        self.assertIsNone(m["cached_tokens"])
        self.assertIsNone(m["kv_cache_hit_rate"])
        self.assertIsNone(m["kv_cache_drops"])
        self.assertIsNone(m["prefill_ms"])
        self.assertEqual(m["uncached_prompt_tokens"], 1000)

    def test_parse_partial_verifier_handles_errors_and_failed_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test-stdout.txt"
            p.write_text("... \n=== 2 passed, 1 failed, 1 error in 1.23s ===\n")
            res = parse_partial_verifier(p)
            self.assertEqual(res, {"passed": 2, "failed": 1, "errors": 1, "total": 4, "ratio": 0.5})

            p.write_text("=== 1 error in 0.05s ===\n")
            self.assertEqual(parse_partial_verifier(p)["ratio"], 0.0)

            # Failed trial with all-passing pytest must still cap partial_score < 1.0
            job = Path(tmp) / "job"
            tdir = _make_trial(job, "edge", "abc", reward=0.0, pytest_line="=== 2 passed in 0.1s ===")
            rec = extract_trial_telemetry(tdir)
            self.assertFalse(rec["passed"])
            self.assertLess(rec["partial_score"], 1.0)

    def test_parse_itsy_txt_warnings_and_errors(self):
        raw = (
            "  ⚙ bash \n  ✗ Exit code 1\n  ⚙ read_and_patch \n  ✗ Patch failed\n"
            "  ⚠ thinking degeneration loop detected\n  ⚠ pausing thinking for 2 turns\n"
            "[itsy-bench] trial timed out after 240s\n"
        )
        m = parse_itsy_txt_content(raw)
        self.assertEqual(m["tool_calls_txt"], 2)
        self.assertEqual(m["non_zero_exits"], 1)
        self.assertEqual(m["tool_errors"], 1)
        # thinking_cooldown is tracked in by_type, not double-counted in budget warnings_total
        self.assertEqual(m["warnings_by_type"]["thinking_cooldown"], 1)
        self.assertEqual(m["warnings_total"], 2)
        self.assertTrue(m["timed_out"])

    def test_parse_telemetry_jsonl_anonymised_events(self):
        events = [
            {"event": "llm_call", "v": 1, "seq": 0, "attempt": 1, "prompt_tokens": 1800, "cached_tokens": 0, "completion_tokens": 90, "prefill_ms": 110.0, "decode_ms": 420.0, "wall_ms": 540, "tool_call_count": 1, "finish_reason": "tool_calls"},
            {"event": "tool_call", "v": 1, "tool": "bash", "duration_ms": 25, "outcome": "exit_non_zero", "repeat_sig": "a1b2c3d4e5f60718"},
            {"event": "llm_call", "v": 1, "seq": 1, "attempt": 2, "prompt_tokens": 2200, "cached_tokens": 1750, "completion_tokens": 70, "prefill_ms": 25.0, "decode_ms": 310.0, "wall_ms": 350, "tool_call_count": 1, "finish_reason": "tool_calls"},
            {"event": "tool_call", "v": 1, "tool": "bash", "duration_ms": 20, "outcome": "ok", "repeat_sig": "a1b2c3d4e5f60718"},
            {"event": "llm_call", "v": 1, "seq": 2, "attempt": 1, "prompt_tokens": 2400, "cached_tokens": 400, "completion_tokens": 50, "prefill_ms": 130.0, "decode_ms": 200.0, "wall_ms": 340, "tool_call_count": 0, "finish_reason": "stop"},
            {"event": "harness_signal", "v": 1, "kind": "thinking_degen_loop"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "telemetry.jsonl"
            p.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            m = parse_telemetry_jsonl(p)
        self.assertEqual(m["llm_calls"], 3)
        self.assertEqual(m["retry_calls"], 1)
        self.assertEqual(m["prompt_tokens"], 6400)
        self.assertEqual(m["cached_tokens"], 2150)
        self.assertEqual(m["uncached_prompt_tokens"], 1800 + 450 + 2000)
        self.assertEqual(m["completion_tokens"], 210)
        self.assertEqual(m["kv_cache_drops"], 1)
        self.assertAlmostEqual(m["prefill_ms"], 265.0)
        self.assertAlmostEqual(m["decode_ms"], 930.0)
        self.assertEqual(m["command_thrash"], 1)
        self.assertEqual(m["non_zero_exits_jsonl"], 1)
        self.assertEqual(m["signals_by_type_jsonl"]["thinking_degen_loop"], 1)
        self.assertEqual(m["llm_wall_ms"], 540 + 350 + 340)
        self.assertEqual(m["tool_duration_ms"], 45)

    def test_extract_trial_uses_structured_jsonl_and_parallel_batch_thrash(self):
        # Verify:
        # 1) Alternating parallel batches [A, B] -> [A, B] count as command_thrash == 2
        # 2) Structured JSONL tool_error / blocked / duration_ms / signals work even without itsy.txt
        events = [
            {"event": "llm_call", "v": 1, "seq": 0, "attempt": 1, "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 40, "prefill_ms": 50.0, "decode_ms": 100.0, "wall_ms": 160, "tool_call_count": 2, "finish_reason": "tool_calls"},
            {"event": "tool_call", "v": 1, "tool": "read_file", "duration_ms": 12, "outcome": "tool_error", "repeat_sig": "aaaaaaaaaaaaaaaa"},
            {"event": "tool_call", "v": 1, "tool": "bash", "duration_ms": 30, "outcome": "exit_non_zero", "repeat_sig": "bbbbbbbbbbbbbbbb"},
            {"event": "llm_call", "v": 1, "seq": 1, "attempt": 1, "prompt_tokens": 1200, "cached_tokens": 980, "completion_tokens": 40, "prefill_ms": 20.0, "decode_ms": 90.0, "wall_ms": 120, "tool_call_count": 2, "finish_reason": "tool_calls"},
            {"event": "tool_call", "v": 1, "tool": "read_file", "duration_ms": 0, "outcome": "blocked", "repeat_sig": "aaaaaaaaaaaaaaaa"},
            {"event": "tool_call", "v": 1, "tool": "bash", "duration_ms": 25, "outcome": "ok", "repeat_sig": "bbbbbbbbbbbbbbbb"},
            {"event": "harness_signal", "v": 1, "kind": "cycle_blocked"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "job"
            tdir = _make_trial(job, "jsonl_only", "1", reward=0.0, itsy_txt="")
            (tdir / "agent" / "itsy.txt").unlink()
            (tdir / "agent" / "telemetry.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n"
            )
            rec = extract_trial_telemetry(tdir, prefer_cached=False)
        self.assertEqual(rec["tools"]["calls"], 4)
        self.assertEqual(rec["tools"]["errors"], 1)
        self.assertEqual(rec["tools"]["non_zero_exits"], 1)
        self.assertEqual(rec["tools"]["blocked"], 1)
        self.assertEqual(rec["tools"]["duration_ms"], 67)
        self.assertEqual(rec["tools"]["command_thrash"], 2)
        self.assertEqual(rec["llm"]["wall_ms"], 280)
        self.assertEqual(rec["warnings"]["total"], 1)
        self.assertEqual(rec["warnings"]["by_type"]["cycle_blocked"], 1)


class StatsAndCompareTests(unittest.TestCase):
    def test_exact_mcnemar_pvalue(self):
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_pvalue(5, 5), 1.0)
        self.assertEqual(exact_mcnemar_pvalue(1, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(6, 0), 2.0 / 64.0, places=9)
        self.assertAlmostEqual(exact_mcnemar_pvalue(0, 6), exact_mcnemar_pvalue(6, 0), places=9)

    def test_clustered_bootstrap_deterministic_and_bounds(self):
        clusters = [[(0.0, 1.0), (0.0, 1.0)] for _ in range(10)]
        a = clustered_paired_bootstrap_ci(clusters, n_resamples=1000, seed=7)
        b = clustered_paired_bootstrap_ci(clusters, n_resamples=1000, seed=7)
        self.assertEqual(a, b)
        self.assertEqual(a, (1.0, 1.0, 1.0))

        self.assertEqual(clustered_paired_bootstrap_ci([]), (0.0, 0.0, 0.0))

    def test_pass_at_k_and_pass_pow_k(self):
        by_task = {
            "t1": [True, True],
            "t2": [True, False],
            "t3": [False, False],
            "t4": [False, True],
        }
        p_at, p_pow, k = compute_pass_at_and_pow_k(by_task)
        self.assertEqual(k, 2)
        self.assertAlmostEqual(p_at, 0.75)  # t1, t2, t4
        self.assertAlmostEqual(p_pow, 0.25)  # t1 only

    def test_compare_subset_and_multiseed_and_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b1, b2 = root / "base_s42", root / "base_s101"
            c1, c2 = root / "cand_s42", root / "cand_s101"
            for name, b_rew1, b_rew2, c_rew1, c_rew2 in [
                ("t_a", 1.0, 1.0, 1.0, 1.0),
                ("t_b", 0.0, 1.0, 1.0, 1.0),
                ("t_c", 0.0, 0.0, 1.0, 1.0),
                ("t_d", 0.0, 0.0, 1.0, 0.0),
            ]:
                calls_b = [_chat_entry(0, 2000, 0, 100), _chat_entry(1, 2200, 2000, 100)]
                calls_c = [_chat_entry(0, 1500, 0, 80), _chat_entry(1, 1700, 1500, 80)]
                _make_trial(b1, name, "1", reward=b_rew1, chat_calls=calls_b)
                _make_trial(b2, name, "2", reward=b_rew2, chat_calls=calls_b)
                _make_trial(c1, name, "1", reward=c_rew1, chat_calls=calls_c)
                _make_trial(c2, name, "2", reward=c_rew2, chat_calls=calls_c)
            # Extra baseline-only task to verify strict-subset pairing
            _make_trial(b1, "t_extra", "1", reward=0.0, chat_calls=[_chat_entry(0, 1000, 0, 50)])
            _make_trial(b2, "t_extra", "2", reward=0.0, chat_calls=[_chat_entry(0, 1000, 0, 50)])

            rep = compare_job_sets([b1, b2], [c1, c2], n_bootstrap=500)
            self.assertEqual(rep["matched"]["tasks"], 4)
            self.assertEqual(rep["matched"]["seeds_per_task"], 2)
            self.assertEqual(rep["matched"]["base_only_tasks"], ["t_extra"])
            self.assertEqual(rep["stats"]["n01_wins"], 4)
            self.assertEqual(rep["stats"]["n10_losses"], 0)
            self.assertAlmostEqual(rep["consistency"]["base_pass_at_k"], 0.5)
            self.assertAlmostEqual(rep["consistency"]["base_pass_pow_k"], 0.25)
            self.assertAlmostEqual(rep["consistency"]["cand_pass_at_k"], 1.0)
            self.assertAlmostEqual(rep["consistency"]["cand_pass_pow_k"], 0.75)
            self.assertEqual(rep["exit_code"], 0)

            # Archive baseline strips itsy.log but preserves telemetry identically
            arch_dir = root / "archived_base"
            archive_job(b1, arch_dir)
            self.assertFalse(any(arch_dir.rglob("itsy.log")))
            self.assertTrue(any(arch_dir.rglob("telemetry.json")))
            rep_from_arch = compare_job_sets([arch_dir], [c1], n_bootstrap=200)
            self.assertEqual(
                rep_from_arch["base"]["total_uncached_prompt_tokens"],
                aggregate_trials([extract_trial_telemetry(b1 / f"{n}__1") for n in ["t_a", "t_b", "t_c", "t_d"]])["total_uncached_prompt_tokens"],
            )

    def test_efficiency_win_and_kv_drop_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, eff_dir, drop_dir = root / "base", root / "eff", root / "drop"
            for i in range(4):
                _make_trial(
                    base_dir, f"t{i}", "1", reward=1.0, agent_secs=40.0,
                    chat_calls=[_chat_entry(0, 2000, 0, 100), _chat_entry(1, 2500, 1800, 100)],
                )
                # Same pass rate, >25% fewer uncached prompt tokens -> EFFICIENCY_WIN
                _make_trial(
                    eff_dir, f"t{i}", "1", reward=1.0, agent_secs=28.0,
                    chat_calls=[_chat_entry(0, 1200, 0, 80), _chat_entry(1, 1500, 1150, 80)],
                )
                # Same pass rate, but KV-cache drops on every trial -> REGRESSION
                _make_trial(
                    drop_dir, f"t{i}", "1", reward=1.0, agent_secs=55.0,
                    chat_calls=[_chat_entry(0, 2000, 0, 100), _chat_entry(1, 2500, 100, 100)],
                )

            rep_eff = compare_job_sets([base_dir], [eff_dir], n_bootstrap=200)
            self.assertEqual(rep_eff["verdict"], "EFFICIENCY_WIN")
            self.assertEqual(rep_eff["exit_code"], 0)

            rep_drop = compare_job_sets([base_dir], [drop_dir], n_bootstrap=200)
            self.assertEqual(rep_drop["verdict"], "REGRESSION")
            self.assertEqual(rep_drop["exit_code"], 1)

    def test_compare_rejects_harbor_exception_and_partial_drop_efficiency_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, err_dir, quit_early_dir = root / "base", root / "err", root / "early"
            for i in range(4):
                # Baseline: 0/4 pass, 75% partial score, 100s, high tokens
                _make_trial(
                    base_dir, f"t{i}", "1", reward=0.0, agent_secs=100.0,
                    pytest_line="=== 3 passed, 1 failed in 0.50s ===",
                    chat_calls=[_chat_entry(0, 2000, 0, 100), _chat_entry(1, 2500, 1800, 100)],
                )
                # Candidate 1: gives up early (saves >40% tokens & time) but tanks partial score to 25%
                _make_trial(
                    quit_early_dir, f"t{i}", "1", reward=0.0, agent_secs=30.0,
                    pytest_line="=== 1 passed, 3 failed in 0.50s ===",
                    chat_calls=[_chat_entry(0, 1000, 0, 40), _chat_entry(1, 1100, 950, 40)],
                )
                # Candidate 2: crashes with a Harbor exception on t0 while looking faster
                tdir = _make_trial(
                    err_dir, f"t{i}", "1", reward=0.0, agent_secs=20.0,
                    pytest_line="=== 3 passed, 1 failed in 0.50s ===",
                    chat_calls=[_chat_entry(0, 1000, 0, 40)],
                )
                if i == 0:
                    rj = json.loads((tdir / "result.json").read_text())
                    rj["exception_info"] = {"exception_type": "NonZeroAgentExitCodeError"}
                    (tdir / "result.json").write_text(json.dumps(rj))

            rep_early = compare_job_sets([base_dir], [quit_early_dir], n_bootstrap=200)
            self.assertNotEqual(rep_early["verdict"], "EFFICIENCY_WIN")
            self.assertEqual(rep_early["exit_code"], 2)

            rep_err = compare_job_sets([base_dir], [err_dir], n_bootstrap=200)
            self.assertEqual(rep_err["verdict"], "REGRESSION")
            self.assertEqual(rep_err["exit_code"], 1)

    def test_pass_at_k_uneven_seeds_uses_k_min_slice(self):
        # Task t1 fails seed 0 and passes seed 1; task t2 only has seed 0 (fail).
        # At k_min=1, pass@1 must only inspect outcomes[:1], giving 0.0 (not 0.5).
        by_task = {"t1": [False, True], "t2": [False]}
        p_at, p_pow, k = compute_pass_at_and_pow_k(by_task)
        self.assertEqual(k, 1)
        self.assertEqual(p_at, 0.0)
        self.assertEqual(p_pow, 0.0)

    def test_micro_bench_compare_fails_on_zero_matched_tasks(self):
        fast_eval_scripts = BENCH_DIR.parent / "fast-eval-loop" / "scripts"
        if str(fast_eval_scripts) not in sys.path:
            sys.path.insert(0, str(fast_eval_scripts))
        import micro_bench

        with tempfile.TemporaryDirectory() as tmp:
            base_p = Path(tmp) / "base.json"
            base_p.write_text(
                json.dumps(
                    {
                        "results": [
                            {
                                "name": "task_a",
                                "seed": 42,
                                "passed": True,
                                "assertions_passed": 2,
                                "assertions_total": 2,
                                "duration_s": 5.0,
                                "tool_calls": 3,
                                "warnings": 0,
                                "tool_errors": 0,
                            }
                        ]
                    }
                )
            )
            cur = {
                "results": [
                    {
                        "name": "task_unrelated",
                        "seed": 42,
                        "passed": True,
                        "assertions_passed": 2,
                        "assertions_total": 2,
                        "duration_s": 5.0,
                        "tool_calls": 3,
                        "warnings": 0,
                        "tool_errors": 0,
                    }
                ]
            }
            rc = micro_bench.evaluate_comparison(base_p, cur)
            self.assertEqual(rc, 1)

    def test_run_capability_bench_rejects_unknown_flags(self):
        import subprocess

        script = TB21_DIR / "run_capability_bench.sh"
        res = subprocess.run(
            [str(script), "--unknown-bogus-flag"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("unknown option", res.stderr)


class SuiteManifestTests(unittest.TestCase):
    def test_capability_20_manifest_structure(self):
        manifest = json.loads((TB21_DIR / "suites" / "capability-20.json").read_text())
        datasets = manifest["datasets"]
        self.assertEqual(len(datasets), 4)
        all_tasks = []
        fast_tasks = []
        for ds in datasets:
            self.assertTrue(ds["name"].startswith("NovitaAI/tb21-"))
            ds_fast = [t["name"] for t in ds["tasks"] if t.get("fast")]
            self.assertGreaterEqual(len(ds_fast), 2, f"dataset {ds['name']} needs >=2 fast tasks")
            for t in ds["tasks"]:
                self.assertTrue(t["name"].startswith("terminal-bench/"))
                all_tasks.append(t["name"])
            fast_tasks.extend(ds_fast)
        self.assertEqual(len(all_tasks), 20)
        self.assertEqual(len(set(all_tasks)), 20)
        self.assertEqual(len(fast_tasks), 12)

    def test_archive_baseline_redacts_secret_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "job"
            _make_trial(
                src,
                "sanitize-git-repo",
                "1",
                reward=0.0,
                chat_calls=[_chat_entry(0, 1000, 0, 50)],
                itsy_txt="found token hf_ABCDEFGH1234567890abcdefgh12345678 and AKIA1234567890ABCDEF",
            )
            dst = root / "archived"
            archive_job(src, dst)
            archived_txt = (dst / "sanitize-git-repo__1" / "agent" / "itsy.txt").read_text()
            self.assertNotIn("hf_ABCDEFGH", archived_txt)
            self.assertNotIn("AKIA1234567890ABCDEF", archived_txt)
            self.assertIn("[REDACTED:hf_token]", archived_txt)
            self.assertIn("[REDACTED:aws_key]", archived_txt)


if __name__ == "__main__":
    unittest.main()
