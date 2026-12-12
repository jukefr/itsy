#!/usr/bin/env python3
"""Paired statistical & economics A/B evaluator for itsy Harbor benchmark runs.

Compares one or more baseline Harbor job dirs against one or more candidate
Harbor job dirs on matched `(task, seed_slot)` pairs and reports:
  - Binary pass rate, pass@k (capability ceiling), pass^k (consistency)
  - Continuous partial verifier score (mean pytest pass ratio)
  - Exact two-sided McNemar test on discordant pairs (0->1 wins vs 1->0 losses)
  - Task-clustered paired bootstrap 95% confidence intervals (B=10,000)
  - Economics & harness telemetry diff (wall clock, prefill/decode/overhead ms,
    LLM calls, prompt / uncached prompt / completion tokens, KV-cache hit rate
    & drops, tool calls, tool errors, non-zero exits, command thrash, warnings)
  - Per-dataset and per-task breakdowns

Usage:
    # Single-seed paired comparison
    eval_compare.py baselines/tb21-cap20-v0.2.16-t0s42 jobs/feat-x-s42

    # Multi-seed paired comparison (computes pass@k and pass^k across k seeds)
    eval_compare.py \
        --base baselines/tb21-cap20-v0.2.16-t0s42 \
        --base baselines/tb21-cap20-v0.2.16-t0s101 \
        --cand jobs/feat-x-s42 \
        --cand jobs/feat-x-s101

Exit codes:
    0  Pass / improvement (or clean hold at >=baseline pass rate with efficiency win or 100% guardrail)
    1  Regression (net pass loss, warning spike, or KV-cache drop regression)
    2  Inconclusive / flat within noise (recommend adding seeds or reverting complexity)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow running directly as a script from any working directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from telemetry import aggregate_trials, discover_trials, extract_trial_telemetry  # noqa: E402


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value via binomial tail sum (n = n01 + n10)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Use log-space or math.comb for exact precision without overflow.
    denom = 2**n
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / denom)


def clustered_paired_bootstrap_ci(
    clusters: list[list[tuple[float, float]]],
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Task-clustered paired bootstrap CI for mean(cand - base).

    `clusters` is a list of tasks; each task holds `[(base_val, cand_val), ...]`
    across its paired seeds. Resampling clusters (not individual trials) keeps
    multi-seed measurements of the same task properly clustered.

    Returns `(mean_delta, ci_low, ci_high)`.
    """
    valid = [c for c in clusters if c]
    if not valid:
        return (0.0, 0.0, 0.0)

    # Observed mean across all paired trials
    all_diffs = [c - b for cluster in valid for b, c in cluster]
    obs = sum(all_diffs) / len(all_diffs)
    if len(valid) == 1:
        return (obs, obs, obs)

    rng = random.Random(seed)
    n_clusters = len(valid)
    cluster_sums = [sum(c - b for b, c in cl) for cl in valid]
    cluster_lens = [len(cl) for cl in valid]

    samples: list[float] = []
    for _ in range(n_resamples):
        tot_diff = 0.0
        tot_n = 0
        for _ in range(n_clusters):
            idx = rng.randrange(n_clusters)
            tot_diff += cluster_sums[idx]
            tot_n += cluster_lens[idx]
        samples.append(tot_diff / tot_n)

    samples.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1))))
    return (obs, samples[lo_idx], samples[hi_idx])


def load_job_records(job_dir: Path) -> list[dict[str, Any]]:
    if not job_dir.is_dir():
        sys.exit(f"error: job dir does not exist: {job_dir}")
    trials = discover_trials(job_dir)
    if not trials:
        sys.exit(f"error: no trial directories found in {job_dir}")
    return [extract_trial_telemetry(t) for t in trials]


def index_slot_records(
    job_dirs: list[Path],
) -> tuple[dict[tuple[str, int], dict[str, Any]], int]:
    """Map `(task, slot_idx)` -> trial record across 1+ job dirs (or multi-attempt jobs).

    If a single job dir has multiple attempts for the same task (e.g. Release Suite
    `n_samples=2`), each attempt receives a sequential slot index `0, 1, ...`.
    If multiple job dirs are passed (e.g. `s42`, `s101`), each job dir occupies
    sequential slot(s) in the order provided so `--base s42 s101` aligns 1:1 with
    `--cand s42 s101`.
    """
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    slot_base = 0
    for jd in job_dirs:
        recs = load_job_records(jd)
        per_task_seen: dict[str, int] = defaultdict(int)
        max_attempts = 1
        for r in recs:
            t = r["task"]
            att = per_task_seen[t]
            per_task_seen[t] += 1
            if per_task_seen[t] > max_attempts:
                max_attempts = per_task_seen[t]
            indexed[(t, slot_base + att)] = r
        slot_base += max_attempts
    return indexed, slot_base


def compute_pass_at_and_pow_k(
    by_task: dict[str, list[bool]],
) -> tuple[float, float, int]:
    """Compute pass@k (any pass) and pass^k (all pass) across tasks.

    Evaluates each task over its first `k_min` matched seeds so uneven seed
    counts never bias `pass@k` upward for tasks with extra trials.
    Returns `(pass_at_k, pass_pow_k, k_min)`.
    """
    if not by_task:
        return (0.0, 0.0, 0)
    n_tasks = len(by_task)
    k_min = min(len(v) for v in by_task.values())
    if k_min == 0:
        return (0.0, 0.0, 0)
    any_pass = sum(1 for outcomes in by_task.values() if any(outcomes[:k_min]))
    all_pass = sum(1 for outcomes in by_task.values() if all(outcomes[:k_min]))
    return (any_pass / n_tasks, all_pass / n_tasks, k_min)


def _fmt_pct(val: float | None, w: int = 8) -> str:
    if val is None:
        return f"{'n/a':>{w}}"
    return f"{val * 100:>{w - 1}.1f}%"


def _fmt_num(val: float | int | None, w: int = 10, spec: str = ",.0f") -> str:
    if val is None:
        return f"{'n/a':>{w}}"
    return f"{val:>{w}{spec}}"


def _pct_delta(base_v: float | int | None, cand_v: float | int | None) -> str:
    if base_v is None or cand_v is None:
        return "n/a"
    diff = cand_v - base_v
    if base_v == 0:
        return f"{diff:+.1f}" if isinstance(diff, float) else f"{diff:+d}"
    pct = (diff / base_v) * 100.0
    if isinstance(base_v, int) and isinstance(cand_v, int):
        return f"{diff:+,d} ({pct:+.1f}%)"
    return f"{diff:+.1f} ({pct:+.1f}%)"


def compare_job_sets(
    base_dirs: list[Path],
    cand_dirs: list[Path],
    *,
    threshold: float = 0.02,
    max_warn_increase: int = 4,
    max_kv_drop_increase: int = 2,
    efficiency_pct: float = 10.0,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Run full paired statistical + economics comparison between job sets."""
    base_idx, base_slots = index_slot_records(base_dirs)
    cand_idx, cand_slots = index_slot_records(cand_dirs)

    matched_keys = sorted(set(base_idx.keys()) & set(cand_idx.keys()))
    if not matched_keys:
        sys.exit("error: zero overlapping (task, seed) pairs between baseline and candidate")

    base_only_tasks = sorted({k[0] for k in base_idx} - {k[0] for k in matched_keys})
    cand_only_tasks = sorted({k[0] for k in cand_idx} - {k[0] for k in matched_keys})

    base_recs = [base_idx[k] for k in matched_keys]
    cand_recs = [cand_idx[k] for k in matched_keys]

    base_agg = aggregate_trials(base_recs)
    cand_agg = aggregate_trials(cand_recs)

    # Group paired outcomes by task (preserving cluster structure for bootstrap & pass@k / pass^k)
    task_pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for k in matched_keys:
        task_pairs[k[0]].append((base_idx[k], cand_idx[k]))

    tasks_sorted = sorted(task_pairs.keys())
    n_tasks = len(tasks_sorted)
    n_pairs = len(matched_keys)

    base_outcomes_by_task = {t: [b["passed"] for b, _ in task_pairs[t]] for t in tasks_sorted}
    cand_outcomes_by_task = {t: [c["passed"] for _, c in task_pairs[t]] for t in tasks_sorted}

    base_pass_at_k, base_pass_pow_k, k_val = compute_pass_at_and_pow_k(base_outcomes_by_task)
    cand_pass_at_k, cand_pass_pow_k, _ = compute_pass_at_and_pow_k(cand_outcomes_by_task)

    # McNemar 2x2 table across matched pairs
    n11 = n01 = n10 = n00 = 0
    for b, c in zip(base_recs, cand_recs):
        bp, cp = b["passed"], c["passed"]
        if bp and cp:
            n11 += 1
        elif (not bp) and cp:
            n01 += 1
        elif bp and (not cp):
            n10 += 1
        else:
            n00 += 1
    mcnemar_p = exact_mcnemar_pvalue(n01, n10)

    # Task-clustered paired bootstrap 95% CIs
    pass_clusters = [
        [(1.0 if b["passed"] else 0.0, 1.0 if c["passed"] else 0.0) for b, c in task_pairs[t]]
        for t in tasks_sorted
    ]
    partial_clusters = [
        [(float(b["partial_score"]), float(c["partial_score"])) for b, c in task_pairs[t]]
        for t in tasks_sorted
    ]
    wall_clusters = [
        [
            (b["timing_s"]["agent"], c["timing_s"]["agent"])
            for b, c in task_pairs[t]
            if b["timing_s"].get("agent") is not None and c["timing_s"].get("agent") is not None
        ]
        for t in tasks_sorted
    ]
    uncached_clusters = [
        [
            (float(b["llm"]["uncached_prompt_tokens"]), float(c["llm"]["uncached_prompt_tokens"]))
            for b, c in task_pairs[t]
            if b["llm"]["calls"] > 0 and c["llm"]["calls"] > 0
        ]
        for t in tasks_sorted
    ]

    pass_ci = clustered_paired_bootstrap_ci(pass_clusters, n_resamples=n_bootstrap, seed=0)
    partial_ci = clustered_paired_bootstrap_ci(partial_clusters, n_resamples=n_bootstrap, seed=1)
    wall_ci = clustered_paired_bootstrap_ci(wall_clusters, n_resamples=n_bootstrap, seed=2)
    uncached_ci = clustered_paired_bootstrap_ci(uncached_clusters, n_resamples=n_bootstrap, seed=3)

    # Per-dataset summary
    by_ds: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "base_pass": 0, "cand_pass": 0, "base_part": 0.0, "cand_part": 0.0}
    )
    for b, c in zip(base_recs, cand_recs):
        ds = b.get("dataset") or c.get("dataset") or "unknown"
        d = by_ds[ds]
        d["n"] += 1
        d["base_pass"] += int(b["passed"])
        d["cand_pass"] += int(c["passed"])
        d["base_part"] += float(b["partial_score"])
        d["cand_part"] += float(c["partial_score"])

    # Verdict logic
    delta_pass = cand_agg["pass_rate"] - base_agg["pass_rate"]
    delta_partial = cand_agg["mean_partial_score"] - base_agg["mean_partial_score"]
    delta_warns = cand_agg["total_warnings"] - base_agg["total_warnings"]

    base_kv_drops = base_agg.get("total_kv_drops")
    cand_kv_drops = cand_agg.get("total_kv_drops")
    delta_kv_drops = (
        cand_kv_drops - base_kv_drops
        if base_kv_drops is not None and cand_kv_drops is not None
        else 0
    )

    # Check efficiency win on wall clock or uncached prompt tokens
    eff_win_reasons: list[str] = []
    if base_agg.get("total_uncached_prompt_tokens") and cand_agg.get("total_uncached_prompt_tokens"):
        pct_tok = (
            (cand_agg["total_uncached_prompt_tokens"] - base_agg["total_uncached_prompt_tokens"])
            / base_agg["total_uncached_prompt_tokens"]
            * 100.0
        )
        if pct_tok <= -efficiency_pct:
            eff_win_reasons.append(f"uncached prompt tokens {pct_tok:+.1f}%")
    if base_agg.get("total_agent_s") and cand_agg.get("total_agent_s"):
        pct_wall = (
            (cand_agg["total_agent_s"] - base_agg["total_agent_s"])
            / base_agg["total_agent_s"]
            * 100.0
        )
        if pct_wall <= -efficiency_pct:
            eff_win_reasons.append(f"wall time {pct_wall:+.1f}%")

    regressed_tasks = [
        t for t in tasks_sorted
        if sum(cand_outcomes_by_task[t]) < sum(base_outcomes_by_task[t])
    ]
    improved_tasks = [
        t for t in tasks_sorted
        if sum(cand_outcomes_by_task[t]) > sum(base_outcomes_by_task[t])
    ]

    if cand_agg["n_errored"] > base_agg["n_errored"]:
        verdict = "REGRESSION"
        reason = (
            f"Harbor exceptions increased {base_agg['n_errored']} -> {cand_agg['n_errored']} "
            f"(Δpass={delta_pass*100:+.1f}pp)"
        )
        exit_code = 1
    elif delta_pass <= -threshold:
        verdict = "REGRESSION"
        reason = f"pass rate dropped {delta_pass*100:+.1f}pp (n01={n01}, n10={n10}, McNemar p={mcnemar_p:.4f})"
        exit_code = 1
    elif delta_warns > max_warn_increase and delta_pass < threshold:
        verdict = "REGRESSION"
        reason = f"warning churn spiked +{delta_warns} (> +{max_warn_increase}) without pass-rate gain"
        exit_code = 1
    elif delta_kv_drops > max_kv_drop_increase and delta_pass < threshold:
        verdict = "REGRESSION"
        reason = f"KV-cache drops increased +{delta_kv_drops} (> +{max_kv_drop_increase}) without pass-rate gain"
        exit_code = 1
    elif delta_pass >= threshold:
        sig_note = f"McNemar p={mcnemar_p:.4f}, 95% CI [{pass_ci[1]*100:+.1f}pp, {pass_ci[2]*100:+.1f}pp]"
        if mcnemar_p <= 0.10 or pass_ci[1] > 0.0:
            verdict = "IMPROVEMENT"
            reason = f"pass rate {delta_pass*100:+.1f}pp (n01={n01}, n10={n10}; {sig_note})"
        else:
            verdict = "PROMISING_GAIN"
            reason = (
                f"pass rate {delta_pass*100:+.1f}pp (n01={n01}, n10={n10}; {sig_note}) — "
                f"confirm with additional seeds for statistical significance"
            )
        exit_code = 0
    elif not regressed_tasks and delta_pass >= 0.0 and delta_partial > -0.05 and eff_win_reasons:
        verdict = "EFFICIENCY_WIN"
        reason = f"held pass rate ({cand_agg['pass_rate']*100:.1f}%) with {', '.join(eff_win_reasons)}"
        exit_code = 0
    elif not regressed_tasks and base_agg["pass_rate"] >= 0.999 and cand_agg["pass_rate"] >= 0.999:
        verdict = "HOLD_100"
        reason = "held 100% guardrail with 0 regressions"
        exit_code = 0
    else:
        verdict = "FLAT_OR_NOISE"
        reason = (
            f"Δpass={delta_pass*100:+.1f}pp, Δpartial={delta_partial*100:+.1f}pp "
            f"(n01={n01}, n10={n10}, McNemar p={mcnemar_p:.4f}) — add seeds or discard complexity"
        )
        exit_code = 2

    return {
        "base_labels": [p.name for p in base_dirs],
        "cand_labels": [p.name for p in cand_dirs],
        "matched": {
            "tasks": n_tasks,
            "seeds_per_task": k_val,
            "paired_trials": n_pairs,
            "base_only_tasks": base_only_tasks,
            "cand_only_tasks": cand_only_tasks,
        },
        "base": base_agg,
        "cand": cand_agg,
        "consistency": {
            "k": k_val,
            "base_pass_at_k": round(base_pass_at_k, 4),
            "cand_pass_at_k": round(cand_pass_at_k, 4),
            "base_pass_pow_k": round(base_pass_pow_k, 4),
            "cand_pass_pow_k": round(cand_pass_pow_k, 4),
        },
        "stats": {
            "n11": n11,
            "n01_wins": n01,
            "n10_losses": n10,
            "n00": n00,
            "mcnemar_p": round(mcnemar_p, 6),
            "bootstrap_resamples": n_bootstrap,
            "delta_pass_ci95": [round(x, 4) for x in pass_ci],
            "delta_partial_ci95": [round(x, 4) for x in partial_ci],
            "delta_wall_s_ci95": [round(x, 2) for x in wall_ci],
            "delta_uncached_tokens_ci95": [round(x, 1) for x in uncached_ci],
        },
        "by_dataset": dict(by_ds),
        "improved_tasks": improved_tasks,
        "regressed_tasks": regressed_tasks,
        "task_pairs": {
            t: [
                {
                    "base_passed": b["passed"],
                    "cand_passed": c["passed"],
                    "base_partial": b["partial_score"],
                    "cand_partial": c["partial_score"],
                    "base_s": b["timing_s"].get("agent"),
                    "cand_s": c["timing_s"].get("agent"),
                    "base_uncached": b["llm"]["uncached_prompt_tokens"] if b["llm"]["calls"] > 0 else None,
                    "cand_uncached": c["llm"]["uncached_prompt_tokens"] if c["llm"]["calls"] > 0 else None,
                    "base_warns": b["warnings"]["total"],
                    "cand_warns": c["warnings"]["total"],
                }
                for b, c in task_pairs[t]
            ]
            for t in tasks_sorted
        },
        "verdict": verdict,
        "reason": reason,
        "exit_code": exit_code,
    }


def print_report(rep: dict[str, Any]) -> None:
    m = rep["matched"]
    b = rep["base"]
    c = rep["cand"]
    cons = rep["consistency"]
    st = rep["stats"]

    base_lbl = "+".join(rep["base_labels"])[:28]
    cand_lbl = "+".join(rep["cand_labels"])[:28]

    print()
    print(
        f"=== Paired Eval Comparison: {m['tasks']} tasks × k={m['seeds_per_task']} "
        f"= {m['paired_trials']} paired trials ==="
    )
    if m["base_only_tasks"] or m["cand_only_tasks"]:
        print(
            f"  (excluded unmatched: {len(m['base_only_tasks'])} baseline-only, "
            f"{len(m['cand_only_tasks'])} candidate-only)"
        )
    print(f"  Baseline:  {', '.join(rep['base_labels'])}")
    print(f"  Candidate: {', '.join(rep['cand_labels'])}")
    print()

    print(f"{'Metric':<28s} {base_lbl:>18s} {cand_lbl:>18s}   Delta / 95% CI")
    print("─" * 96)

    dp = (c["pass_rate"] - b["pass_rate"]) * 100.0
    p_lo, p_hi = st["delta_pass_ci95"][1] * 100.0, st["delta_pass_ci95"][2] * 100.0
    b_pass_s = f"{b['n_passed']}/{b['n_trials']} ({b['pass_rate']*100:.1f}%)"
    c_pass_s = f"{c['n_passed']}/{c['n_trials']} ({c['pass_rate']*100:.1f}%)"
    print(
        f"{'pass_rate':<28s} {b_pass_s:>18s} {c_pass_s:>18s}   "
        f"{dp:+.1f}pp  CI95 [{p_lo:+.1f}, {p_hi:+.1f}]pp"
    )
    k = cons["k"]
    print(
        f"{f'pass@{k} (capability)':<28s} {_fmt_pct(cons['base_pass_at_k'], 18)} "
        f"{_fmt_pct(cons['cand_pass_at_k'], 18)}   "
        f"{(cons['cand_pass_at_k'] - cons['base_pass_at_k'])*100:+.1f}pp"
    )
    print(
        f"{f'pass^{k} (consistency)':<28s} {_fmt_pct(cons['base_pass_pow_k'], 18)} "
        f"{_fmt_pct(cons['cand_pass_pow_k'], 18)}   "
        f"{(cons['cand_pass_pow_k'] - cons['base_pass_pow_k'])*100:+.1f}pp"
    )
    dpart = (c["mean_partial_score"] - b["mean_partial_score"]) * 100.0
    pt_lo, pt_hi = st["delta_partial_ci95"][1] * 100.0, st["delta_partial_ci95"][2] * 100.0
    print(
        f"{'mean_partial_score':<28s} {_fmt_pct(b['mean_partial_score'], 18)} "
        f"{_fmt_pct(c['mean_partial_score'], 18)}   "
        f"{dpart:+.1f}pp  CI95 [{pt_lo:+.1f}, {pt_hi:+.1f}]pp"
    )
    print(
        f"{'mcnemar (0->1 / 1->0)':<28s} {'n11=' + str(st['n11']) + ' n00=' + str(st['n00']):>18s} "
        f"{'+' + str(st['n01_wins']) + ' / -' + str(st['n10_losses']):>18s}   "
        f"net={st['n01_wins'] - st['n10_losses']:+d}, exact p={st['mcnemar_p']:.4f}"
    )

    print("─" * 96)
    print(
        f"{'avg agent s / trial':<28s} {_fmt_num(b.get('avg_agent_s'), 18, '.1f')} "
        f"{_fmt_num(c.get('avg_agent_s'), 18, '.1f')}   "
        f"{_pct_delta(b.get('avg_agent_s'), c.get('avg_agent_s'))}"
    )
    if b.get("total_prefill_ms") is not None or c.get("total_prefill_ms") is not None:
        bp_s = b["total_prefill_ms"] / 1000.0 if b.get("total_prefill_ms") is not None else None
        cp_s = c["total_prefill_ms"] / 1000.0 if c.get("total_prefill_ms") is not None else None
        bd_s = b["total_decode_ms"] / 1000.0 if b.get("total_decode_ms") is not None else None
        cd_s = c["total_decode_ms"] / 1000.0 if c.get("total_decode_ms") is not None else None
        print(
            f"{'total prefill s':<28s} {_fmt_num(bp_s, 18, '.1f')} {_fmt_num(cp_s, 18, '.1f')}   "
            f"{_pct_delta(bp_s, cp_s)}"
        )
        print(
            f"{'total decode s':<28s} {_fmt_num(bd_s, 18, '.1f')} {_fmt_num(cd_s, 18, '.1f')}   "
            f"{_pct_delta(bd_s, cd_s)}"
        )
    if b.get("total_llm_calls") is not None or c.get("total_llm_calls") is not None:
        print(
            f"{'total LLM calls':<28s} {_fmt_num(b.get('total_llm_calls'), 18)} "
            f"{_fmt_num(c.get('total_llm_calls'), 18)}   "
            f"{_pct_delta(b.get('total_llm_calls'), c.get('total_llm_calls'))}"
        )
        print(
            f"{'uncached prompt tokens':<28s} {_fmt_num(b.get('total_uncached_prompt_tokens'), 18)} "
            f"{_fmt_num(c.get('total_uncached_prompt_tokens'), 18)}   "
            f"{_pct_delta(b.get('total_uncached_prompt_tokens'), c.get('total_uncached_prompt_tokens'))}"
        )
        print(
            f"{'completion tokens':<28s} {_fmt_num(b.get('total_completion_tokens'), 18)} "
            f"{_fmt_num(c.get('total_completion_tokens'), 18)}   "
            f"{_pct_delta(b.get('total_completion_tokens'), c.get('total_completion_tokens'))}"
        )
        kv_d = (
            f"{(c['kv_cache_hit_rate'] - b['kv_cache_hit_rate'])*100:+.1f}pp"
            if b.get("kv_cache_hit_rate") is not None and c.get("kv_cache_hit_rate") is not None
            else "n/a"
        )
        print(
            f"{'KV-cache hit rate':<28s} {_fmt_pct(b.get('kv_cache_hit_rate'), 18)} "
            f"{_fmt_pct(c.get('kv_cache_hit_rate'), 18)}   {kv_d}"
        )
        kv2_d = (
            f"{(c['kv_cache_steady_hit_rate'] - b['kv_cache_steady_hit_rate'])*100:+.1f}pp"
            if b.get("kv_cache_steady_hit_rate") is not None and c.get("kv_cache_steady_hit_rate") is not None
            else "n/a"
        )
        print(
            f"{'KV-cache steady (call 2+)':<28s} {_fmt_pct(b.get('kv_cache_steady_hit_rate'), 18)} "
            f"{_fmt_pct(c.get('kv_cache_steady_hit_rate'), 18)}   {kv2_d}"
        )
        dr_d = (
            f"{c['total_kv_drops'] - b['total_kv_drops']:+d}"
            if b.get("total_kv_drops") is not None and c.get("total_kv_drops") is not None
            else "n/a"
        )
        print(
            f"{'KV-cache drops':<28s} {_fmt_num(b.get('total_kv_drops'), 18)} "
            f"{_fmt_num(c.get('total_kv_drops'), 18)}   {dr_d}"
        )
    print(
        f"{'tool calls':<28s} {_fmt_num(b['total_tool_calls'], 18)} "
        f"{_fmt_num(c['total_tool_calls'], 18)}   "
        f"{_pct_delta(b['total_tool_calls'], c['total_tool_calls'])}"
    )
    b_err_s = f"{b['total_tool_errors']} / {b['total_non_zero_exits']}"
    c_err_s = f"{c['total_tool_errors']} / {c['total_non_zero_exits']}"
    print(
        f"{'tool errors / nz exits':<28s} {b_err_s:>18s} {c_err_s:>18s}   "
        f"{c['total_tool_errors'] - b['total_tool_errors']:+d} / {c['total_non_zero_exits'] - b['total_non_zero_exits']:+d}"
    )
    if b.get("total_command_thrash") is not None and c.get("total_command_thrash") is not None:
        print(
            f"{'command thrash':<28s} {_fmt_num(b['total_command_thrash'], 18)} "
            f"{_fmt_num(c['total_command_thrash'], 18)}   "
            f"{c['total_command_thrash'] - b['total_command_thrash']:+d}"
        )
    print(
        f"{'harness warnings':<28s} {_fmt_num(b['total_warnings'], 18)} "
        f"{_fmt_num(c['total_warnings'], 18)}   "
        f"{c['total_warnings'] - b['total_warnings']:+d}"
    )
    b_to_s = f"{b['n_timed_out']} / {b['n_errored']}"
    c_to_s = f"{c['n_timed_out']} / {c['n_errored']}"
    print(
        f"{'timeouts / errored':<28s} {b_to_s:>18s} {c_to_s:>18s}   "
        f"{c['n_timed_out'] - b['n_timed_out']:+d} / {c['n_errored'] - b['n_errored']:+d}"
    )

    if len(rep["by_dataset"]) > 1:
        print()
        print(f"{'Dataset':<28s} {'Base Pass':>12s} {'Cand Pass':>12s}   {'Base Part':>10s} {'Cand Part':>10s}")
        print("─" * 80)
        for ds in sorted(rep["by_dataset"]):
            d = rep["by_dataset"][ds]
            bp_ds = f"{d['base_pass']}/{d['n']}"
            cp_ds = f"{d['cand_pass']}/{d['n']}"
            print(
                f"{ds:<28s} {bp_ds:>12s} {cp_ds:>12s}   "
                f"{d['base_part']/d['n']*100:9.1f}% {d['cand_part']/d['n']*100:9.1f}%"
            )

    print()
    print(f"{'Task':<30s} {'Pass':>11s} {'Partial':>15s} {'Sec':>15s} {'UncachTok':>17s} {'Wrn':>7s}")
    print("─" * 100)
    for t, rows in rep["task_pairs"].items():
        bp = sum(1 for r in rows if r["base_passed"])
        cp = sum(1 for r in rows if r["cand_passed"])
        n_r = len(rows)
        b_pt = sum(r["base_partial"] for r in rows) / n_r * 100.0
        c_pt = sum(r["cand_partial"] for r in rows) / n_r * 100.0
        b_s = [r["base_s"] for r in rows if r["base_s"] is not None]
        c_s = [r["cand_s"] for r in rows if r["cand_s"] is not None]
        s_str = (
            f"{sum(b_s)/len(b_s):5.1f}->{sum(c_s)/len(c_s):5.1f}s"
            if b_s and c_s
            else "n/a"
        )
        b_u = [r["base_uncached"] for r in rows if r["base_uncached"] is not None]
        c_u = [r["cand_uncached"] for r in rows if r["cand_uncached"] is not None]
        u_str = f"{sum(b_u)//len(b_u):,}->{sum(c_u)//len(c_u):,}" if b_u and c_u else "n/a"
        bw = sum(r["base_warns"] for r in rows)
        cw = sum(r["cand_warns"] for r in rows)
        mark = "↑" if cp > bp else ("↓" if cp < bp else " ")
        print(
            f"{t[:30]:<30s} {mark} {bp}/{n_r}->{cp}/{n_r}   "
            f"{b_pt:5.1f}%->{c_pt:5.1f}%   {s_str:>13s} {u_str:>17s} {bw:2d}->{cw:2d}"
        )

    print()
    if rep["improved_tasks"]:
        print(f"IMPROVEMENTS: {', '.join(rep['improved_tasks'])}")
    if rep["regressed_tasks"]:
        print(f"REGRESSIONS:  {', '.join(rep['regressed_tasks'])}")
    print("─" * 96)
    print(f"VERDICT [{rep['verdict']}]: {rep['reason']}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Paired statistical & economics A/B comparison for itsy Harbor jobs."
    )
    ap.add_argument("positional", nargs="*", type=Path, help="Optional shorthand: <baseline_dir> <candidate_dir>")
    ap.add_argument("--base", dest="base_dirs", action="append", type=Path, default=[], help="Baseline job dir (repeatable for multi-seed)")
    ap.add_argument("--cand", dest="cand_dirs", action="append", type=Path, default=[], help="Candidate job dir (repeatable for multi-seed)")
    ap.add_argument("--threshold", type=float, default=0.02, help="Minimum pass-rate delta for win/regression (default: 0.02)")
    ap.add_argument("--max-warn-increase", type=int, default=4, help="Max allowed warning increase without pass gain (default: 4)")
    ap.add_argument("--max-kv-drop-increase", type=int, default=2, help="Max allowed KV-drop increase without pass gain (default: 2)")
    ap.add_argument("--efficiency-pct", type=float, default=10.0, help="Percent token/wall reduction needed for EFFICIENCY_WIN on flat pass rate (default: 10)")
    ap.add_argument("--bootstrap", type=int, default=10_000, help="Paired bootstrap resamples (default: 10000)")
    ap.add_argument("--json", type=Path, default=None, help="Save JSON comparison report to path")
    args = ap.parse_args()

    base_dirs = list(args.base_dirs)
    cand_dirs = list(args.cand_dirs)
    if args.positional:
        if len(args.positional) != 2 or base_dirs or cand_dirs:
            ap.error("pass either `<baseline> <candidate>` OR `--base ... --cand ...`")
        base_dirs = [args.positional[0]]
        cand_dirs = [args.positional[1]]

    if not base_dirs or not cand_dirs:
        ap.error("must specify baseline and candidate job directories")

    rep = compare_job_sets(
        base_dirs,
        cand_dirs,
        threshold=args.threshold,
        max_warn_increase=args.max_warn_increase,
        max_kv_drop_increase=args.max_kv_drop_increase,
        efficiency_pct=args.efficiency_pct,
        n_bootstrap=args.bootstrap,
    )
    print_report(rep)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved comparison JSON: {args.json}")

    return int(rep["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
