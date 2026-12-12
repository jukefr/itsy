# baselines/

Compact git-friendly Harbor and Tier-1 snapshots for `itsy` regression guardrails and multi-dataset Capability Eval comparisons.

Every Harbor snapshot is created with `archive_baseline.py`, which stores `result.json`, `config.json`, per-trial `result.json`, `verifier/reward.txt`, `verifier/test-stdout.txt`, `agent/itsy.txt`, and `agent/telemetry.json` (~1–2 KiB/trial extracted from `agent/itsy.log` so full KV-cache, token, timing, and thrashing metrics survive without committing multi-MB raw chat logs).

## Current `v0.2.16`/`v0.2.17` baselines (exact `v0.2.13` `83f7446` runtime + opt-in anonymised telemetry)

```text
baselines/
  tier1-micro-v0.2.16-t0s42.json      # Tier-1 host micro-bench (10/10, 40/40, KV & prefill/decode telemetry)
  tier1-micro-v0.2.16-t0s42-101.json  # Tier-1 multi-seed (20/20, 80/80)
  tb21-canary-v0.2.16-t0s42/          # Tier-2R 4-task regression floor (4/4, temp=0, seed=42)
  tb21-canary-v0.2.16-t01s42/         # Tier-2R 4-task production-temp headroom (3/4, temp=0.1, seed=42)
  tb21-cap20-v0.2.16-t0s42/           # Tier-2C 20-task multi-dataset Capability baseline (temp=0, seed=42, 8/20)
  tb21-cap20-v0.2.17-t0s101/          # Tier-2C 20-task multi-dataset Capability baseline (temp=0, seed=101, 3/20; combined k=2 = 11/40)
  tb21-release-v0.2.13/               # Tier-3 5-tier x 2-attempt Release baseline (8/10, 16m 00s)
```

Historical baselines (`v0.2.0`, `v0.2.7`, `v0.2.9`, `post-v0.2.11`, superseded `v0.2.14` & `v0.2.15`) are preserved alongside them for longitudinal reference.

## Snapshot a run

```bash
python3 .agents/skills/benchmark-driven-development/archive_baseline.py jobs/<job-name>
```

## Compare baseline vs candidate

```bash
# Single-seed or strict-subset (e.g. fast12 vs full20) comparison
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
  jobs/<candidate-job>

# Multi-seed comparison (pass@k, pass^k, exact McNemar p, task-clustered 95% CI)
python3 .agents/skills/benchmark-driven-development/eval_compare.py \
  --base .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.16-t0s42 \
  --base .agents/skills/benchmark-driven-development/baselines/tb21-cap20-v0.2.17-t0s101 \
  --cand jobs/<cand>-s42 \
  --cand jobs/<cand>-s101
```
