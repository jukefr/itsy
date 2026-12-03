# baselines/

Compact Harbor result snapshots for Terminal-Bench 2.1 regression comparisons.

Store only `result.json`, each trial's `result.json`, and each trial's `verifier/reward.txt` (never multi-MB agent chat logs):

```text
baselines/
  tb21-fast-v0.2.0/         # <= 5 min fast regression baseline (3 tasks x 1 attempt)
  tb21-release-v0.2.0/      # release baseline (5 difficulty-tiered tasks x 2 attempts)
```

## Snapshot a run

```bash
JOB=tb21-fast-my-branch
mkdir -p ".agents/skills/benchmark-driven-development/baselines/$JOB"
cp "jobs/$JOB/result.json" ".agents/skills/benchmark-driven-development/baselines/$JOB/"
for d in "jobs/$JOB"/*/; do
  name=$(basename "$d")
  mkdir -p ".agents/skills/benchmark-driven-development/baselines/$JOB/$name/verifier"
  cp "$d/result.json" ".agents/skills/benchmark-driven-development/baselines/$JOB/$name/"
  [ -f "$d/verifier/reward.txt" ] && cp "$d/verifier/reward.txt" ".agents/skills/benchmark-driven-development/baselines/$JOB/$name/verifier/"
done
```

## Compare two runs

```bash
python3 .agents/skills/benchmark-driven-development/diff.py \
  .agents/skills/benchmark-driven-development/baselines/tb21-fast-v0.2.0 \
  jobs/<new-job-name>
```
