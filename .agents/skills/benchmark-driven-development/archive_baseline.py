#!/usr/bin/env python3
"""Archive a Harbor job dir into a compact git-friendly baseline snapshot.

Copies only lightweight files (`result.json`, `config.json`, per-trial
`result.json`, `verifier/reward.txt`, `verifier/test-stdout.txt`,
`agent/itsy.txt`) and writes `agent/telemetry.json` extracted from
`agent/itsy.log` so full KV-cache, token, timing, and thrashing metrics are
preserved without checking in multi-megabyte raw `itsy.log` files.

Usage:
    python3 archive_baseline.py jobs/<job-name> [baselines/<dest-name>]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

_SECRET_PATTERNS = [
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED:hf_token]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:aws_key]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED:gh_token]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED:api_key]"),
]


def redact_archived_text(text: str) -> str:
    """Scrub synthetic benchmark secret fixtures (e.g. HF/AWS/GitHub tokens)
    from archived log files so git snapshots never trigger push protection."""
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from telemetry import aggregate_trials, discover_trials, extract_trial_telemetry  # noqa: E402


def archive_job(src_job: Path, dst_dir: Path, overwrite: bool = False) -> dict:
    if not src_job.is_dir():
        raise FileNotFoundError(f"source job dir does not exist: {src_job}")
    trials = discover_trials(src_job)
    if not trials:
        raise ValueError(f"no trial directories found in {src_job}")

    if dst_dir.exists():
        if not overwrite:
            raise FileExistsError(f"destination already exists (pass --overwrite): {dst_dir}")
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for top_file in ("result.json", "config.json"):
        src_f = src_job / top_file
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / top_file)

    records = []
    for tdir in trials:
        t_dst = dst_dir / tdir.name
        t_dst.mkdir(parents=True, exist_ok=True)

        for rel in (
            "result.json",
            "config.json",
            "verifier/reward.txt",
            "verifier/test-stdout.txt",
            "agent/itsy.txt",
        ):
            sf = tdir / rel
            if sf.is_file():
                df = t_dst / rel
                df.parent.mkdir(parents=True, exist_ok=True)
                if rel in ("agent/itsy.txt", "verifier/test-stdout.txt"):
                    raw = sf.read_text(encoding="utf-8", errors="replace")
                    df.write_text(redact_archived_text(raw), encoding="utf-8")
                else:
                    shutil.copy2(sf, df)

        rec = extract_trial_telemetry(tdir, prefer_cached=False)
        records.append(rec)
        agent_dst = t_dst / "agent"
        agent_dst.mkdir(parents=True, exist_ok=True)
        (agent_dst / "telemetry.json").write_text(
            json.dumps(rec, indent=2) + "\n",
            encoding="utf-8",
        )

    agg = aggregate_trials(records)
    (dst_dir / "telemetry_summary.json").write_text(
        json.dumps({"label": dst_dir.name, "summary": agg}, indent=2) + "\n",
        encoding="utf-8",
    )
    total_bytes = sum(p.stat().st_size for p in dst_dir.rglob("*") if p.is_file())
    return {"trials": len(records), "bytes": total_bytes, "summary": agg}


def main() -> int:
    ap = argparse.ArgumentParser(description="Archive a Harbor job into a slim telemetry-preserving baseline.")
    ap.add_argument("source", type=Path, help="Source Harbor job dir (e.g. jobs/tb21-cap20-v0.2.16-t0s42)")
    ap.add_argument(
        "dest",
        nargs="?",
        type=Path,
        default=None,
        help="Destination dir (default: .agents/skills/benchmark-driven-development/baselines/<source.name>)",
    )
    ap.add_argument("--overwrite", action="store_true", help="Replace destination if it exists")
    args = ap.parse_args()

    dest = args.dest or (_THIS_DIR / "baselines" / args.source.name)
    info = archive_job(args.source, dest, overwrite=args.overwrite)
    s = info["summary"]
    print(
        f"Archived {info['trials']} trials -> {dest} ({info['bytes'] / 1024:.1f} KiB) | "
        f"pass={s['n_passed']}/{s['n_trials']} ({s['pass_rate']*100:.1f}%) "
        f"partial={s['mean_partial_score']*100:.1f}% "
        f"kv={s['kv_cache_hit_rate']*100:.1f}%" if s.get("kv_cache_hit_rate") is not None else
        f"Archived {info['trials']} trials -> {dest} ({info['bytes'] / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
