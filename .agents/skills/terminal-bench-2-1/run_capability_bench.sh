#!/usr/bin/env bash
set -euo pipefail

# Tier-2C Multi-Dataset Capability Eval Suite for itsy on Terminal-Bench 2.1.
#
# Unlike the saturated 4-task regression guardrail (run_canary_bench.sh), this
# suite spans all 4 Harbor Terminal-Bench 2.1 datasets (20 tasks total; or a
# 12-task stratified strict subset via `ITSY_SLICE=fast12` / `--fast`) targeting
# the unsaturated ~30-55% baseline pass band so upward capability gains,
# partial pytest progress, pass@k / pass^k consistency, and KV-cache / token
# economics are all statistically measurable.
#
# Strictly sequential (`n_concurrent_trials: 1`) for single-GPU local Ollama.
#
# Usage:
#   ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh <job-prefix>
#   ITSY_SLICE=fast12 ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh feat-x-fast12
#   ITSY_SEEDS="42 101" ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh feat-x-cap20
#   ./.agents/skills/terminal-bench-2-1/run_capability_bench.sh --dry-run test-cfg

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SKILL_DIR="${REPO_ROOT}/.agents/skills/terminal-bench-2-1"
BENCH_SKILL_DIR="${REPO_ROOT}/.agents/skills/benchmark-driven-development"
SUITE_FILE="${ITSY_SUITE_FILE:-${SKILL_DIR}/suites/capability-20.json}"

SLICE="${ITSY_SLICE:-full20}"
DRY_RUN=0
JOB_PREFIX=""

while [ $# -gt 0 ]; do
    case "$1" in
        --fast|--fast12)
            SLICE="fast12"
            shift
            ;;
        --full|--full20)
            SLICE="full20"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '4,20p' "$0"
            exit 0
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [ -n "$JOB_PREFIX" ]; then
                echo "error: unexpected extra argument: $1" >&2
                exit 2
            fi
            JOB_PREFIX="$1"
            shift
            ;;
    esac
done

JOB_PREFIX="${JOB_PREFIX:-tb21-cap-${SLICE}-$(date +%Y%m%d-%H%M%S)}"

MODEL="${ITSY_MODEL:-mimo-v2.6:latest}"
BASE_URL="${ITSY_BASE_URL:-http://127.0.0.1:11434/v1}"
CTX_WIN="${ITSY_CONTEXT_WINDOW:-32768}"
BINARY="${ITSY_BINARY:-${REPO_ROOT}/target/x86_64-unknown-linux-musl/release/itsy}"
ATTEMPTS="${ITSY_ATTEMPTS:-1}"
TRIAL_TIMEOUT="${ITSY_TRIAL_TIMEOUT_SECS:-240}"
TEMPERATURE="${ITSY_TEMPERATURE:-0}"
SEED="${ITSY_SEED:-42}"
SEEDS="${ITSY_SEEDS:-}"
ENV_TYPE="${HARBOR_ENV:-podman}"

if [ ! -f "$SUITE_FILE" ]; then
    echo "error: suite manifest not found at $SUITE_FILE" >&2
    exit 1
fi

if [ "$DRY_RUN" -eq 0 ] && [ ! -x "$BINARY" ]; then
    echo "error: static itsy binary not found at $BINARY" >&2
    echo "Build it first with:" >&2
    echo "  podman run --rm -v \"\$PWD:/src:Z\" -w /src -v \"\$HOME/.cargo/registry:/usr/local/cargo/registry:Z\" docker.io/library/rust:alpine sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS=\"-C target-feature=+crt-static\" cargo build --release --target x86_64-unknown-linux-musl'" >&2
    exit 1
fi

build_harbor_config() {
    local job_name="$1"
    local out_cfg="$2"
    python3 - "$SUITE_FILE" "$SLICE" "$job_name" "${REPO_ROOT}/jobs" "$MODEL" "$ATTEMPTS" "$ENV_TYPE" "$out_cfg" <<'PYEOF'
import json, sys
from pathlib import Path

suite_path, slice_mode, job_name, jobs_dir, model, attempts, env_type, out_cfg = sys.argv[1:]
suite = json.loads(Path(suite_path).read_text())

datasets = []
total_tasks = 0
for ds in suite["datasets"]:
    names = [
        t["name"]
        for t in ds["tasks"]
        if slice_mode == "full20" or (slice_mode == "fast12" and t.get("fast"))
    ]
    if names:
        entry = {
            "name": ds["name"],
            "task_names": names,
        }
        if ds.get("ref"):
            entry["ref"] = ds["ref"]
        datasets.append(entry)
        total_tasks += len(names)

if total_tasks == 0:
    sys.exit(f"error: slice '{slice_mode}' selected 0 tasks (use full20 or fast12)")

cfg = {
    "job_name": job_name,
    "jobs_dir": jobs_dir,
    "n_samples": int(attempts),
    "n_concurrent_trials": 1,
    "environment": {
        "type": env_type,
        "delete": True,
    },
    "agents": [
        {
            "name": "itsy_agent:ItsyAgent",
            "model_name": model,
        }
    ],
    "datasets": datasets,
}
Path(out_cfg).write_text(json.dumps(cfg, indent=2) + "\n")
print(f"{total_tasks} tasks across {len(datasets)} datasets")
PYEOF
}

TMP_CFGS=()
cleanup_tmp_cfgs() {
    if [ "${#TMP_CFGS[@]}" -gt 0 ]; then
        rm -f "${TMP_CFGS[@]}"
    fi
}
trap cleanup_tmp_cfgs EXIT

run_one_seed() {
    local job_name="$1"
    local cur_seed="$2"
    local tmp_cfg
    tmp_cfg="$(mktemp /tmp/harbor-cap-XXXXXX.json)"
    TMP_CFGS+=("$tmp_cfg")

    local summary_line
    summary_line="$(build_harbor_config "$job_name" "$tmp_cfg")"

    echo "=== itsy Terminal-Bench 2.1 CAPABILITY SUITE (${SLICE}: ${summary_line}) ==="
    echo "  Job:      ${job_name}"
    echo "  Model:    ${MODEL} (context: ${CTX_WIN}, temp=${TEMPERATURE}, seed=${cur_seed}, sequential --n-concurrent 1)"
    echo "  Timeout:  ${TRIAL_TIMEOUT}s per trial, attempts=${ATTEMPTS}"
    echo "  Env:      ${ENV_TYPE}"
    echo ""

    if [ "$DRY_RUN" -eq 1 ]; then
        PYTHONPATH="$SKILL_DIR" \
        uv run --with harbor harbor run --config "$tmp_cfg" --print-config
        return 0
    fi

    ITSY_BINARY="$BINARY" \
    ITSY_BASE_URL="$BASE_URL" \
    ITSY_MODEL="$MODEL" \
    ITSY_CONTEXT_WINDOW="$CTX_WIN" \
    ITSY_TRIAL_TIMEOUT_SECS="$TRIAL_TIMEOUT" \
    ITSY_TEMPERATURE="$TEMPERATURE" \
    ITSY_SEED="$cur_seed" \
    PYTHONPATH="$SKILL_DIR" \
    uv run --with harbor harbor run --config "$tmp_cfg"

    echo ""
    python3 "${BENCH_SKILL_DIR}/telemetry.py" --write "${REPO_ROOT}/jobs/${job_name}"
}

if [ -n "$SEEDS" ]; then
    for s in $SEEDS; do
        run_one_seed "${JOB_PREFIX}-s${s}" "$s"
    done
else
    run_one_seed "$JOB_PREFIX" "$SEED"
fi
