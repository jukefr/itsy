#!/usr/bin/env bash
set -euo pipefail

# Tier-2 paired deterministic Harbor canary suite for itsy on Terminal-Bench 2.1 (~5-7 min/seed).
# Runs all 4 solvable Release Suite tasks (Easy -> Hard; omits cobol-modernization,
# which is a confirmed 0% 9B capability ceiling that adds 7 min of dead time):
#   Easy:        fix-git
#   Easy-Medium: git-leak-recovery
#   Medium:      pypi-server
#   Hard:        kv-store-grpc
#
# Defaults to deterministic sampling (ITSY_TEMPERATURE=0, ITSY_SEED=42, 210s cap)
# so baseline vs candidate A/B diffs reflect real harness changes rather than
# random 9B sampling variance. Set ITSY_SEEDS="42 101" to run multiple paired seeds.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SKILL_DIR="${REPO_ROOT}/.agents/skills/terminal-bench-2-1"
BENCH_SKILL_DIR="${REPO_ROOT}/.agents/skills/benchmark-driven-development"

MODEL="${ITSY_MODEL:-mimo-v2.6:latest}"
BASE_URL="${ITSY_BASE_URL:-http://127.0.0.1:11434/v1}"
CTX_WIN="${ITSY_CONTEXT_WINDOW:-32768}"
BINARY="${ITSY_BINARY:-${REPO_ROOT}/target/x86_64-unknown-linux-musl/release/itsy}"
ATTEMPTS="${ITSY_ATTEMPTS:-1}"
TRIAL_TIMEOUT="${ITSY_TRIAL_TIMEOUT_SECS:-210}"
TEMPERATURE="${ITSY_TEMPERATURE:-0}"
SEED="${ITSY_SEED:-42}"
SEEDS="${ITSY_SEEDS:-}"
ENV_TYPE="${HARBOR_ENV:-podman}"
JOB_PREFIX="${1:-tb21-canary-$(date +%Y%m%d-%H%M%S)}"

TASKS=(
    terminal-bench/fix-git
    terminal-bench/git-leak-recovery
    terminal-bench/pypi-server
    terminal-bench/kv-store-grpc
)

if [ ! -x "$BINARY" ]; then
    echo "error: static itsy binary not found at $BINARY" >&2
    echo "Build it first with:" >&2
    echo "  podman run --rm -v \"\$PWD:/src:Z\" -w /src -v \"\$HOME/.cargo/registry:/usr/local/cargo/registry:Z\" docker.io/library/rust:alpine sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS=\"-C target-feature=+crt-static\" cargo build --release --target x86_64-unknown-linux-musl'" >&2
    exit 1
fi

TASK_FLAGS=()
for t in "${TASKS[@]}"; do
    TASK_FLAGS+=(--include-task-name "$t")
done

run_one_seed() {
    local job_name="$1"
    local cur_seed="$2"
    echo "=== itsy Terminal-Bench 2.1 TIER-2 CANARY (4 solvable tasks, temp=${TEMPERATURE}, seed=${cur_seed}) ==="
    echo "  Job:      ${job_name}"
    echo "  Model:    ${MODEL} (context: ${CTX_WIN}, sequential --n-concurrent 1)"
    echo "  Tasks:    ${TASKS[*]} (${ATTEMPTS} attempts each = $((${#TASKS[@]} * ATTEMPTS)) trials)"
    echo "  Timeout:  ${TRIAL_TIMEOUT}s per trial"
    echo "  Env:      ${ENV_TYPE}"
    echo ""

    ITSY_BINARY="$BINARY" \
    ITSY_BASE_URL="$BASE_URL" \
    ITSY_MODEL="$MODEL" \
    ITSY_CONTEXT_WINDOW="$CTX_WIN" \
    ITSY_TRIAL_TIMEOUT_SECS="$TRIAL_TIMEOUT" \
    ITSY_TEMPERATURE="$TEMPERATURE" \
    ITSY_SEED="$cur_seed" \
    PYTHONPATH="$SKILL_DIR" \
    uv run --with harbor harbor run \
        --dataset NovitaAI/tb21-code-debug \
        --env "$ENV_TYPE" \
        --agent itsy_agent:ItsyAgent \
        --model "$MODEL" \
        "${TASK_FLAGS[@]}" \
        --n-attempts "$ATTEMPTS" \
        --n-concurrent 1 \
        --job-name "$job_name" \
        --jobs-dir "${REPO_ROOT}/jobs"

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
