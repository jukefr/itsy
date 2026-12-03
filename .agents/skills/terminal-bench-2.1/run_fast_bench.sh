#!/usr/bin/env bash
set -euo pipefail

# Fast sequential Terminal-Bench 2.1 runner for itsy on local Ollama (32k ctx).
# Runs 5 curated difficulty-tiered tasks x 2 attempts = 10 sequential trials
# designed to finish under 15 minutes on a single GPU without VRAM contention.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SKILL_DIR="${REPO_ROOT}/.agents/skills/terminal-bench-2.1"

MODEL="${ITSY_MODEL:-mimo-v2.6:latest}"
BASE_URL="${ITSY_BASE_URL:-http://127.0.0.1:11434/v1}"
CTX_WIN="${ITSY_CONTEXT_WINDOW:-32768}"
BINARY="${ITSY_BINARY:-${REPO_ROOT}/target/x86_64-unknown-linux-musl/release/itsy}"
ATTEMPTS="${ITSY_ATTEMPTS:-2}"
TRIAL_TIMEOUT="${ITSY_TRIAL_TIMEOUT_SECS:-150}"
ENV_TYPE="${HARBOR_ENV:-podman}"
JOB_NAME="${1:-tb21-fast-$(date +%Y%m%d-%H%M%S)}"

# Curated 5-task difficulty ladder from NovitaAI/tb21-code-debug
# (every task also overlaps with smallcode's published scoreboard):
#   Easy:        fix-git
#   Easy-Medium: git-leak-recovery
#   Medium:      pypi-server
#   Medium-Hard: cobol-modernization
#   Hard:        kv-store-grpc
TASKS=(
    terminal-bench/fix-git
    terminal-bench/git-leak-recovery
    terminal-bench/pypi-server
    terminal-bench/cobol-modernization
    terminal-bench/kv-store-grpc
)

if [ ! -x "$BINARY" ]; then
    echo "error: static itsy binary not found at $BINARY" >&2
    echo "Build it first with:" >&2
    echo "  podman run --rm -v \"\$PWD:/src:Z\" -w /src -v \"\$HOME/.cargo/registry:/usr/local/cargo/registry:Z\" docker.io/library/rust:alpine sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS=\"-C target-feature=+crt-static\" cargo build --release --target x86_64-unknown-linux-musl'" >&2
    exit 1
fi

echo "=== itsy Terminal-Bench 2.1 fast sequential suite ==="
echo "  Job:      ${JOB_NAME}"
echo "  Model:    ${MODEL} (context: ${CTX_WIN}, sequential --n-concurrent 1)"
echo "  Endpoint: ${BASE_URL}"
echo "  Tasks:    ${TASKS[*]} (${ATTEMPTS} attempts each = $((${#TASKS[@]} * ATTEMPTS)) trials)"
echo "  Binary:   ${BINARY}"
echo "  Env:      ${ENV_TYPE}"
echo ""

TASK_FLAGS=()
for t in "${TASKS[@]}"; do
    TASK_FLAGS+=(--include-task-name "$t")
done

ITSY_BINARY="$BINARY" \
ITSY_BASE_URL="$BASE_URL" \
ITSY_MODEL="$MODEL" \
ITSY_CONTEXT_WINDOW="$CTX_WIN" \
ITSY_TRIAL_TIMEOUT_SECS="$TRIAL_TIMEOUT" \
PYTHONPATH="$SKILL_DIR" \
uv run --with harbor harbor run \
    --dataset NovitaAI/tb21-code-debug \
    --env "$ENV_TYPE" \
    --agent itsy_agent:ItsyAgent \
    --model "$MODEL" \
    "${TASK_FLAGS[@]}" \
    --n-attempts "$ATTEMPTS" \
    --n-concurrent 1 \
    --job-name "$JOB_NAME" \
    --jobs-dir "${REPO_ROOT}/jobs"
