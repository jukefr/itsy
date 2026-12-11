#!/usr/bin/env bash
set -euo pipefail

# Fast regression suite for itsy on Terminal-Bench 2.1 (target: <= 5 minutes).
# Runs 3 fast tasks (Easy -> Medium) x 1 attempt = 3 sequential trials on
# local Ollama (mimo-v2.6:latest, 32k context, --n-concurrent 1).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SKILL_DIR="${REPO_ROOT}/.agents/skills/terminal-bench-2-1"

MODEL="${ITSY_MODEL:-mimo-v2.6:latest}"
BASE_URL="${ITSY_BASE_URL:-http://127.0.0.1:11434/v1}"
CTX_WIN="${ITSY_CONTEXT_WINDOW:-32768}"
BINARY="${ITSY_BINARY:-${REPO_ROOT}/target/x86_64-unknown-linux-musl/release/itsy}"
ATTEMPTS="${ITSY_ATTEMPTS:-1}"
TRIAL_TIMEOUT="${ITSY_TRIAL_TIMEOUT_SECS:-120}"
ENV_TYPE="${HARBOR_ENV:-podman}"
JOB_NAME="${1:-tb21-fast-$(date +%Y%m%d-%H%M%S)}"

# 3 fast, reliable regression tasks from NovitaAI/tb21-code-debug:
#   Easy:        fix-git
#   Easy-Medium: git-leak-recovery
#   Medium:      pypi-server
TASKS=(
    terminal-bench/fix-git
    terminal-bench/git-leak-recovery
    terminal-bench/pypi-server
)

if [ ! -x "$BINARY" ]; then
    echo "error: static itsy binary not found at $BINARY" >&2
    echo "Build it first with:" >&2
    echo "  podman run --rm -v \"\$PWD:/src:Z\" -w /src -v \"\$HOME/.cargo/registry:/usr/local/cargo/registry:Z\" docker.io/library/rust:alpine sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS=\"-C target-feature=+crt-static\" cargo build --release --target x86_64-unknown-linux-musl'" >&2
    exit 1
fi

echo "=== itsy Terminal-Bench 2.1 FAST regression suite (<= 5 min target) ==="
echo "  Job:      ${JOB_NAME}"
echo "  Model:    ${MODEL} (context: ${CTX_WIN}, sequential --n-concurrent 1)"
echo "  Tasks:    ${TASKS[*]} (${ATTEMPTS} attempts each = $((${#TASKS[@]} * ATTEMPTS)) trials)"
echo "  Timeout:  ${TRIAL_TIMEOUT}s per trial"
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
ITSY_TEMPERATURE="${ITSY_TEMPERATURE:-}" \
ITSY_SEED="${ITSY_SEED:-}" \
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
