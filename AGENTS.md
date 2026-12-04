# AGENTS.md

## Commands
- Fast check: `cargo check -p itsy`
- Targeted test: `cargo test -p itsy <test_name>`
- Full test suite: `cargo test --workspace`
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`
- Host release build: `cargo build --release`

## Guardrails
- Never overfit to benchmarks (no task-specific prompts, hardcoded paths/commands, or per-task tuning); every change must be general-purpose.
- Use `tokio` for I/O and `parking_lot` locks only for short synchronous sections; never hold a `parking_lot` guard across `.await` (clone or `mem::take` first).
- No `unsafe` outside guarded process/fd helpers (`SAFETY:` comment + `FD_CLOEXEC`) or tests holding `crate::paths::env_lock()`.
- Never auto-execute user/agent code on file writes (`governor::verify_code` is syntax-check only).
- `itsy` owns `stdout` (TUI + `--mcp` JSON-RPC); log diagnostics via `runtime::logger::debug` (`ITSY_DEBUG`), never raw `eprintln!` in hot paths.
- Never write `.itsy/` into project trees; route all state paths through `crates/itsy/src/paths.rs`.
- Do not run `cargo update` in passing; keep `Cargo.lock` deliberate.
