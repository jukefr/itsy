# AGENTS.md

Rules and reference for AI coding agents working on `itsy`.

## What this repo is

- Single-crate Rust workspace (`crates/itsy`, edition 2024, MSRV 1.85), licensed `GPL-3.0-or-later`.
- One binary (`itsy`): fullscreen Ratatui TUI (default), `--classic` REPL, `-p` non-interactive mode, `--mcp` JSON-RPC server, and `--update` self-updater.
- First launch without a config opens a Quick Setup popup inside the TUI with automatic local server detection (`Ollama`, `LM Studio`, `llama.cpp`, `vLLM`, `Jan`). `itsy --init` reopens it; `itsy --init --classic` runs terminal prompts.

## Commands

```bash
cargo check -p itsy                          # fastest edit loop
cargo test --workspace                       # unit + doc tests
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release                        # host release binary
```

Static Linux release binary (portable across distros and benchmark containers):

```bash
podman run --rm \
  -v "$PWD:/src:Z" -w /src \
  -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
  docker.io/library/rust:alpine \
  sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'
```

## Non-negotiable rules

### 1. Do NOT overfit to benchmarks

Never add task-specific prompt hints, hardcoded benchmark workarounds, special-cased filenames, libraries, commands, or per-task config tuning to game benchmark scores. Every change to prompts, tools, guards, or runtime behavior must be a clean, general-purpose improvement that helps real-world software engineering across arbitrary repositories. If a benchmark failure is a model limitation rather than an `itsy` bug, document it honestly instead of hacking around it.

### 2. Concurrency and safety

- Use `tokio` for I/O and `parking_lot::Mutex` / `RwLock` for short synchronous critical sections.
- **Never** hold a `parking_lot` guard across `.await` — clone or `mem::take` before awaiting.
- No `unsafe` outside guarded process-startup/fd helpers (must include a `SAFETY:` comment and set `FD_CLOEXEC` on any duplicated/piped fds so child processes never inherit parent streams).
- Never auto-execute user/agent-written code during file writes (`governor::verify_code` runs syntax checks only).
- Do not run `cargo update` in passing; keep `Cargo.lock` deliberate.

### 3. Output and paths

- `itsy` owns `stdout` for user output (and clean JSON-RPC in `--mcp` mode). Put diagnostics behind `ITSY_DEBUG` via `runtime::logger::debug`, never raw `eprintln!` in hot paths.
- Never write `.itsy/` files into a user's project tree. Route every state path through `crate::paths`:
  - `paths::config_file()` -> `~/.config/itsy/config.toml`
  - `paths::plugins_dir()`, `paths::skills_dir()`
  - `paths::project_dir(cwd)`, `paths::memory_db(cwd)`, `paths::codegraph_db(cwd)`
  - `paths::sessions_dir(cwd)`, `paths::traces_dir(cwd)`, `paths::snapshots_dir(cwd)`

## Where to make changes

- **New tool**: add schema in `tools.rs`, dispatch arm in `executor.rs::execute_tool`, and category entry in `runtime::tool_router::get_tools_for_category`.
- **New config option**: add field to `config::Config` and `Option<...>` (`#[serde(default)]`) in `config::ConfigFile`, mirror in `settings::Settings` (`from_full_config` + `apply_set_override`), expose in `fullscreen_widgets::config_panel` if user-facing, and document in `docs/configuration.md`. Bump `config::CURRENT_CONFIG_VERSION` + add a `MIGRATIONS` entry only for breaking schema changes.
- **Provider / local server support**: update `providers_detect.rs` (presets, local discovery, active context-window probing).
- **Fullscreen TUI**: core loop & layout in `fullscreen.rs`; widgets in `fullscreen_widgets/` (`theme.rs`, `markdown.rs`, `config_panel.rs`, `slash_overlay.rs`, `status_line.rs`, `output_block.rs`, `todo.rs`).

## Benchmarking

Always run sequentially (`--n-concurrent 1`) on local Ollama (`mimo-v2.6:latest`, 32k context) using the skills in `.agents/skills/terminal-bench-2.1/` and `.agents/skills/benchmark-driven-development/`:

- **Fast regression suite** (`<= 5 min`): `./.agents/skills/terminal-bench-2.1/run_fast_bench.sh`
- **Release suite** (`< 20 min`): `./.agents/skills/terminal-bench-2.1/run_release_bench.sh`

## Repo layout

Keep the root lean:

- `README.md`, `AGENTS.md`, `LICENSE` (GPL-3.0)
- `install.sh` — Linux release installer with SHA-256 verification
- `Cargo.toml`, `Cargo.lock`
- `crates/itsy/` — library, binary, and preview generator example
- `docs/` — user documentation (`providers.md`, `configuration.md`, `keybindings.md`, `benchmarks.md`, `architecture.md`)
- `assets/` — TUI preview media
- `.agents/skills/` — Terminal-Bench 2.1 and benchmark-driven-development skills
