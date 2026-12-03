# AGENTS.md

Guidance for AI coding agents working on this repository.

## Project shape

- Rust workspace, single crate (`crates/itsy`), edition 2024, rust-version 1.85.
- One binary: `itsy` (fullscreen TUI + classic REPL + non-interactive mode + MCP server). First launch with no config opens an interactive Quick Setup popup inside the TUI (`itsy --init` reopens it; `itsy --init --classic` uses terminal prompts).
- One library: `itsy` (reusable runtime and TUI modules consumed by the binary).

## Build, test, run

```bash
cargo build              # debug
cargo build --release    # release (target/release/itsy)
cargo check              # fastest feedback loop
cargo test               # unit + doc tests
cargo clippy --all-targets -- -D warnings
```

When iterating on a single module, prefer `cargo check -p itsy` over full builds.

## Conventions

- No `unsafe` outside guarded startup/env-var helpers (see SAFETY comments).
- Errors: `anyhow::Result` at module boundaries.
- Concurrency: `tokio` for I/O, `parking_lot::Mutex` / `RwLock` for short non-async critical sections. Never hold a `parking_lot` guard across `.await`.
- Logging: stderr only. The agent owns stdout for user-facing output.
- Doc comments (`//!` for modules, `///` for items) explain *why* and cross-link sibling modules with `[`backticks`]`.

## Path conventions

All runtime state lives under `~/.config/itsy/` (overridable via `ITSY_HOME` or `XDG_CONFIG_HOME`). Nothing is written into the project working tree.

Never hardcode `.itsy/` paths anywhere. Route through [`crate::paths`]:

| Want | Use |
| --- | --- |
| config file | `paths::config_file()` |
| user plugins / skills | `paths::plugins_dir()` / `skills_dir()` |
| per-project root | `paths::project_dir(cwd)` |
| project memory DB | `paths::memory_db(cwd)` |
| code-graph DB | `paths::codegraph_db(cwd)` |
| sessions / traces / snaps | `paths::sessions_dir(cwd)` etc. |
| tool scores | `paths::tool_scores(cwd)` |

## Adding a tool

1. Append the JSON schema to `TOOLS` (or `COMPOUND_TOOLS`) in `tools.rs`.
2. Add a `match` arm in `executor.rs::execute_tool`.
3. List the tool in the appropriate category in `runtime::tool_router::get_tools_for_category` so the 2-stage router can pick it up on small-context models.

## Adding a config knob

1. Add the field to the appropriate sub-struct in `config::Config`.
2. Add the same field with `#[serde(default)]` to the corresponding `Option<...>` in `ConfigFile`.
3. Mirror it into `settings::Settings` (`from_full_config` + `apply_set_override`).
4. Expose user-facing knobs in `fullscreen_widgets::config_panel` and `docs/configuration.md`.

If your change is a breaking schema bump:

1. Increment `config::CURRENT_CONFIG_VERSION`.
2. Add a `Migration` fn to `config::MIGRATIONS` keyed by the *old* version.

## Benchmarking

Use the fast sequential Terminal-Bench 2.1 workflow documented in `.agents/skills/terminal-bench-2.1/SKILL.md` and `.agents/skills/benchmark-driven-development/SKILL.md` (fast <= 5 min regression suite + < 20 min release suite, strictly `--n-concurrent 1` on local Ollama `mimo-v2.6:latest` at 32k context).

> **CRITICAL — DO NOT OVERFIT TO THE BENCHMARK.**
> Never add task-specific prompt hints, hardcoded benchmark workarounds, special-cased filenames/commands/libraries, or per-task tuning to game benchmark scores. Every change to prompts, tools, guards, or runtime behavior MUST be a clean, general-purpose improvement that helps real-world software engineering tasks across arbitrary codebases. If a benchmark failure is caused by model limitations rather than a genuine bug in `itsy`, document it honestly instead of hacking around it.

## Repo root

Keep the root lean:

- `README.md`, `AGENTS.md`, `LICENSE`
- `install.sh` — prebuilt Linux installer with SHA-256 verification
- `.gitignore`
- `Cargo.toml`, `Cargo.lock`
- `crates/` — workspace crate (`crates/itsy`)
- `docs/` — user-facing documentation
- `assets/` — TUI preview media
- `.agents/` — benchmark and workflow skills

## Heads-up

- `cargo update` is a deliberate operation. Do not bump `Cargo.lock` in passing.
- No `tokio::process` writes from inside a synchronous mutex guard.
- No `eprintln!` in hot paths; gate diagnostic output behind `ITSY_DEBUG` via `runtime::logger::debug`.
- License is GNU GPL v3.0 or later (`GPL-3.0-or-later`).
