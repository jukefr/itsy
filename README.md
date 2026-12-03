# itsy

A terminal coding agent in Rust for small local LLMs (8B to 35B parameters) over OpenAI-compatible endpoints.

[![Rust](https://img.shields.io/badge/Rust-1.85%2B-CE412B?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![SQLite](https://img.shields.io/badge/SQLite-FTS5-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/fts5.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](https://github.com/jukefr/itsy/blob/main/LICENSE)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=ko-fi&logoColor=white)](https://ko-fi.com/cmoswipe)

![itsy terminal session showing a COBOL-to-Python port on Qwen3.6-35B IQ2_XXS](docs/itsy-tui.png)

<sub>Rendered from real run logs of a `cobol-modernization` solve on Qwen3.6-35B IQ2_XXS. The ANSI source lives at [`docs/itsy-tui.ansi`](docs/itsy-tui.ansi) and regenerates via [`docs/regen-screenshot.sh`](docs/regen-screenshot.sh).</sub>

itsy started as a Rust port of [smallcode](https://github.com/Doorman11991/smallcode) (now archived) and grew from there. It trades extra tokens and wall time for reliability when running quantized local models at IQ2 to Q4, such as Qwen3.5/3.6 and Gemma 4, against LM Studio, Ollama, vLLM, or llama-server.

## How it works

Small quantized models lose track of edits, emit malformed tool calls, and repeat failing commands. itsy wraps the agent loop in deterministic guardrails so multi-step work finishes:

- Forgiving tool-call parsing that accepts JSON, XML-style tags, and fenced code blocks, paired with a two-stage tool router for tight context windows.
- Search-and-replace patching (`read_and_patch`) with an LLM semantic-merge fallback when `old_str` drifts, plus a write guard that blocks overwriting files the model has not read.
- On-disk task contracts (`propose_contract`, `mark_assertion`, `close_contract`) that require testable assertions and command evidence before closing a task.
- Per-turn snapshots with automatic rollback on hard failures, tool-call deduplication, a persistent shell session, and optional second-opinion review (`--second-opinion-model`).
- Bundled SQLite + FTS5 project memory and a tree-sitter code graph (Rust, TypeScript, JavaScript, Python, Go, Java) stored outside your repo under `~/.config/itsy/`.

## Requirements

- Rust 1.85+ (edition 2024). The build bundles SQLite via `rusqlite`.
- A running OpenAI-compatible HTTP endpoint (LM Studio, Ollama, vLLM, llama-server, or a cloud API).
- Optional: `musl-tools` and the `x86_64-unknown-linux-musl` rustup target for static Linux binaries.

## Installation

```bash
git clone https://github.com/jukefr/itsy
cd itsy
cargo build --release
```

The workspace builds `target/release/itsy` and `target/release/itsy-bench` (a live TUI dashboard for terminal-bench-2 runs). Copy `target/release/itsy` onto your `$PATH` or invoke it from the build directory.

For containers or older Linux distributions with an older glibc, build statically against musl:

```bash
rustup target add x86_64-unknown-linux-musl
sudo apt-get install -y musl-tools
cargo build --release --target x86_64-unknown-linux-musl
```

## Quick start

```bash
itsy
```

When `~/.config/itsy/config.toml` does not exist, itsy runs an interactive setup wizard asking for your provider, endpoint, model name, and safeguards for your quantization tier. It probes `/models` on the endpoint to detect the context window. Re-run the wizard any time with `itsy --init`.

Launch modes:

- `itsy` opens the fullscreen ratatui REPL.
- `itsy --classic` starts the line-based REPL for SSH sessions or `docker exec` where alternate-screen rendering misbehaves.
- `itsy -p "fix it"` runs a single prompt, prints the response, and exits (pass `-n` to read the prompt from stdin).
- `itsy --resume` resumes the most recent session for the current working directory.
- `itsy --mcp` starts itsy as an MCP server over stdio.
- `itsy --eval <suite>` runs an evaluation suite (`classify_accuracy`, `tool_selection`, or `response_quality`).

Inside the REPL, run `/help` for the full command list. Available commands include `/model`, `/endpoint`, `/stats`, `/tokens`, `/budget`, `/memory`, `/compact`, `/profile`, `/diff`, `/git`, `/files`, `/undo`, `/checkpoint`, `/rollback`, `/sessions`, `/session`, `/skill`, `/plugin`, `/lsp`, `/web`, `/auto-approve`, `/trace`, `/eval`, `/share`, `/clear`, and `/quit`.

## Configuration

Runtime state and config live under `~/.config/itsy/` (overridable with `ITSY_HOME` or `XDG_CONFIG_HOME`). itsy writes nothing into the project working tree.

The wizard generates `~/.config/itsy/config.toml`:

```toml
version = "2"

[model]
provider = "openai"
name = "Qwen3-Coder-30B-A3B-Instruct"
baseUrl = "http://localhost:1234/v1"
timeout = 300

[context]
detected_window = 32768
max_budget_pct = 70
working_memory_tokens = 500
summary_threshold = 200

[tools]
bash_timeout = 30
tool_routing = "direct"   # "direct", "two_stage", or "auto"
shell_persist = true

[limits]
max_tool_calls_per_turn = 250
max_output_tokens = 0     # 0 = auto (thinking_budget + 4096 headroom)
request_timeout_ms = 120000

[security]
allow_outside_paths = true   # allows /data and /tmp while blocking sensitive paths

[features]
contract = true
snapshot = true
write_guard = true
clarifier = true
semantic_merge = true
error_diagnosis = true
context_retrieval = true

[tui]
show_token_usage = true
auto_approve = false
classic = false
theme = "dark"
```

Keep the `version` field at the top of the file so older schemas migrate forward on load.

Every common setting has a matching CLI flag (see `itsy --help`), including `--model`, `--endpoint`, `--auto-approve`, `--thinking-budget`, `--second-opinion-model`, and `--second-opinion-endpoint`. For deeper knobs such as dedup thresholds or disabling the code graph, pass repeatable `--set key=value` overrides (for example `--set dedup.similarity=0.85` or `--set code_graph.disable=true`).

By default, itsy reads configuration from `config.toml` and CLI flags. It reads `ITSY_HOME` and `XDG_CONFIG_HOME` to locate its state directory, plus standard cloud API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`) when talking to cloud endpoints.

## Benchmarks

Scored on 11 tasks from [terminal-bench-2](https://github.com/harbor-framework/terminal-bench-2) using Qwen3.6-35B IQ2_XXS (`n-concurrent=1`), compared against [smallcode](https://github.com/Doorman11991/smallcode) on the same model and endpoint. The itsy run used 3 attempts per task with Gemma 4 26B enabled as a second-opinion model. Raw results live at [`.agents/skills/benchmark-driven-development/baselines/scoreboard-3x-20260525-streaming/`](.agents/skills/benchmark-driven-development/baselines/scoreboard-3x-20260525-streaming/).

| Task | smallcode (5x) | itsy (3x) |
| --- | --- | --- |
| fix-git | 80% | **100%** |
| multi-source-data-merger | 100% | **100%** |
| git-leak-recovery | 100% | **100%** |
| pypi-server | 100% | **100%** |
| kv-store-grpc | 40% | **100%** |
| prove-plus-comm | 60% | **100%** |
| cobol-modernization | 80% | 67% |
| regex-log | 0% | **67%** |
| overfull-hbox | 0% | **33%** |
| break-filter-js-from-html | 0% | 0% |
| filter-js-from-html | 0% | 0% |
| **Overall** | **50.9%** | **69.7%** |

Both agents score 0% on `break-filter-js-from-html` and `filter-js-from-html` at IQ2 quantization. Failure analysis lives in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md).

## Development

```bash
cargo check
cargo test
cargo clippy --all-targets
```

Project layout:

- `crates/itsy/` contains the `itsy` binary and library crate.
- `crates/bench-tui/` contains the `itsy-bench` terminal-bench-2 live dashboard.
- `docs/` holds benchmark reports, contract design notes, and the screenshot generator.

## Support and license

If you find itsy useful, you can support maintenance on [Ko-fi](https://ko-fi.com/cmoswipe).

Licensed under the MIT License (`MIT`). See [LICENSE](./LICENSE). Originally forked and ported from [Doorman11991/smallcode](https://github.com/Doorman11991/smallcode).
