# Architecture

`itsy` is a single-crate Rust workspace (`crates/itsy`, Rust edition 2024) shipping one library and one self-contained `itsy` binary.

## Module layout

```text
crates/itsy/src/
  bin/itsy.rs          CLI parsing, interactive fullscreen/classic loops, non-interactive & MCP modes
  config.rs            Schema-versioned TOML loader, migrations, auth header resolution
  settings.rs          Global merged runtime settings (config.toml + CLI flags + --set)
  providers_detect.rs  Local/cloud presets, concurrent local server discovery, 32k context probing
  updater.rs           GitHub Releases SemVer checker, pure-Rust SHA-256 verification, atomic swap
  model_client.rs      OpenAI-compatible HTTP + SSE streaming, 429/5xx retry, reasoning & XML tool recovery
  model/               Model capability profiles, system prompt assembly (KV-cache split), adaptive temp, thinking budget
  tools.rs             JSON tool schemas and category filtering
  executor.rs          Tool execution, file snapshots, read-before-edit tracking, output capping
  tools_impl/          Persistent shell, dedup, file tree, read tracker, test runner, web browse, MCP client
  runtime/             Agent turn guards, loop/stall detection, two-stage tool router, helper LLM prompts, MCP server
  governor/            Task classification, verification history, early-stop patch/bash spiral guards
  verification.rs      Zero-LLM native project verification discovery (cargo, pytest, go, npm, make)
  code_graph/          Tree-sitter SQLite symbol indexer (Rust, TS/JS, Python, Go, Java)
  memory.rs            SQLite FTS5 persistent per-project memory
  session/             Compaction, snapshots, git context, @file references, image attachments, persistence
  fullscreen.rs        Ratatui fullscreen TUI runtime, event loop, and frame renderer
  fullscreen_widgets/  Theme presets, Markdown renderer, Config Panel, slash palette, status line, todo widget
  plugins/             Markdown skills and opt-in external plugins
```

## Agent loop design

`itsy` is built for fast local models (8B-35B) with tight context budgets (such as 32k on local Ollama):

- **KV-cache friendly prompts**: Static instructions stay in the invariant system prompt while dynamic memory, skills, and git context attach to the outgoing user turn so local inference engines keep prompt-cache hits high.
- **Fast zero-LLM verification**: `verification.rs` detects native project test/build commands (`cargo test`, `pytest`, `go test`, `npm test`, `make`) automatically without spending extra LLM round-trips on heavyweight multi-agent contract loops.
- **Loop and spiral protection**: Duplicate tool calls, stale re-reads, repeated identical responses, and failing patch/bash spirals are caught early and steered toward recovery.
- **Read-before-write safety and snapshots**: Edits require reading the target file first, and pre-edit snapshots allow instant rollback with `/undo` or `/rollback`.

## Origin and attribution

`itsy` originally started as a Rust port of [`Doorman11991/smallcode`](https://github.com/Doorman11991/smallcode) (now archived). Since then it has been extensively rewritten in Rust with a native Ratatui TUI, local server discovery, tree-sitter indexing, self-updates, and a streamlined agent runtime under GNU GPL v3.0 or later.
