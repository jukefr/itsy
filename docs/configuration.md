# Configuration and Themes

All configuration and runtime state lives under `~/.config/itsy/` (overridable via `ITSY_HOME` or `XDG_CONFIG_HOME`). `itsy` never writes `.itsy/` folders into your repository working tree.

## Editing settings

Press `Ctrl+,` (or run `/config`) inside the fullscreen TUI to edit your provider preset, endpoint URL, model, context window, API key, theme (with live preview), tool approval mode, thinking budget, and update checks. Pressing `s` saves directly to `~/.config/itsy/config.toml` and hot-applies changes to the active session.

Run `itsy --init` to open the first-run Quick Setup popup again (`itsy --init --classic` runs the terminal prompt version).

## Example `config.toml`

```toml
version = "2"

[model]
provider = "ollama"
name = "mimo-v2.6:latest"
base_url = "http://localhost:11434/v1"
timeout = 300

[context]
max_budget_pct = 70
detected_window = 32768
working_memory_tokens = 500
summary_threshold = 200

[tools]
bash_timeout = 30
tool_routing = "direct"
web_browse = false
shell_persist = true
shell_contain = false
rtk = true

[tui]
show_token_usage = true
auto_approve = false
theme = "adaptive"
classic = false

[git]
auto_commit = false

[updates]
check = true
```

## Built-in themes

Switch themes live in `Ctrl+,` (`/config`) or set `tui.theme` in `config.toml`:

- `adaptive` (default — inherits your terminal's native background and ANSI palette)
- `tokyo-night`
- `catppuccin-mocha`
- `dracula`
- `gruvbox-dark`
- `rose-pine`
- `light`
- `minimal`

## CLI flags

| Flag | Description |
| --- | --- |
| `--provider <preset>` | Provider preset (`ollama`, `lmstudio`, `llamacpp`, `vllm`, `jan`, `openrouter`, `openai`, `anthropic`, `deepseek`, `custom`) |
| `--endpoint <url\|preset>` | Endpoint URL or preset name |
| `--model <name>` | Model identifier |
| `--context-window <tokens>` | Override detected context window (for example `32768`) |
| `-p, --prompt <text>` | Run one prompt non-interactively and exit |
| `--auto-approve` | Approve all tool calls without prompting |
| `--classic` | Use the line-based REPL instead of the fullscreen TUI |
| `--resume` | Resume the most recent saved session for the current directory |
| `--thinking-budget <tokens>` | Cap reasoning tokens per turn (`0` = per-task heuristic) |
| `--max-tool-calls-per-turn <n>` | Hard ceiling on tool calls per turn (default `250`) |
| `--set <key=value>` | Override any nested setting for a single run (repeatable) |
| `--check-update` | Check GitHub Releases for a newer version and exit |
| `--update` | Download, verify SHA-256, and install the latest release |
| `--mcp` | Run as a JSON-RPC 2.0 MCP server over stdio |

## Auto-updates

When `[updates].check = true` (default), `itsy` checks GitHub Releases asynchronously when the fullscreen TUI launches. If a newer release exists, a badge appears in the top header bar (`↑ vX.Y.Z (Ctrl+U)`). Press `Ctrl+U` on an empty prompt (or run `/update install` or `itsy --update`) to verify SHA-256, smoke-test `--version`, and swap the binary atomically.

## Storage layout

| Data | Location |
| --- | --- |
| Config file | `~/.config/itsy/config.toml` |
| User skills & plugins | `~/.config/itsy/skills/`, `~/.config/itsy/plugins/` |
| Per-project state | `~/.config/itsy/projects/<hash>/` |
| Memory & code graph DBs | `~/.config/itsy/projects/<hash>/memory.db`, `codegraph.db` |
| Sessions, snapshots, traces | `sessions/`, `snapshots/`, `traces/` under the project directory |
