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
# Optional deterministic sampling overrides (or pass `--set temperature=0 --set seed=42`):
# temperature = 0.0
# seed = 42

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

[telemetry]
# Strictly opt-in, local-only, entirely anonymised harness metrics (default: false).
enabled = false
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

Most settings live in `~/.config/itsy/config.toml` and `Ctrl+,` (`/config`). Any config key can still be overridden for a single run via `--set key=value`.

| Flag | Description |
| --- | --- |
| `-p, --prompt <text>` | Run one prompt non-interactively and exit (positional prompts and piped stdin also run non-interactively) |
| `--model <name>` | Override model identifier |
| `--provider <preset>` | Provider preset (`ollama`, `lmstudio`, `llamacpp`, `vllm`, `jan`, `openrouter`, `openai`, `anthropic`, `deepseek`, `custom`) |
| `--endpoint <url\|preset>` | Override endpoint URL or preset name |
| `--resume` | Resume the most recent saved session for the current directory |
| `--auto-approve` | Approve all tool calls without prompting |
| `--classic` | Use the line-based REPL instead of the fullscreen TUI |
| `--init` | Reopen the first-run Quick Setup wizard |
| `--update` | Check GitHub Releases, verify SHA-256, and install the latest version |
| `--mcp` | Run as a JSON-RPC 2.0 MCP server over stdio |
| `--set <key=value>` | Override any nested setting for a single run (repeatable, e.g. `--set detected_window=32768`) |
| `itsy record [list\|inspect]` | Record, list, or inspect redacted session reports for GitHub bug reports |

## Auto-updates

When `[updates].check = true` (default), `itsy` checks GitHub Releases asynchronously when the fullscreen TUI launches. If a newer release exists, a badge appears in the top header bar (`↑ vX.Y.Z (Ctrl+U)`). Press `Ctrl+U` on an empty prompt (or run `/update install` or `itsy --update`) to verify SHA-256, smoke-test `--version`, and swap the binary atomically.

## Opt-in local telemetry

`itsy` collects **zero** telemetry by default (`[telemetry].enabled = false`) and **never** transmits telemetry over the network.

If you explicitly opt in via `[telemetry].enabled = true` in `config.toml` or `--set telemetry.enabled=true` (for example during local benchmarking), `itsy` appends strictly anonymised JSONL metrics to `~/.config/itsy/telemetry/metrics-YYYYMMDD.jsonl` (`0600` permissions, local disk only):

- **Recorded (numeric and closed-enum metrics only):** token counts (`prompt_tokens`, `cached_tokens`, `completion_tokens`), server prefill/decode timings (`prefill_ms`, `decode_ms`) and wall duration, allowlisted built-in tool names (plugin/MCP tools collapse to `"external"`), closed outcome buckets (`ok`, `tool_error`, `exit_non_zero`, `timeout`, `blocked`), harness guard signal enums, and an ephemeral per-process salted repeat hash for duplicate-call detection.
- **Never recorded:** prompts, model replies, thinking text, code snippets, file contents, file paths, working directory names or hashes, usernames, hostnames, model names/URLs/endpoints, API keys, or tool/command arguments.

## Storage layout

| Data | Location |
| --- | --- |
| Config file | `~/.config/itsy/config.toml` |
| User skills & plugins | `~/.config/itsy/skills/`, `~/.config/itsy/plugins/` |
| Opt-in local telemetry | `~/.config/itsy/telemetry/` (created only when `[telemetry].enabled = true`) |
| Per-project state | `~/.config/itsy/projects/<hash>/` |
| Memory & code graph DBs | `~/.config/itsy/projects/<hash>/memory.db`, `codegraph.db` |
| Sessions, snapshots, traces | `sessions/`, `snapshots/`, `traces/` under the project directory |
