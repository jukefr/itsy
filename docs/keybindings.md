# Keybindings and Slash Commands

## Fullscreen TUI shortcuts

| Key | Action |
| --- | --- |
| `/` | Open inline slash-command palette in the input box |
| `Ctrl+P` | Toggle slash-command palette from anywhere |
| `Ctrl+,` / `Alt+,` / `F2` | Open interactive Settings & Provider panel |
| `Ctrl+T` | Toggle expanded model thinking / reasoning blocks |
| `Ctrl+U` | Open Update popup (when update available and input is empty) or clear input line |
| `Ctrl+L` | Force full terminal redraw |
| `Ctrl+C` | Interrupt active model turn (press again to quit) |
| `Ctrl+Q` / `Esc` | Quit confirmation dialog (or dismiss open palette/modal) |
| `Ctrl+A` / `Ctrl+E` | Move cursor to start / end of input |
| `Up` / `Down` | Cycle input history (or move selection in palette / modals) |
| `Tab` | Autocomplete selected slash command (or cycle session tabs) |
| `PageUp` / `PageDown` | Scroll chat history up / down |
| `Mouse Wheel` | Scroll chat history |

## Settings panel shortcuts (`Ctrl+,`)

| Key | Action |
| --- | --- |
| `Up` / `Down` or `j` / `k` | Move between settings |
| `Left` / `Right` or `h` / `l` | Cycle provider presets, discovered models, context window, themes, or toggles |
| `Enter` | Inline text edit (URL, custom model, exact context window, API key) or toggle |
| `Space` | Cycle or toggle the selected setting |
| `s` | Save to `~/.config/itsy/config.toml` and hot-apply immediately |
| `r` | Reset unsaved edits back to saved values |
| `Esc` / `q` | Close without saving (reverts any previewed theme) |

## Slash commands

| Command | Description |
| --- | --- |
| `/config` (`/settings`) | Open the interactive Settings & Provider panel |
| `/model [name]` | List available models from the active endpoint, or switch models |
| `/endpoint [preset\|url]` | Switch to a provider preset (`ollama`, `lmstudio`, `llamacpp`, `vllm`, ...) or custom URL |
| `/clear` | Clear current conversation history |
| `/compact` | Compact conversation history to free context budget |
| `/undo` | Restore the previous file snapshot |
| `/checkpoint [label]` | Create a manual file snapshot |
| `/rollback [reason]` | Restore the latest snapshot |
| `/diff` | Show a git diff summary for the repository |
| `/git <args...>` | Run a git subcommand |
| `/files` | List files in the working directory |
| `/memory [list\|clear\|stats\|remember\|forget]` | Inspect or manage persistent project memory |
| `/skill [list\|enable\|disable\|add\|remove]` | Manage reusable markdown skills |
| `/plugin [list]` | Show loaded plugins |
| `/sessions [list\|resume\|new]` | List or resume saved conversations |
| `/stats`, `/tokens`, `/budget` | Inspect token counts, context window usage, and session stats |
| `/profile` | Show resolved model capability profile |
| `/trace [list\|start\|stop\|replay]` | Inspect execution traces |
| `/eval <suite>` | Run built-in evaluation suites |
| `/share [json\|html\|md\|<path>]` | Export the current conversation |
| `/web [on\|off]` | Toggle `web_search` and `web_fetch` tools |
| `/auto-approve [on\|off]` | Toggle automatic tool approval |
| `/update [install]` | Check GitHub Releases or open update confirmation popup |
| `/record [start\|stop\|note\|status\|list]` | Record session trace (`● REC`) for bug reports |
| `/version` | Print the installed version |
| `/help` (`/?`) | Show all slash commands |
| `/quit` (`/q`) | Exit `itsy` |
