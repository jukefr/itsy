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
| `PageUp` / `PageDown` | Scroll chat history up / down by page |
| `Shift+Up` / `Shift+Down` | Scroll chat history by 1 line (`Ctrl+Up`/`Down` for 3 lines) |
| `Ctrl+Home` / `Ctrl+End` | Jump to top / bottom of chat history |
| `Mouse Wheel` | Scroll chat history, Settings panel, or command palette (hold `Shift` + drag to select text) |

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

Provider/endpoint switching, context window, themes, web browse, auto-approve, and thinking budget live in `Ctrl+,` (`/config`).

| Command | Description |
| --- | --- |
| `/config` (`/settings`) | Open the interactive Settings & Provider panel (`Ctrl+,`) |
| `/model [name]` | List available models from the active endpoint, or switch models |
| `/status` | Show version, model/provider, context window usage bar, and session stats |
| `/clear` | Clear current conversation history |
| `/compact` | Compress older conversation history into a summary (shown as a separate color segment on the footer context bar) |
| `/resume [<id>\|new]` | Open interactive chat picker (`↑`/`↓`, `Enter` resume, `n` new, `d` delete) |
| `/undo [save [label]\|all]` | Restore the previous file snapshot, save a checkpoint, or revert git changes |
| `/diff` | Show a git diff summary for the repository |
| `/memory [list\|clear\|stats\|remember\|forget]` | Inspect or manage persistent project memory |
| `/skill [list\|enable\|disable\|add\|remove]` | Manage reusable markdown skills |
| `/record [start\|stop\|note\|status\|list]` | Record session trace (`● REC`) for bug reports |
| `/update [install]` | Check GitHub Releases or open update confirmation popup |
| `/help` (`/?`) | Show commands and shortcuts |
| `/quit` (`/q`) | Exit `itsy` |
