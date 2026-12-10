# itsy

A Rust terminal coding agent with a fullscreen TUI built specifically for small local models (8B to 35B) via Ollama, LM Studio, llama.cpp, vLLM, and OpenAI-compatible endpoints.

[![Release](https://img.shields.io/github/v/release/jukefr/itsy?style=flat-square&color=2EA44F)](https://github.com/jukefr/itsy/releases)
[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-FCC624?style=flat-square&logo=linux&logoColor=black)](https://github.com/jukefr/itsy/releases)
[![License](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)](https://github.com/jukefr/itsy/blob/main/LICENSE)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat-square&logo=ko-fi&logoColor=white)](https://ko-fi.com/cmoswipe)

![itsy fullscreen TUI preview showing chat with diffs, inline slash palette, settings panel, and quick setup](./assets/itsy-preview.gif)

## Install

Linux (`x86_64` static binary with SHA-256 verification):

```bash
curl -fsSL https://raw.githubusercontent.com/jukefr/itsy/main/install.sh | sh
```

Windows (`x86_64` PowerShell installer with SHA-256 verification):

```powershell
irm https://raw.githubusercontent.com/jukefr/itsy/main/install.ps1 | iex
```

Or build from source with Cargo (Rust 1.85+, edition 2024):

```bash
cargo install --git https://github.com/jukefr/itsy.git --root ~/.local
```

## What it does

- First-run Quick Setup popup inside the fullscreen TUI (`itsy --init` anytime) that scans for running local Ollama, LM Studio, llama.cpp, vLLM, and Jan servers and reads active context windows such as Ollama's 32k runtime cap from `/api/ps`.
- Interactive Settings panel (`Ctrl+,` or `/config`), inline `/` slash-command palette (`Ctrl+P`), syntax-highlighted diffs, Markdown output, and 8 built-in themes (`tokyo-night`, `catppuccin-mocha`, `dracula`, `gruvbox-dark`, `rose-pine`, `adaptive`, `light`, `minimal`).
- Agent loop tuned for 8B to 35B local models: KV-cache friendly prompts, read-before-edit write protection, pre-edit file snapshots (`/undo`), loop and duplicate-call guards, and automatic native test discovery (`cargo test`, `pytest`, `go test`, `npm test`, `make`).
- Bundled SQLite FTS5 per-project memory and tree-sitter code graph (Rust, TypeScript, JavaScript, Python, Go, Java) stored under `~/.config/itsy/` so nothing is written into your repository.
- Built-in GitHub release checker and self-updater (`itsy --update`, `/update install`, or `Ctrl+U` in the TUI) with SHA-256 verification and atomic binary replacement.

## Quick start

```bash
itsy                                              # fullscreen TUI (opens Quick Setup on first run)
itsy --provider ollama --model mimo-v2.6:latest   # launch with a specific local provider and model
itsy -p "add retry logic to model_client.rs"      # single non-interactive prompt
itsy --classic                                    # line-based REPL for SSH or basic terminals
itsy --resume                                     # resume the last session for this directory
itsy --mcp                                        # run as an MCP JSON-RPC 2.0 server over stdio
itsy --update                                     # download, verify, and install the latest release
itsy record                                       # record a redacted session report for GitHub issues
```

Inside the TUI, type `/` for commands, press `Ctrl+,` to change providers, models, context windows, or themes, and press `Ctrl+T` to toggle model reasoning blocks.

## Docs

- [Providers and local models](./docs/providers.md)
- [Configuration, CLI flags, and themes](./docs/configuration.md)
- [Keybindings and slash commands](./docs/keybindings.md)
- [Terminal-Bench 2.1 benchmarks](./docs/benchmarks.md)
- [Architecture](./docs/architecture.md)

## Requirements

- Linux or Windows (`x86_64` prebuilt binaries, or build from source with Rust 1.85+)
- A running local model server (Ollama, LM Studio, llama.cpp, vLLM, Jan) or an OpenAI-compatible cloud API key

## License

Licensed under the GNU General Public License v3.0 or later (`GPL-3.0-or-later`). See [LICENSE](./LICENSE). Originally started as a Rust port of [Doorman11991/smallcode](https://github.com/Doorman11991/smallcode) (now archived).
