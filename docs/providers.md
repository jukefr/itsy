# Providers and Local Models

`itsy` works with any OpenAI-compatible chat completions endpoint and includes built-in presets plus automatic local server discovery.

## First-run setup and live switching

When you launch `itsy` for the first time (or press `Ctrl+,` / run `/config` at any time), the Settings popup scans your machine for running local servers:

| Preset | Default endpoint | Default context | Notes |
| --- | --- | --- | --- |
| `ollama` | `http://localhost:11434/v1` | `32768` | Honors `OLLAMA_HOST`, probes `/api/tags` and `/api/ps` |
| `lmstudio` | `http://localhost:1234/v1` | `32768` | Lists loaded models and `max_context_length` |
| `llamacpp` | `http://localhost:8080/v1` | auto (`/props`) | Reads `default_generation_settings.n_ctx` directly |
| `vllm` | `http://localhost:8000/v1` | auto (`/v1/models`) | Supports local GPU OpenAI-compatible serving |
| `jan` | `http://localhost:1337/v1` | `32768` | Local desktop model server |
| `openrouter` | `https://openrouter.ai/api/v1` | model-advertised | Needs `OPENROUTER_API_KEY` or config `api_key` |
| `openai` | `https://api.openai.com/v1` | model-advertised | Needs `OPENAI_API_KEY` or config `api_key` |
| `anthropic` | `https://api.anthropic.com/v1` | model-advertised | Needs `ANTHROPIC_API_KEY` or config `api_key` |
| `deepseek` | `https://api.deepseek.com/v1` | model-advertised | Needs `DEEPSEEK_API_KEY` or config `api_key` |
| `custom` | user-defined | configurable | Any OpenAI-compatible server URL |

## Ollama (32k context aware)

Ollama's `/api/show` reports the model's theoretical GGUF architecture ceiling (often 128k or 262k) even when your Ollama server is configured with `OLLAMA_CONTEXT_LENGTH=32768` to fit in local VRAM.

`itsy` handles this cleanly:

1. On startup, `itsy` probes Ollama's `/api/ps` endpoint to read the active runtime `context_length` of the loaded model (for example `32768`).
2. If the model is not yet loaded, `itsy` checks explicit `num_ctx` overrides in `/api/show`, checks `OLLAMA_CONTEXT_LENGTH` in the environment, and falls back to `32768` for Ollama endpoints instead of assuming 128k.
3. You can always pin an exact context size inside `Ctrl+,` (`/config`) or via `--set detected_window=32768`.

Quick start with Ollama:

```bash
itsy --provider ollama --model mimo-v2.6:latest
```

## LM Studio, llama.cpp, and vLLM

Switch providers from the CLI or inside the TUI via `Ctrl+,` (`/config`):

```bash
# CLI
itsy --provider lmstudio --model qwen3-coder-30b
itsy --provider llamacpp --model local-model
itsy --provider vllm --model Qwen/Qwen3-32B

# Inside the TUI
# Press Ctrl+, (or run /config) to pick a preset, or run /model to switch models
```

## Cloud providers

Set your API key either in `Ctrl+,` (`/config`) or via standard provider environment variables (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`). Keys stored in `~/.config/itsy/config.toml` are written with `0600` file permissions on Unix.
