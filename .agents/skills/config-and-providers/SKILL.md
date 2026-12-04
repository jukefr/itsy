---
name: config-and-providers
description: >-
  Add or migrate configuration options and add or update LLM provider presets,
  local server discovery, or context-window probing in itsy. Use whenever
  editing `crates/itsy/src/config.rs`, `crates/itsy/src/settings.rs`,
  `crates/itsy/src/providers_detect.rs`,
  `crates/itsy/src/fullscreen_widgets/config_panel.rs`,
  `docs/configuration.md`, or `docs/providers.md`.
---

# Configuration Options and Provider Support

Keep TOML configuration, CLI `--set` overrides, the interactive TUI Config Panel, provider auto-detection, and user docs synchronized.

## Adding or Changing a Config Option
1. **Schema structs (`crates/itsy/src/config.rs`)**:
   - Add the field (with a default function or `#[serde(default)]`) to `Config` or its appropriate sub-struct (`ModelConfig`, `ContextConfig`, `ToolsConfig`, `TuiConfig`, `FeaturesConfig`, `SecurityConfig`, `UpdatesConfig`, etc.).
   - Mirror the optional override field (`Option<...>` with `#[serde(default)]`) in `ConfigFile`.
   - Keep `ITSY_*` env vars out of config loading; `ITSY_HOME` (handled in `crates/itsy/src/paths.rs`) is the only pre-config env exception.
2. **Breaking schema changes only**: Bump `CURRENT_CONFIG_VERSION` and append a migration function to `MIGRATIONS` in `crates/itsy/src/config.rs`. Add a migration round-trip test.
3. **Runtime settings (`crates/itsy/src/settings.rs`)**:
   - Mirror the field in `Settings`.
   - Map it in `from_full_config` and wire dotted/flat CLI override parsing in `Settings::apply_set_override`.
4. **Interactive Config Panel (if user-facing)**: Expose the field in `ConfigValues` (`from_config` and `apply_to_config`) and `ConfigField` inside `crates/itsy/src/fullscreen_widgets/config_panel.rs`.
5. **Documentation**: Update `docs/configuration.md` with the TOML key, default value, and behavior.

## Adding or Updating a Provider / Local Server
1. **Preset entry (`crates/itsy/src/providers_detect.rs`)**: Add or update the `ProviderPreset` in `PRESETS` (`id`, `label`, `default_url`, `is_local`, `needs_api_key`, `default_context_window`, `hint`).
2. **Discovery and active context probing**: Update local server discovery and active runtime context-window probing in `crates/itsy/src/providers_detect.rs` (for example, Ollama probes `/api/ps` and `/api/show` rather than trusting raw GGUF maximums).
3. **Auth env mapping**: If the provider uses a cloud API key env var, update `provider_env_map` in `crates/itsy/src/config.rs`.
4. **Documentation**: Update the provider table and notes in `docs/providers.md`.

## Verification
- `cargo test -p itsy config`
- `cargo test -p itsy settings`
- `cargo test -p itsy providers_detect`
- `cargo clippy --workspace --all-targets -- -D warnings`
