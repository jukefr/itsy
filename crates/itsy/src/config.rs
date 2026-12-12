//! Configuration loader. Precedence (last wins):
//!
//!   1. Built-in defaults
//!   2. `~/.config/itsy/config.toml` (TOML, versioned, migration-aware)
//!   3. CLI flags
//!
//! `ITSY_*` env vars are no longer consulted as of v2 of the schema —
//! every previously-env-only knob now lives in [`Config`] (or one of
//! its sub-structs) and is overridable via a CLI flag. `ITSY_HOME` is
//! the lone exception because it resolves before the config file is
//! loaded; see [`crate::paths`].
//!
//! The TOML file has a `version = "N"` field at the top. On load, any
//! version older than [`CURRENT_CONFIG_VERSION`] is run through the
//! migration chain in [`MIGRATIONS`] before being parsed into [`Config`].

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};

/// CLI flags that may override config values.
#[derive(Debug, Default, Clone)]
pub struct Flags {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub endpoint: Option<String>,
    pub base_url: Option<String>,
    pub classic: bool,
    pub verbose: bool,
}

fn default_provider() -> String { "openai".into() }
fn default_base_url() -> String { "http://localhost:1234/v1".into() }
fn default_timeout() -> u64 { 300 }
fn default_max_budget_pct() -> u32 { 70 }
fn default_detected_window() -> u32 { 128_000 }
fn default_working_memory_tokens() -> u32 { 500 }
fn default_summary_threshold() -> u32 { 200 }
fn default_bash_timeout() -> u32 { 30 }
fn default_theme() -> String { "adaptive".into() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default)]
    pub name: String,
    #[serde(rename = "baseUrl", alias = "base_url", default = "default_base_url")]
    pub base_url: String,
    #[serde(default = "default_timeout")]
    pub timeout: u64,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional explicit sampling temperature override (0.0–2.0). When `None`,
    /// uses adaptive/default temperature (0.1 for coding).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional RNG seed forwarded to OpenAI-compatible servers (Ollama,
    /// llama.cpp, vLLM, OpenAI) for reproducible evaluation runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextConfig {
    #[serde(default = "default_max_budget_pct")]
    pub max_budget_pct: u32,
    #[serde(default = "default_detected_window")]
    pub detected_window: u32,
    #[serde(default = "default_working_memory_tokens")]
    pub working_memory_tokens: u32,
    #[serde(default = "default_summary_threshold")]
    pub summary_threshold: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolsConfig {
    #[serde(default = "default_bash_timeout")]
    pub bash_timeout: u32,
    /// Tool routing mode: "direct" or "two_stage" or "auto".
    #[serde(default = "default_tool_routing")]
    pub tool_routing: String,
    /// Enable web_search / web_fetch tools.
    #[serde(default)]
    pub web_browse: bool,
    /// Use a persistent shell so `cd src` etc. stick across calls.
    #[serde(default = "default_true")]
    pub shell_persist: bool,
    /// Contain bash cwd to project root.
    #[serde(default)]
    pub shell_contain: bool,
    /// Enable reasoning-format toolkit (parses non-JSON tool calls).
    #[serde(default = "default_true")]
    pub rtk: bool,
}

fn default_tool_routing() -> String {
    "direct".into()
}

fn default_true() -> bool {
    true
}

/// Small-model safeguards. Every toggle here is a real field on disk;
/// they used to also be readable from `ITSY_*` env vars but the env-var
/// layer was removed in schema v2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeaturesConfig {
    /// Wrap each turn in a checkpoint so failures can roll back.
    #[serde(default = "default_true")]
    pub snapshot: bool,
    /// Auto-rollback on hard failure (build break, exception).
    #[serde(default = "default_true")]
    pub snapshot_auto_rollback: bool,
    /// Refuse `write_file` on a file the model hasn't read this turn.
    #[serde(default = "default_true")]
    pub write_guard: bool,
    /// Inject a project bootstrap (cwd, file listing, project type) on the
    /// first message of a new session.
    #[serde(default = "default_true")]
    pub bootstrap: bool,
    /// Cap on the size of the bootstrap injection in characters.
    #[serde(default = "default_bootstrap_max")]
    pub bootstrap_max_chars: usize,
    /// Adapt sampling temperature based on recent repair history.
    #[serde(default = "default_true")]
    pub temp_adapt: bool,
    /// Hard cap for reasoning-model thinking tokens per turn. `0` means
    /// "use the per-task heuristic".
    #[serde(default)]
    pub thinking_budget: u32,
    /// Detect vague short inputs via an extra LLM call and ask the model to
    /// clarify before acting. Off by default because secondary LLM calls evict
    /// single-slot local KV caches (Ollama / llama.cpp).
    #[serde(default)]
    pub clarifier: bool,
    /// Diagnose `bash` failures via an extra LLM call prepended to the tool
    /// result. Off by default because secondary LLM calls evict single-slot
    /// local KV caches (Ollama / llama.cpp) and add latency on every non-zero exit.
    #[serde(default)]
    pub error_diagnosis: bool,
    /// LLM self-critique after every successful write/patch. Costs one
    /// extra LLM call per edit — off by default for small models.
    #[serde(default)]
    pub validate_edits: bool,
    /// Inject relevant code-graph hits into the system prompt for long
    /// user messages.
    #[serde(default = "default_true")]
    pub context_retrieval: bool,
}

fn default_bootstrap_max() -> usize {
    4000
}

impl Default for FeaturesConfig {
    fn default() -> Self {
        Self {
            snapshot: true,
            snapshot_auto_rollback: true,
            write_guard: true,
            bootstrap: true,
            bootstrap_max_chars: 4000,
            temp_adapt: true,
            thinking_budget: 0,
            clarifier: false,
            error_diagnosis: false,
            validate_edits: false,
            context_retrieval: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuiConfig {
    #[serde(default = "default_true")]
    pub show_token_usage: bool,
    #[serde(default)]
    pub auto_approve: bool,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default)]
    pub classic: bool,
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GitConfig {
    #[serde(default)]
    pub auto_commit: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MultiModels {
    #[serde(default)]
    pub fast: String,
    #[serde(default)]
    pub default: String,
    #[serde(default)]
    pub strong: String,
}

/// Per-run hard limits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LimitsConfig {
    #[serde(default = "default_max_tool_calls_per_turn")]
    pub max_tool_calls_per_turn: u32,
    /// 0 = auto (`thinking_budget + 4096`).
    #[serde(default)]
    pub max_output_tokens: u32,
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_tool_calls_per_turn: 250,
            max_output_tokens: 0,
            request_timeout_ms: 120_000,
        }
    }
}

fn default_max_tool_calls_per_turn() -> u32 { 250 }
fn default_request_timeout_ms() -> u64 { 120_000 }

/// Filesystem / network safety.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityConfig {
    /// Allow read/write tools to touch absolute paths outside the project
    /// root. Sensitive-path patterns (credentials, ssh keys) are still
    /// blocked regardless.
    #[serde(default = "default_true")]
    pub allow_outside_paths: bool,
    /// Allow `web_fetch` to hit public internet endpoints (default:
    /// loopback / link-local only).
    #[serde(default)]
    pub allow_public_endpoints: bool,
    /// Respect robots.txt for `web_fetch`.
    #[serde(default)]
    pub web_respect_robots: bool,
    /// SearxNG instance to use for `web_search`.
    #[serde(default)]
    pub searx_url: Option<String>,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            allow_outside_paths: true,
            allow_public_endpoints: false,
            web_respect_robots: false,
            searx_url: None,
        }
    }
}

/// Read-tracker diff display.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffConfig {
    /// Show contextual diff vs. last-read state.
    #[serde(default)]
    pub context: bool,
    #[serde(default = "default_diff_lines")]
    pub context_lines: usize,
    #[serde(default = "default_diff_ratio")]
    pub max_ratio: f64,
    #[serde(default = "default_diff_ttl")]
    pub ttl_minutes: u64,
}

impl Default for DiffConfig {
    fn default() -> Self {
        Self {
            context: false,
            context_lines: 3,
            max_ratio: 0.5,
            ttl_minutes: 30,
        }
    }
}

fn default_diff_lines() -> usize { 3 }
fn default_diff_ratio() -> f64 { 0.5 }
fn default_diff_ttl() -> u64 { 30 }

/// `find_files` / file-tree tool tuning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileTreeConfig {
    #[serde(default = "default_filetree_max")]
    pub max: usize,
    /// `true` to sort by mtime, `false` for default (alphabetical).
    #[serde(default)]
    pub sort_mtime: bool,
}

impl Default for FileTreeConfig {
    fn default() -> Self {
        Self {
            max: 200,
            sort_mtime: false,
        }
    }
}

fn default_filetree_max() -> usize { 200 }

/// Snapshot store overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SnapshotPathsConfig {
    /// Directory that holds snapshot files. `None` → default under
    /// `~/.config/itsy/snapshots`.
    #[serde(default)]
    pub dir: Option<PathBuf>,
}

/// Native code-graph index tuning.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodeGraphConfig {
    /// Path to the SQLite DB. `None` → default under `~/.config/itsy/`.
    #[serde(default)]
    pub db: Option<PathBuf>,
    /// Disable the code-graph index entirely.
    #[serde(default)]
    pub disable: bool,
}

/// Test-runner tool.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TestsConfig {
    #[serde(default)]
    pub disable: bool,
    /// Override the auto-detected test runner command.
    #[serde(default)]
    pub runner: Option<String>,
}

/// Trace recorder.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TracesConfig {
    #[serde(default)]
    pub disable: bool,
}

/// Opt-in, local-only, strictly anonymised telemetry metrics (disabled by default).
///
/// Never sends data over the network and never records prompts, code, file
/// paths, usernames, hostnames, endpoints, or tool arguments.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetryConfig {
    #[serde(default)]
    pub enabled: bool,
}

/// Tool-call deduplicator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_dedup_window")]
    pub window: usize,
    #[serde(default = "default_dedup_ttl")]
    pub ttl_secs: u64,
    /// Warn instead of caching on duplicate.
    #[serde(default)]
    pub soft: bool,
    #[serde(default = "default_dedup_sim")]
    pub similarity: f64,
    /// Extra tool names to bypass dedup (in addition to the built-in list).
    #[serde(default)]
    pub noisy_extra: Vec<String>,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window: 5,
            ttl_secs: 30,
            soft: false,
            similarity: 0.92,
            noisy_extra: Vec::new(),
        }
    }
}

fn default_dedup_window() -> usize { 5 }
fn default_dedup_ttl() -> u64 { 30 }
fn default_dedup_sim() -> f64 { 0.92 }

/// External plugin loader.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginsConfig {
    /// Comma-separated plugin spec (was `ITSY_PLUGINS`).
    #[serde(default)]
    pub spec: Option<String>,
    #[serde(default = "default_plugin_timeout")]
    pub timeout_secs: u64,
    /// Explicitly allow loading plugins from `<cwd>/.itsy/plugins/`.
    /// Disabled by default so opening an untrusted repo cannot auto-run
    /// arbitrary commands or inject system prompts.
    #[serde(default)]
    pub allow_project: bool,
}

impl Default for PluginsConfig {
    fn default() -> Self {
        Self {
            spec: None,
            timeout_secs: 30,
            allow_project: false,
        }
    }
}

fn default_plugin_timeout() -> u64 { 30 }

/// A secondary model used for independent second-opinion calls:
/// adversarial evaluator and any other place where a fresh perspective
/// on the main model's output is useful.
/// Defaults to the main model when not set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SecondOpinionConfig {
    /// Model name override. `None` → use main model.
    #[serde(default)]
    pub model: Option<String>,
    /// Endpoint URL override. `None` → use main endpoint.
    #[serde(default)]
    pub endpoint: Option<String>,
}

impl SecondOpinionConfig {
    /// Resolve the effective model name, falling back to the main config.
    pub fn resolved_model<'a>(&'a self, main: &'a Config) -> &'a str {
        self.model.as_deref().unwrap_or(&main.model.name)
    }

    /// Resolve the effective endpoint, falling back to the main config.
    pub fn resolved_endpoint<'a>(&'a self, main: &'a Config) -> &'a str {
        self.endpoint.as_deref().unwrap_or(&main.model.base_url)
    }

    /// Resolve the API key to send to the second-opinion endpoint.
    /// Only forwards `main.model.api_key` when the second-opinion endpoint
    /// shares the exact same origin (`scheme://host:port`) as
    /// `main.model.base_url`, preventing primary credentials from leaking to
    /// unrelated third-party or local hosts.
    pub fn resolved_api_key<'a>(&self, main: &'a Config) -> Option<&'a str> {
        let target = self.resolved_endpoint(main);
        if same_endpoint_origin(target, &main.model.base_url) {
            main.model.api_key.as_deref()
        } else {
            None
        }
    }
}

/// Returns true if two endpoint URLs normalize to the same HTTP(S) origin
/// (`scheme`, case-insensitive `host`, and effective `port`).
pub(crate) fn same_endpoint_origin(a: &str, b: &str) -> bool {
    let norm_a = normalize_base_url(a);
    let norm_b = normalize_base_url(b);
    let (Ok(ua), Ok(ub)) = (url::Url::parse(&norm_a), url::Url::parse(&norm_b)) else {
        return false;
    };
    let Some(ha) = ua.host_str() else { return false };
    let Some(hb) = ub.host_str() else { return false };
    ua.scheme().eq_ignore_ascii_case(ub.scheme())
        && ha.eq_ignore_ascii_case(hb)
        && ua.port_or_known_default() == ub.port_or_known_default()
}

/// Automatic update check settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdatesConfig {
    /// Check GitHub Releases in the background on interactive TUI startup.
    #[serde(default = "default_true")]
    pub check: bool,
}

impl Default for UpdatesConfig {
    fn default() -> Self {
        Self { check: true }
    }
}

/// Diagnostic / dev knobs that aren't worth a wizard prompt.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiagConfig {
    /// Verbose tool output.
    #[serde(default)]
    pub verbose: bool,
    /// Picks a built-in model profile by name.
    #[serde(default)]
    pub profile: Option<String>,
    /// Print SIGTSTP debug info.
    #[serde(default)]
    pub debug_sigtstp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub model: ModelConfig,
    pub context: ContextConfig,
    pub tools: ToolsConfig,
    pub tui: TuiConfig,
    pub git: GitConfig,
    #[serde(default)]
    pub features: FeaturesConfig,
    #[serde(default)]
    pub models: Option<MultiModels>,
    #[serde(default)]
    pub limits: LimitsConfig,
    #[serde(default)]
    pub security: SecurityConfig,
    #[serde(default)]
    pub diff: DiffConfig,
    #[serde(default)]
    pub filetree: FileTreeConfig,
    #[serde(default)]
    pub snapshots: SnapshotPathsConfig,
    #[serde(default)]
    pub code_graph: CodeGraphConfig,
    #[serde(default)]
    pub tests: TestsConfig,
    #[serde(default)]
    pub traces: TracesConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    #[serde(default)]
    pub dedup: DedupConfig,
    #[serde(default)]
    pub plugins: PluginsConfig,
    #[serde(default)]
    pub diag: DiagConfig,
    #[serde(default)]
    pub updates: UpdatesConfig,
    #[serde(default)]
    pub second_opinion: SecondOpinionConfig,
}

/// Schema version currently understood. Bump when a breaking change is
/// introduced and a corresponding entry is added to [`MIGRATIONS`].
pub const CURRENT_CONFIG_VERSION: &str = "2";

/// On-disk shape of `config.toml`. The top-level `version` field is
/// inspected before parsing; older versions are migrated to current before
/// being deserialised into [`Config`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigFile {
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub model: Option<ModelConfig>,
    #[serde(default)]
    pub context: Option<ContextConfig>,
    #[serde(default)]
    pub tools: Option<ToolsConfig>,
    #[serde(default)]
    pub tui: Option<TuiConfig>,
    #[serde(default)]
    pub git: Option<GitConfig>,
    #[serde(default)]
    pub features: Option<FeaturesConfig>,
    #[serde(default)]
    pub models: Option<MultiModels>,
    #[serde(default)]
    pub limits: Option<LimitsConfig>,
    #[serde(default)]
    pub security: Option<SecurityConfig>,
    #[serde(default)]
    pub diff: Option<DiffConfig>,
    #[serde(default)]
    pub filetree: Option<FileTreeConfig>,
    #[serde(default)]
    pub snapshots: Option<SnapshotPathsConfig>,
    #[serde(default)]
    pub code_graph: Option<CodeGraphConfig>,
    #[serde(default)]
    pub tests: Option<TestsConfig>,
    #[serde(default)]
    pub traces: Option<TracesConfig>,
    #[serde(default)]
    pub telemetry: Option<TelemetryConfig>,
    #[serde(default)]
    pub dedup: Option<DedupConfig>,
    #[serde(default)]
    pub plugins: Option<PluginsConfig>,
    #[serde(default)]
    pub diag: Option<DiagConfig>,
    #[serde(default)]
    pub updates: Option<UpdatesConfig>,
    #[serde(default)]
    pub second_opinion: Option<SecondOpinionConfig>,
}

fn default_version() -> String {
    CURRENT_CONFIG_VERSION.into()
}

/// One step in the migration chain. Takes the raw `toml::Value` of the
/// file at version `from`, returns the equivalent value bumped to the
/// next version. If the migration needs user input to proceed, return
/// `Err(MigrationError::NeedsUserInput(prompt))` so the caller (the init
/// wizard at first launch) can interactively complete it.
pub type Migration = fn(&mut toml::Value) -> Result<()>;

/// Migration chain. Each entry runs in order until the file version
/// matches [`CURRENT_CONFIG_VERSION`]. Entries are keyed by the version
/// they migrate *from*.
pub const MIGRATIONS: &[(&str, Migration)] = &[
    ("1", v1_to_v2),
];

/// v1 → v2 migration: env-var support was dropped. The migration is
/// purely additive — every new section gets created with defaults if it
/// wasn't already present. Nothing existing is dropped.
fn v1_to_v2(value: &mut toml::Value) -> Result<()> {
    let Some(table) = value.as_table_mut() else {
        anyhow::bail!("config root is not a table");
    };
    for key in [
        "limits", "security", "diff", "filetree", "snapshots", "code_graph",
        "tests", "traces", "dedup", "evidence", "plugins", "diag",
    ] {
        table
            .entry(key.to_string())
            .or_insert(toml::Value::Table(Default::default()));
    }
    // [features] picked up a new field this version — give old files the
    // default so deserialisation doesn't fail on missing keys without
    // a #[serde(default)].
    if let Some(features) = table.get_mut("features").and_then(|v| v.as_table_mut()) {
        features
            .entry("bootstrap_max_chars".to_string())
            .or_insert(toml::Value::Integer(4000));
    }
    // [tools] picked up shell_contain + rtk.
    if let Some(tools) = table.get_mut("tools").and_then(|v| v.as_table_mut()) {
        tools
            .entry("shell_contain".to_string())
            .or_insert(toml::Value::Boolean(false));
        tools
            .entry("rtk".to_string())
            .or_insert(toml::Value::Boolean(true));
    }
    table.insert("version".into(), toml::Value::String("2".into()));
    Ok(())
}

impl ConfigFile {
    /// Parse a TOML file. Runs any pending schema migrations before
    /// deserialising into the typed struct.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("read config: {}", path.display()))?;
        Self::parse_and_migrate(&text, path)
    }

    fn parse_and_migrate(text: &str, path: &Path) -> Result<Self> {
        let mut value: toml::Value = toml::from_str(text)
            .with_context(|| format!("parse config: {}", path.display()))?;
        Self::apply_migrations(&mut value)?;
        let parsed: ConfigFile = value
            .try_into()
            .with_context(|| format!("deserialise config: {}", path.display()))?;
        Ok(parsed)
    }

    /// Apply migrations in-place, bumping the embedded `version` to the
    /// current value. No-op if the file already matches.
    pub fn apply_migrations(value: &mut toml::Value) -> Result<()> {
        loop {
            let current = value
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("1")
                .to_string();
            if current == CURRENT_CONFIG_VERSION {
                return Ok(());
            }
            let migrator = MIGRATIONS
                .iter()
                .find(|(from, _)| *from == current)
                .map(|(_, m)| *m);
            match migrator {
                Some(m) => m(value)?,
                None => {
                    anyhow::bail!(
                        "config version {current} has no migration to {CURRENT_CONFIG_VERSION}",
                    );
                }
            }
        }
    }

    /// Save to disk, prepending a friendly header. Atomic via tmp+rename.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        let mut body = String::new();
        body.push_str("# itsy config — see https://github.com/jukefr/itsy\n");
        body.push_str("# This file is migration-aware: the `version` field at top\n");
        body.push_str("# is honored on load and the file is rewritten in newer\n");
        body.push_str("# layouts as needed. Do not remove `version`.\n\n");
        body.push_str(&toml::to_string_pretty(self).with_context(|| "serialise config")?);
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let pid = std::process::id();
        let ts = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("toml.tmp.{pid}.{ts}.{seq}"));
        {
            use std::io::Write;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts
                .open(&tmp)
                .with_context(|| format!("create {}", tmp.display()))?;
            if let Err(e) = f.write_all(body.as_bytes()) {
                let _ = fs::remove_file(&tmp);
                return Err(e).with_context(|| format!("write {}", tmp.display()));
            }
        }
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("rename {} → {}", tmp.display(), path.display()));
        }
        Ok(())
    }

    /// Merge any populated sections of this file into a base [`Config`].
    pub fn apply_to(&self, config: &mut Config) {
        if let Some(m) = self.model.clone() {
            config.model = m;
        }
        if let Some(c) = self.context.clone() {
            config.context = c;
        }
        if let Some(t) = self.tools.clone() {
            config.tools = t;
        }
        if let Some(t) = self.tui.clone() {
            config.tui = t;
        }
        if let Some(g) = self.git.clone() {
            config.git = g;
        }
        if let Some(f) = self.features.clone() {
            config.features = f;
        }
        if self.models.is_some() {
            config.models = self.models.clone();
        }
        if let Some(v) = self.limits.clone() {
            config.limits = v;
        }
        if let Some(v) = self.security.clone() {
            config.security = v;
        }
        if let Some(v) = self.diff.clone() {
            config.diff = v;
        }
        if let Some(v) = self.filetree.clone() {
            config.filetree = v;
        }
        if let Some(v) = self.snapshots.clone() {
            config.snapshots = v;
        }
        if let Some(v) = self.code_graph.clone() {
            config.code_graph = v;
        }
        if let Some(v) = self.tests.clone() {
            config.tests = v;
        }
        if let Some(v) = self.traces.clone() {
            config.traces = v;
        }
        if let Some(v) = self.telemetry.clone() {
            config.telemetry = v;
        }
        if let Some(v) = self.dedup.clone() {
            config.dedup = v;
        }
        if let Some(v) = self.plugins.clone() {
            config.plugins = v;
        }
        if let Some(v) = self.diag.clone() {
            config.diag = v;
        }
        if let Some(v) = self.updates.clone() {
            config.updates = v;
        }
        if let Some(v) = self.second_opinion.clone() {
            config.second_opinion = v;
        }
    }
}

impl From<&Config> for ConfigFile {
    fn from(c: &Config) -> Self {
        Self {
            version: CURRENT_CONFIG_VERSION.into(),
            model: Some(c.model.clone()),
            context: Some(c.context.clone()),
            tools: Some(c.tools.clone()),
            tui: Some(c.tui.clone()),
            git: Some(c.git.clone()),
            features: Some(c.features.clone()),
            models: c.models.clone(),
            limits: Some(c.limits.clone()),
            security: Some(c.security.clone()),
            diff: Some(c.diff.clone()),
            filetree: Some(c.filetree.clone()),
            snapshots: Some(c.snapshots.clone()),
            code_graph: Some(c.code_graph.clone()),
            tests: Some(c.tests.clone()),
            traces: Some(c.traces.clone()),
            telemetry: if c.telemetry.enabled {
                Some(c.telemetry.clone())
            } else {
                None
            },
            dedup: Some(c.dedup.clone()),
            plugins: Some(c.plugins.clone()),
            diag: Some(c.diag.clone()),
            updates: Some(c.updates.clone()),
            second_opinion: if c.second_opinion.model.is_some() || c.second_opinion.endpoint.is_some() {
                Some(c.second_opinion.clone())
            } else {
                None
            },
        }
    }
}

/// Backwards-compatible no-op. The env-var bridge was removed in
/// schema v2 — every consumer now reads from [`crate::settings`]. This
/// shim stays so external callers that still invoke
/// `load_dotenv()` keep compiling during the deprecation window.
pub fn load_dotenv() {
    // Intentionally empty. Persistent settings live in `config.toml`.
}

/// Read a non-empty env var. Retained for *external* env vars such as
/// `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_HOST` — those are
/// upstream conventions and are still honoured. **Do not use this for
/// any `ITSY_*` variable**; use [`crate::settings::get`] instead.
fn env_str(name: &str) -> Option<String> {
    env::var(name).ok().filter(|s| !s.is_empty())
}

fn base_default_config() -> Config {
    // Start from built-in defaults. Every section has its own `Default`
    // impl. `Config` itself doesn't derive `Default` because the
    // top-level [model] section is mandatory and has no sensible blank
    // value — we materialise it here.
    Config {
        model: ModelConfig {
            provider: "openai".into(),
            name: String::new(),
            base_url: "http://localhost:1234/v1".into(),
            timeout: 300,
            api_key: None,
            temperature: None,
            seed: None,
        },
        context: ContextConfig {
            max_budget_pct: 70,
            detected_window: 128_000,
            working_memory_tokens: 500,
            summary_threshold: 200,
        },
        tools: ToolsConfig {
            bash_timeout: 30,
            tool_routing: "direct".into(),
            web_browse: false,
            shell_persist: true,
            shell_contain: false,
            rtk: true,
        },
        tui: TuiConfig {
            show_token_usage: true,
            auto_approve: false,
            theme: "adaptive".into(),
            classic: false,
        },
        git: GitConfig { auto_commit: false },
        features: FeaturesConfig::default(),
        models: None,
        limits: LimitsConfig::default(),
        security: SecurityConfig::default(),
        diff: DiffConfig::default(),
        filetree: FileTreeConfig::default(),
        snapshots: SnapshotPathsConfig::default(),
        code_graph: CodeGraphConfig::default(),
        tests: TestsConfig::default(),
        traces: TracesConfig::default(),
        telemetry: TelemetryConfig::default(),
        dedup: DedupConfig::default(),
        plugins: PluginsConfig::default(),
        diag: DiagConfig::default(),
        updates: UpdatesConfig::default(),
        second_opinion: SecondOpinionConfig::default(),
    }
}

/// Load the persisted configuration from `path` merged onto built-in defaults,
/// without applying CLI flags or `--set` overrides, returning `(config, existed)`.
///
/// If `path` does not exist yet, returns `(defaults, false)`. Unlike
/// [`load_config`], parse/migration/I/O errors are returned instead of being
/// printed to stderr so fullscreen TUI callers can report them cleanly.
pub fn load_persisted_config_state(path: &Path) -> Result<(Config, bool)> {
    let mut config = base_default_config();
    let existed = match fs::read_to_string(path) {
        Ok(text) => {
            let file = ConfigFile::parse_and_migrate(&text, path)?;
            file.apply_to(&mut config);
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            return Err(e).with_context(|| format!("read config: {}", path.display()));
        }
    };
    config.model.base_url = normalize_base_url(&config.model.base_url);
    Ok((config, existed))
}

/// Load the persisted configuration from `path` merged onto built-in defaults,
/// without applying CLI flags or `--set` overrides.
pub fn load_persisted_config(path: &Path) -> Result<Config> {
    load_persisted_config_state(path).map(|(cfg, _)| cfg)
}

pub fn load_config(flags: &Flags) -> Config {
    let mut config = base_default_config();

    // Merge the persisted TOML file on top of defaults. Surface parse/migration
    // failures to stderr so users know why config.toml was skipped.
    let toml_path = crate::paths::config_file();
    if toml_path.exists() {
        match ConfigFile::load_from_path(&toml_path) {
            Ok(file) => file.apply_to(&mut config),
            Err(e) => eprintln!("  ⚠ Failed to load {}: {e}", toml_path.display()),
        }
    }

    // Apply CLI overrides last.
    if let Some(m) = flags.model.clone() {
        config.model.name = m;
    }
    if let Some(p) = flags.provider.clone() {
        config.model.provider = p;
    }
    if let Some(b) = flags.endpoint.clone().or_else(|| flags.base_url.clone()) {
        config.model.base_url = b;
    }
    // Normalise: prepend http:// if the URL lacks a scheme. `reqwest` and our
    // SSRF guard both refuse `host:port/path` URLs without one.
    config.model.base_url = normalize_base_url(&config.model.base_url);
    if flags.classic {
        config.tui.classic = true;
    }
    if flags.verbose {
        config.diag.verbose = true;
    }

    config
}

/// Normalize a model endpoint base URL:
/// - Trims whitespace and trailing slashes.
/// - Prepends `http://` when no scheme (`http://`, `https://`, `unix://`) is given.
/// - Appends `/v1` when targeting known OpenAI-compatible local server ports
///   (Ollama `:11434`, LM Studio `:1234`, `:11435`) with an empty path (upstream #44).
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return "http://localhost:1234/v1".to_string();
    }
    let has_scheme = trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("unix://");
    let with_scheme = if has_scheme {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    if let Ok(parsed) = url::Url::parse(&with_scheme) {
        let path = parsed.path();
        let has_path = !path.is_empty() && path != "/";
        if !has_path && matches!(parsed.port(), Some(11434 | 1234 | 11435)) {
            return format!("{with_scheme}/v1");
        }
    }
    with_scheme
}

/// Remove any embedded `user:pass@` credentials from a URL before printing.
pub fn redact_url_credentials(raw: &str) -> String {
    if let Ok(mut u) = url::Url::parse(raw) {
        if !u.username().is_empty() || u.password().is_some() {
            let _ = u.set_username("");
            let _ = u.set_password(None);
            return u.to_string().trim_end_matches('/').to_string();
        }
    }
    raw.to_string()
}

/// Select the provider-appropriate API key for `base_url`, preferring an
/// explicit `config.model.api_key` over unrelated ambient env vars and
/// checking URL-embedded basic auth credentials when present.
fn resolve_auth_header(api_key: Option<&str>, base_url: &str) -> Option<String> {
    // 1. Explicit key in config.toml wins over ambient env vars.
    if let Some(k) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(format!("Bearer {k}"));
    }
    // 2. URL-embedded basic auth (`https://user:pass@host`) → Authorization: Basic ...
    if let Ok(u) = url::Url::parse(base_url) {
        if !u.username().is_empty() || u.password().is_some() {
            use base64::Engine;
            let pair = format!("{}:{}", u.username(), u.password().unwrap_or(""));
            let encoded = base64::engine::general_purpose::STANDARD.encode(pair.as_bytes());
            return Some(format!("Basic {encoded}"));
        }
    }
    // 3. Provider-aware ambient env var selection (avoids leaking OpenAI key to DeepSeek/Anthropic).
    let lower = base_url.to_ascii_lowercase();
    let env_key = if lower.contains("anthropic.com") {
        env_str("ANTHROPIC_API_KEY")
    } else if lower.contains("deepseek.com") {
        env_str("DEEPSEEK_API_KEY")
    } else if lower.contains("openrouter.ai") {
        env_str("OPENROUTER_API_KEY").or_else(|| env_str("OPENAI_API_KEY"))
    } else if lower.contains("api.openai.com") {
        env_str("OPENAI_API_KEY")
    } else {
        env_str("OPENAI_API_KEY")
            .or_else(|| env_str("ANTHROPIC_API_KEY"))
            .or_else(|| env_str("DEEPSEEK_API_KEY"))
            .or_else(|| env_str("OPENROUTER_API_KEY"))
    };
    env_key.map(|k| format!("Bearer {k}"))
}

/// Build auth headers for API requests (mirrors `buildAuthHeaders`).
pub fn build_auth_headers(config: &Config) -> HeaderMap {
    build_auth_headers_for(config.model.api_key.as_deref(), &config.model.base_url)
}

/// Build auth headers from explicit fields (no &Config dependency).
pub fn build_auth_headers_for(
    api_key: Option<&str>,
    base_url: &str,
) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Some(auth) = resolve_auth_header(api_key, base_url) {
        if let Ok(v) = HeaderValue::from_str(&auth) {
            headers.insert(AUTHORIZATION, v);
        }
    }
    if base_url.to_ascii_lowercase().contains("openrouter.ai") {
        if let Ok(v) = HeaderValue::from_str("itsy") {
            headers.insert("X-Title", v);
        }
    }
    headers
}

/// Mirror of `checkEndpoint` — prints status, mutates context window if the
/// remote advertises one. Returns whether the endpoint was reachable.
pub async fn check_endpoint(config: &mut Config) -> bool {
    let ollama_host = env_str("OLLAMA_HOST").unwrap_or_else(|| "http://localhost:11434".into());
    let base_url = if !config.model.base_url.is_empty() {
        config.model.base_url.clone()
    } else {
        ollama_host.clone()
    };
    let display_url = redact_url_credentials(&base_url);

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };

    let headers = build_auth_headers(config);

    if config.model.provider == "openai" || base_url.contains("/v1") {
        let req = client.get(format!("{base_url}/models")).headers(headers);
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(data) = resp.json::<serde_json::Value>().await {
                    let models = data.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
                    if !models.is_empty() {
                        println!("  Connected: {display_url}");
                        println!("  Model: {}", config.model.name);
                        let want = config.model.name.as_str();
                        let active = models
                            .iter()
                            .find(|m| {
                                let id = m.get("id").and_then(|v| v.as_str()).unwrap_or("");
                                let nm = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                id.contains(want) || nm.contains(want)
                            })
                            .unwrap_or(&models[0]);
                        if let Some(cl) = active.get("context_length").and_then(|v| v.as_u64()) {
                            config.context.detected_window = cl as u32;
                            println!("  Context: {cl} tokens");
                        }
                    }
                }
                true
            }
            Ok(resp) => {
                let status = resp.status().as_u16();
                println!("  ⚠ Cannot reach endpoint at {display_url} (HTTP {status})");
                if status == 404 && !base_url.contains("/v1") {
                    println!("  Tip: this URL has no /v1 path. Try {display_url}/v1.");
                } else {
                    println!("  Check that your model server is running and accessible.");
                }
                if status == 401 || status == 403 {
                    println!("  Got {status} — set `api_key` in config.toml or export OPENAI_API_KEY.");
                }
                false
            }
            Err(e) => {
                let err_msg = crate::security::redact_string(&e.to_string())
                    .replace(&base_url, &display_url);
                println!("  ⚠ Cannot reach endpoint at {display_url}: {err_msg}");
                println!("  Check that your model server is running and the URL is correct.");
                false
            }
        }
    } else {
        // Remote Ollama fix (upstream #59): prefer config.model.base_url over
        // localhost/OLLAMA_HOST, strip any trailing /v1, and carry auth headers.
        let host = base_url
            .trim_end_matches('/')
            .strip_suffix("/v1")
            .unwrap_or(base_url.trim_end_matches('/'));
        let display_host = redact_url_credentials(host);
        let tags_url = format!("{host}/api/tags");
        match client.get(&tags_url).headers(headers).send().await {
            Ok(resp) if resp.status().is_success() => {
                let data: serde_json::Value = resp.json().await.unwrap_or_default();
                let want = config.model.name.split(':').next().unwrap_or("");
                let has_model = data
                    .get("models")
                    .and_then(|m| m.as_array())
                    .map(|arr| {
                        arr.iter().any(|m| {
                            m.get("name").and_then(|n| n.as_str()).is_some_and(|n| n.contains(want))
                        })
                    })
                    .unwrap_or(false);
                if !has_model {
                    println!("  ⚠ Model \"{}\" not found on Ollama at {display_host}.", config.model.name);
                    println!("  Run: ollama pull {}", config.model.name);
                    return false;
                }
                true
            }
            Ok(resp) => {
                let status = resp.status().as_u16();
                println!("  ⚠ Ollama returned HTTP {status} from {display_host}/api/tags");
                false
            }
            Err(e) => {
                let err_msg = crate::security::redact_string(&e.to_string())
                    .replace(host, &display_host);
                println!("  ⚠ Cannot reach Ollama at {display_host}/api/tags: {err_msg}");
                false
            }
        }
    }
}

/// Resolve which API key, if any, would be used for the current provider.
pub fn resolve_api_key(config: &Config) -> Option<String> {
    config
        .model
        .api_key
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| env_str("OPENAI_API_KEY"))
        .or_else(|| env_str("ANTHROPIC_API_KEY"))
        .or_else(|| env_str("DEEPSEEK_API_KEY"))
        .or_else(|| env_str("OPENROUTER_API_KEY"))
}

/// Returns a stable map of provider → env-var name for diagnostic UI.
pub fn provider_env_map() -> HashMap<&'static str, &'static str> {
    let mut m = HashMap::new();
    m.insert("anthropic", "ANTHROPIC_API_KEY");
    m.insert("openai", "OPENAI_API_KEY");
    m.insert("deepseek", "DEEPSEEK_API_KEY");
    m
}

pub fn deps_ok() -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── normalize_base_url ───────────────────────────────────────────────

    #[test]
    fn normalize_empty_returns_default() {
        assert_eq!(normalize_base_url(""), "http://localhost:1234/v1");
        assert_eq!(normalize_base_url("   "), "http://localhost:1234/v1");
    }

    #[test]
    fn normalize_strips_trailing_slash() {
        assert_eq!(normalize_base_url("http://api.openai.com/"), "http://api.openai.com");
        assert_eq!(normalize_base_url("http://api.openai.com/v1/"), "http://api.openai.com/v1");
    }

    #[test]
    fn normalize_preserves_http_scheme() {
        assert_eq!(normalize_base_url("http://localhost:8080"), "http://localhost:8080");
        assert_eq!(normalize_base_url("https://api.example.com/v1"), "https://api.example.com/v1");
    }

    #[test]
    fn normalize_preserves_unix_scheme() {
        // Unix socket scheme is recognised — anti-regression for local proxies.
        assert_eq!(normalize_base_url("unix:///tmp/api.sock"), "unix:///tmp/api.sock");
    }

    #[test]
    fn normalize_adds_http_scheme_when_missing() {
        assert_eq!(normalize_base_url("localhost:8080"), "http://localhost:8080");
        assert_eq!(normalize_base_url("api.example.com/v1"), "http://api.example.com/v1");
    }

    // ── provider_env_map ─────────────────────────────────────────────────

    #[test]
    fn provider_env_map_covers_main_providers() {
        let m = provider_env_map();
        assert_eq!(m.get("openai").copied(), Some("OPENAI_API_KEY"));
        assert_eq!(m.get("anthropic").copied(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(m.get("deepseek").copied(), Some("DEEPSEEK_API_KEY"));
    }

    // ── build_auth_headers_for ──────────────────────────────────────────

    #[test]
    fn auth_headers_include_content_type() {
        let h = build_auth_headers_for(None, "http://localhost");
        assert_eq!(h.get(CONTENT_TYPE).unwrap(), "application/json");
    }

    #[test]
    fn auth_headers_include_bearer_when_api_key_provided() {
        let h = build_auth_headers_for(Some("sk-test123"), "http://localhost");
        let auth = h.get(AUTHORIZATION).unwrap().to_str().unwrap();
        assert_eq!(auth, "Bearer sk-test123");
    }

    #[test]
    fn auth_headers_omit_bearer_when_no_key_anywhere() {
        // Only assert if no env keys are set — otherwise env could provide one.
        if env_str("OPENAI_API_KEY").is_some() || env_str("ANTHROPIC_API_KEY").is_some()
            || env_str("DEEPSEEK_API_KEY").is_some() { return; }
        let h = build_auth_headers_for(None, "http://localhost");
        assert!(h.get(AUTHORIZATION).is_none(),
            "no key configured anywhere → no Authorization header");
    }

    #[test]
    fn auth_headers_add_openrouter_title() {
        let h = build_auth_headers_for(Some("x"), "https://openrouter.ai/api/v1");
        assert_eq!(h.get("X-Title").unwrap(), "itsy",
            "openrouter must get the X-Title courtesy header");
    }

    #[test]
    fn auth_headers_omit_openrouter_title_for_other_endpoints() {
        let h = build_auth_headers_for(Some("x"), "https://api.openai.com/v1");
        assert!(h.get("X-Title").is_none(),
            "non-openrouter endpoints must NOT get the X-Title header");
    }

    // ── Config migrations ──────────────────────────────────────────────────

    #[test]
    fn migration_already_current_is_noop() {
        let mut v: toml::Value = toml::from_str(&format!(r#"version = "{CURRENT_CONFIG_VERSION}""#)).unwrap();
        ConfigFile::apply_migrations(&mut v).unwrap();
        assert_eq!(v.get("version").and_then(|x| x.as_str()), Some(CURRENT_CONFIG_VERSION));
    }

    /// v1 file gets every new section added with empty-table defaults.
    /// Anti-regression: a missing section would break deserialisation.
    #[test]
    fn v1_to_v2_inserts_new_sections() {
        let mut v: toml::Value = toml::from_str(r#"
version = "1"
[model]
provider = "openai"
name = "test"
base_url = "x"
timeout = 60
[context]
max_budget_pct = 70
detected_window = 32768
working_memory_tokens = 8192
summary_threshold = 8000
[tools]
bash_timeout = 30
tool_routing = "direct"
web_browse = false
shell_persist = true
[tui]
show_token_usage = false
auto_approve = false
theme = "dark"
classic = false
[git]
auto_commit = false
"#).unwrap();
        ConfigFile::apply_migrations(&mut v).unwrap();
        assert_eq!(v.get("version").and_then(|x| x.as_str()), Some("2"));
        // All new sections present.
        for sec in ["limits", "security", "diff", "filetree", "snapshots", "code_graph",
                    "tests", "traces", "dedup", "evidence", "plugins", "diag"] {
            assert!(v.get(sec).is_some(),
                "v1→v2 must add section [{sec}]; got {v:?}");
        }
        // [tools] picked up shell_contain + rtk.
        let tools = v.get("tools").and_then(|x| x.as_table()).unwrap();
        assert_eq!(tools.get("shell_contain").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(tools.get("rtk").and_then(|x| x.as_bool()), Some(true));
    }

    /// v1 with already-present `shell_contain` / `rtk` is NOT overwritten —
    /// migration is additive only.
    #[test]
    fn v1_to_v2_preserves_existing_values() {
        let mut v: toml::Value = toml::from_str(r#"
version = "1"
[tools]
shell_contain = true
rtk = false
"#).unwrap();
        ConfigFile::apply_migrations(&mut v).unwrap();
        let tools = v.get("tools").and_then(|x| x.as_table()).unwrap();
        assert_eq!(tools.get("shell_contain").and_then(|x| x.as_bool()), Some(true),
            "existing value must be preserved");
        assert_eq!(tools.get("rtk").and_then(|x| x.as_bool()), Some(false));
    }

    /// v1 with existing [features] gets `bootstrap_max_chars` added.
    #[test]
    fn v1_to_v2_adds_bootstrap_max_to_features() {
        let mut v: toml::Value = toml::from_str(r#"
version = "1"
[features]
temp_adapt = true
"#).unwrap();
        ConfigFile::apply_migrations(&mut v).unwrap();
        let features = v.get("features").and_then(|x| x.as_table()).unwrap();
        assert_eq!(features.get("temp_adapt").and_then(|x| x.as_bool()), Some(true),
            "existing field must survive");
        assert_eq!(features.get("bootstrap_max_chars").and_then(|x| x.as_integer()), Some(4000));
    }

    /// Migration on a non-table root errors cleanly.
    #[test]
    fn migration_on_non_table_root_errors() {
        // Non-table root explicitly.
        let mut v = toml::Value::String("nope".into());
        let r = ConfigFile::apply_migrations(&mut v);
        // The first migration attempt will hit the non-table branch and bail.
        assert!(r.is_err());
    }

    /// Unknown version with no migration in the chain returns an error.
    #[test]
    fn unknown_version_returns_error() {
        let mut v: toml::Value = toml::from_str(r#"version = "999""#).unwrap();
        let err = ConfigFile::apply_migrations(&mut v).unwrap_err();
        let s = err.to_string();
        assert!(s.contains("999") || s.contains("no migration"),
            "must point at the unknown version; got: {s}");
    }

    /// Missing version defaults to "1" (assumes old file).
    #[test]
    fn missing_version_assumed_v1() {
        let mut v: toml::Value = toml::from_str("# empty\n[tools]\nbash_timeout = 30\n").unwrap();
        ConfigFile::apply_migrations(&mut v).unwrap();
        assert_eq!(v.get("version").and_then(|x| x.as_str()), Some(CURRENT_CONFIG_VERSION),
            "no-version file must be migrated to current");
    }

    // ── env_str ─────────────────────────────────────────────────────────────

    /// `env_str` returns None when env var is unset OR empty.
    /// Anti-regression: empty string from env shouldn't be treated as "set".
    #[test]
    fn env_str_treats_empty_as_unset() {
        // Use a name that's overwhelmingly unlikely to be set in any test env.
        let name = "ITSY_TEST_UNLIKELY_VAR_NAME_THAT_IS_NEVER_SET_999";
        assert!(env_str(name).is_none());
    }

    // ── resolve_api_key ────────────────────────────────────────────────────

    /// Without any env keys, the config's own api_key is used.
    #[test]
    fn resolve_api_key_uses_config_when_env_empty() {
        // Only assert when env is clean.
        if env_str("OPENAI_API_KEY").is_some()
            || env_str("ANTHROPIC_API_KEY").is_some()
            || env_str("DEEPSEEK_API_KEY").is_some() { return; }
        use crate::config::{
            ContextConfig, GitConfig, ModelConfig, ToolsConfig, TuiConfig,
        };
        let cfg = Config {
            model: ModelConfig {
                provider: "openai".into(),
                name: "x".into(),
                base_url: "http://localhost".into(),
                timeout: 60,
                api_key: Some("cfg-key".into()),
                temperature: None,
                seed: None,
            },
            context: ContextConfig { max_budget_pct: 70, detected_window: 32_768, working_memory_tokens: 8192, summary_threshold: 8000 },
            tools: ToolsConfig { bash_timeout: 30, tool_routing: "direct".into(), web_browse: false, shell_persist: true, shell_contain: false, rtk: true },
            tui: TuiConfig { show_token_usage: false, auto_approve: false, theme: "dark".into(), classic: false },
            git: GitConfig { auto_commit: false },
            features: Default::default(), models: None, limits: Default::default(),
            security: Default::default(), diff: Default::default(), filetree: Default::default(),
            snapshots: Default::default(), code_graph: Default::default(),
            tests: Default::default(), traces: Default::default(),
            telemetry: Default::default(),
            dedup: Default::default(),
            plugins: Default::default(), diag: Default::default(),
            updates: Default::default(),
            second_opinion: Default::default(),
        };
        assert_eq!(resolve_api_key(&cfg).as_deref(), Some("cfg-key"));
    }

    // ── default helper functions ───────────────────────────────────────────

    #[test]
    fn default_constants_have_sensible_values() {
        assert!(default_max_tool_calls_per_turn() >= 50, "must allow meaningful tool budget");
        assert!(!TelemetryConfig::default().enabled, "telemetry must default to OFF");
        assert!(!base_default_config().telemetry.enabled, "base config telemetry must default to OFF");
        assert!(default_request_timeout_ms() >= 10_000, "timeout must allow real network calls");
        assert!(default_diff_lines() >= 1);
        assert!(default_diff_ratio() > 0.0 && default_diff_ratio() <= 1.0);
        assert!(default_dedup_window() > 0);
        assert!(default_dedup_sim() > 0.0 && default_dedup_sim() <= 1.0);
    }

    #[test]
    fn normalize_base_url_appends_v1_for_known_local_ports() {
        assert_eq!(normalize_base_url("http://localhost:11434"), "http://localhost:11434/v1");
        assert_eq!(normalize_base_url("localhost:11434/"), "http://localhost:11434/v1");
        assert_eq!(normalize_base_url("http://127.0.0.1:1234"), "http://127.0.0.1:1234/v1");
        // Existing path is preserved untouched
        assert_eq!(normalize_base_url("http://localhost:11434/v1"), "http://localhost:11434/v1");
        assert_eq!(normalize_base_url("http://localhost:11434/api"), "http://localhost:11434/api");
        // Non-matching ports are untouched
        assert_eq!(normalize_base_url("https://api.openai.com/v1"), "https://api.openai.com/v1");
    }

    #[test]
    fn redact_url_credentials_strips_userinfo() {
        assert_eq!(
            redact_url_credentials("https://alice:s3cr3t@ollama.example.com:11434/v1"),
            "https://ollama.example.com:11434/v1"
        );
        assert_eq!(
            redact_url_credentials("http://localhost:8080/v1"),
            "http://localhost:8080/v1"
        );
    }

    #[test]
    fn build_auth_headers_prefers_explicit_key_and_supports_basic_auth() {
        let h_explicit = build_auth_headers_for(Some("explicit-key"), "https://user:pass@example.com/v1");
        assert_eq!(h_explicit.get(AUTHORIZATION).unwrap(), "Bearer explicit-key");

        let h_basic = build_auth_headers_for(None, "https://alice:secret@ollama.example.com/v1");
        // base64("alice:secret") == "YWxpY2U6c2VjcmV0"
        assert_eq!(h_basic.get(AUTHORIZATION).unwrap(), "Basic YWxpY2U6c2VjcmV0");
    }

    #[test]
    fn partial_toml_sections_deserialize_with_defaults() {
        let raw = r#"
version = "2"
[model]
name = "qwen3-coder"
[context]
max_budget_pct = 80
[tui]
theme = "light"
"#;
        let parsed: ConfigFile = toml::from_str(raw).expect("partial TOML should deserialize");
        assert_eq!(parsed.model.as_ref().unwrap().name, "qwen3-coder");
        assert_eq!(parsed.context.as_ref().unwrap().max_budget_pct, 80);
        assert_eq!(parsed.tui.as_ref().unwrap().theme, "light");
    }

    #[test]
    fn second_opinion_resolved_api_key_is_origin_scoped() {
        let mut cfg = load_config(&Flags::default());
        cfg.model.base_url = "https://api.openai.com/v1".into();
        cfg.model.api_key = Some("sk-primary-secret".into());

        // Same endpoint (default fallback) -> forwards primary key.
        cfg.second_opinion.endpoint = None;
        assert_eq!(cfg.second_opinion.resolved_api_key(&cfg), Some("sk-primary-secret"));

        // Explicit same origin (different path / explicit default port) -> forwards primary key.
        cfg.second_opinion.endpoint = Some("https://api.openai.com:443/v1/extra".into());
        assert_eq!(cfg.second_opinion.resolved_api_key(&cfg), Some("sk-primary-secret"));

        // Different host or port -> MUST NOT leak primary API key.
        cfg.second_opinion.endpoint = Some("http://127.0.0.1:11434/v1".into());
        assert_eq!(cfg.second_opinion.resolved_api_key(&cfg), None);

        cfg.second_opinion.endpoint = Some("https://openrouter.ai/api/v1".into());
        assert_eq!(cfg.second_opinion.resolved_api_key(&cfg), None);

        cfg.second_opinion.endpoint = Some("https://api.openai.com:8443/v1".into());
        assert_eq!(cfg.second_opinion.resolved_api_key(&cfg), None);
    }

    #[test]
    fn load_persisted_config_handles_missing_valid_v1_and_corrupt_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");

        // 1. Missing file returns defaults with existed = false.
        let (missing, existed) = load_persisted_config_state(&path).unwrap();
        assert!(!existed);
        assert_eq!(missing.tools.bash_timeout, 30);
        assert!(!missing.git.auto_commit);

        // 2. Existing v1 file migrates and preserves configured sections with existed = true.
        fs::write(
            &path,
            r#"
version = "1"
[model]
provider = "ollama"
name = "qwen3:8b"
baseUrl = "localhost:11434"
[tools]
bash_timeout = 75
shell_contain = true
"#,
        )
        .unwrap();
        let (migrated, existed) = load_persisted_config_state(&path).unwrap();
        assert!(existed);
        assert_eq!(migrated.model.provider, "ollama");
        assert_eq!(migrated.model.name, "qwen3:8b");
        assert_eq!(migrated.model.base_url, "http://localhost:11434/v1");
        assert_eq!(migrated.tools.bash_timeout, 75);
        assert!(migrated.tools.shell_contain);

        // 3. Corrupt TOML returns an error cleanly.
        fs::write(&path, "[[[not valid toml").unwrap();
        assert!(load_persisted_config(&path).is_err());
    }
}
