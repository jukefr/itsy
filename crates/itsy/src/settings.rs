//! Centralised runtime settings.
//!
//! Every knob that used to be an `ITSY_*` env var now lives here. The
//! struct is built once at startup by merging:
//!
//!   CLI flags  (highest precedence — set by `clap` in `bin/itsy.rs`)
//! > config.toml (versioned, persisted under `~/.config/itsy/`)
//! > built-in defaults
//!
//! After [`init`] is called, the merged view is stored in a `OnceLock`
//! and every other module reads from [`get`] — there is no longer any
//! direct `std::env::var("ITSY_X")` lookup at runtime.
//!
//! The one exception is `ITSY_HOME` (see [`crate::paths`]) — it has to
//! resolve *before* we can read the config file, so the chicken-and-egg
//! forces us to keep it as an env var. Everything else is config + CLI.

use std::path::PathBuf;
use std::sync::OnceLock;

use parking_lot::{RwLock, RwLockReadGuard};

use crate::config::Config;

/// Global runtime settings. Populated once at startup; slash commands
/// like `/web on` can mutate fields at runtime via [`update`].
static SETTINGS: OnceLock<RwLock<Settings>> = OnceLock::new();

/// Merged settings derived from CLI + config.toml + defaults.
///
/// Add new fields here when you need a runtime knob. Do *not* read
/// from `std::env` directly — wire it through CLI / config + this
/// struct instead.
#[derive(Debug, Clone)]
pub struct Settings {
    // ── core ─────────────────────────────────────────────────────
    /// Verbose tool output (was `ITSY_VERBOSE`).
    pub verbose: bool,
    /// Picks a built-in model profile by name (was `ITSY_PROFILE`).
    pub profile: Option<String>,
    /// Print SIGTSTP debug info (was `ITSY_DEBUG_SIGTSTP`). Dev-only.
    pub debug_sigtstp: bool,

    // ── model name + endpoint (mirrors config.model.*) ──────────
    /// Default model name (was `ITSY_MODEL`).
    pub model_name: String,
    /// Provider identifier (e.g. `ollama`, `lmstudio`, `llamacpp`, `openai`, `anthropic`).
    pub provider: String,
    /// Endpoint base URL (was `ITSY_BASE_URL`).
    pub base_url: String,
    /// Optional explicit API key from `[model].api_key`.
    pub api_key: Option<String>,
    /// Optional "strong" model name for higher-quality tiers
    /// (was `ITSY_MODEL_STRONG`). Falls back to `model_name` if unset.
    pub model_strong: Option<String>,

    // ── tool budgets ─────────────────────────────────────────────
    /// Hard cap on tool calls per single turn.
    pub max_tool_calls_per_turn: u32,
    /// Per-request chat-completion timeout in ms (was `ITSY_TIMEOUT_MS`).
    pub request_timeout_ms: u64,
    /// Bash command timeout in seconds (mirrors `config.tools.bash_timeout`).
    pub bash_timeout: u32,
    /// Persistent shell (was `ITSY_SHELL_PERSIST`).
    pub shell_persist: bool,
    /// Constrain shell cwd to project root (was `ITSY_SHELL_CONTAIN`).
    pub shell_contain: bool,
    /// Tool routing mode: "direct" / "two_stage" / "auto" (was `ITSY_TOOL_ROUTING`).
    pub tool_routing: String,
    /// Reasoning-format toolkit (was `ITSY_RTK`). Set false to disable.
    pub rtk: bool,

    // ── model ────────────────────────────────────────────────────
    /// Hard cap on max_tokens in chat requests (was `ITSY_MAX_OUTPUT_TOKENS`).
    /// 0 = auto (thinking_budget + 4k headroom).
    pub max_output_tokens: u32,
    /// Reasoning-token budget per turn (was `ITSY_THINKING_BUDGET`).
    /// 0 = use per-task heuristic.
    pub thinking_budget: u32,
    /// Optional explicit base sampling temperature (0.0–2.0). `None` = adaptive/default.
    pub temperature: Option<f64>,
    /// Optional RNG seed forwarded in OpenAI-compatible chat requests.
    pub seed: Option<u64>,

    // ── context ──────────────────────────────────────────────────
    /// Detected context window (auto-detected from /props, fallback to configured).
    pub detected_window: u32,
    /// Maximum budget percentage of the context window to use.
    pub max_budget_pct: u32,

    // ── features (mirrors config.features) ───────────────────────
    pub snapshot: bool,
    pub snapshot_auto_rollback: bool,
    pub write_guard: bool,
    pub bootstrap: bool,
    pub bootstrap_max_chars: usize,
    pub temp_adapt: bool,
    pub clarifier: bool,
    pub error_diagnosis: bool,
    pub validate_edits: bool,
    pub context_retrieval: bool,

    // ── tui ──────────────────────────────────────────────────────
    pub auto_approve: bool,
    pub tui_classic: bool,

    // ── git ──────────────────────────────────────────────────────
    pub auto_commit: bool,

    // ── security / network ──────────────────────────────────────
    /// Allow read/write tools to touch absolute paths outside the
    /// project root (was `ITSY_ALLOW_OUTSIDE_PATHS`). Sensitive-path
    /// patterns are still blocked.
    pub allow_outside_paths: bool,
    /// Allow `web_fetch` to hit public internet endpoints (was
    /// `ITSY_ALLOW_PUBLIC_ENDPOINTS`).
    pub allow_public_endpoints: bool,
    /// Respect robots.txt for `web_fetch` (was `ITSY_WEB_RESPECT_ROBOTS`).
    pub web_respect_robots: bool,
    /// Enable web_browse / web_fetch tools (was `ITSY_WEB_BROWSE`).
    pub web_browse: bool,
    /// SearxNG instance for web_search (was `ITSY_SEARX_URL`).
    pub searx_url: Option<String>,

    // ── diff tracker (was ITSY_DIFF_*) ──────────────────────────
    pub diff_context: bool,
    pub diff_context_lines: usize,
    pub diff_max_ratio: f64,
    pub diff_ttl_minutes: u64,

    // ── file-tree tool (was ITSY_FILETREE_*) ────────────────────
    pub filetree_max: usize,
    pub filetree_sort_mtime: bool,

    // ── snapshots (was ITSY_SNAPSHOT_DIR) ───────────────────────
    pub snapshot_dir: Option<PathBuf>,

    // ── code graph (was ITSY_CODEGRAPH_*) ───────────────────────
    pub codegraph_db: Option<PathBuf>,
    pub codegraph_disable: bool,

    // ── test runner (was ITSY_TEST_*) ───────────────────────────
    pub test_disable: bool,
    pub test_runner: Option<String>,

    // ── traces (was ITSY_TRACES_DISABLE) ────────────────────────
    pub traces_disable: bool,

    // ── telemetry (strictly opt-in, local-only, anonymised) ─────
    pub telemetry_enabled: bool,

    // ── dedup (was ITSY_DEDUP_*) ────────────────────────────────
    pub dedup_enabled: bool,
    pub dedup_window: usize,
    pub dedup_ttl_secs: u64,
    pub dedup_soft: bool,
    pub dedup_similarity: f64,
    pub dedup_noisy_extra: Vec<String>,

    // ── plugins (was ITSY_PLUGINS, ITSY_PLUGIN_TIMEOUT_SECS) ────
    pub plugins_spec: Option<String>,
    pub plugin_timeout_secs: u64,
    /// Opt-in gate for project-local `<cwd>/.itsy/plugins/` (default false).
    pub plugins_allow_project: bool,

    // ── updates ──────────────────────────────────────────────────
    pub check_updates: bool,
}

impl Settings {
    /// Defaults that mirror what the legacy env-var lookups returned
    /// when the var was unset. Anything tuned during the
    /// terminal-bench fixes (e.g. `max_tool_calls_per_turn = 250`,
    /// `allow_outside_paths = true`) lives here.
    pub fn defaults() -> Self {
        Self {
            verbose: false,
            profile: None,
            debug_sigtstp: false,

            model_name: String::new(),
            provider: "openai".into(),
            base_url: "http://localhost:1234/v1".into(),
            api_key: None,
            model_strong: None,

            max_tool_calls_per_turn: 250,
            request_timeout_ms: 120_000,
            bash_timeout: 30,
            shell_persist: true,
            shell_contain: false,
            tool_routing: "auto".into(),
            rtk: true,

            max_output_tokens: 0,
            thinking_budget: 0,
            temperature: None,
            seed: None,

            // ── context ──────────────────────────────────────────────
            detected_window: 0,
            max_budget_pct: 0,

            snapshot: true,
            snapshot_auto_rollback: true,
            write_guard: true,
            bootstrap: true,
            bootstrap_max_chars: 4000,
            temp_adapt: true,
            clarifier: false,
            error_diagnosis: false,
            validate_edits: false,
            context_retrieval: true,

            auto_approve: false,
            tui_classic: false,

            auto_commit: false,

            allow_outside_paths: true,
            allow_public_endpoints: false,
            web_respect_robots: false,
            web_browse: false,
            searx_url: None,

            diff_context: false,
            diff_context_lines: 3,
            diff_max_ratio: 0.5,
            diff_ttl_minutes: 30,

            filetree_max: 200,
            filetree_sort_mtime: false,

            snapshot_dir: None,

            codegraph_db: None,
            codegraph_disable: false,

            test_disable: false,
            test_runner: None,

            traces_disable: false,
            telemetry_enabled: false,

            dedup_enabled: true,
            dedup_window: 5,
            dedup_ttl_secs: 30,
            dedup_soft: false,
            dedup_similarity: 0.92,
            dedup_noisy_extra: Vec::new(),

            plugins_spec: None,
            plugin_timeout_secs: 30,
            plugins_allow_project: false,
            check_updates: true,
        }
    }

    /// Populate from a parsed [`Config`]. Each field in `Config` (or one
    /// of its sub-structs) corresponds to a Settings field; anything not
    /// represented in the config schema stays at its default.
    pub fn from_config(cfg: &Config) -> Self {
        let mut s = Self::defaults();
        s.model_name = cfg.model.name.clone();
        s.provider = cfg.model.provider.clone();
        s.base_url = cfg.model.base_url.clone();
        s.api_key = cfg.model.api_key.clone();
        s.temperature = cfg.model.temperature;
        s.seed = cfg.model.seed;
        s.model_strong = cfg.models.as_ref().map(|m| m.strong.clone());
        s.detected_window = cfg.context.detected_window;
        s.max_budget_pct = cfg.context.max_budget_pct;
        s.bash_timeout = cfg.tools.bash_timeout;
        s.tool_routing = cfg.tools.tool_routing.clone();
        s.shell_persist = cfg.tools.shell_persist;
        s.web_browse = cfg.tools.web_browse;
        s.auto_approve = cfg.tui.auto_approve;
        s.tui_classic = cfg.tui.classic;
        s.auto_commit = cfg.git.auto_commit;
        s.snapshot = cfg.features.snapshot;
        s.snapshot_auto_rollback = cfg.features.snapshot_auto_rollback;
        s.write_guard = cfg.features.write_guard;
        s.bootstrap = cfg.features.bootstrap;
        s.temp_adapt = cfg.features.temp_adapt;
        s.thinking_budget = cfg.features.thinking_budget;
        s.clarifier = cfg.features.clarifier;
        s.error_diagnosis = cfg.features.error_diagnosis;
        s.validate_edits = cfg.features.validate_edits;
        s.context_retrieval = cfg.features.context_retrieval;
        s
    }
}

impl Settings {
    /// Apply a dotted-path `--set key=value` override. Returns
    /// `Err(message)` if the path doesn't match a known field or the
    /// value can't be parsed. Used by the CLI's repeatable `--set`
    /// flag — see `Cli::set_overrides`.
    pub fn apply_set_override(&mut self, key: &str, value: &str) -> Result<(), String> {
        // Helpers for parsing.
        fn parse_bool(v: &str) -> Result<bool, String> {
            match v.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" => Ok(false),
                _ => Err(format!("expected boolean, got `{v}`")),
            }
        }
        fn parse_u32(v: &str) -> Result<u32, String> {
            v.parse().map_err(|e: std::num::ParseIntError| e.to_string())
        }
        fn parse_u64(v: &str) -> Result<u64, String> {
            v.parse().map_err(|e: std::num::ParseIntError| e.to_string())
        }
        fn parse_usize(v: &str) -> Result<usize, String> {
            v.parse().map_err(|e: std::num::ParseIntError| e.to_string())
        }
        fn parse_f64(v: &str) -> Result<f64, String> {
            v.parse().map_err(|e: std::num::ParseFloatError| e.to_string())
        }

        match key {
            // core / diag
            "diag.verbose" | "verbose" => self.verbose = parse_bool(value)?,
            "diag.profile" | "profile" => self.profile = Some(value.to_string()),
            "diag.debug_sigtstp" | "debug_sigtstp" => self.debug_sigtstp = parse_bool(value)?,

            // tool budgets / limits
            "limits.max_tool_calls_per_turn" | "max_tool_calls_per_turn" => {
                self.max_tool_calls_per_turn = parse_u32(value)?;
            }
            "limits.request_timeout_ms" | "request_timeout_ms" => {
                self.request_timeout_ms = parse_u64(value)?;
            }
            "tools.bash_timeout" | "bash_timeout" => self.bash_timeout = parse_u32(value)?,
            "tools.shell_persist" | "shell_persist" => self.shell_persist = parse_bool(value)?,
            "tools.shell_contain" | "shell_contain" => self.shell_contain = parse_bool(value)?,
            "tools.tool_routing" | "tool_routing" => self.tool_routing = value.to_string(),
            "tools.rtk" | "rtk" => self.rtk = parse_bool(value)?,

            // model / context
            "model.name" | "model" => self.model_name = value.to_string(),
            "model.provider" | "provider" => self.provider = value.to_string(),
            "model.base_url" | "base_url" => {
                self.base_url = crate::config::normalize_base_url(value);
            }
            "model.api_key" | "api_key" => {
                self.api_key = if value.is_empty() { None } else { Some(value.to_string()) };
            }
            "model.temperature" | "temperature" => {
                let v = value.trim().to_ascii_lowercase();
                if v.is_empty() || v == "none" || v == "auto" {
                    self.temperature = None;
                } else {
                    let t = parse_f64(&v)?;
                    if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                        return Err(format!("temperature must be between 0.0 and 2.0, got `{value}`"));
                    }
                    self.temperature = Some(t);
                }
            }
            "model.seed" | "seed" => {
                let v = value.trim().to_ascii_lowercase();
                if v.is_empty() || v == "none" || v == "auto" {
                    self.seed = None;
                } else {
                    self.seed = Some(parse_u64(&v)?);
                }
            }
            "context.detected_window" | "detected_window" => {
                self.detected_window = parse_u32(value)?;
            }
            "context.max_budget_pct" | "max_budget_pct" => {
                self.max_budget_pct = parse_u32(value)?;
            }
            "limits.max_output_tokens" | "max_output_tokens" => {
                self.max_output_tokens = parse_u32(value)?;
            }
            "features.thinking_budget" | "thinking_budget" => {
                self.thinking_budget = parse_u32(value)?;
            }

            // features
            "features.snapshot" | "snapshot" => self.snapshot = parse_bool(value)?,
            "features.snapshot_auto_rollback" => self.snapshot_auto_rollback = parse_bool(value)?,
            "features.write_guard" => self.write_guard = parse_bool(value)?,
            "features.bootstrap" | "bootstrap" => self.bootstrap = parse_bool(value)?,
            "features.bootstrap_max_chars" => self.bootstrap_max_chars = parse_usize(value)?,
            "features.temp_adapt" => self.temp_adapt = parse_bool(value)?,
            "features.clarifier" => self.clarifier = parse_bool(value)?,
            "features.error_diagnosis" => self.error_diagnosis = parse_bool(value)?,
            "features.validate_edits" => self.validate_edits = parse_bool(value)?,
            "features.context_retrieval" => self.context_retrieval = parse_bool(value)?,

            // tui
            "tui.auto_approve" | "auto_approve" => self.auto_approve = parse_bool(value)?,
            "tui.classic" => self.tui_classic = parse_bool(value)?,

            // git
            "git.auto_commit" | "auto_commit" => self.auto_commit = parse_bool(value)?,

            // security / network
            "security.allow_outside_paths" | "allow_outside_paths" => {
                self.allow_outside_paths = parse_bool(value)?;
            }
            "security.allow_public_endpoints" | "allow_public_endpoints" => {
                self.allow_public_endpoints = parse_bool(value)?;
            }
            "security.web_respect_robots" | "web_respect_robots" => {
                self.web_respect_robots = parse_bool(value)?;
            }
            "security.searx_url" | "searx_url" => self.searx_url = Some(value.to_string()),
            "tools.web_browse" | "web_browse" => self.web_browse = parse_bool(value)?,

            // diff
            "diff.context" => self.diff_context = parse_bool(value)?,
            "diff.context_lines" => self.diff_context_lines = parse_usize(value)?,
            "diff.max_ratio" => self.diff_max_ratio = parse_f64(value)?,
            "diff.ttl_minutes" => self.diff_ttl_minutes = parse_u64(value)?,

            // filetree
            "filetree.max" => self.filetree_max = parse_usize(value)?,
            "filetree.sort_mtime" => self.filetree_sort_mtime = parse_bool(value)?,

            // snapshots
            "snapshots.dir" => self.snapshot_dir = Some(PathBuf::from(value)),

            // code_graph
            "code_graph.db" => self.codegraph_db = Some(PathBuf::from(value)),
            "code_graph.disable" => self.codegraph_disable = parse_bool(value)?,

            // tests
            "tests.disable" => self.test_disable = parse_bool(value)?,
            "tests.runner" => self.test_runner = Some(value.to_string()),

            // traces
            "traces.disable" => self.traces_disable = parse_bool(value)?,

            // telemetry (opt-in, local-only, anonymised)
            "telemetry.enabled" => self.telemetry_enabled = parse_bool(value)?,

            // dedup
            "dedup.enabled" => self.dedup_enabled = parse_bool(value)?,
            "dedup.window" => self.dedup_window = parse_usize(value)?,
            "dedup.ttl_secs" => self.dedup_ttl_secs = parse_u64(value)?,
            "dedup.soft" => self.dedup_soft = parse_bool(value)?,
            "dedup.similarity" => self.dedup_similarity = parse_f64(value)?,
            "dedup.noisy_extra" => {
                self.dedup_noisy_extra = value
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }

            // plugins
            "plugins.spec" => self.plugins_spec = Some(value.to_string()),
            "plugins.timeout_secs" => self.plugin_timeout_secs = parse_u64(value)?,
            "plugins.allow_project" => self.plugins_allow_project = parse_bool(value)?,

            // updates
            "updates.check" | "check_updates" => self.check_updates = parse_bool(value)?,

            unknown => return Err(format!("unknown setting `{unknown}`")),
        }
        Ok(())
    }

    /// Reflect every setting in `self` back onto `cfg` so `session.shared.config`
    /// stays completely synchronized with CLI flags and `--set` overrides.
    pub fn apply_to_config(&self, cfg: &mut Config) {
        cfg.model.name = self.model_name.clone();
        cfg.model.provider = self.provider.clone();
        cfg.model.base_url = self.base_url.clone();
        cfg.model.api_key = self.api_key.clone();
        cfg.model.temperature = self.temperature;
        cfg.model.seed = self.seed;

        cfg.context.detected_window = self.detected_window;
        cfg.context.max_budget_pct = self.max_budget_pct;

        cfg.tools.bash_timeout = self.bash_timeout;
        cfg.tools.tool_routing = self.tool_routing.clone();
        cfg.tools.web_browse = self.web_browse;
        cfg.tools.shell_persist = self.shell_persist;
        cfg.tools.shell_contain = self.shell_contain;
        cfg.tools.rtk = self.rtk;

        cfg.tui.auto_approve = self.auto_approve;
        cfg.tui.classic = self.tui_classic;

        cfg.git.auto_commit = self.auto_commit;

        cfg.features.snapshot = self.snapshot;
        cfg.features.snapshot_auto_rollback = self.snapshot_auto_rollback;
        cfg.features.write_guard = self.write_guard;
        cfg.features.bootstrap = self.bootstrap;
        cfg.features.bootstrap_max_chars = self.bootstrap_max_chars;
        cfg.features.temp_adapt = self.temp_adapt;
        cfg.features.thinking_budget = self.thinking_budget;
        cfg.features.clarifier = self.clarifier;
        cfg.features.error_diagnosis = self.error_diagnosis;
        cfg.features.validate_edits = self.validate_edits;
        cfg.features.context_retrieval = self.context_retrieval;

        cfg.limits.max_tool_calls_per_turn = self.max_tool_calls_per_turn;
        cfg.limits.max_output_tokens = self.max_output_tokens;
        cfg.limits.request_timeout_ms = self.request_timeout_ms;

        cfg.security.allow_outside_paths = self.allow_outside_paths;
        cfg.security.allow_public_endpoints = self.allow_public_endpoints;
        cfg.security.web_respect_robots = self.web_respect_robots;
        cfg.security.searx_url = self.searx_url.clone();

        cfg.diff.context = self.diff_context;
        cfg.diff.context_lines = self.diff_context_lines;
        cfg.diff.max_ratio = self.diff_max_ratio;
        cfg.diff.ttl_minutes = self.diff_ttl_minutes;

        cfg.filetree.max = self.filetree_max;
        cfg.filetree.sort_mtime = self.filetree_sort_mtime;

        cfg.snapshots.dir = self.snapshot_dir.clone();

        cfg.code_graph.db = self.codegraph_db.clone();
        cfg.code_graph.disable = self.codegraph_disable;

        cfg.tests.disable = self.test_disable;
        cfg.tests.runner = self.test_runner.clone();

        cfg.traces.disable = self.traces_disable;
        cfg.telemetry.enabled = self.telemetry_enabled;

        cfg.dedup.enabled = self.dedup_enabled;
        cfg.dedup.window = self.dedup_window;
        cfg.dedup.ttl_secs = self.dedup_ttl_secs;
        cfg.dedup.soft = self.dedup_soft;
        cfg.dedup.similarity = self.dedup_similarity;
        cfg.dedup.noisy_extra = self.dedup_noisy_extra.clone();

        cfg.plugins.spec = self.plugins_spec.clone();
        cfg.plugins.timeout_secs = self.plugin_timeout_secs;
        cfg.plugins.allow_project = self.plugins_allow_project;

        cfg.diag.verbose = self.verbose;
        cfg.diag.profile = self.profile.clone();
        cfg.diag.debug_sigtstp = self.debug_sigtstp;

        cfg.updates.check = self.check_updates;
    }
}

/// Install the merged settings. Call exactly once at startup, before any
/// other module reads from [`get`]. A second call replaces the contents
/// (useful for tests).
pub fn init(s: Settings) {
    match SETTINGS.get() {
        Some(lock) => {
            *lock.write() = s;
        }
        None => {
            let _ = SETTINGS.set(RwLock::new(s));
        }
    }
}

fn slot() -> &'static RwLock<Settings> {
    SETTINGS.get_or_init(|| RwLock::new(Settings::defaults()))
}

/// Read the merged settings. Cheap: takes a read lock, which is
/// uncontended in steady state. Hold the guard only for as long as
/// needed (or `clone()` the field you need).
pub fn get() -> RwLockReadGuard<'static, Settings> {
    slot().read()
}

/// Snapshot a cloned `Settings` for callers that want owned data
/// without holding a lock guard.
pub fn snapshot() -> Settings {
    slot().read().clone()
}

/// Apply a mutation in-place. Used by slash commands like `/web on`
/// that flip a toggle at runtime.
pub fn update<F: FnOnce(&mut Settings)>(f: F) {
    let mut guard = slot().write();
    f(&mut guard);
}

/// Populate [`Settings`] from a `Config` and pull in the additional
/// sections that don't live in `Config`'s sub-structs (e.g. `[limits]`,
/// `[security]`, `[diff]`). Mirrors `Settings::from_config` plus the
/// freshly-added v2 sections.
pub fn from_full_config(cfg: &Config) -> Settings {
    let mut s = Settings::from_config(cfg);
    // limits: honor explicit [limits].request_timeout_ms; otherwise inherit
    // [model].timeout (seconds) so legacy configs keep their configured timeout.
    s.max_tool_calls_per_turn = cfg.limits.max_tool_calls_per_turn;
    s.max_output_tokens = cfg.limits.max_output_tokens;
    s.request_timeout_ms = if cfg.limits.request_timeout_ms != 120_000 {
        cfg.limits.request_timeout_ms
    } else if cfg.model.timeout > 0 {
        cfg.model.timeout.saturating_mul(1000)
    } else {
        cfg.limits.request_timeout_ms
    };
    // tools (the new fields)
    s.shell_contain = cfg.tools.shell_contain;
    s.rtk = cfg.tools.rtk;
    // features (the new field)
    s.bootstrap_max_chars = cfg.features.bootstrap_max_chars;
    // security
    s.allow_outside_paths = cfg.security.allow_outside_paths;
    s.allow_public_endpoints = cfg.security.allow_public_endpoints;
    s.web_respect_robots = cfg.security.web_respect_robots;
    s.searx_url = cfg.security.searx_url.clone();
    // diff
    s.diff_context = cfg.diff.context;
    s.diff_context_lines = cfg.diff.context_lines;
    s.diff_max_ratio = cfg.diff.max_ratio;
    s.diff_ttl_minutes = cfg.diff.ttl_minutes;
    // filetree
    s.filetree_max = cfg.filetree.max;
    s.filetree_sort_mtime = cfg.filetree.sort_mtime;
    // snapshots
    s.snapshot_dir = cfg.snapshots.dir.clone();
    // code_graph
    s.codegraph_db = cfg.code_graph.db.clone();
    s.codegraph_disable = cfg.code_graph.disable;
    // tests
    s.test_disable = cfg.tests.disable;
    s.test_runner = cfg.tests.runner.clone();
    // traces
    s.traces_disable = cfg.traces.disable;
    // telemetry
    s.telemetry_enabled = cfg.telemetry.enabled;
    // dedup
    s.dedup_enabled = cfg.dedup.enabled;
    s.dedup_window = cfg.dedup.window;
    s.dedup_ttl_secs = cfg.dedup.ttl_secs;
    s.dedup_soft = cfg.dedup.soft;
    s.dedup_similarity = cfg.dedup.similarity;
    s.dedup_noisy_extra = cfg.dedup.noisy_extra.clone();
    // plugins
    s.plugins_spec = cfg.plugins.spec.clone();
    s.plugin_timeout_secs = cfg.plugins.timeout_secs;
    s.plugins_allow_project = cfg.plugins.allow_project;
    // diag
    s.verbose = cfg.diag.verbose;
    s.profile = cfg.diag.profile.clone();
    s.debug_sigtstp = cfg.diag.debug_sigtstp;
    // tui
    s.tui_classic = cfg.tui.classic;
    // updates
    s.check_updates = cfg.updates.check;
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `defaults()` produces sensible values for all fields.
    #[test]
    fn defaults_have_sensible_values() {
        let d = Settings::defaults();
        assert!(d.max_tool_calls_per_turn >= 50, "default budget must be meaningful");
        assert!(d.request_timeout_ms >= 5_000, "default timeout must allow real network");
        assert!(d.bash_timeout >= 10, "default bash timeout must be reasonable");
        assert!(!d.telemetry_enabled, "telemetry must default to OFF");
        // The public-endpoints gate is OFF by default — anti-regression for the
        // SSRF default. (allow_outside_paths is intentionally true for now so
        // home-dir refs work; that's pinned by the next test.)
        assert!(!d.allow_public_endpoints, "default must refuse public endpoints");
        assert!(!d.web_browse, "web browsing off by default");
    }

    /// `allow_outside_paths` defaults to true — anti-regression: changing this
    /// to false would break `@~/...` home-dir references. If it's intentional
    /// to change, this test forces an explicit update.
    #[test]
    fn allow_outside_paths_default_pins_current_value() {
        assert!(Settings::defaults().allow_outside_paths,
            "default allow_outside_paths is true (home-dir refs depend on it)");
    }

    // ── apply_set_override: boolean parsing ────────────────────────────────

    #[test]
    fn override_bool_accepts_truthy_values() {
        for truthy in ["true", "TRUE", "1", "yes", "YES", "on", "On"] {
            let mut s = Settings::defaults();
            assert!(s.apply_set_override("verbose", truthy).is_ok(),
                "value {truthy:?} must parse as true");
            assert!(s.verbose, "verbose must be set to true for {truthy:?}");
        }
    }

    #[test]
    fn override_bool_accepts_falsy_values() {
        for falsy in ["false", "FALSE", "0", "no", "NO", "off", "Off"] {
            let mut s = Settings::defaults();
            s.verbose = true;
            assert!(s.apply_set_override("verbose", falsy).is_ok());
            assert!(!s.verbose, "verbose must be false for {falsy:?}");
        }
    }

    #[test]
    fn override_bool_rejects_garbage() {
        let mut s = Settings::defaults();
        let err = s.apply_set_override("verbose", "maybe").unwrap_err();
        assert!(err.contains("boolean"));
        // Original unchanged on error.
        assert!(!s.verbose);
    }

    // ── apply_set_override: integer parsing ────────────────────────────────

    #[test]
    fn override_u32_parses_decimal() {
        let mut s = Settings::defaults();
        s.apply_set_override("max_tool_calls_per_turn", "500").unwrap();
        assert_eq!(s.max_tool_calls_per_turn, 500);
    }

    #[test]
    fn override_u64_parses_decimal() {
        let mut s = Settings::defaults();
        s.apply_set_override("request_timeout_ms", "30000").unwrap();
        assert_eq!(s.request_timeout_ms, 30_000);
    }

    #[test]
    fn override_usize_parses_decimal() {
        let mut s = Settings::defaults();
        s.apply_set_override("filetree.max", "500").unwrap();
        assert_eq!(s.filetree_max, 500);
    }

    #[test]
    fn override_f64_parses_decimal() {
        let mut s = Settings::defaults();
        s.apply_set_override("diff.max_ratio", "0.75").unwrap();
        assert!((s.diff_max_ratio - 0.75).abs() < 1e-9);
    }

    #[test]
    fn override_int_rejects_non_numeric() {
        let mut s = Settings::defaults();
        assert!(s.apply_set_override("max_tool_calls_per_turn", "abc").is_err());
        assert!(s.apply_set_override("request_timeout_ms", "1.5").is_err());
    }

    // ── apply_set_override: dotted-path equivalence ─────────────────────────

    /// `security.allow_outside_paths` and bare `allow_outside_paths` both work.
    /// Anti-regression: removing the alias would silently break docs/scripts.
    #[test]
    fn override_dotted_and_bare_paths_equivalent() {
        let mut a = Settings::defaults();
        let mut b = Settings::defaults();
        a.apply_set_override("security.allow_outside_paths", "true").unwrap();
        b.apply_set_override("allow_outside_paths", "true").unwrap();
        assert_eq!(a.allow_outside_paths, b.allow_outside_paths);
        assert!(a.allow_outside_paths);
    }

    // ── apply_set_override: string fields ───────────────────────────────────

    #[test]
    fn override_string_field() {
        let mut s = Settings::defaults();
        s.apply_set_override("tool_routing", "two_stage").unwrap();
        assert_eq!(s.tool_routing, "two_stage");
    }

    #[test]
    fn override_optional_string_field() {
        let mut s = Settings::defaults();
        s.apply_set_override("profile", "qwen3-iq2").unwrap();
        assert_eq!(s.profile.as_deref(), Some("qwen3-iq2"));
    }

    /// PathBuf-typed field gets wrapped.
    #[test]
    fn override_path_field() {
        let mut s = Settings::defaults();
        s.apply_set_override("snapshots.dir", "/tmp/snaps").unwrap();
        assert_eq!(s.snapshot_dir.as_ref().unwrap(), &PathBuf::from("/tmp/snaps"));
    }

    /// Comma-separated list field parses correctly.
    #[test]
    fn override_csv_list_field() {
        let mut s = Settings::defaults();
        s.apply_set_override("dedup.noisy_extra", "foo, bar ,baz").unwrap();
        assert_eq!(s.dedup_noisy_extra, vec!["foo", "bar", "baz"]);
    }

    /// Unknown key returns a descriptive error.
    #[test]
    fn override_unknown_key_errors() {
        let mut s = Settings::defaults();
        let err = s.apply_set_override("nonexistent.key", "value").unwrap_err();
        assert!(err.contains("unknown setting"));
        assert!(err.contains("nonexistent.key"));
    }

    #[test]
    fn apply_to_config_syncs_all_overridden_sections() {
        let mut cfg = crate::config::load_config(&crate::config::Flags::default());
        let mut s = from_full_config(&cfg);
        s.apply_set_override("model", "m-override").unwrap();
        s.apply_set_override("features.validate_edits", "true").unwrap();
        s.apply_set_override("features.clarifier", "true").unwrap();
        s.apply_set_override("tools.bash_timeout", "77").unwrap();
        s.apply_set_override("tools.web_browse", "true").unwrap();
        s.apply_set_override("git.auto_commit", "true").unwrap();
        s.apply_set_override("tui.classic", "true").unwrap();
        s.apply_set_override("tui.auto_approve", "true").unwrap();
        s.apply_set_override("traces.disable", "true").unwrap();
        s.apply_set_override("security.allow_outside_paths", "false").unwrap();
        s.apply_set_override("updates.check", "false").unwrap();

        s.apply_to_config(&mut cfg);
        assert_eq!(cfg.model.name, "m-override");
        assert!(cfg.features.validate_edits);
        assert!(cfg.features.clarifier);
        assert_eq!(cfg.tools.bash_timeout, 77);
        assert!(cfg.tools.web_browse);
        assert!(cfg.git.auto_commit);
        assert!(cfg.tui.classic);
        assert!(cfg.tui.auto_approve);
        assert!(cfg.traces.disable);
        assert!(!cfg.security.allow_outside_paths);
        assert!(!cfg.updates.check);
    }

    #[test]
    fn override_temperature_and_seed_validate_and_sync() {
        let mut cfg = crate::config::load_config(&crate::config::Flags::default());
        let mut s = from_full_config(&cfg);
        assert_eq!(s.temperature, None);
        assert_eq!(s.seed, None);

        s.apply_set_override("temperature", "0").unwrap();
        s.apply_set_override("seed", "42").unwrap();
        assert_eq!(s.temperature, Some(0.0));
        assert_eq!(s.seed, Some(42));
        s.apply_to_config(&mut cfg);
        assert_eq!(cfg.model.temperature, Some(0.0));
        assert_eq!(cfg.model.seed, Some(42));

        assert!(s.apply_set_override("model.temperature", "-0.1").is_err());
        assert!(s.apply_set_override("model.temperature", "2.5").is_err());
        assert!(s.apply_set_override("model.seed", "not-a-number").is_err());

        s.apply_set_override("model.temperature", "auto").unwrap();
        s.apply_set_override("model.seed", "none").unwrap();
        assert_eq!(s.temperature, None);
        assert_eq!(s.seed, None);
    }
}
