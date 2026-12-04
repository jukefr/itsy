//! Session bug-report recorder (`itsy record` and `/record`).
//!
//! Captures timestamped keystrokes, terminal resizes, rendered TUI frame
//! snapshots, LLM turns (tokens/latency/errors), tool calls, and environment
//! metadata into a single redacted JSON report suitable for attaching to
//! GitHub issues.

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use chrono::Utc;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::config::{redact_url_credentials, Config};
use crate::security::redact_string;

const FORMAT_VERSION: u32 = 1;
const MAX_RECORDED_EVENTS: usize = 20_000;
const MAX_FRAME_SNAPSHOTS: usize = 120;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentInfo {
    pub os: String,
    pub arch: String,
    pub term: Option<String>,
    pub colorterm: Option<String>,
    pub term_program: Option<String>,
    pub desktop: Option<String>,
    pub session_type: Option<String>,
    pub wayland: bool,
    pub x11: bool,
    pub hyprland: bool,
    pub shell: Option<String>,
    pub lang: Option<String>,
}

impl EnvironmentInfo {
    pub fn collect() -> Self {
        let non_empty = |key: &str| {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            term: non_empty("TERM"),
            colorterm: non_empty("COLORTERM"),
            term_program: non_empty("TERM_PROGRAM"),
            desktop: non_empty("XDG_CURRENT_DESKTOP"),
            session_type: non_empty("XDG_SESSION_TYPE"),
            wayland: std::env::var_os("WAYLAND_DISPLAY").is_some(),
            x11: std::env::var_os("DISPLAY").is_some(),
            hyprland: std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some(),
            shell: non_empty("SHELL"),
            lang: non_empty("LANG"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigSnapshot {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub context_window: u32,
    pub theme: String,
    pub tool_routing: String,
    pub thinking_budget: u32,
    pub auto_approve: bool,
    pub check_updates: bool,
}

impl ConfigSnapshot {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            provider: cfg.model.provider.clone(),
            base_url: redact_url_credentials(&cfg.model.base_url),
            model: cfg.model.name.clone(),
            context_window: cfg.context.detected_window,
            theme: cfg.tui.theme.clone(),
            tool_routing: cfg.tools.tool_routing.clone(),
            thinking_budget: cfg.features.thinking_budget,
            auto_approve: cfg.tui.auto_approve,
            check_updates: cfg.updates.check,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReportMeta {
    pub format_version: u32,
    pub itsy_version: String,
    pub started_at_unix_ms: u64,
    pub ended_at_unix_ms: u64,
    pub duration_ms: u64,
    pub include_content: bool,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    pub env: EnvironmentInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordEvent {
    pub t_ms: u64,
    #[serde(flatten)]
    pub kind: RecordEventKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RecordEventKind {
    SessionStart {
        cols: u16,
        rows: u16,
    },
    Resize {
        cols: u16,
        rows: u16,
    },
    Key {
        code: String,
        modifiers: String,
    },
    Paste {
        len: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    Action {
        action: String,
    },
    LlmTurn {
        model: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        duration_ms: u64,
        streaming: bool,
        tool_calls: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    ToolCall {
        name: String,
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        duration_ms: u64,
    },
    FrameSnapshot {
        cols: u16,
        rows: u16,
        cursor_x: u16,
        cursor_y: u16,
        lines: Vec<String>,
    },
    Note {
        text: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionReport {
    pub meta: ReportMeta,
    pub config: ConfigSnapshot,
    pub events: Vec<RecordEvent>,
}

#[derive(Debug, Clone)]
pub struct SavedReportInfo {
    pub path: PathBuf,
    pub duration_ms: u64,
    pub event_count: usize,
    pub include_content: bool,
    pub truncated: bool,
}

struct ActiveRecorder {
    output_path: PathBuf,
    started_at_unix_ms: u64,
    started_instant: Instant,
    include_content: bool,
    truncated: bool,
    frame_snapshots: usize,
    notes: Vec<String>,
    config: ConfigSnapshot,
    env: EnvironmentInfo,
    events: Vec<RecordEvent>,
}

impl ActiveRecorder {
    fn push(&mut self, kind: RecordEventKind) {
        if self.events.len() >= MAX_RECORDED_EVENTS {
            self.truncated = true;
            return;
        }
        let t_ms = self.started_instant.elapsed().as_millis() as u64;
        self.events.push(RecordEvent { t_ms, kind });
    }
}

static RECORDER: Lazy<Mutex<Option<ActiveRecorder>>> = Lazy::new(|| Mutex::new(None));

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn default_recordings_dir() -> PathBuf {
    crate::paths::recordings_dir()
}

pub fn default_report_path() -> PathBuf {
    let ts = Utc::now().format("%Y%m%d-%H%M%S");
    default_recordings_dir().join(format!("itsy-report-{ts}.json"))
}

pub fn is_recording() -> bool {
    RECORDER.lock().is_some()
}

pub fn active_path() -> Option<PathBuf> {
    RECORDER.lock().as_ref().map(|r| r.output_path.clone())
}

/// Start recording the current session into `output_path` (or the default path
/// under `~/.config/itsy/recordings/`).
pub fn start(
    cfg: &Config,
    output_path: Option<PathBuf>,
    note: Option<String>,
    include_content: bool,
) -> PathBuf {
    let path = output_path.unwrap_or_else(default_report_path);
    let mut rec = ActiveRecorder {
        output_path: path.clone(),
        started_at_unix_ms: now_unix_ms(),
        started_instant: Instant::now(),
        include_content,
        truncated: false,
        frame_snapshots: 0,
        notes: Vec::new(),
        config: ConfigSnapshot::from_config(cfg),
        env: EnvironmentInfo::collect(),
        events: Vec::with_capacity(256),
    };
    if let Some(n) = note.filter(|s| !s.trim().is_empty()) {
        let clean = redact_string(n.trim());
        rec.notes.push(clean.clone());
        rec.push(RecordEventKind::Note { text: clean });
    }
    *RECORDER.lock() = Some(rec);
    path
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
    }
    Ok(())
}

/// Stop recording and write the JSON bug report to disk (`0600` on Unix).
pub fn stop(note: Option<String>) -> Result<Option<SavedReportInfo>> {
    let Some(mut rec) = RECORDER.lock().take() else {
        return Ok(None);
    };
    if let Some(n) = note.filter(|s| !s.trim().is_empty()) {
        let clean = redact_string(n.trim());
        rec.notes.push(clean.clone());
        rec.push(RecordEventKind::Note { text: clean });
    }
    let ended_at_unix_ms = now_unix_ms();
    let duration_ms = rec.started_instant.elapsed().as_millis() as u64;
    let event_count = rec.events.len();
    let include_content = rec.include_content;
    let truncated = rec.truncated;
    let path = rec.output_path.clone();

    let report = SessionReport {
        meta: ReportMeta {
            format_version: FORMAT_VERSION,
            itsy_version: env!("CARGO_PKG_VERSION").to_string(),
            started_at_unix_ms: rec.started_at_unix_ms,
            ended_at_unix_ms,
            duration_ms,
            include_content,
            truncated,
            notes: rec.notes,
            env: rec.env,
        },
        config: rec.config,
        events: rec.events,
    };

    ensure_parent_dir(&path)?;
    let json = serde_json::to_string_pretty(&report).context("failed to serialize report")?;
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&path)
            .with_context(|| format!("failed to open {}", path.display()))?;
        f.write_all(json.as_bytes())
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }

    Ok(Some(SavedReportInfo {
        path,
        duration_ms,
        event_count,
        include_content,
        truncated,
    }))
}

pub fn add_note(text: &str) -> bool {
    let mut guard = RECORDER.lock();
    let Some(rec) = guard.as_mut() else {
        return false;
    };
    let clean = redact_string(text.trim());
    if !clean.is_empty() {
        rec.notes.push(clean.clone());
        rec.push(RecordEventKind::Note { text: clean });
    }
    true
}

pub fn record_session_start(cols: u16, rows: u16) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        rec.push(RecordEventKind::SessionStart { cols, rows });
    }
}

pub fn record_resize(cols: u16, rows: u16) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        rec.push(RecordEventKind::Resize { cols, rows });
    }
}

pub fn record_key(code: String, modifiers: String) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        // When content redaction is active, keep modifier chords/special keys
        // while redacting plain typed characters so passwords/prompts never leak.
        let safe_code = if !rec.include_content
            && (modifiers == "NONE" || modifiers == "SHIFT")
            && code.starts_with("Char(")
        {
            "Char('*')".to_string()
        } else {
            code
        };
        rec.push(RecordEventKind::Key {
            code: safe_code,
            modifiers,
        });
    }
}

pub fn record_paste(text: &str) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        let len = text.len();
        let captured = if rec.include_content {
            Some(redact_string(&text.chars().take(500).collect::<String>()))
        } else {
            None
        };
        rec.push(RecordEventKind::Paste {
            len,
            text: captured,
        });
    }
}

pub fn record_action(action: impl Into<String>) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        rec.push(RecordEventKind::Action {
            action: redact_string(&action.into()),
        });
    }
}

pub fn record_llm_turn(
    model: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    duration_ms: u64,
    streaming: bool,
    tool_calls: usize,
    error: Option<String>,
) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        rec.push(RecordEventKind::LlmTurn {
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            duration_ms,
            streaming,
            tool_calls,
            error: error.map(|e| redact_string(&e)),
        });
    }
}

pub fn record_tool_call(name: &str, status: &str, summary: &str, duration_ms: u64) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        let summary_opt = if rec.include_content && !summary.is_empty() {
            Some(redact_string(&summary.chars().take(240).collect::<String>()))
        } else {
            None
        };
        rec.push(RecordEventKind::ToolCall {
            name: name.to_string(),
            status: status.to_string(),
            summary: summary_opt,
            duration_ms,
        });
    }
}

pub fn record_frame_snapshot(
    cols: u16,
    rows: u16,
    cursor_x: u16,
    cursor_y: u16,
    lines: Vec<String>,
) {
    if let Some(rec) = RECORDER.lock().as_mut() {
        if !rec.include_content || rec.frame_snapshots >= MAX_FRAME_SNAPSHOTS {
            return;
        }
        rec.frame_snapshots += 1;
        let clean_lines: Vec<String> = lines.into_iter().map(|l| redact_string(&l)).collect();
        rec.push(RecordEventKind::FrameSnapshot {
            cols,
            rows,
            cursor_x,
            cursor_y,
            lines: clean_lines,
        });
    }
}

/// List saved recording files under `~/.config/itsy/recordings/` (newest first).
pub fn list_saved_recordings() -> Vec<PathBuf> {
    let dir = default_recordings_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut files: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                return None;
            }
            let mtime = e
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(UNIX_EPOCH);
            Some((mtime, path))
        })
        .collect();
    files.sort_by_key(|a| std::cmp::Reverse(a.0));
    files.into_iter().map(|(_, p)| p).collect()
}

pub fn load_report(path: &Path) -> Result<SessionReport> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("failed to parse {}", path.display()))
}

/// Render a human-readable diagnostic summary + event timeline for GitHub issues.
pub fn format_report_summary(report: &SessionReport) -> String {
    let mut out = String::new();
    let m = &report.meta;
    let c = &report.config;
    let e = &m.env;

    out.push_str(&format!(
        "itsy session report (format v{}, itsy v{})\n",
        m.format_version, m.itsy_version
    ));
    out.push_str(&format!(
        "Duration: {:.2}s | Events: {} | Content: {}{}\n",
        m.duration_ms as f64 / 1000.0,
        report.events.len(),
        if m.include_content { "included" } else { "metadata-only" },
        if m.truncated { " (truncated)" } else { "" }
    ));
    out.push_str(&format!(
        "Config: provider={} model={} endpoint={} ctx={} theme={}\n",
        c.provider, c.model, c.base_url, c.context_window, c.theme
    ));
    out.push_str(&format!(
        "Env: {}/{} TERM={} COLORTERM={} DESKTOP={} WAYLAND={} HYPRLAND={}\n",
        e.os,
        e.arch,
        e.term.as_deref().unwrap_or("-"),
        e.colorterm.as_deref().unwrap_or("-"),
        e.desktop.as_deref().unwrap_or("-"),
        e.wayland,
        e.hyprland
    ));

    if !m.notes.is_empty() {
        out.push_str("\nNotes:\n");
        for n in &m.notes {
            out.push_str(&format!("  - {n}\n"));
        }
    }

    let mut keys = 0usize;
    let mut resizes = 0usize;
    let mut turns = 0usize;
    let mut tools = 0usize;
    let mut frames = 0usize;
    for ev in &report.events {
        match &ev.kind {
            RecordEventKind::Key { .. } => keys += 1,
            RecordEventKind::Resize { .. } => resizes += 1,
            RecordEventKind::LlmTurn { .. } => turns += 1,
            RecordEventKind::ToolCall { .. } => tools += 1,
            RecordEventKind::FrameSnapshot { .. } => frames += 1,
            _ => {}
        }
    }
    out.push_str(&format!(
        "\nCounts: keys={keys} resizes={resizes} llm_turns={turns} tools={tools} frames={frames}\n"
    ));

    out.push_str("\nTimeline (up to 60 key events):\n");
    let mut shown = 0usize;
    for ev in &report.events {
        let line = match &ev.kind {
            RecordEventKind::SessionStart { cols, rows } => {
                format!("start ({cols}x{rows})")
            }
            RecordEventKind::Resize { cols, rows } => format!("resize -> {cols}x{rows}"),
            RecordEventKind::Key { code, modifiers } => {
                if modifiers == "NONE" {
                    format!("key {code}")
                } else {
                    format!("key {modifiers}+{code}")
                }
            }
            RecordEventKind::Paste { len, .. } => format!("paste ({len} bytes)"),
            RecordEventKind::Action { action } => format!("action {action}"),
            RecordEventKind::LlmTurn {
                model,
                prompt_tokens,
                completion_tokens,
                duration_ms,
                streaming,
                tool_calls,
                error,
            } => format!(
                "llm({model}, stream={streaming}) pt={prompt_tokens} ct={completion_tokens} tc={tool_calls} {duration_ms}ms{}",
                error.as_deref().map(|e| format!(" err={e}")).unwrap_or_default()
            ),
            RecordEventKind::ToolCall {
                name,
                status,
                summary,
                duration_ms,
            } => format!(
                "tool {name} [{status}] {duration_ms}ms{}",
                summary.as_deref().map(|s| format!(" {s}")).unwrap_or_default()
            ),
            RecordEventKind::FrameSnapshot {
                cols,
                rows,
                cursor_x,
                cursor_y,
                ..
            } => format!("frame {cols}x{rows} cursor=({cursor_x},{cursor_y})"),
            RecordEventKind::Note { text } => format!("note: {text}"),
        };
        out.push_str(&format!("  +{:>6}ms  {line}\n", ev.t_ms));
        shown += 1;
        if shown >= 60 {
            let rem = report.events.len().saturating_sub(shown);
            if rem > 0 {
                out.push_str(&format!("  ... ({rem} more events)\n"));
            }
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialise tests that share the process-global `RECORDER` singleton.
    static RECORDER_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn record_round_trip_redacts_secrets_and_formats_summary() {
        let _guard = RECORDER_TEST_LOCK.lock();
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("report.json");
        let mut cfg = crate::config::load_config(&crate::config::Flags::default());
        cfg.model.provider = "ollama".into();
        cfg.model.name = "mimo-v2.6:latest".into();
        cfg.model.base_url = "http://user:secretpass@localhost:11434/v1".into();

        start(&cfg, Some(out_path.clone()), Some("testing ctrl+,".into()), true);
        assert!(is_recording());
        record_session_start(80, 24);
        record_key("Char(',')".into(), "CONTROL".into());
        record_action("open_config");
        record_llm_turn("mimo-v2.6:latest", 1200, 80, 420, true, 0, None);
        record_tool_call("read_file", "ok", "sk-1234567890abcdef1234567890abcdef", 4);
        let saved = stop(Some("done".into())).unwrap().expect("saved");
        assert!(!is_recording());
        assert_eq!(saved.path, out_path);

        let report = load_report(&out_path).unwrap();
        assert!(!report.config.base_url.contains("secretpass"));
        let summary = format_report_summary(&report);
        assert!(summary.contains("mimo-v2.6:latest"));
        assert!(summary.contains("CONTROL+Char(',')"));
        assert!(!summary.contains("sk-1234567890abcdef1234567890abcdef"));
    }

    #[test]
    fn no_content_mode_omits_frame_snapshots_and_plain_chars() {
        let _guard = RECORDER_TEST_LOCK.lock();
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("meta.json");
        let cfg = crate::config::load_config(&crate::config::Flags::default());

        start(&cfg, Some(out_path.clone()), None, false);
        record_key("Char('a')".into(), "NONE".into());
        record_key("Char('A')".into(), "SHIFT".into());
        record_key("Char('!')".into(), "SHIFT".into());
        record_key("Char(',')".into(), "CONTROL".into());
        record_frame_snapshot(80, 24, 2, 20, vec!["secret line".into()]);
        let _ = stop(None).unwrap();

        let report = load_report(&out_path).unwrap();
        let json = serde_json::to_string(&report).unwrap();
        assert!(!json.contains("secret line"));
        assert!(!json.contains("Char('a')"));
        assert!(!json.contains("Char('A')"), "SHIFT-typed uppercase must be redacted: {json}");
        assert!(!json.contains("Char('!')"), "SHIFT-typed symbols must be redacted: {json}");
        assert!(json.contains("Char('*')"));
        assert!(json.contains("CONTROL"));
    }

    #[test]
    fn ensure_parent_dir_handles_relative_filename_without_parent() {
        // Path::new("report.json").parent() is Some("") which used to fail
        // std::fs::create_dir_all("") with NotFound.
        ensure_parent_dir(Path::new("report.json")).expect("empty parent must succeed");
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a/b/report.json");
        ensure_parent_dir(&nested).expect("nested parent must be created");
        assert!(dir.path().join("a/b").is_dir());
    }
}
