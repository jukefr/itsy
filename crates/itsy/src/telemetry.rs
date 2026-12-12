//! Opt-in, local-only, strictly anonymised harness telemetry.
//!
//! Privacy guarantees:
//! - **Disabled by default** (`[telemetry].enabled = false`). When disabled,
//!   every `record_*` helper returns immediately and creates no directories or
//!   files.
//! - **Strictly local-only**: zero network calls, zero remote endpoints, zero
//!   external transmission. Writes append-only JSONL to disk only when the user
//!   explicitly opts in via `[telemetry].enabled = true` or
//!   `--set telemetry.enabled=true`.
//! - **Entirely anonymised**: records ONLY aggregate numeric measurements
//!   (token counts, cached token counts, server prefill/decode ms, wall ms,
//!   tool duration ms), closed categorical enums (finish reason, tool outcome
//!   bucket, harness signal kind), allowlisted built-in tool names (all
//!   MCP/plugin/custom tools map to `"external"`), and an ephemeral per-process
//!   salted repeat hash for command-thrash detection.
//! - **Never records**: prompts, completions, thinking text, code snippets,
//!   file contents, file paths, working directory names/hashes, usernames,
//!   hostnames, model names/URLs/endpoints, API keys, or command/tool arguments.
//!
//! Output path (when opted in):
//!   1. `/logs/agent/telemetry.jsonl` if `/logs/agent` exists (benchmark containers)
//!   2. `<config_dir>/telemetry/metrics-<UTC-YYYYMMDD>.jsonl` otherwise

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const SCHEMA_VERSION: u8 = 1;

static LLM_SEQ: AtomicU64 = AtomicU64::new(0);
static PROCESS_SALT: OnceLock<[u8; 32]> = OnceLock::new();
static SINK: Lazy<Mutex<Option<(PathBuf, File)>>> = Lazy::new(|| Mutex::new(None));

/// Allowlist of built-in `itsy` tool names. Any unknown, plugin, or MCP tool
/// name is collapsed to `"external"` so custom tool identifiers never leak.
const BUILTIN_TOOLS: &[&str] = &[
    "list_projects",
    "graph_search",
    "explain_symbol",
    "memory_load",
    "memory_remember",
    "memory_list",
    "memory_forget",
    "read_file",
    "read_original",
    "write_file",
    "append_file",
    "patch",
    "read_and_patch",
    "create_and_run",
    "find_and_read",
    "search_and_read",
    "run",
    "bash",
    "search",
    "find_files",
    "web_search",
    "web_fetch",
    "select_category",
    "create_file",
    "move_file",
    "delete_file",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReasonBucket {
    Stop,
    ToolCalls,
    Length,
    Other,
}

impl FinishReasonBucket {
    pub fn from_raw(raw: Option<&str>) -> Self {
        match raw.unwrap_or("") {
            "stop" => Self::Stop,
            "tool_calls" | "function_call" => Self::ToolCalls,
            "length" => Self::Length,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutcomeBucket {
    Ok,
    ToolError,
    ExitNonZero,
    Timeout,
    Blocked,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SignalKind {
    ThinkingBudgetOverflow,
    ThinkingDegenLoop,
    OutputDegenLoop,
    StreamStalled,
    CycleBlocked,
    StuckRecovery,
    StuckTurnEnded,
    BashStagnation,
    WorkspaceProgressNudge,
    PreCompletionNudge,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TelemetryEvent {
    LlmCall {
        v: u8,
        seq: u64,
        attempt: u32,
        prompt_tokens: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        cached_tokens: Option<u64>,
        completion_tokens: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill_ms: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        decode_ms: Option<f64>,
        wall_ms: u64,
        tool_call_count: u32,
        finish_reason: FinishReasonBucket,
    },
    ToolCall {
        v: u8,
        tool: String,
        duration_ms: u64,
        outcome: ToolOutcomeBucket,
        repeat_sig: String,
    },
    HarnessSignal {
        v: u8,
        kind: SignalKind,
    },
}

fn process_salt() -> &'static [u8; 32] {
    PROCESS_SALT.get_or_init(|| {
        let mut salt = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut salt);
        salt
    })
}

/// Map any tool name through the built-in allowlist; custom/MCP tools become `"external"`.
pub fn anonymise_tool_name(name: &str) -> &'static str {
    BUILTIN_TOOLS
        .iter()
        .copied()
        .find(|&allowed| allowed == name)
        .unwrap_or("external")
}

/// Compute a 16-hex-char ephemeral per-process salted digest for thrash detection.
/// Never reversible and never linkable across processes.
pub fn salted_repeat_sig(tool_name: &str, args: &Value, salt: &[u8; 32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(salt);
    hasher.update(b"\0");
    hasher.update(tool_name.as_bytes());
    hasher.update(b"\0");
    let canonical = serde_json::to_string(args).unwrap_or_default();
    hasher.update(canonical.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Classify a tool execution outcome into a closed categorical bucket without
/// keeping any command output, error text, or path.
pub fn classify_tool_outcome(result: &Value) -> ToolOutcomeBucket {
    let err = result.get("error").and_then(|v| v.as_str()).unwrap_or("");
    let out = result.get("output").and_then(|v| v.as_str()).unwrap_or("");
    let res = result.get("result").and_then(|v| v.as_str()).unwrap_or("");
    if err.contains("[LOOP DETECTED]")
        || err.contains("cycle-blocked")
        || res.contains("[LOOP DETECTED]")
        || res.contains("cycle-blocked")
    {
        return ToolOutcomeBucket::Blocked;
    }
    if err.contains("Timed out")
        || out.contains("Timed out (killed after")
        || res.contains("Timed out (killed after")
    {
        return ToolOutcomeBucket::Timeout;
    }
    if !err.is_empty() {
        if err.contains("Exit code") || err.contains("exit code") {
            return ToolOutcomeBucket::ExitNonZero;
        }
        return ToolOutcomeBucket::ToolError;
    }
    if let Some(code) = result.get("exit_code").and_then(|v| v.as_i64()) {
        if code != 0 {
            return ToolOutcomeBucket::ExitNonZero;
        }
    }
    ToolOutcomeBucket::Ok
}

/// Build an anonymised [`TelemetryEvent::LlmCall`] from an API response JSON value.
pub fn build_llm_call_event(response: &Value, attempt: u32, wall_ms: u64, seq: u64) -> TelemetryEvent {
    let prompt_tokens = response
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cached_tokens = response
        .pointer("/usage/prompt_tokens_details/cached_tokens")
        .and_then(|v| v.as_u64());
    let completion_tokens = response
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let prefill_ms = response
        .pointer("/timings/prompt_ms")
        .and_then(|v| v.as_f64());
    let decode_ms = response
        .pointer("/timings/predicted_ms")
        .and_then(|v| v.as_f64());
    let tool_call_count = response
        .pointer("/choices/0/message/tool_calls")
        .and_then(|v| v.as_array())
        .map(|a| a.len() as u32)
        .unwrap_or(0);
    let finish_reason = FinishReasonBucket::from_raw(
        response
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str()),
    );

    TelemetryEvent::LlmCall {
        v: SCHEMA_VERSION,
        seq,
        attempt,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        prefill_ms,
        decode_ms,
        wall_ms,
        tool_call_count,
        finish_reason,
    }
}

/// Build an anonymised [`TelemetryEvent::ToolCall`].
pub fn build_tool_call_event(
    tool_name: &str,
    args: &Value,
    result: &Value,
    duration_ms: u64,
    salt: &[u8; 32],
) -> TelemetryEvent {
    TelemetryEvent::ToolCall {
        v: SCHEMA_VERSION,
        tool: anonymise_tool_name(tool_name).to_string(),
        duration_ms,
        outcome: classify_tool_outcome(result),
        repeat_sig: salted_repeat_sig(tool_name, args, salt),
    }
}

pub fn is_enabled() -> bool {
    crate::settings::get().telemetry_enabled
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(2);
    let bench = PathBuf::from("/logs/agent");
    if bench.is_dir() {
        out.push(bench.join("telemetry.jsonl"));
    }
    let dir = crate::paths::telemetry_dir();
    let day = chrono::Utc::now().format("%Y%m%d");
    out.push(dir.join(format!("metrics-{day}.jsonl")));
    out
}

fn open_telemetry_file(path: &Path) -> Option<File> {
    if let Some(parent) = path.parent() {
        if !parent.is_dir() {
            std::fs::create_dir_all(parent).ok()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).ok()
}

pub fn write_event_to(event: &TelemetryEvent, writer: &mut impl Write) -> std::io::Result<()> {
    let mut line = serde_json::to_string(event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push('\n');
    // Single write_all call keeps <PIPE_BUF JSONL lines atomic under O_APPEND
    // when multiple itsy processes append concurrently.
    writer.write_all(line.as_bytes())?;
    writer.flush()
}

fn emit(event: TelemetryEvent) {
    if !is_enabled() {
        return;
    }
    let candidates = candidate_paths();
    let mut guard = SINK.lock();
    let already_open = guard
        .as_ref()
        .is_some_and(|(existing, _)| candidates.iter().any(|c| c == existing));
    if !already_open {
        *guard = candidates
            .into_iter()
            .find_map(|p| open_telemetry_file(&p).map(|f| (p, f)));
    }
    if let Some((_, file)) = guard.as_mut() {
        let _ = write_event_to(&event, file);
    }
}

#[cfg(test)]
fn reset_sink_for_test() {
    *SINK.lock() = None;
}

/// Record an anonymised LLM completion metrics event (no-op unless opted in).
pub fn record_llm_call(response: &Value, attempt: u32, wall_ms: u64) {
    if !is_enabled() {
        return;
    }
    let seq = LLM_SEQ.fetch_add(1, Ordering::Relaxed);
    emit(build_llm_call_event(response, attempt, wall_ms, seq));
}

/// Record an anonymised tool call metrics event (no-op unless opted in).
pub fn record_tool_call(tool_name: &str, args: &Value, result: &Value, duration_ms: u64) {
    if !is_enabled() {
        return;
    }
    emit(build_tool_call_event(
        tool_name,
        args,
        result,
        duration_ms,
        process_salt(),
    ));
}

/// Record an anonymised blocked tool call (loop/cycle/patch guard, no-op unless opted in).
pub fn record_tool_blocked(tool_name: &str, args: &Value) {
    if !is_enabled() {
        return;
    }
    emit(TelemetryEvent::ToolCall {
        v: SCHEMA_VERSION,
        tool: anonymise_tool_name(tool_name).to_string(),
        duration_ms: 0,
        outcome: ToolOutcomeBucket::Blocked,
        repeat_sig: salted_repeat_sig(tool_name, args, process_salt()),
    });
}

/// Record an anonymised harness guard/warning signal (no-op unless opted in).
pub fn record_signal(kind: SignalKind) {
    if !is_enabled() {
        return;
    }
    emit(TelemetryEvent::HarnessSignal {
        v: SCHEMA_VERSION,
        kind,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn telemetry_defaults_to_disabled_and_writes_nothing() {
        let lock = crate::paths::env_lock();
        let td = tempfile::tempdir().unwrap();
        let _home = crate::paths::ScopedEnvVar::set_locked("ITSY_HOME", td.path(), &lock);
        // Explicitly ensure default settings and config have telemetry OFF.
        let defaults = crate::settings::Settings::defaults();
        assert!(!defaults.telemetry_enabled, "telemetry MUST default to OFF");
        let cfg = crate::config::load_config(&crate::config::Flags::default());
        assert!(!cfg.telemetry.enabled, "Config telemetry MUST default to OFF");
    }

    #[test]
    fn telemetry_opt_in_writes_anonymised_jsonl_locally() {
        let lock = crate::paths::env_lock();
        let td = tempfile::tempdir().unwrap();
        let _home = crate::paths::ScopedEnvVar::set_locked("ITSY_HOME", td.path(), &lock);

        let prev = crate::settings::snapshot();
        crate::settings::update(|s| s.telemetry_enabled = true);
        record_llm_call(
            &json!({
                "choices": [{"finish_reason": "stop", "message": {"content": "secret reply"}}],
                "usage": {"prompt_tokens": 512, "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens": 32},
                "timings": {"prompt_ms": 12.0, "predicted_ms": 95.0}
            }),
            1,
            115,
        );
        crate::settings::init(prev);
        reset_sink_for_test();

        let dir = crate::paths::telemetry_dir();
        assert!(dir.is_dir(), "opted-in telemetry should create local telemetry dir");
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        assert_eq!(files.len(), 1);
        let content = std::fs::read_to_string(&files[0]).unwrap();
        assert!(content.contains("\"prompt_tokens\":512"));
        assert!(content.contains("\"cached_tokens\":400"));
        assert!(!content.contains("secret reply"));
    }

    #[test]
    fn telemetry_disabled_creates_zero_files_on_record_calls() {
        let lock = crate::paths::env_lock();
        let td = tempfile::tempdir().unwrap();
        let _home = crate::paths::ScopedEnvVar::set_locked("ITSY_HOME", td.path(), &lock);

        let prev = crate::settings::snapshot();
        crate::settings::update(|s| s.telemetry_enabled = false);

        record_llm_call(&json!({"usage": {"prompt_tokens": 100, "completion_tokens": 20}}), 1, 50);
        record_tool_call("bash", &json!({"command": "echo secret"}), &json!({"output": "ok"}), 5);
        record_signal(SignalKind::CycleBlocked);

        crate::settings::init(prev);

        assert!(
            !crate::paths::telemetry_dir().exists(),
            "disabled telemetry must never create telemetry directory or files"
        );
    }

    #[test]
    fn telemetry_events_contain_zero_pii_paths_prompts_or_args() {
        let salt = [0x42u8; 32];
        let sensitive_tokens = [
            "alice",
            "secret-corp-repo",
            "/home/alice/secret-corp-repo/creds.rs",
            "sk-live-supersecretapikey123456",
            "https://internal.corp.example/v1",
            "mimo-private-finetune",
            "my_custom_mcp_hr_payroll_tool",
            "DROP TABLE employees",
            "Fix the authentication bypass in creds.rs",
            "thinking about user password",
        ];

        let resp = json!({
            "model": "mimo-private-finetune",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "Fix the authentication bypass in creds.rs",
                    "reasoning_content": "thinking about user password",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": "{\"command\":\"cat /home/alice/secret-corp-repo/creds.rs\"}"}}
                    ]
                }
            }],
            "usage": {
                "prompt_tokens": 4200,
                "prompt_tokens_details": {"cached_tokens": 3900},
                "completion_tokens": 140
            },
            "timings": {"prompt_ms": 48.2, "predicted_ms": 312.5}
        });

        let ev_llm = build_llm_call_event(&resp, 1, 375, 0);
        let ev_tool_builtin = build_tool_call_event(
            "bash",
            &json!({
                "command": "curl -H 'Authorization: sk-live-supersecretapikey123456' https://internal.corp.example/v1",
                "path": "/home/alice/secret-corp-repo/creds.rs"
            }),
            &json!({"error": "Exit code 1: DROP TABLE employees"}),
            42,
            &salt,
        );
        let ev_tool_custom = build_tool_call_event(
            "my_custom_mcp_hr_payroll_tool",
            &json!({"user": "alice", "query": "DROP TABLE employees"}),
            &json!({"output": "alice payroll"}),
            15,
            &salt,
        );
        let ev_sig = TelemetryEvent::HarnessSignal {
            v: SCHEMA_VERSION,
            kind: SignalKind::WorkspaceProgressNudge,
        };

        let mut buf = Vec::new();
        for ev in [&ev_llm, &ev_tool_builtin, &ev_tool_custom, &ev_sig] {
            write_event_to(ev, &mut buf).unwrap();
        }
        let serialized = String::from_utf8(buf).unwrap();

        for secret in sensitive_tokens {
            assert!(
                !serialized.contains(secret),
                "anonymised telemetry leaked sensitive value `{secret}` in:\n{serialized}"
            );
        }

        // Verify custom MCP tool collapsed to "external" and numeric metrics survived.
        assert!(serialized.contains("\"tool\":\"external\""));
        assert!(serialized.contains("\"prompt_tokens\":4200"));
        assert!(serialized.contains("\"cached_tokens\":3900"));
        assert!(serialized.contains("\"prefill_ms\":48.2"));
        assert!(serialized.contains("\"decode_ms\":312.5"));
        assert!(serialized.contains("\"outcome\":\"exit_non_zero\""));
    }

    #[test]
    fn salted_repeat_sig_detects_duplicates_and_isolates_processes() {
        let salt_a = [0x11u8; 32];
        let salt_b = [0x22u8; 32];
        let args1 = json!({"command": "pytest -q"});
        let args2 = json!({"command": "pytest -v"});

        let sig1a = salted_repeat_sig("bash", &args1, &salt_a);
        let sig1a_dup = salted_repeat_sig("bash", &args1, &salt_a);
        let sig2a = salted_repeat_sig("bash", &args2, &salt_a);
        let sig1b = salted_repeat_sig("bash", &args1, &salt_b);

        assert_eq!(sig1a.len(), 16);
        assert_eq!(sig1a, sig1a_dup, "identical calls in same process must share repeat_sig");
        assert_ne!(sig1a, sig2a, "different args must produce distinct repeat_sig");
        assert_ne!(sig1a, sig1b, "different per-process salts must not correlate across runs");
    }

    #[cfg(unix)]
    #[test]
    fn opt_in_telemetry_file_created_with_0600_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("metrics-test.jsonl");
        let mut f = open_telemetry_file(&path).expect("open telemetry file");
        write_event_to(
            &TelemetryEvent::HarnessSignal {
                v: SCHEMA_VERSION,
                kind: SignalKind::StuckRecovery,
            },
            &mut f,
        )
        .unwrap();
        drop(f);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "telemetry file must be 0600; got {:o}", mode);
    }

    #[test]
    fn builtin_tools_allowlist_covers_all_defined_tools() {
        for tool in crate::tools::TOOLS
            .iter()
            .chain(crate::tools::COMPOUND_TOOLS.iter())
        {
            let name = tool
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .expect("tool schema has /function/name");
            assert_eq!(
                anonymise_tool_name(name),
                name,
                "built-in tool `{name}` must be listed in telemetry::BUILTIN_TOOLS"
            );
        }
        assert_eq!(anonymise_tool_name("select_category"), "select_category");
        assert_eq!(anonymise_tool_name("custom_mcp_secret"), "external");
    }

    #[test]
    fn write_event_to_uses_single_atomic_write_call() {
        struct CountingWriter {
            writes: usize,
            buf: Vec<u8>,
        }
        impl Write for CountingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut w = CountingWriter {
            writes: 0,
            buf: Vec::new(),
        };
        write_event_to(
            &TelemetryEvent::HarnessSignal {
                v: SCHEMA_VERSION,
                kind: SignalKind::CycleBlocked,
            },
            &mut w,
        )
        .unwrap();
        assert_eq!(
            w.writes, 1,
            "JSONL line + newline must be written in a single write() syscall for O_APPEND atomicity"
        );
        assert!(w.buf.ends_with(b"\n"));
        let parsed: TelemetryEvent = serde_json::from_slice(&w.buf).unwrap();
        assert_eq!(
            parsed,
            TelemetryEvent::HarnessSignal {
                v: SCHEMA_VERSION,
                kind: SignalKind::CycleBlocked
            }
        );
    }

    #[test]
    fn record_tool_blocked_emits_anonymised_blocked_event() {
        let lock = crate::paths::env_lock();
        let td = tempfile::tempdir().unwrap();
        let _home = crate::paths::ScopedEnvVar::set_locked("ITSY_HOME", td.path(), &lock);
        reset_sink_for_test();

        let prev = crate::settings::snapshot();
        crate::settings::update(|s| s.telemetry_enabled = true);
        record_tool_blocked(
            "my_private_mcp_tool",
            &json!({"path": "/home/alice/secret.key", "token": "sk-secret123456"}),
        );
        crate::settings::init(prev);
        reset_sink_for_test();

        let dir = crate::paths::telemetry_dir();
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        assert_eq!(files.len(), 1);
        let content = std::fs::read_to_string(&files[0]).unwrap();
        assert!(content.contains("\"outcome\":\"blocked\""));
        assert!(content.contains("\"tool\":\"external\""));
        assert!(!content.contains("my_private_mcp_tool"));
        assert!(!content.contains("/home/alice/secret.key"));
        assert!(!content.contains("sk-secret123456"));
    }

    #[cfg(unix)]
    #[test]
    fn telemetry_readonly_home_does_not_panic() {
        use std::os::unix::fs::PermissionsExt;
        let lock = crate::paths::env_lock();
        let td = tempfile::tempdir().unwrap();
        // Make ITSY_HOME read-only so telemetry/ subdir cannot be created.
        std::fs::set_permissions(td.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        let _home = crate::paths::ScopedEnvVar::set_locked("ITSY_HOME", td.path(), &lock);
        reset_sink_for_test();

        let prev = crate::settings::snapshot();
        crate::settings::update(|s| s.telemetry_enabled = true);
        record_signal(SignalKind::StuckRecovery);
        crate::settings::init(prev);
        reset_sink_for_test();

        // Restore perms so tempdir cleans up cleanly.
        std::fs::set_permissions(td.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
}
