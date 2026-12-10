//! Trace recorder — captures agent execution traces (tool calls, model
//! responses, validations) to `.itsy/traces/<id>.json` with redaction
//! applied. Supports replay, debugging, and trace-to-test generation.

use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::security::{redact_string, redact_value};

#[cfg(unix)]
const FILE_MODE: u32 = 0o600;
#[cfg(unix)]
const DIR_MODE: u32 = 0o700;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TraceStep {
    #[serde(rename = "tool_call")]
    ToolCall {
        name: String,
        args: Value,
        result: String,
        #[serde(rename = "durationMs")]
        duration_ms: u64,
        timestamp: u128,
    },
    #[serde(rename = "model_response")]
    ModelResponse {
        content: Option<String>,
        #[serde(rename = "toolCalls")]
        tool_calls: Option<Vec<ModelToolCall>>,
        timestamp: u128,
    },
    #[serde(rename = "validation")]
    Validation {
        #[serde(rename = "filePath")]
        file_path: String,
        passed: bool,
        errors: Vec<String>,
        timestamp: u128,
    },
    /// Snapshot of the request body about to be sent. Captures everything
    /// needed to re-run the call against a smarter model later.
    #[serde(rename = "chat_request")]
    ChatRequest {
        model: String,
        #[serde(rename = "messageCount")]
        message_count: usize,
        #[serde(rename = "toolCount")]
        tool_count: usize,
        #[serde(rename = "systemPrompt")]
        system_prompt: String,
        messages: Value,
        tools: Value,
        timestamp: u128,
    },
    /// Failure recorded inside the agent loop (chat-completion errors,
    /// classifier panics, escalation refusals, ...).
    #[serde(rename = "error")]
    Error {
        scope: String,
        message: String,
        timestamp: u128,
    },
    /// What the deterministic tool router + task classifier picked for
    /// this user message.
    #[serde(rename = "classification")]
    Classification {
        #[serde(rename = "taskType")]
        task_type: String,
        #[serde(rename = "toolCategory")]
        tool_category: Option<String>,
        confidence: f64,
        timestamp: u128,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelToolCall {
    pub name: String,
    pub args: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Tokens {
    pub prompt: u64,
    pub completion: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trace {
    pub id: String,
    pub model: String,
    pub prompt: String,
    #[serde(rename = "startedAt")]
    pub started_at: String,
    #[serde(rename = "endedAt", default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<String>,
    #[serde(rename = "durationMs", default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    pub steps: Vec<TraceStep>,
    pub tokens: Tokens,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceSummary {
    pub id: String,
    pub prompt: String,
    pub model: String,
    pub steps: usize,
    pub tokens: Tokens,
    #[serde(rename = "startedAt")]
    pub started_at: String,
    #[serde(rename = "durationMs", skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

pub struct TraceRecorder {
    pub workdir: PathBuf,
    pub traces_dir: PathBuf,
    pub current: Option<Trace>,
    pub recording: bool,
}

impl TraceRecorder {
    pub fn new(workdir: PathBuf) -> Self {
        let traces_dir = crate::paths::traces_dir(&workdir);
        Self { workdir, traces_dir, current: None, recording: false }
    }

    pub fn start(&mut self, prompt: &str, model: &str) -> String {
        let id = short_id();
        self.current = Some(Trace {
            id: id.clone(),
            model: model.to_string(),
            prompt: prompt.to_string(),
            started_at: Utc::now().to_rfc3339(),
            ended_at: None,
            duration_ms: None,
            steps: Vec::new(),
            tokens: Tokens::default(),
        });
        self.recording = true;
        id
    }

    pub fn record_tool_call(&mut self, name: &str, args: &Value, result: &Value, duration_ms: u64) {
        if !self.recording {
            return;
        }
        let safe_args = redact_value(args);
        let safe_result = match result {
            Value::String(s) => {
                let red = redact_string(s);
                truncate(&red, 2000)
            }
            other => truncate(&redact_value(other).to_string(), 2000),
        };
        let Some(trace) = self.current.as_mut() else { return };
        trace.steps.push(TraceStep::ToolCall {
            name: name.to_string(),
            args: safe_args,
            result: safe_result,
            duration_ms,
            timestamp: now_ms(),
        });
    }

    pub fn record_model_response(&mut self, content: Option<&str>, tool_calls: Option<&[Value]>) {
        if !self.recording {
            return;
        }
        let safe_content = content.map(|c| truncate(&redact_string(c), 1000));
        let safe_tools = tool_calls.map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let func = tc.get("function")?;
                    let name = func.get("name")?.as_str()?.to_string();
                    let args_raw = func.get("arguments")?;
                    let args = match args_raw {
                        Value::String(s) => redact_string(s),
                        other => redact_value(other).to_string(),
                    };
                    Some(ModelToolCall { name, args })
                })
                .collect::<Vec<_>>()
        });
        let Some(trace) = self.current.as_mut() else { return };
        trace.steps.push(TraceStep::ModelResponse {
            content: safe_content,
            tool_calls: safe_tools,
            timestamp: now_ms(),
        });
    }

    pub fn record_tokens(&mut self, prompt: u64, completion: u64) {
        if !self.recording {
            return;
        }
        if let Some(t) = self.current.as_mut() {
            t.tokens.prompt += prompt;
            t.tokens.completion += completion;
        }
    }

    pub fn record_validation(&mut self, file_path: &str, passed: bool, errors: &[String]) {
        if !self.recording {
            return;
        }
        let truncated_errors: Vec<String> = errors.iter().take(5).cloned().collect();
        if let Some(t) = self.current.as_mut() {
            t.steps.push(TraceStep::Validation {
                file_path: file_path.to_string(),
                passed,
                errors: truncated_errors,
                timestamp: now_ms(),
            });
        }
    }

    /// Capture a snapshot of the request body about to be sent. The
    /// `messages` and `tools` Values are redacted before being stored.
    pub fn record_chat_request(
        &mut self,
        model: &str,
        system_prompt: &str,
        messages: &Value,
        tools: &Value,
    ) {
        if !self.recording {
            return;
        }
        let msg_count = messages.as_array().map(|a| a.len()).unwrap_or(0);
        let tool_count = tools.as_array().map(|a| a.len()).unwrap_or(0);
        let messages_safe = redact_value(messages);
        let tools_safe = redact_value(tools);
        let system_safe = redact_string(system_prompt);
        if let Some(t) = self.current.as_mut() {
            t.steps.push(TraceStep::ChatRequest {
                model: model.to_string(),
                message_count: msg_count,
                tool_count,
                system_prompt: truncate(&system_safe, 8000),
                messages: messages_safe,
                tools: tools_safe,
                timestamp: now_ms(),
            });
        }
    }

    /// Record an internal error (chat-completion failure, classifier
    /// panic, escalation refusal, …) with a free-form `scope` label.
    pub fn record_error(&mut self, scope: &str, message: &str) {
        if !self.recording {
            return;
        }
        if let Some(t) = self.current.as_mut() {
            t.steps.push(TraceStep::Error {
                scope: scope.to_string(),
                message: truncate(&redact_string(message), 2000),
                timestamp: now_ms(),
            });
        }
    }

    /// Record the routing decision (task type, tool category, confidence).
    pub fn record_classification(
        &mut self,
        task_type: &str,
        tool_category: Option<&str>,
        confidence: f64,
    ) {
        if !self.recording {
            return;
        }
        if let Some(t) = self.current.as_mut() {
            t.steps.push(TraceStep::Classification {
                task_type: task_type.to_string(),
                tool_category: tool_category.map(String::from),
                confidence,
                timestamp: now_ms(),
            });
        }
    }

    pub fn stop(&mut self) -> Option<Trace> {
        if !self.recording {
            return None;
        }
        let mut trace = self.current.take()?;
        self.recording = false;
        let now = Utc::now();
        let started = chrono::DateTime::parse_from_rfc3339(&trace.started_at).ok().map(|d| d.timestamp_millis() as u64).unwrap_or(0);
        let ended = now.timestamp_millis() as u64;
        trace.ended_at = Some(now.to_rfc3339());
        trace.duration_ms = Some(ended.saturating_sub(started));
        trace.prompt = redact_string(&trace.prompt);

        if !self.traces_dir.exists() {
            let _ = fs::create_dir_all(&self.traces_dir);
            #[cfg(unix)]
            {
                let _ = fs::set_permissions(&self.traces_dir, fs::Permissions::from_mode(DIR_MODE));
            }
        }
        let id: String = trace.id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
        if id.is_empty() {
            return None;
        }
        let file_path = self.traces_dir.join(format!("{id}.json"));
        if !file_path.starts_with(&self.traces_dir) {
            return None;
        }
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = self.traces_dir.join(format!(
            "{id}.json.tmp.{}.{}.{}",
            std::process::id(),
            now_ms(),
            seq
        ));
        let body = serde_json::to_string_pretty(&trace).ok()?;
        let write_ok = {
            use std::io::Write;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(FILE_MODE);
            }
            opts.open(&tmp_path)
                .and_then(|mut f| f.write_all(body.as_bytes()))
                .is_ok()
        };
        if !write_ok {
            let _ = fs::remove_file(&tmp_path);
            return None;
        }
        if fs::rename(&tmp_path, &file_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return None;
        }
        #[cfg(unix)]
        {
            let _ = fs::set_permissions(&file_path, fs::Permissions::from_mode(FILE_MODE));
        }
        Some(trace)
    }

    pub fn list(&self) -> Vec<TraceSummary> {
        if !self.traces_dir.exists() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.traces_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(text) = fs::read_to_string(&path) {
                    if let Ok(trace) = serde_json::from_str::<Trace>(&text) {
                        let prompt_short: String = trace.prompt.chars().take(60).collect();
                        out.push(TraceSummary {
                            id: trace.id,
                            prompt: prompt_short,
                            model: trace.model,
                            steps: trace.steps.len(),
                            tokens: trace.tokens,
                            started_at: trace.started_at,
                            duration_ms: trace.duration_ms,
                        });
                    }
                }
            }
        }
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    pub fn load(&self, id: &str) -> Option<Trace> {
        if id.is_empty()
            || id.len() > 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return None;
        }
        let path = self.traces_dir.join(format!("{id}.json"));
        if !path.starts_with(&self.traces_dir) || !path.exists() {
            return None;
        }
        let text = fs::read_to_string(&path).ok()?;
        serde_json::from_str::<Trace>(&text).ok()
    }

    /// Generate a Jest-style test file from a trace. Mirrors the JS version's
    /// schema even though we don't actually run JS — useful for `/share` and
    /// for replay in CI.
    pub fn generate_test(&self, trace_id: &str) -> Option<String> {
        let trace = self.load(trace_id)?;
        let tool_steps: Vec<&TraceStep> = trace
            .steps
            .iter()
            .filter(|s| matches!(s, TraceStep::ToolCall { .. }))
            .collect();
        if tool_steps.is_empty() {
            return None;
        }
        let prompt_short_80: String = trace.prompt.chars().take(80).collect();
        let prompt_short_40: String = trace.prompt.chars().take(40).collect();
        let mut lines = vec![
            format!("// Auto-generated from trace {}", trace.id),
            format!("// Original prompt: \"{}\"", prompt_short_80.replace('"', "\\\"")),
            format!(
                "// Model: {} | Steps: {} | Tokens: {}",
                trace.model,
                trace.steps.len(),
                trace.tokens.prompt + trace.tokens.completion
            ),
            String::new(),
            "const { execSync } = require('child_process');".into(),
            "const fs = require('fs');".into(),
            "const path = require('path');".into(),
            String::new(),
            format!(
                "describe('Trace {}: {}', () => {{",
                trace.id,
                prompt_short_40.replace('\'', "\\'")
            ),
        ];
        for (i, step) in tool_steps.iter().enumerate() {
            let TraceStep::ToolCall { name, args, duration_ms, .. } = step else { continue };
            let args_v = if let Value::String(s) = args {
                serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
            } else {
                args.clone()
            };
            match name.as_str() {
                "write_file" | "patch" => {
                    let path_arg = args_v.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let path_short: String = path_arg.chars().take(30).collect();
                    lines.push(format!("  test('step {}: {} {}', () => {{", i + 1, name, path_short));
                    lines.push(format!("    // Tool: {} took {}ms", name, duration_ms));
                    if name == "write_file" {
                        let path_literal = serde_json::to_string(path_arg).unwrap_or_else(|_| "\"\"".into());
                        lines.push(format!("    const filePath = path.resolve({});", path_literal));
                        lines.push("    expect(fs.existsSync(filePath)).toBe(true);".into());
                    }
                    lines.push("  });".into());
                    lines.push(String::new());
                }
                "bash" => {
                    let cmd = args_v.get("command").and_then(|v| v.as_str()).unwrap_or("");
                    let cmd_short: String = cmd
                        .chars()
                        .take(40)
                        .collect::<String>()
                        .replace(['\'', '`', '\\', '\r', '\n'], " ");
                    let cmd_literal = serde_json::to_string(cmd).unwrap_or_default();
                    lines.push(format!("  test('step {}: bash {}', () => {{", i + 1, cmd_short));
                    lines.push(format!(
                        "    const result = execSync({}, {{ encoding: 'utf-8', timeout: 15000 }});",
                        cmd_literal
                    ));
                    lines.push("    expect(result).toBeDefined();".into());
                    lines.push("  });".into());
                    lines.push(String::new());
                }
                _ => {}
            }
        }
        lines.push("});".into());
        Some(lines.join("\n"))
    }
}

fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn short_id() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 4];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut out = String::with_capacity(8);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        let mut end = n;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s[..end].to_string()
    }
}

fn _unused(_p: &Path) {} // keep PermissionsExt import live on non-Unix builds

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp() -> tempfile::TempDir { tempfile::tempdir().unwrap() }

    /// `start` returns a non-empty ID and switches into recording mode.
    #[test]
    fn start_returns_id_and_enables_recording() {
        let dir = tmp();
        let mut r = TraceRecorder::new(dir.path().to_path_buf());
        assert!(!r.recording);
        assert!(r.current.is_none());
        let id = r.start("test prompt", "test-model");
        assert!(!id.is_empty());
        assert!(r.recording);
        let cur = r.current.as_ref().unwrap();
        assert_eq!(cur.prompt, "test prompt");
        assert_eq!(cur.model, "test-model");
        assert_eq!(cur.id, id);
    }

    /// Recording when not started is a no-op (doesn't panic).
    #[test]
    fn record_tool_call_before_start_is_noop() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        r.record_tool_call("bash", &serde_json::json!({}), &serde_json::json!({}), 5);
        assert!(r.current.is_none(), "no recording → no trace");
    }

    /// `record_tool_call` appends a step with the safe args + truncated result.
    #[test]
    fn record_tool_call_appends_step() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        let _id = r.start("p", "m");
        r.record_tool_call("bash", &serde_json::json!({"command":"ls"}),
            &serde_json::json!({"result":"file1\nfile2"}), 42);
        let cur = r.current.as_ref().unwrap();
        assert_eq!(cur.steps.len(), 1);
        match &cur.steps[0] {
            TraceStep::ToolCall { name, duration_ms, .. } => {
                assert_eq!(name, "bash");
                assert_eq!(*duration_ms, 42);
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    /// `record_tokens` accumulates token totals.
    #[test]
    fn record_tokens_accumulates() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        let _ = r.start("p", "m");
        r.record_tokens(100, 50);
        r.record_tokens(20, 10);
        let t = &r.current.as_ref().unwrap().tokens;
        assert_eq!(t.prompt, 120);
        assert_eq!(t.completion, 60);
    }

    /// `record_classification` only records when `recording` is true.
    #[test]
    fn record_classification_respects_recording_flag() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        // No start() — should be no-op.
        r.record_classification("coding", Some("plan"), 0.8);
        assert!(r.current.is_none());

        let _ = r.start("p", "m");
        r.record_classification("coding", Some("plan"), 0.8);
        let cur = r.current.as_ref().unwrap();
        assert_eq!(cur.steps.len(), 1);
    }

    /// `stop` finalises the trace (sets ended_at, duration_ms) and clears
    /// the recorder for the next session.
    #[test]
    fn stop_finalises_trace_and_clears_state() {
        let dir = tmp();
        let mut r = TraceRecorder::new(dir.path().to_path_buf());
        let _ = r.start("p", "m");
        std::thread::sleep(std::time::Duration::from_millis(5));
        let trace = r.stop().expect("must return the finalised trace");
        assert!(trace.ended_at.is_some());
        assert!(trace.duration_ms.is_some());
        assert!(trace.duration_ms.unwrap() >= 1, "expected non-trivial duration");
        assert!(!r.recording);
        assert!(r.current.is_none());
    }

    /// `stop` when not recording returns None.
    #[test]
    fn stop_without_start_returns_none() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        assert!(r.stop().is_none());
    }

    /// Pure helpers — truncate is char-boundary safe.
    #[test]
    fn truncate_helper_handles_multibyte() {
        // 'é' is 2 bytes — naive truncate(5) on "héllo" panics; this must not.
        let s = truncate(&"é".repeat(2000), 50);
        assert!(s.len() <= 50);
        assert!(s.chars().count() > 0);
    }

    #[test]
    fn truncate_helper_passes_through_short() {
        assert_eq!(truncate("hi", 100), "hi");
    }

    /// `short_id` produces non-empty, alphanumeric IDs.
    #[test]
    fn short_id_is_alphanumeric() {
        let id = short_id();
        assert!(!id.is_empty());
        assert!(id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
            "got id={id}");
    }

    /// `record_error` captures scope + message.
    #[test]
    fn record_error_captures_message() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        let _ = r.start("p", "m");
        r.record_error("model_client", "API timeout");
        let cur = r.current.as_ref().unwrap();
        assert_eq!(cur.steps.len(), 1);
        // Just confirm the step was recorded (variant detail is internal).
    }

    /// `record_validation` captures file path + pass/fail.
    #[test]
    fn record_validation_captures_path_and_status() {
        let mut r = TraceRecorder::new(tmp().path().to_path_buf());
        let _ = r.start("p", "m");
        r.record_validation("src/foo.rs", true, &[]);
        r.record_validation("src/bar.rs", false, &["error1".into(), "error2".into()]);
        let cur = r.current.as_ref().unwrap();
        assert_eq!(cur.steps.len(), 2);
    }
}
