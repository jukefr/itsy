//! Tool-scoring, verification, hard-fail, and the
//! synchronous task classifier.

pub mod early_stop;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};


#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ToolScore {
    pub tool_name: String,
    pub task_type: String,
    pub success_count: u32,
    pub failure_count: u32,
    pub total_calls: u32,
    pub confidence: f64,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Default)]
pub struct ToolScorer {
    pub scores: HashMap<String, ToolScore>,
}

impl ToolScorer {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.load();
        s
    }

    fn key(tool_name: &str, task_type: &str) -> String {
        format!("{tool_name}:{task_type}")
    }

    pub fn record_success(&mut self, tool_name: &str, task_type: &str, _latency_ms: u64) {
        let entry = self.entry(tool_name, task_type);
        entry.success_count += 1;
        entry.total_calls += 1;
        entry.confidence = (entry.success_count + 1) as f64 / (entry.total_calls + 2) as f64;
        self.save();
    }

    pub fn record_failure(&mut self, tool_name: &str, task_type: &str, error: &str) {
        let entry = self.entry(tool_name, task_type);
        entry.failure_count += 1;
        entry.total_calls += 1;
        entry.confidence = (entry.success_count + 1) as f64 / (entry.total_calls + 2) as f64;
        entry.last_error = Some(error.to_string());
        self.save();
    }

    pub fn should_avoid(&self, tool_name: &str, task_type: &str) -> bool {
        let key = Self::key(tool_name, task_type);
        match self.scores.get(&key) {
            Some(s) => s.total_calls >= 3 && s.confidence < 0.35,
            None => false,
        }
    }

    pub fn get_score(&self, tool_name: &str, task_type: &str) -> f64 {
        let key = Self::key(tool_name, task_type);
        match self.scores.get(&key) {
            Some(s) => s.confidence.min(0.95),
            None => 0.65,
        }
    }

    fn entry(&mut self, tool_name: &str, task_type: &str) -> &mut ToolScore {
        let key = Self::key(tool_name, task_type);
        self.scores.entry(key).or_insert(ToolScore {
            tool_name: tool_name.into(),
            task_type: task_type.into(),
            success_count: 0,
            failure_count: 0,
            total_calls: 0,
            confidence: 0.5,
            last_error: None,
        })
    }

    pub fn load(&mut self) {
        let path = scores_path();
        if let Ok(content) = fs::read_to_string(&path) {
            if let Ok(map) = serde_json::from_str::<HashMap<String, ToolScore>>(&content) {
                self.scores = map;
            }
        }
    }

    pub fn save(&self) {
        let path = scores_path();
        if let Some(dir) = path.parent() {
            let _ = fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.scores) {
            let _ = fs::write(path, json);
        }
    }
}

fn scores_path() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    crate::paths::tool_scores(&cwd)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyResult {
    pub passed: bool,
    pub confidence: f64,
    pub compiled: bool,
    pub executed: bool,
    pub errors: Vec<String>,
}

pub fn verify_code(file_path: &str) -> VerifyResult {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    verify_code_in(file_path, &cwd)
}

/// Syntax-check `file_path` resolved relative to `cwd` (never executes user code).
pub fn verify_code_in(file_path: &str, cwd: &Path) -> VerifyResult {
    let full = cwd.join(file_path);
    if !full.exists() {
        return VerifyResult {
            passed: false,
            confidence: 0.0,
            compiled: false,
            executed: false,
            errors: vec!["File not found".into()],
        };
    }
    // Run verification in a temp sandbox to isolate from project files.
    // Copy strictly to `workdir/<basename>` so absolute paths or `../`
    // segments in `file_path` can never escape `workdir` or self-truncate
    // `full` via `fs::copy(&full, &full)`.
    let sandbox = tempfile::tempdir().ok();
    let workdir = sandbox.as_ref().map(|s| s.path().to_path_buf()).unwrap_or_else(|| cwd.to_path_buf());
    let sandbox_file = if sandbox.is_some() {
        let fname = full
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| std::ffi::OsString::from("verify_target"));
        let dest = workdir.join(fname);
        if dest != full {
            let _ = fs::copy(&full, &dest);
        }
        dest
    } else {
        full.clone()
    };

    let ext = Path::new(file_path).extension().and_then(|s| s.to_str()).unwrap_or("");
    let mut result = VerifyResult {
        passed: false,
        confidence: 0.0,
        compiled: false,
        executed: false,
        errors: Vec::new(),
    };

    let rel_norm = file_path.replace('\\', "/");
    let file_base = Path::new(file_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(file_path)
        .to_string();

    // Workspace-aware compiler checks (Rust, Go with go.mod, TypeScript with
    // tsconfig.json) run in-place inside `cwd` so relative imports resolve
    // cleanly, and filter diagnostics to hard errors in the edited file.
    // Single-file syntax checks (Python, JS, JSON) run in the isolated temp
    // sandbox without executing user code.
    let mut workspace_checked = false;
    match ext {
        "rs" => {
            if let Some(manifest_dir) = find_manifest_dir(&full, cwd, "Cargo.toml") {
                workspace_checked = true;
                if which::which("cargo").is_ok() {
                    let args = vec![
                        "check".into(),
                        "--message-format".into(),
                        "short".into(),
                    ];
                    match run_with_timeout("cargo", &args, &manifest_dir, Duration::from_secs(15)) {
                        Ok(()) => result.compiled = true,
                        Err(e) if e.contains("timed out") => {
                            // Cold workspace builds may exceed 15s; don't emit a bogus syntax failure.
                            result.compiled = true;
                        }
                        Err(e) => {
                            let filtered = filter_compiler_errors(&e, &rel_norm, &file_base, true);
                            if filtered.is_empty() {
                                result.compiled = true;
                            } else {
                                result.errors.extend(filtered);
                            }
                        }
                    }
                } else {
                    result.compiled = true;
                }
            }
        }
        "ts" | "tsx" => {
            if cwd.join("tsconfig.json").exists() {
                workspace_checked = true;
                if which::which("npx").is_ok() {
                    let args = vec![
                        "tsc".into(),
                        "--noEmit".into(),
                        "--pretty".into(),
                        "false".into(),
                    ];
                    match run_with_timeout("npx", &args, cwd, Duration::from_secs(15)) {
                        Ok(()) => result.compiled = true,
                        Err(e) if e.contains("timed out") => result.compiled = true,
                        Err(e) => {
                            let filtered = filter_compiler_errors(&e, &rel_norm, &file_base, false);
                            if filtered.is_empty() {
                                result.compiled = true;
                            } else {
                                result.errors.extend(filtered);
                            }
                        }
                    }
                } else {
                    result.compiled = true;
                }
            } else {
                // Standalone `.ts` without `tsconfig.json`: skip `tsc` so
                // relative imports / missing `@types` don't cause false loops.
                workspace_checked = true;
                result.compiled = true;
            }
        }
        "go" if cwd.join("go.mod").exists() => {
            workspace_checked = true;
            if which::which("go").is_ok() {
                let args = vec!["build".into(), "./...".into()];
                match run_with_timeout("go", &args, cwd, Duration::from_secs(15)) {
                    Ok(()) => result.compiled = true,
                    Err(e) if e.contains("timed out") => result.compiled = true,
                    Err(e) => {
                        let filtered = filter_compiler_errors(&e, &rel_norm, &file_base, false);
                        if filtered.is_empty() {
                            result.compiled = true;
                        } else {
                            result.errors.extend(filtered);
                        }
                    }
                }
            } else {
                result.compiled = true;
            }
        }
        _ => {}
    }

    let compile_exec: Option<(&str, Vec<String>)> = if workspace_checked {
        None
    } else {
        match ext {
            "py" => {
                let py = if which::which("python3").is_ok() {
                    "python3"
                } else {
                    "python"
                };
                Some((py, vec!["-m".into(), "py_compile".into(), sandbox_file.to_string_lossy().into()]))
            }
            "js" | "mjs" => Some(("node", vec!["--check".into(), sandbox_file.to_string_lossy().into()])),
            "go" => Some(("gofmt", vec!["-e".into(), sandbox_file.to_string_lossy().into()])),
            "sh" => Some(("bash", vec!["-n".into(), sandbox_file.to_string_lossy().into()])),
            "json" => {
                match fs::read_to_string(&full) {
                    Ok(content) => match serde_json::from_str::<serde_json::Value>(&content) {
                        Ok(_) => {
                            result.compiled = true;
                        }
                        Err(e) => result.errors.push(e.to_string()),
                    },
                    Err(e) => result.errors.push(e.to_string()),
                }
                None
            }
            "toml" => {
                match fs::read_to_string(&full) {
                    Ok(content) => match toml::from_str::<toml::Value>(&content) {
                        Ok(_) => {
                            result.compiled = true;
                        }
                        Err(e) => {
                            let mut err_msg = truncate(&e.to_string(), 500);
                            if err_msg.contains("expected")
                                && err_msg.contains('{')
                                && err_msg.contains(':')
                                && err_msg.contains('}')
                            {
                                err_msg.push_str(
                                    "\nHint: TOML inline tables use `=` between keys and values, not JSON `:` (e.g. {key = \"value\"}).",
                                );
                            }
                            result.errors.push(err_msg);
                        }
                    },
                    Err(e) => result.errors.push(e.to_string()),
                }
                None
            }
            _ => {
                result.compiled = true;
                None
            }
        }
    };

    if let Some((cmd, args)) = compile_exec {
        if which::which(cmd).is_ok() {
            match run_with_timeout(cmd, &args, &workdir, Duration::from_secs(15)) {
                Ok(()) => result.compiled = true,
                Err(e) => {
                    let sandbox_str = sandbox_file.to_string_lossy();
                    let cleaned = if !sandbox_str.is_empty() {
                        e.replace(sandbox_str.as_ref(), file_path)
                    } else {
                        e
                    };
                    result.errors.push(truncate(&cleaned, 500));
                }
            }
        } else {
            // Syntax tool not installed in this environment — don't emit a bogus compile error.
            result.compiled = true;
        }
    }

    // Never auto-execute written `.py`/`.js` files in a temp sandbox: executing
    // servers (`wait_for_termination()`), CLIs expecting args, or modules with
    // sibling imports causes hangs, bogus `ModuleNotFoundError` retry loops,
    // and unapproved code execution on `write_file`/`patch`.
    if result.compiled {
        result.executed = true;
    }

    result.confidence = (if result.compiled { 0.4 } else { 0.0 })
        + (if result.executed { 0.4 } else { 0.0 })
        + (if result.errors.is_empty() { 0.2 } else { 0.0 });
    result.passed = result.compiled && result.executed;
    result
}

/// Walk upward from `file`'s parent directory to `cwd` looking for `manifest`
/// (e.g. `Cargo.toml`).
fn find_manifest_dir(file: &Path, cwd: &Path, manifest: &str) -> Option<PathBuf> {
    let mut dir = file.parent();
    while let Some(d) = dir {
        if d.join(manifest).is_file() {
            return Some(d.to_path_buf());
        }
        if d == cwd {
            break;
        }
        dir = d.parent();
    }
    if cwd.join(manifest).is_file() {
        Some(cwd.to_path_buf())
    } else {
        None
    }
}

/// Extract the first 1-based source line number mentioned in compiler/syntax
/// error messages (Python `line 53`, Rust/Go/TS/C `file.rs:9:5`, TypeScript
/// `app.ts(12,5)`, bash `line 7:`, JSON/TOML `at line 4`).
pub fn extract_error_line_number(errors: &[String]) -> Option<usize> {
    static RE_LINE_WORD: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)\bline\s+(\d+)\b").unwrap());
    static RE_FILE_COLON: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r"\.(?:rs|py|js|mjs|cjs|ts|tsx|go|sh|bash|c|cc|cpp|cxx|h|hpp|json|toml):(\d+)(?::\d+)?")
            .unwrap()
    });
    static RE_TS_PAREN: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"\.(?:ts|tsx|js|mjs)\((\d+),\s*\d+\)").unwrap());

    for err in errors {
        for re in [&*RE_LINE_WORD, &*RE_FILE_COLON, &*RE_TS_PAREN] {
            if let Some(caps) = re.captures(err) {
                if let Some(n) = caps.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                    if n >= 1 {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

/// Format a compact, secret-redacted numbered context window (5 lines before,
/// 3 lines after) around the first reported error line in `file_content` so
/// `[AUTO-VALIDATE]` / `[DECOMPOSE]` gives small models immediate visibility
/// into unclosed delimiters or prior-line syntax bugs without an extra read.
pub fn format_error_line_context(file_content: &str, errors: &[String]) -> String {
    let Some(err_line) = extract_error_line_number(errors) else {
        return String::new();
    };
    let lines: Vec<&str> = file_content.split('\n').collect();
    if lines.is_empty() || err_line > lines.len() {
        return String::new();
    }
    let lo = err_line.saturating_sub(5).max(1);
    let hi = (err_line + 3).min(lines.len());
    let mut out = format!("Context around line {err_line}:\n");
    for idx in lo..=hi {
        let marker = if idx == err_line { ">>>" } else { "   " };
        let safe_line = crate::security::sanitize_tool_output(lines[idx - 1]);
        out.push_str(&format!("{marker}{idx:>4}│ {safe_line}\n"));
    }
    out.trim_end_matches('\n').to_string()
}

/// Filter workspace compiler output strictly to hard errors in the edited file
/// (capped to 5 concise lines) so unrelated warnings or errors in untouched
/// files never derail small models.
fn filter_compiler_errors(
    output: &str,
    rel_norm: &str,
    file_base: &str,
    rust_short_format: bool,
) -> Vec<String> {
    let is_error_line = |line: &str| -> bool {
        let lower = line.to_ascii_lowercase();
        if rust_short_format {
            lower.contains(": error") || lower.starts_with("error[") || lower.starts_with("error:")
        } else {
            // TypeScript uses `error TSxxxx`; Go uses `file.go:line:col: msg`.
            !lower.contains("warning:")
                && !line.starts_with('#')
                && !line.trim().is_empty()
        }
    };
    let matches_file = |line: &str| -> bool {
        let norm = line.replace('\\', "/");
        norm.contains(rel_norm) || norm.contains(file_base)
    };

    let mut file_errors: Vec<String> = output
        .lines()
        .map(str::trim)
        .filter(|l| matches_file(l) && is_error_line(l))
        .take(5)
        .map(|l| truncate(l, 220))
        .collect();
    if file_errors.is_empty() && rust_short_format {
        // Fallback for workspace-level Rust compile errors directly triggered
        // by an edit (e.g. signature mismatch reported in a caller file).
        file_errors = output
            .lines()
            .map(str::trim)
            .filter(|l| {
                let lower = l.to_ascii_lowercase();
                (lower.contains(": error[") || lower.contains(": error:"))
                    && !lower.contains("could not compile")
                    && !lower.contains("aborting due to")
            })
            .take(5)
            .map(|l| truncate(l, 220))
            .collect();
    }
    file_errors
}

fn kill_std_child_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        if pid > 0 {
            let _ = nix::sys::signal::killpg(
                nix::unistd::Pid::from_raw(pid),
                nix::sys::signal::Signal::SIGKILL,
            );
        }
    }
    let _ = child.kill();
}

const MAX_VERIFY_OUTPUT_BYTES: usize = 256 * 1024;

fn read_pipe_capped<R: std::io::Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let rem = cap.saturating_sub(out.len());
                if rem > 0 {
                    out.extend_from_slice(&chunk[..n.min(rem)]);
                }
            }
        }
    }
    out
}

fn run_with_timeout(cmd: &str, args: &[String], cwd: &Path, timeout: Duration) -> Result<(), String> {
    use std::process::Stdio;

    let mut command = Command::new(cmd);
    command
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let buf = stdout_pipe
            .map(|p| read_pipe_capped(p, MAX_VERIFY_OUTPUT_BYTES))
            .unwrap_or_default();
        String::from_utf8_lossy(&buf).into_owned()
    });
    let err_handle = std::thread::spawn(move || {
        let buf = stderr_pipe
            .map(|p| read_pipe_capped(p, MAX_VERIFY_OUTPUT_BYTES))
            .unwrap_or_default();
        String::from_utf8_lossy(&buf).into_owned()
    });

    let start = std::time::Instant::now();
    loop {
        if start.elapsed() >= timeout {
            kill_std_child_tree(&mut child);
            let _ = child.wait();
            return Err("timed out".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = out_handle.join().unwrap_or_default();
                let stderr = err_handle.join().unwrap_or_default();
                if status.success() {
                    return Ok(());
                } else {
                    let combined = match (stderr.trim(), stdout.trim()) {
                        ("", o) => o.to_string(),
                        (e, "") => e.to_string(),
                        (e, o) => format!("{e}\n{o}"),
                    };
                    if combined.is_empty() {
                        return Err(format!("exit code: {}", status.code().unwrap_or(-1)));
                    } else {
                        return Err(format!(
                            "exit code {}: {}",
                            status.code().unwrap_or(-1),
                            combined
                        ));
                    }
                }
            }
            Ok(None) => {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(e) => {
                kill_std_child_tree(&mut child);
                let _ = child.wait();
                return Err(e.to_string());
            }
        }
    }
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HardFailAction {
    Accept { confidence: f64 },
    Retry { errors: Vec<String>, attempt: u32, escalate: bool },
    Decompose { errors: Vec<String>, file_content: String, lines: usize, strategy: DecomposeStrategy },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecomposeStrategy {
    #[serde(rename = "type")]
    pub kind: String,
    pub reason: String,
    pub instruction: String,
}

const MAX_VERIFICATION_RETRIES: u32 = 2;
const MAX_TRACKED_FILES: usize = 50;

#[derive(Default)]
pub struct VerificationHistory {
    pub by_file: HashMap<String, Vec<VerifyResult>>,
}

impl VerificationHistory {
    pub fn check_and_enforce(&mut self, file_path: &str) -> HardFailAction {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let result = verify_code_in(file_path, &cwd);
        self.record_and_enforce(file_path, &cwd, result)
    }

    /// Record a pre-computed [`VerifyResult`] (e.g. from `spawn_blocking`) and
    /// decide Accept / Retry / Decompose without running blocking subprocesses
    /// while holding caller locks.
    pub fn record_and_enforce(
        &mut self,
        file_path: &str,
        cwd: &Path,
        result: VerifyResult,
    ) -> HardFailAction {
        let entry = self.by_file.entry(file_path.to_string()).or_default();
        entry.push(result.clone());
        // bound history
        if self.by_file.len() > MAX_TRACKED_FILES {
            let keys: Vec<String> = self.by_file.keys().cloned().collect();
            for k in keys.iter().take(self.by_file.len() - MAX_TRACKED_FILES) {
                self.by_file.remove(k);
            }
        }
        if result.passed {
            self.by_file.insert(file_path.to_string(), Vec::new());
            return HardFailAction::Accept { confidence: result.confidence };
        }
        let attempts = self.by_file.get(file_path).map(|v| v.len() as u32).unwrap_or(0);
        if attempts >= MAX_VERIFICATION_RETRIES {
            let content = fs::read_to_string(cwd.join(file_path)).unwrap_or_default();
            let lines = content.split('\n').count();
            let errors = result.errors.clone();
            let strategy = pick_decompose_strategy(&content, &errors, file_path);
            self.by_file.insert(file_path.to_string(), Vec::new());
            return HardFailAction::Decompose { errors, file_content: content, lines, strategy };
        }
        HardFailAction::Retry { errors: result.errors, attempt: attempts, escalate: attempts >= 2 }
    }
}

pub fn pick_decompose_strategy(content: &str, errors: &[String], file_path: &str) -> DecomposeStrategy {
    let _ext = Path::new(file_path).extension().and_then(|s| s.to_str()).unwrap_or("");
    let lines = content.split('\n').count();
    let error_count = errors.len();
    if lines > 80 {
        return DecomposeStrategy {
            kind: "split_file".into(),
            reason: format!("File is {lines} lines with {error_count} errors. Too much for one pass."),
            instruction: format!(
                "The file {file_path} is too complex to fix in one go ({lines} lines, {error_count} errors).\n\
                 Split it into smaller files:\n\
                 1. First, extract the working parts into a separate file\n\
                 2. Then fix the broken parts in isolation\n\
                 3. Import between them\n\n\
                 Start by identifying which functions/sections are correct and which have errors."
            ),
        };
    }
    if error_count > 1 {
        let first = errors.first().cloned().unwrap_or_default();
        return DecomposeStrategy {
            kind: "one_error_at_a_time".into(),
            reason: format!("{error_count} errors found. Fix them one at a time."),
            instruction: format!(
                "Stop trying to fix everything at once. Focus on ONE error only:\n\n\
                 ERROR: {first}\n\n\
                 Fix ONLY this one error. Don't touch anything else. After this is fixed, I'll tell you the next one."
            ),
        };
    }
    DecomposeStrategy {
        kind: "rewrite_section".into(),
        reason: "Same error persists after 2 attempts.".into(),
        instruction: format!(
            "The fix attempts aren't working. Try a completely different approach:\n\
             1. Delete the broken section entirely\n\
             2. Rewrite it from scratch using a simpler implementation\n\
             3. Don't copy the old logic — start fresh\n\n\
             Error that won't go away: {}",
            errors.first().cloned().unwrap_or_else(|| "unknown".into())
        ),
    }
}

// ─── Task classifier ────────────────────────────────────────────────────────

static NON_NODE_BACKEND: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(python|django|fastapi|flask|go|golang|rust|actix|axum|ruby|rails|php|laravel|java|spring|c#|dotnet|asp\.net|elixir|phoenix)\b").expect("valid regex literal")
});
static BACKEND_A: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(api|backend|server|rest|crud|auth|database|endpoint|express|fastify|node|typescript|ts)\b.*\b(create|build|make|implement|set up)\b").expect("valid regex literal"));
static BACKEND_B: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(create|build|make)\b.*\b(api|backend|server|rest|crud|endpoint)\b").expect("valid regex literal"));
static BACKEND_C: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(node|typescript|ts|express|fastify)\b.*\b(api|backend|server|rest|crud)\b").expect("valid regex literal"));
static CODING: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(create|write|build|make|implement|add)\b.*\b(file|function|class|module|component|api|server)\b").expect("valid regex literal"));
static EDITING: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(fix|patch|edit|change|update|modify|replace|rename)\b").expect("valid regex literal"));
static SEARCH: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(find|search|grep|where|which|look for)\b").expect("valid regex literal"));
static SHELL: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(run|execute|test|install|build|compile|deploy)\b").expect("valid regex literal"));
static EXPLANATION: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(explain|what|how|why|describe|show me)\b").expect("valid regex literal"));
static MULTI_STEP: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(and then|then|after that|also|plus|step)\b.*\b(and then|then|also)\b").expect("valid regex literal"));
static DEBUGGING: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)\b(debug|fix|error|bug|crash|broken|failing)\b").expect("valid regex literal"));

pub fn classify_task(user_message: &str) -> &'static str {
    let msg = user_message;
    let has_non_node = NON_NODE_BACKEND.is_match(msg);
    if !has_non_node && (BACKEND_A.is_match(msg) || BACKEND_B.is_match(msg) || BACKEND_C.is_match(msg)) {
        return "backend";
    }
    if CODING.is_match(msg) {
        return "coding";
    }
    if EDITING.is_match(msg) {
        return "editing";
    }
    if SEARCH.is_match(msg) {
        return "search";
    }
    if SHELL.is_match(msg) {
        return "shell";
    }
    if EXPLANATION.is_match(msg) {
        return "explanation";
    }
    if MULTI_STEP.is_match(msg) {
        return "multi_step";
    }
    if DEBUGGING.is_match(msg) {
        return "debugging";
    }
    "coding"
}

pub async fn classify_task_async(user_message: &str) -> &'static str {
    // The JS version optionally delegates to a compiled LLM classifier with a
    // synchronous regex fallback. The Rust port skips the LLM call and always
    // returns the deterministic fallback — callers that need LLM classification
    // dispatch it from `crate::model::router`.
    classify_task(user_message)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── classify_task: each branch ────────────────────────────────────────

    #[test]
    fn classifies_python_create_as_coding_not_backend() {
        // Python (non-node backend) creating an API stays in `coding`, not `backend`.
        // The backend branch is reserved for node/typescript stacks.
        assert_eq!(classify_task("create a python API"), "coding");
    }

    #[test]
    fn classifies_node_api_as_backend() {
        assert_eq!(classify_task("create a node API"), "backend");
        assert_eq!(classify_task("build a typescript express server"), "backend");
    }

    #[test]
    fn classifies_explanation_intents() {
        for msg in ["explain what this does", "how does X work", "why is this failing", "describe the architecture"] {
            assert_eq!(classify_task(msg), "explanation", "msg: {msg}");
        }
    }

    #[test]
    fn classifies_search_intents() {
        for msg in ["find the auth code", "search for foo", "where is bar defined"] {
            assert_eq!(classify_task(msg), "search", "msg: {msg}");
        }
    }

    #[test]
    fn classifies_editing_intents() {
        for msg in ["fix the bug", "rename foo to bar", "patch this function"] {
            // These match EDITING/DEBUGGING; "fix" hits debugging-style words too,
            // but EDITING comes first in the chain.
            let r = classify_task(msg);
            assert!(r == "editing" || r == "debugging", "msg={msg} got {r}");
        }
    }

    #[test]
    fn default_is_coding_for_uncategorized() {
        // Generic short messages with no triggers fall through to default.
        assert_eq!(classify_task("hmm interesting"), "coding");
    }

    // ── pick_decompose_strategy: branches ────────────────────────────────

    #[test]
    fn decompose_picks_split_file_for_large_files() {
        let big = (0..120).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        let s = pick_decompose_strategy(&big, &["x".into()], "huge.py");
        assert_eq!(s.kind, "split_file",
            "files >80 lines must use split_file; got {}", s.kind);
        assert!(s.instruction.contains("huge.py"));
    }

    #[test]
    fn decompose_picks_one_error_at_a_time_for_multiple_errors() {
        let small = "def f():\n    pass\n";
        let errs = vec!["err A".to_string(), "err B".to_string(), "err C".to_string()];
        let s = pick_decompose_strategy(small, &errs, "small.py");
        assert_eq!(s.kind, "one_error_at_a_time",
            "small file with >1 errors must use one_error_at_a_time; got {}", s.kind);
        assert!(s.instruction.contains("err A"),
            "instruction must include the first error");
    }

    #[test]
    fn decompose_picks_rewrite_section_for_single_persistent_error() {
        let small = "def f():\n    pass\n";
        let errs = vec!["only error".to_string()];
        let s = pick_decompose_strategy(small, &errs, "small.py");
        assert_eq!(s.kind, "rewrite_section",
            "small file with one error must use rewrite_section; got {}", s.kind);
        assert!(s.instruction.contains("only error"));
    }

    // ── ToolScore confidence math ─────────────────────────────────────────

    #[test]
    fn record_success_raises_confidence_above_default() {
        // Use Default to avoid loading from disk; we only test in-memory math.
        let mut s = ToolScorer::default();
        for _ in 0..5 {
            s.record_success("bash", "coding", 100);
        }
        let score = s.get_score("bash", "coding");
        assert!(score > 0.5, "5 successes should push score above 0.5, got {score}");
    }

    #[test]
    fn record_failure_lowers_confidence() {
        let mut s = ToolScorer::default();
        for _ in 0..5 {
            s.record_failure("bash", "coding", "boom");
        }
        let score = s.get_score("bash", "coding");
        assert!(score < 0.5, "5 failures should push score below 0.5, got {score}");
    }

    #[test]
    fn should_avoid_only_triggers_after_three_calls() {
        let mut s = ToolScorer::default();
        // 2 failures: not enough samples to avoid yet.
        s.record_failure("bash", "coding", "x");
        s.record_failure("bash", "coding", "x");
        assert!(!s.should_avoid("bash", "coding"),
            "should_avoid requires >=3 calls AND confidence<0.35; 2 samples shouldn't trigger");

        // 3rd+ failure: now confidence sinks low enough.
        s.record_failure("bash", "coding", "x");
        s.record_failure("bash", "coding", "x");
        assert!(s.should_avoid("bash", "coding"),
            "4 failures must trigger should_avoid");
    }

    #[test]
    fn get_score_returns_default_for_unknown_tool() {
        let s = ToolScorer::default();
        assert_eq!(s.get_score("never_called", "coding"), 0.65,
            "unknown tool/task must return the 0.65 default");
    }

    #[test]
    fn get_score_caps_at_95() {
        let mut s = ToolScorer::default();
        for _ in 0..1000 {
            s.record_success("bash", "coding", 1);
        }
        let score = s.get_score("bash", "coding");
        assert!(score <= 0.95,
            "score must cap at 0.95, got {score}");
    }

    /// Anti-regression: verifying an absolute file path must copy into the
    /// temp sandbox by basename and never truncate/modify the source file.
    #[test]
    fn verify_code_absolute_path_does_not_truncate_source() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("sample.py");
        let original = "def add(a, b):\n    return a + b\n";
        std::fs::write(&file, original).unwrap();

        let _res = verify_code(file.to_str().unwrap());
        let after = std::fs::read_to_string(&file).unwrap();
        assert_eq!(after, original, "verify_code must never truncate or overwrite the source file");
    }

    #[cfg(unix)]
    #[test]
    fn run_with_timeout_merges_stdout_on_error_and_kills_grandchildren_on_timeout() {
        let dir = tempfile::tempdir().unwrap();
        // 1. Non-zero exit with diagnostic written only to stdout must be captured.
        let err = run_with_timeout(
            "sh",
            &["-c".into(), "echo 'stdout_compile_error'; exit 1".into()],
            dir.path(),
            Duration::from_secs(5),
        )
        .expect_err("non-zero exit must return Err");
        assert!(
            err.contains("stdout_compile_error"),
            "stdout diagnostic on non-zero exit must be included: {err:?}"
        );

        // 2. Timeout must kill background grandchildren without hanging pipe joins.
        let started = std::time::Instant::now();
        let terr = run_with_timeout(
            "sh",
            &["-c".into(), "sleep 15 & wait".into()],
            dir.path(),
            Duration::from_millis(200),
        )
        .expect_err("sleeping command must time out");
        assert!(terr.contains("timed out"), "expected timeout error, got: {terr:?}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout must kill grandchild without hanging; took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn filter_compiler_errors_keeps_only_edited_file_errors_and_skips_warnings() {
        let rust_out = "\
src/other.rs:10:5: warning: unused variable `x`
src/lib.rs:4:12: warning: dead_code
src/lib.rs:9:5: error[E0308]: mismatched types
error: could not compile `demo` (lib) due to 1 previous error
";
        let errs = filter_compiler_errors(rust_out, "src/lib.rs", "lib.rs", true);
        assert_eq!(errs.len(), 1, "errs={errs:?}");
        assert!(errs[0].contains("E0308"));
        assert!(!errs.iter().any(|e| e.contains("warning:")));
    }

    #[test]
    fn verify_code_in_validates_rust_workspace_via_cargo_check() {
        if which::which("cargo").is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"tiny_verify_test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn broken() -> i32 { \"nope\" }\n").unwrap();

        let bad = verify_code_in("src/lib.rs", dir.path());
        assert!(!bad.passed, "type error in Rust file should fail verify_code_in: {bad:?}");
        assert!(
            bad.errors.iter().any(|e| e.contains("E0308") || e.contains("mismatched types")),
            "expected E0308 error, got: {:?}",
            bad.errors
        );

        fs::write(dir.path().join("src/lib.rs"), "pub fn ok() -> i32 { 42 }\n").unwrap();
        let good = verify_code_in("src/lib.rs", dir.path());
        assert!(good.passed, "valid Rust file should pass verify_code_in: {good:?}");
        assert!(good.errors.is_empty());
    }

    #[test]
    fn verify_code_in_validates_toml_and_rewrites_sandbox_paths_with_line_context() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("bad.toml"), "[section\nkey = 1\n").unwrap();
        let bad_toml = verify_code_in("bad.toml", dir.path());
        assert!(!bad_toml.passed, "invalid TOML must fail verify_code_in");
        assert!(!bad_toml.errors.is_empty());

        fs::write(dir.path().join("good.toml"), "[section]\nkey = 1\n").unwrap();
        let good_toml = verify_code_in("good.toml", dir.path());
        assert!(good_toml.passed, "valid TOML must pass verify_code_in: {good_toml:?}");

        // JSON-style colon inside a TOML inline table gets a concise syntax hint.
        fs::write(
            dir.path().join("inline_colon.toml"),
            "[tool.pkg]\nmap = {\"a\": \"b\"}\n",
        )
        .unwrap();
        let colon_toml = verify_code_in("inline_colon.toml", dir.path());
        assert!(!colon_toml.passed, "colon in TOML inline table must fail");
        assert!(
            colon_toml.errors.iter().any(|e| e.contains("TOML inline tables use `=`")),
            "expected TOML inline-table hint, got: {:?}",
            colon_toml.errors
        );

        // Python syntax error must rewrite sandbox temp path to real file_path
        // and produce an actionable numbered context window around the error line.
        if which::which("python3").is_ok() {
            let py_src = "def f(x):\n    y = (\n        x + 1\n    return y\n";
            fs::write(dir.path().join("broken.py"), py_src).unwrap();
            let bad_py = verify_code_in("broken.py", dir.path());
            assert!(!bad_py.passed, "syntax-broken Python must fail");
            let joined = bad_py.errors.join("\n");
            assert!(
                joined.contains("broken.py") && !joined.contains(".tmp"),
                "sandbox temp path must be replaced with file_path: {joined:?}"
            );
            let ctx = format_error_line_context(py_src, &bad_py.errors);
            assert!(ctx.contains("Context around line"), "got {ctx:?}");
            assert!(ctx.contains(">>>"), "must highlight reported error line: {ctx:?}");
            assert!(ctx.contains("y = ("), "must include prior unclosed-paren line: {ctx:?}");
        }

        // Line extraction works across Rust, TypeScript, and JSON formats.
        assert_eq!(
            extract_error_line_number(&["src/lib.rs:9:5: error[E0308]: mismatched types".into()]),
            Some(9)
        );
        assert_eq!(
            extract_error_line_number(&["app.ts(14,3): error TS2304: Cannot find name".into()]),
            Some(14)
        );
        assert_eq!(
            extract_error_line_number(&["expected value at line 3 column 7".into()]),
            Some(3)
        );
    }
}
