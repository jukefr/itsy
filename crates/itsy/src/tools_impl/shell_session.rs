//! True persistent shell session — holds ONE long-lived bash subprocess and
//! demuxes per-command output via sentinel markers. This is what makes
//! `cd src && ls` behave like a user would expect across sequential tool
//! calls: cwd, exported env, shell variables, sourced scripts all persist.
//!
//! Architecture:
//!   * Spawn `bash --norc --noprofile` (non-interactive persistent shell; or
//!     `cmd.exe /Q /K` on Windows) with piped stdin/stdout/stderr. Avoids `-i`
//!     so GNU Readline never echoes wrapped commands or sentinel `printf` lines
//!     into command output.
//!   * A background tokio task drains stdout + stderr into a shared buffer.
//!   * Each `run()` call writes the user command followed by a printf that
//!     emits `__ITSY_END_<hex>_<exit>_` to mark end-of-output. The dispatcher
//!     scans for this sentinel and returns everything before it.
//!   * Per-command timeout. On timeout we SIGKILL the shell and mark it dead;
//!     the next `run()` call will respawn a fresh process. (Trying to recover
//!     a half-written buffer is hopeless — sentinel may never arrive.)
//!   * Optional cwd containment: parses `cd`/`pushd`/`chdir` and refuses to
//!     escape the project root. Sub-shell escapes (`bash -c ...`) are refused.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use rand::RngCore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Notify};

use crate::security::sanitize_tool_output_checked;

const SENTINEL_PREFIX: &str = "__ITSY_END_";

pub struct ShellOptions {
    pub cwd: PathBuf,
    pub timeout: Duration,
    pub contain_cwd: bool,
    pub max_output_bytes: usize,
}

impl Default for ShellOptions {
    fn default() -> Self {
        let secs = crate::settings::get().bash_timeout.max(1) as u64;
        Self {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            timeout: Duration::from_secs(secs),
            contain_cwd: crate::settings::get().shell_contain,
            max_output_bytes: 1024 * 1024,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ShellResult {
    pub stdout: String,
    pub exit_code: i32,
    pub timed_out: bool,
    pub error: Option<String>,
    pub redacted_count: usize,
    /// Persistent shell working directory after the command finished (when
    /// reported by the sentinel wrapper). Used to surface `[cwd: ...]` when
    /// the shell has navigated away from the session workspace root.
    pub shell_cwd: Option<String>,
}

struct PendingCmd {
    sentinel: String,
    tx: oneshot::Sender<ShellResult>,
}

struct Inner {
    proc: Option<Child>,
    stdin: Option<ChildStdin>,
    buffer: String,
    scan_offset: usize,
    queue: Vec<PendingCmd>,
    dead: bool,
    generation: u64,
    active_readers: usize,
    bytes_read: u64,
}

pub struct ShellSession {
    options: ShellOptions,
    root_dir: PathBuf,
    run_lock: tokio::sync::Mutex<()>,
    inner: Mutex<Inner>,
    notify: Arc<Notify>,
}

impl ShellSession {
    pub fn new(options: ShellOptions) -> Self {
        let root_dir = std::fs::canonicalize(&options.cwd).unwrap_or_else(|_| options.cwd.clone());
        Self {
            options,
            root_dir,
            run_lock: tokio::sync::Mutex::new(()),
            inner: Mutex::new(Inner {
                proc: None,
                stdin: None,
                buffer: String::new(),
                scan_offset: 0,
                queue: Vec::new(),
                dead: true,
                generation: 0,
                active_readers: 0,
                bytes_read: 0,
            }),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Spawn (or respawn) the persistent shell. Idempotent.
    pub async fn start(self: &Arc<Self>) -> bool {
        let _guard = self.run_lock.lock().await;
        self.start_locked().await
    }

    async fn start_locked(self: &Arc<Self>) -> bool {
        {
            let inner = self.inner.lock();
            if inner.proc.is_some() && !inner.dead {
                return true;
            }
        }

        let (cmd, args): (&str, Vec<&str>) = if cfg!(windows) {
            ("cmd.exe", vec!["/Q", "/K", "echo off & prompt $G"])
        } else {
            // Non-interactive persistent bash: cwd, env, and functions persist
            // across commands without readline echo or prompt/sentinel noise.
            ("bash", vec!["--norc", "--noprofile"])
        };

        let mut cmd_builder = Command::new(cmd);
        cmd_builder
            .args(&args)
            .current_dir(&self.options.cwd)
            .env("PS1", "")
            .env("PROMPT_COMMAND", "")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd_builder.process_group(0);

        let mut child = match cmd_builder.spawn() {
            Ok(c) => c,
            Err(_) => {
                self.inner.lock().dead = true;
                return false;
            }
        };

        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                self.inner.lock().dead = true;
                return false;
            }
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let reader_count = usize::from(stdout.is_some()) + usize::from(stderr.is_some());

        let generation = {
            let mut inner = self.inner.lock();
            if let Some(old) = inner.proc.take() {
                kill_child_tree(old);
            }
            inner.generation = inner.generation.wrapping_add(1);
            inner.proc = Some(child);
            inner.stdin = Some(stdin);
            inner.buffer.clear();
            inner.scan_offset = 0;
            inner.dead = false;
            inner.active_readers = reader_count;
            inner.bytes_read = 0;
            inner.generation
        };

        // Background readers — one per stream — push into shared buffer
        // and ping the dispatcher to re-check for sentinels.
        if let Some(out) = stdout {
            self.spawn_reader(out, generation, true);
        }
        if let Some(err) = stderr {
            self.spawn_reader(err, generation, false);
        }
        true
    }

    fn spawn_reader<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
        self: &Arc<Self>,
        mut reader: R,
        generation: u64,
        is_stdout: bool,
    ) {
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut chunk = [0u8; 8192];
            let mut pending_utf8: Vec<u8> = Vec::new();
            let mut pending_sentinel = String::new();
            let mut decoded = String::new();
            loop {
                let n = match reader.read(&mut chunk).await {
                    Ok(0) => {
                        if !pending_sentinel.is_empty() || !pending_utf8.is_empty() {
                            if !pending_utf8.is_empty() {
                                pending_sentinel.push_str(&String::from_utf8_lossy(&pending_utf8));
                                pending_utf8.clear();
                            }
                            if let Some(strong) = weak.upgrade() {
                                let mut inner = strong.inner.lock();
                                if inner.generation == generation {
                                    inner.buffer.push_str(&pending_sentinel);
                                    inner.bytes_read = inner
                                        .bytes_read
                                        .saturating_add(pending_sentinel.len() as u64);
                                }
                            }
                            pending_sentinel.clear();
                        }
                        break;
                    }
                    Ok(n) => n,
                    Err(_) => break,
                };
                decoded.clear();
                if is_stdout && !pending_sentinel.is_empty() {
                    decoded.push_str(&pending_sentinel);
                    pending_sentinel.clear();
                }
                let mut slice: &[u8] = if pending_utf8.is_empty() {
                    &chunk[..n]
                } else {
                    pending_utf8.extend_from_slice(&chunk[..n]);
                    &pending_utf8
                };
                let mut carry: Vec<u8> = Vec::new();
                while !slice.is_empty() {
                    match std::str::from_utf8(slice) {
                        Ok(valid) => {
                            decoded.push_str(valid);
                            break;
                        }
                        Err(e) => {
                            let valid_len = e.valid_up_to();
                            if valid_len > 0 {
                                if let Ok(valid) = std::str::from_utf8(&slice[..valid_len]) {
                                    decoded.push_str(valid);
                                }
                            }
                            match e.error_len() {
                                Some(bad_len) => {
                                    decoded.push('\u{FFFD}');
                                    slice = &slice[valid_len + bad_len..];
                                }
                                None => {
                                    // Incomplete multi-byte UTF-8 sequence split across chunks.
                                    carry.extend_from_slice(&slice[valid_len..]);
                                    break;
                                }
                            }
                        }
                    }
                }
                pending_utf8 = carry;
                if is_stdout {
                    pending_sentinel = hold_potential_sentinel_tail(&mut decoded);
                }
                if decoded.is_empty() {
                    continue;
                }
                let Some(strong) = weak.upgrade() else { break };
                {
                    let mut inner = strong.inner.lock();
                    if inner.generation != generation {
                        // Stale reader from a previously killed shell: exit without
                        // polluting the newly spawned shell's buffer.
                        return;
                    }
                    inner.buffer.push_str(&decoded);
                    inner.bytes_read = inner.bytes_read.saturating_add(decoded.len() as u64);
                    // Hard cap on buffered output (2x the configured max, min 64 KiB).
                    // Trim from the start on a UTF-8 char boundary, keeping the tail
                    // intact so we don't slice through a sentinel.
                    let cap = strong.options.max_output_bytes.saturating_mul(2).max(65_536);
                    if inner.buffer.len() > cap {
                        let keep = strong.options.max_output_bytes.max(32_768);
                        let mut start = inner.buffer.len().saturating_sub(keep);
                        while start < inner.buffer.len() && !inner.buffer.is_char_boundary(start) {
                            start += 1;
                        }
                        inner.buffer = inner.buffer.split_off(start);
                        inner.scan_offset = inner.scan_offset.saturating_sub(start);
                        while inner.scan_offset < inner.buffer.len()
                            && !inner.buffer.is_char_boundary(inner.scan_offset)
                        {
                            inner.scan_offset += 1;
                        }
                    }
                }
                strong.drain();
                strong.notify.notify_waiters();
            }
            if let Some(strong) = weak.upgrade() {
                // Wait for both stdout and stderr readers to reach EOF before
                // resetting on shell exit so stderr diagnostics (e.g. bash
                // syntax errors or multi-KB error output) finish draining into
                // `inner.buffer`. If a grandchild holds the sibling pipe open
                // after bash exited and no new bytes arrive for 25ms, fall back
                // to killing and resetting so the command never hangs.
                let (last_reader, mut prev_bytes) = {
                    let mut inner = strong.inner.lock();
                    if inner.generation != generation {
                        (false, 0)
                    } else {
                        inner.active_readers = inner.active_readers.saturating_sub(1);
                        (inner.active_readers == 0, inner.bytes_read)
                    }
                };
                let should_reset = if last_reader {
                    true
                } else {
                    let mut reset = false;
                    for _ in 0..20 {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        let mut inner = strong.inner.lock();
                        if inner.generation != generation || inner.active_readers == 0 {
                            break;
                        }
                        if inner.bytes_read > prev_bytes {
                            // Sibling reader is still actively draining pipe data.
                            prev_bytes = inner.bytes_read;
                            continue;
                        }
                        let exited = inner
                            .proc
                            .as_mut()
                            .and_then(|p| p.try_wait().ok().flatten())
                            .is_some();
                        if exited {
                            reset = true;
                        }
                        break;
                    }
                    reset
                };
                if should_reset {
                    strong.drain();
                    strong.kill_and_reset_if_gen(generation, "shell exited");
                    strong.notify.notify_waiters();
                }
            }
        });
    }

    /// Run a command in the persistent shell using the configured default timeout.
    /// Output is sanitized (ANSI stripped, secrets redacted) before returning.
    pub async fn run(self: &Arc<Self>, command: &str) -> ShellResult {
        self.run_with_timeout(command, self.options.timeout).await
    }

    /// Run a command in the persistent shell with an explicit per-call timeout
    /// without resetting the persistent shell session.
    pub async fn run_with_timeout(
        self: &Arc<Self>,
        command: &str,
        timeout: Duration,
    ) -> ShellResult {
        #[cfg(unix)]
        {
            let temp_dir = std::env::temp_dir();
            self.run_with_timeout_unix_dir(command, timeout, &temp_dir).await
        }
        #[cfg(not(unix))]
        {
            self.run_with_timeout_inner(command, timeout).await
        }
    }

    #[cfg(unix)]
    async fn run_with_timeout_unix_dir(
        self: &Arc<Self>,
        command: &str,
        timeout: Duration,
        temp_dir: &Path,
    ) -> ShellResult {
        self.run_with_timeout_inner(command, timeout, temp_dir).await
    }

    async fn run_with_timeout_inner(
        self: &Arc<Self>,
        command: &str,
        timeout: Duration,
        #[cfg(unix)] temp_dir: &Path,
    ) -> ShellResult {
        // Containment check first — never even writes to the shell.
        if self.options.contain_cwd {
            if let Err(msg) = self.check_containment(command) {
                return ShellResult { stdout: msg, exit_code: 1, ..Default::default() };
            }
        }

        // Serialize command execution so concurrent calls cannot spawn
        // duplicate shells or race on stdin/queue ordering.
        let _run_guard = self.run_lock.lock().await;

        // Lazy / auto-restart.
        let need_start = {
            let inner = self.inner.lock();
            inner.dead || inner.proc.is_none() || inner.stdin.is_none()
        };
        if need_start && !self.start_locked().await {
            return ShellResult {
                exit_code: -1,
                error: Some("shell unavailable".into()),
                ..Default::default()
            };
        }

        let sentinel = make_sentinel();
        // On Unix, execute each command via a private temp script sourced with
        // `</dev/null` so child processes that read FD 0 (e.g. ffmpeg, ssh,
        // apt/debconf, cat, read) receive immediate EOF instead of consuming
        // the shell's stdin command stream / sentinel line and hanging until
        // timeout. Explicit pipes, heredocs, and `< file` redirects inside the
        // command override `</dev/null` normally, and `.` preserves cwd, env,
        // functions, and variables in the persistent bash process.
        #[cfg(unix)]
        let (_script_guard, wrapped) = match write_unix_cmd_script_in(temp_dir, command) {
            Ok(guard) => {
                let escaped = guard.0.to_string_lossy().replace('\'', "'\\''");
                let w = format!(
                    ". '{escaped}' </dev/null\nbuiltin printf '\\n{sentinel}_CWD=%s\\n{sentinel}_%d_\\n' \"$PWD\" $?\n"
                );
                (Some(guard), w)
            }
            Err(_) => (None, wrap_unix_fallback(command, &sentinel)),
        };
        #[cfg(not(unix))]
        let wrapped = if cfg!(windows) {
            format!("{command}\r\n@echo {sentinel}_CWD=%CD%\r\n@echo {sentinel}_%errorlevel%_\r\n")
        } else {
            format!("{command}\nprintf '\\n{sentinel}_CWD=%s\\n{sentinel}_%d_\\n' \"$PWD\" $?\n")
        };

        let (tx, rx) = oneshot::channel();
        let pending = PendingCmd { sentinel: sentinel.clone(), tx };
        self.inner.lock().queue.push(pending);

        // Write to stdin (briefly take it across await).
        let mut stdin_taken = self.inner.lock().stdin.take();
        if let Some(mut s) = stdin_taken.take() {
            let write_res = s.write_all(wrapped.as_bytes()).await;
            let flush_res = s.flush().await;
            if write_res.is_err() || flush_res.is_err() {
                // Pipe broken (e.g. EPIPE): do not put broken stdin back; reset shell so next call respawns.
                drop(s);
                self.evict_sentinel(&sentinel);
                self.kill_and_reset("write failed — shell reset");
                return ShellResult {
                    exit_code: -1,
                    error: Some("write failed".into()),
                    ..Default::default()
                };
            }
            self.inner.lock().stdin = Some(s);
        } else {
            self.evict_sentinel(&sentinel);
            self.kill_and_reset("no stdin — shell reset");
            return ShellResult {
                exit_code: -1,
                error: Some("no stdin".into()),
                ..Default::default()
            };
        }

        // Sentinel may have arrived between push and write — drain once more.
        self.drain();

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => ShellResult {
                exit_code: -1,
                error: Some("shell closed before reply".into()),
                ..Default::default()
            },
            Err(_) => {
                // Timeout — preserve partial output before resetting the shell.
                let (partial, redacted_count) = {
                    let inner = self.inner.lock();
                    let raw = inner.buffer.trim_end_matches(['\n', '\r']);
                    sanitize_tool_output_checked(&cap_output_bytes(raw, self.options.max_output_bytes))
                };
                self.evict_sentinel(&sentinel);
                self.kill_and_reset("timeout — shell reset");
                ShellResult {
                    stdout: partial,
                    exit_code: -1,
                    timed_out: true,
                    error: Some("timeout — shell reset".into()),
                    redacted_count,
                    shell_cwd: None,
                }
            }
        }
    }

    /// Reset the shell — kill and prepare for a fresh spawn on next `run`.
    pub fn reset(self: &Arc<Self>) {
        self.kill_and_reset("shell reset");
    }

    fn matches_options(&self, new_root: &Path, options: &ShellOptions) -> bool {
        self.root_dir == new_root
            && self.options.timeout == options.timeout
            && self.options.contain_cwd == options.contain_cwd
            && self.options.max_output_bytes == options.max_output_bytes
    }

    /// Tear down the shell. Idempotent.
    pub fn stop(self: &Arc<Self>) {
        self.kill_and_reset("shell stopped");
    }

    // ── Internals ────────────────────────────────────────────────────

    fn drain(self: &Arc<Self>) {
        loop {
            let mut inner = self.inner.lock();
            if inner.queue.is_empty() {
                return;
            }
            let head_sentinel = inner.queue[0].sentinel.clone();
            // Mirror upstream JS: look for sentinel_DIGITS_ with numeric exit code.
            // bash -i echoes our own printf command to stderr (which the stderr reader
            // merges into the same buffer), producing sentinel_%d_ with a literal %d.
            // The previous implementation found that echo sentinel first, then confused
            // the tail of the format string (\n' $?) as the command's stdout output.
            // Fix: skip any sentinel match whose "exit code" isn't numeric.
            let needle = format!("{head_sentinel}_");
            let mut search_from = inner.scan_offset.min(inner.buffer.len());
            while search_from > 0 && !inner.buffer.is_char_boundary(search_from) {
                search_from -= 1;
            }
            let (start, exit_code, end_underscore) = loop {
                let Some(rel) = inner.buffer[search_from..].find(&needle) else {
                    // Advance scan_offset so high-volume output scans in O(N)
                    // rather than O(N^2), keeping enough overlap for a sentinel
                    // split across chunk boundaries.
                    let overlap = needle.len() + 32;
                    let mut next_off = inner.buffer.len().saturating_sub(overlap);
                    while next_off > 0 && !inner.buffer.is_char_boundary(next_off) {
                        next_off -= 1;
                    }
                    inner.scan_offset = next_off;
                    return;
                };
                let abs = search_from + rel;
                let after = &inner.buffer[abs + needle.len()..];
                let Some(end_u) = after.find('_') else {
                    // Partial sentinel at tail — resume from `abs` on next chunk.
                    inner.scan_offset = abs;
                    return;
                };
                let exit_str = &after[..end_u];
                match exit_str.parse::<i32>() {
                    Ok(code) => break (abs, code, end_u),
                    // Non-numeric (e.g. %d from bash echo) — skip this occurrence.
                    Err(_) => search_from = abs + needle.len(),
                }
            };

            let mut stdout_raw = inner.buffer[..start].trim_end_matches(['\n', '\r']).to_string();
            let cwd_marker = format!("{head_sentinel}_CWD=");
            let shell_cwd = strip_cwd_sentinel_line(&mut stdout_raw, &cwd_marker);
            let drop_to = start + needle.len() + end_underscore + 1;
            let buf_len = inner.buffer.len();
            inner.buffer = inner.buffer.split_off(drop_to.min(buf_len));
            inner.scan_offset = 0;
            // Strip leading newline that the printf prelude added.
            while inner.buffer.starts_with('\n') || inner.buffer.starts_with('\r') {
                inner.buffer.remove(0);
            }

            let pending = inner.queue.remove(0);
            drop(inner);

            let capped = cap_output_bytes(&stdout_raw, self.options.max_output_bytes);
            let (clean, redacted_count) = sanitize_tool_output_checked(&capped);
            let _ = pending.tx.send(ShellResult {
                stdout: clean,
                exit_code,
                timed_out: false,
                error: None,
                redacted_count,
                shell_cwd,
            });
        }
    }

    fn evict_sentinel(&self, sentinel: &str) {
        let mut inner = self.inner.lock();
        if let Some(pos) = inner.queue.iter().position(|q| q.sentinel == sentinel) {
            inner.queue.remove(pos);
        }
    }

    fn kill_and_reset(&self, reason: &str) {
        self.kill_and_reset_inner(None, reason);
    }

    fn kill_and_reset_if_gen(&self, expected_gen: u64, reason: &str) {
        self.kill_and_reset_inner(Some(expected_gen), reason);
    }

    fn kill_and_reset_inner(&self, expected_gen: Option<u64>, reason: &str) {
        let mut inner = self.inner.lock();
        if let Some(g) = expected_gen {
            if inner.generation != g {
                return;
            }
        }
        inner.generation = inner.generation.wrapping_add(1);
        if let Some(child) = inner.proc.take() {
            kill_child_tree(child);
        }
        inner.stdin = None;
        let (captured, redacted_count) = {
            let raw = inner.buffer.trim_end_matches(['\n', '\r']);
            sanitize_tool_output_checked(&cap_output_bytes(raw, self.options.max_output_bytes))
        };
        inner.buffer.clear();
        inner.scan_offset = 0;
        inner.dead = true;
        inner.active_readers = 0;
        inner.bytes_read = 0;
        let queue = std::mem::take(&mut inner.queue);
        drop(inner);
        for (idx, pending) in queue.into_iter().enumerate() {
            let _ = pending.tx.send(ShellResult {
                stdout: if idx == 0 { captured.clone() } else { String::new() },
                exit_code: -1,
                error: Some(reason.into()),
                redacted_count: if idx == 0 { redacted_count } else { 0 },
                ..Default::default()
            });
        }
    }

    fn check_containment(&self, command: &str) -> Result<(), String> {
        use once_cell::sync::Lazy;
        use regex::Regex;
        static SUB_RE: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"\b(?:bash|sh|zsh|ksh|fish|pwsh|powershell|cmd)\s+-c\b")
                .expect("valid regex literal")
        });

        if SUB_RE.is_match(command) {
            return Err("(refused: -c sub-shells bypass cwd containment)\n".into());
        }

        let mut simulated = self.root_dir.clone();
        for clause in split_shell_clauses(command) {
            let tokens = tokenize_shell_clause(&clause);
            // Skip leading env assignments (KEY=VAL) and `builtin` / `command` wrappers.
            let mut idx = 0usize;
            while idx < tokens.len() {
                let t = &tokens[idx];
                if !t.quoted && is_env_assignment(&t.value) {
                    idx += 1;
                    continue;
                }
                if !t.quoted && matches!(t.value.as_str(), "builtin" | "command") {
                    idx += 1;
                    continue;
                }
                break;
            }
            let Some(verb) = tokens.get(idx) else {
                continue;
            };
            if verb.quoted || !matches!(verb.value.as_str(), "cd" | "pushd" | "chdir") {
                continue;
            }
            // Walk options (`-L`, `-P`, `-e`, `-n`, `--`) to locate the directory operand.
            let mut arg_idx = idx + 1;
            let mut after_double_dash = false;
            while let Some(tok) = tokens.get(arg_idx) {
                if !after_double_dash && !tok.quoted && tok.value == "--" {
                    after_double_dash = true;
                    arg_idx += 1;
                    continue;
                }
                if !after_double_dash
                    && !tok.quoted
                    && tok.value.starts_with('-')
                    && tok.value != "-"
                {
                    arg_idx += 1;
                    continue;
                }
                break;
            }
            let Some(target_tok) = tokens.get(arg_idx) else {
                return Err("(cd refused: bare cd targets home directory outside project root)\n".into());
            };
            let target = target_tok.value.as_str();
            if target.is_empty()
                || target == "-"
                || target.starts_with('~')
                || (!target_tok.single_quoted && (target.contains('$') || target.contains('`')))
            {
                return Err("(cd refused: dynamic or home target outside project root)\n".into());
            }
            let target_path = Path::new(target);
            let resolved = if target_path.is_absolute() {
                target_path.to_path_buf()
            } else {
                simulated.join(target_path)
            };
            let resolved_canonical = std::fs::canonicalize(&resolved)
                .unwrap_or_else(|_| lexical_normalize(&resolved));
            if !resolved_canonical.starts_with(&self.root_dir) {
                return Err("(cd refused: target outside project root)\n".into());
            }
            simulated = resolved_canonical;
        }
        Ok(())
    }
}

#[derive(Debug)]
struct ShellToken {
    value: String,
    quoted: bool,
    single_quoted: bool,
}

fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name.bytes().enumerate().all(|(i, b)| {
            if i == 0 {
                b.is_ascii_alphabetic() || b == b'_'
            } else {
                b.is_ascii_alphanumeric() || b == b'_'
            }
        })
}

/// Split a shell command into clauses at `;`, `&`, `|`, `\n`, `(`, `)`, `{`, `}`,
/// and `$(` command substitutions (even inside double quotes), while keeping
/// quoted strings intact.
fn split_shell_clauses(command: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut cur = String::new();
    let mut chars = command.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    while let Some(c) = chars.next() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        if c == '\\' && !in_single {
            cur.push(c);
            escaped = true;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            cur.push(c);
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            continue;
        }
        if !in_single && c == '$' && chars.peek() == Some(&'(') {
            let _ = chars.next();
            if !cur.trim().is_empty() {
                clauses.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if !in_single && !in_double && matches!(c, ';' | '&' | '|' | '\n' | '(' | ')' | '{' | '}') {
            if !cur.trim().is_empty() {
                clauses.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        clauses.push(cur);
    }
    clauses
}

/// Tokenize a single shell clause into words, preserving whether each word was quoted.
fn tokenize_shell_clause(clause: &str) -> Vec<ShellToken> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut quoted = false;
    let mut single_quoted = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for c in clause.chars() {
        if escaped {
            cur.push(c);
            has_token = true;
            escaped = false;
            continue;
        }
        if c == '\\' && !in_single {
            escaped = true;
            has_token = true;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            quoted = true;
            if in_single && !has_token {
                single_quoted = true;
            }
            has_token = true;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            quoted = true;
            single_quoted = false;
            has_token = true;
            continue;
        }
        if !in_single && !in_double && c.is_whitespace() {
            if has_token {
                tokens.push(ShellToken {
                    value: std::mem::take(&mut cur),
                    quoted,
                    single_quoted,
                });
                has_token = false;
                quoted = false;
                single_quoted = false;
            }
            continue;
        }
        cur.push(c);
        has_token = true;
    }
    if has_token {
        tokens.push(ShellToken {
            value: cur,
            quoted,
            single_quoted,
        });
    }
    tokens
}

fn kill_child_tree(mut child: Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = nix::sys::signal::killpg(
            nix::unistd::Pid::from_raw(pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        );
    }
    let _ = child.start_kill();
    if child.try_wait().ok().flatten().is_none() {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = child.wait().await;
            });
        }
    }
}

fn lexical_normalize(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

impl Drop for ShellSession {
    fn drop(&mut self) {
        let mut inner = self.inner.lock();
        if let Some(child) = inner.proc.take() {
            kill_child_tree(child);
        }
    }
}

fn make_sentinel() -> String {
    let mut bytes = [0u8; 8];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut s = String::from(SENTINEL_PREFIX);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Withhold a trailing partial line from `stdout` if it could be a split
/// sentinel (`__ITSY_END_<hex>_<exit>_\n`) so concurrent `stderr` chunks can
/// never interleave into the middle of the sentinel and trigger a timeout hang.
fn hold_potential_sentinel_tail(decoded: &mut String) -> String {
    let tail_start = decoded.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let tail = &decoded[tail_start..];
    if tail.is_empty() || tail.len() > 64 {
        return String::new();
    }
    let trimmed_cr = tail.trim_end_matches('\r');
    let could_be_sentinel = !trimmed_cr.is_empty()
        && (SENTINEL_PREFIX.starts_with(trimmed_cr) || trimmed_cr.starts_with(SENTINEL_PREFIX));
    if could_be_sentinel {
        decoded.split_off(tail_start)
    } else {
        String::new()
    }
}

#[cfg(unix)]
struct TempScriptGuard(PathBuf);

#[cfg(unix)]
impl Drop for TempScriptGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(unix)]
fn write_unix_cmd_script_in(raw_dir: &Path, command: &str) -> std::io::Result<TempScriptGuard> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let mut dir = raw_dir.to_path_buf();
    if !dir.is_absolute() {
        dir = std::env::current_dir()?.join(dir);
    }
    let dir_str = dir.to_string_lossy();
    if dir_str.contains('\n') || dir_str.contains('\r') || dir_str.contains('\0') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "temp dir contains control characters",
        ));
    }

    let mut bytes = [0u8; 8];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut name = String::from(".itsy-cmd-");
    for b in bytes {
        name.push_str(&format!("{b:02x}"));
    }
    name.push_str(".sh");
    let path = dir.join(name);
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    // Construct the RAII guard immediately after creation so any write/flush
    // failure (e.g. ENOSPC) unlinks the partial file instead of leaking it.
    let guard = TempScriptGuard(path);
    f.write_all(command.as_bytes())?;
    if !command.ends_with('\n') {
        f.write_all(b"\n")?;
    }
    f.flush()?;
    Ok(guard)
}

#[cfg(unix)]
fn wrap_unix_fallback(command: &str, sentinel: &str) -> String {
    if command.trim().is_empty() {
        return format!(
            ": </dev/null\nbuiltin printf '\\n{sentinel}_CWD=%s\\n{sentinel}_%d_\\n' \"$PWD\" $?\n"
        );
    }
    // An odd run of trailing backslashes escapes the newline before `}`,
    // leaving the brace group unclosed so bash swallows the sentinel line.
    let trailing_bs = command
        .trim_end_matches(['\n', '\r'])
        .chars()
        .rev()
        .take_while(|&c| c == '\\')
        .count();
    let pad = if trailing_bs % 2 == 1 { "\n" } else { "" };
    format!(
        "{{\n{command}\n{pad}}} </dev/null\nbuiltin printf '\\n{sentinel}_CWD=%s\\n{sentinel}_%d_\\n' \"$PWD\" $?\n"
    )
}

/// Extract and remove ONLY the single `{sentinel}_CWD=<path>` line from
/// `stdout_raw`, preserving any interleaved stderr/stdout lines that arrived
/// after `_CWD=` and before `{sentinel}_<rc>_`.
fn strip_cwd_sentinel_line(stdout_raw: &mut String, cwd_marker: &str) -> Option<String> {
    let idx = stdout_raw.rfind(cwd_marker)?;
    let at_line_start = idx == 0 || stdout_raw.as_bytes()[idx - 1] == b'\n';
    if !at_line_start {
        return None;
    }
    let val_start = idx + cwd_marker.len();
    let (line_end, remove_end) = match stdout_raw[val_start..].find('\n') {
        Some(rel) => (val_start + rel, val_start + rel + 1),
        None => (stdout_raw.len(), stdout_raw.len()),
    };
    let cwd_val = stdout_raw[val_start..line_end]
        .trim_end_matches('\r')
        .trim()
        .to_string();
    let remove_start = if remove_end == stdout_raw.len() && idx > 0 && stdout_raw.as_bytes()[idx - 1] == b'\n' {
        idx - 1
    } else {
        idx
    };
    stdout_raw.replace_range(remove_start..remove_end, "");
    *stdout_raw = stdout_raw.trim_end_matches(['\n', '\r']).to_string();
    if cwd_val.is_empty() { None } else { Some(cwd_val) }
}

/// Cap huge output buffers to `max_bytes` (preserving head + tail on UTF-8
/// boundaries) before running regex-based sanitization.
fn cap_output_bytes(s: &str, max_bytes: usize) -> std::borrow::Cow<'_, str> {
    if max_bytes == 0 || s.len() <= max_bytes {
        return std::borrow::Cow::Borrowed(s);
    }
    let head_budget = max_bytes / 4;
    let tail_budget = max_bytes.saturating_sub(head_budget);
    let mut head_end = head_budget.min(s.len());
    while head_end > 0 && !s.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = s.len().saturating_sub(tail_budget);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if tail_start <= head_end {
        return std::borrow::Cow::Borrowed(s);
    }
    let omitted = tail_start - head_end;
    let mut out = String::with_capacity(max_bytes + 64);
    out.push_str(&s[..head_end]);
    out.push_str(&format!("\n...[truncated {omitted} bytes]...\n"));
    out.push_str(&s[tail_start..]);
    std::borrow::Cow::Owned(out)
}

// ─── Module-level singleton (one active shell per option tuple) ──────────

static SHELL: once_cell::sync::Lazy<Mutex<Option<Arc<ShellSession>>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(None));

pub fn get_shell(options: ShellOptions) -> Arc<ShellSession> {
    let new_root = std::fs::canonicalize(&options.cwd)
        .unwrap_or_else(|_| lexical_normalize(&options.cwd));
    let mut slot = SHELL.lock();
    if let Some(existing) = slot.as_ref() {
        if existing.matches_options(&new_root, &options) {
            return Arc::clone(existing);
        }
    }
    let fresh = Arc::new(ShellSession::new(options));
    let old = slot.replace(Arc::clone(&fresh));
    drop(slot);
    // Drop `old` outside the mutex; when no callers hold it, `Drop` kills its child tree.
    drop(old);
    fresh
}

pub fn reset_shell() {
    let current = SHELL.lock().clone();
    if let Some(s) = current {
        s.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn containment_blocks_bare_cd_home_vars_and_nonexistent_parent_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("src");
        std::fs::create_dir_all(&sub).unwrap();
        let shell = ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            contain_cwd: true,
            ..Default::default()
        });

        assert!(shell.check_containment("cd src").is_ok());
        assert!(shell.check_containment("echo 'cd /etc'").is_ok());
        assert!(shell.check_containment("echo \"cd /etc\"").is_ok());
        assert!(shell.check_containment("cd").is_err(), "bare cd escapes to $HOME");
        assert!(shell.check_containment("cd; ls").is_err(), "bare cd before ; escapes to $HOME");
        assert!(shell.check_containment("cd --").is_err(), "cd -- escapes to $HOME");
        assert!(shell.check_containment("cd -P").is_err(), "cd -P escapes to $HOME");
        assert!(shell.check_containment("cd -- /etc").is_err(), "cd -- /etc must be blocked");
        assert!(shell.check_containment("cd -P /etc").is_err(), "cd -P /etc must be blocked");
        assert!(shell.check_containment("cd -L ..").is_err(), "cd -L .. must be blocked");
        assert!(shell.check_containment("cd ~").is_err(), "cd ~ escapes root");
        assert!(shell.check_containment("cd ~root").is_err(), "cd ~root escapes root");
        assert!(shell.check_containment("cd -").is_err(), "cd - escapes root");
        assert!(shell.check_containment("cd $HOME").is_err(), "cd $HOME escapes root");
        assert!(shell.check_containment("(cd /etc; ls)").is_err(), "subshell cd must be blocked");
        assert!(shell.check_containment("{ cd /etc; }").is_err(), "brace-group cd must be blocked");
        assert!(
            shell.check_containment("echo \"$(cd /etc; pwd)\"").is_err(),
            "command-substitution cd inside double quotes must be blocked"
        );
        assert!(
            shell.check_containment("command cd /etc").is_err(),
            "command cd wrapper must be blocked"
        );
        assert!(
            shell.check_containment("FOO=1 cd /etc").is_err(),
            "env-prefixed cd must be blocked"
        );
        assert!(
            shell.check_containment("cd \"a b/../../../etc\"").is_err(),
            "quoted path with spaces escaping root must be blocked"
        );
        assert!(
            shell.check_containment("cd nonexistent/../../etc").is_err(),
            "nonexistent/../../etc must be lexically normalized and blocked"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_preserves_partial_stdout_and_respawns_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_millis(250),
            ..Default::default()
        }));

        let res = shell.run("echo partial_before_timeout; sleep 10 & wait").await;
        assert!(res.timed_out);
        assert!(
            res.stdout.contains("partial_before_timeout"),
            "partial stdout must be preserved on timeout; got {:?}",
            res.stdout
        );

        // Respawn immediately and verify stale readers from the killed shell do not
        // clobber the newly spawned shell.
        let next = shell.run("echo alive_after_respawn").await;
        assert!(!next.timed_out, "respawned shell must not time out: {next:?}");
        assert_eq!(next.exit_code, 0, "respawned shell must succeed: {next:?}");
        assert!(
            next.stdout.contains("alive_after_respawn"),
            "expected output from respawned shell; got {:?}",
            next.stdout
        );
        shell.stop();
    }

    #[tokio::test]
    async fn unexpected_shell_exit_preserves_stderr_and_respawns_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        let res = shell.run("echo fatal_stderr_detail >&2; exit 2").await;
        assert_eq!(res.error.as_deref(), Some("shell exited"));
        assert!(
            res.stdout.contains("fatal_stderr_detail"),
            "stderr printed right before shell exit must be preserved; got {res:?}"
        );

        let next = shell.run("echo recovered_shell").await;
        assert_eq!(next.exit_code, 0, "shell must respawn cleanly after exit: {next:?}");
        assert!(next.stdout.contains("recovered_shell"));
        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unexpected_shell_exit_preserves_multi_kb_stderr_without_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        // Emit >80KB to stderr followed by a distinct tail marker and exit immediately.
        let cmd = "i=0; while [ $i -lt 1500 ]; do printf 'err_line_%04d_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\\n' $i >&2; i=$((i+1)); done; echo FINAL_STDERR_MARKER >&2; exit 2";
        let res = shell.run(cmd).await;
        assert_eq!(res.error.as_deref(), Some("shell exited"));
        assert!(
            res.stdout.contains("FINAL_STDERR_MARKER"),
            "final line of multi-KB stderr before exit must not be truncated; tail={:?}",
            res.stdout.chars().rev().take(200).collect::<String>().chars().rev().collect::<String>()
        );
        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unexpected_shell_exit_with_grandchild_holding_stdout_does_not_hang() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        let started = std::time::Instant::now();
        // Background grandchild inherits stdout while stderr closes and bash exits.
        let res = shell.run("(sleep 30 2>/dev/null) & echo grandchild_err >&2; exit 2").await;
        let elapsed = started.elapsed();
        assert_eq!(res.error.as_deref(), Some("shell exited"));
        assert!(
            res.stdout.contains("grandchild_err"),
            "stderr must be preserved even when grandchild holds stdout open: {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "shell exit with grandchild holding stdout must not hang until 5s timeout (took {elapsed:?})"
        );
        shell.stop();
    }

    #[test]
    fn get_shell_reuses_matching_options_and_rebuilds_on_change() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();

        let s1 = get_shell(ShellOptions {
            cwd: dir1.path().to_path_buf(),
            timeout: Duration::from_secs(10),
            contain_cwd: false,
            max_output_bytes: 1024 * 1024,
        });
        let s1_same = get_shell(ShellOptions {
            cwd: dir1.path().to_path_buf(),
            timeout: Duration::from_secs(10),
            contain_cwd: false,
            max_output_bytes: 1024 * 1024,
        });
        assert!(Arc::ptr_eq(&s1, &s1_same), "matching options must reuse persistent shell");

        // Changing timeout must return a fresh session with the new timeout.
        let s_timeout = get_shell(ShellOptions {
            cwd: dir1.path().to_path_buf(),
            timeout: Duration::from_secs(45),
            contain_cwd: false,
            max_output_bytes: 1024 * 1024,
        });
        assert!(!Arc::ptr_eq(&s1, &s_timeout), "timeout change must replace shell");
        assert_eq!(s_timeout.options.timeout, Duration::from_secs(45));

        // Changing contain_cwd must return a fresh session with containment enabled.
        let s_contain = get_shell(ShellOptions {
            cwd: dir1.path().to_path_buf(),
            timeout: Duration::from_secs(45),
            contain_cwd: true,
            max_output_bytes: 1024 * 1024,
        });
        assert!(!Arc::ptr_eq(&s_timeout, &s_contain), "contain_cwd change must replace shell");
        assert!(s_contain.options.contain_cwd);

        // Changing cwd must return a fresh session rooted in dir2.
        let s_cwd = get_shell(ShellOptions {
            cwd: dir2.path().to_path_buf(),
            timeout: Duration::from_secs(45),
            contain_cwd: true,
            max_output_bytes: 1024 * 1024,
        });
        assert!(!Arc::ptr_eq(&s_contain, &s_cwd), "cwd change must replace shell");
        assert_eq!(
            s_cwd.root_dir,
            std::fs::canonicalize(dir2.path()).unwrap()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdin_reading_command_gets_eof_instead_of_eating_sentinel() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        let started = std::time::Instant::now();
        let r1 = shell.run("cat; echo AFTER_CAT").await;
        assert!(
            !r1.timed_out && started.elapsed() < Duration::from_secs(2),
            "cat reading stdin must receive EOF immediately instead of hanging: {r1:?}"
        );
        assert_eq!(r1.exit_code, 0);
        assert!(r1.stdout.contains("AFTER_CAT"), "got {:?}", r1.stdout);

        // Explicit pipes and heredocs must still override </dev/null cleanly.
        let r2 = shell
            .run("printf 'piped_ok\\n' | cat; cat <<'EOF'\nheredoc_ok\nEOF")
            .await;
        assert_eq!(r2.exit_code, 0);
        assert!(r2.stdout.contains("piped_ok"), "got {:?}", r2.stdout);
        assert!(r2.stdout.contains("heredoc_ok"), "got {:?}", r2.stdout);
        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unclosed_quote_syntax_error_returns_promptly_and_preserves_state() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        let setup = shell.run("cd sub && export PERSIST_VAR=hello_world").await;
        assert_eq!(setup.exit_code, 0);

        let started = std::time::Instant::now();
        let bad = shell.run("echo \"unterminated").await;
        assert!(
            !bad.timed_out && started.elapsed() < Duration::from_secs(2),
            "syntax error must not swallow sentinel and hang: {bad:?}"
        );
        assert_ne!(bad.exit_code, 0);

        let check = shell.run("basename \"$PWD\"; echo \"$PERSIST_VAR\"").await;
        assert_eq!(check.exit_code, 0, "persistent shell must stay alive: {check:?}");
        assert!(check.stdout.contains("sub"), "cwd must persist: {:?}", check.stdout);
        assert!(
            check.stdout.contains("hello_world"),
            "env must persist: {:?}",
            check.stdout
        );
        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn high_volume_stdout_completes_in_linear_time() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(10),
            ..Default::default()
        }));

        let started = std::time::Instant::now();
        // ~100,000 lines (~3.2 MB) — previously caused O(N^2) sentinel scans and timed out.
        let res = shell
            .run("seq 1 100000 | awk '{printf \"line_%06d_xxxxxxxxxxxxxxxxxxxx\\n\", $1}'; echo DONE_TAIL")
            .await;
        let elapsed = started.elapsed();
        assert!(!res.timed_out, "high-volume stdout must not time out (elapsed {elapsed:?})");
        assert_eq!(res.exit_code, 0);
        assert!(
            res.stdout.contains("DONE_TAIL"),
            "tail marker must be preserved; len={}",
            res.stdout.len()
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "100k lines must complete quickly (took {elapsed:?})"
        );
        shell.stop();
    }

    #[test]
    fn hold_potential_sentinel_tail_protects_split_sentinels_without_delaying_normal_output() {
        let mut s1 = String::from("output\n__ITSY");
        assert_eq!(hold_potential_sentinel_tail(&mut s1), "__ITSY");
        assert_eq!(s1, "output\n");

        let mut s2 = String::from("output\n__ITSY_END_0123456789abcdef_0_");
        assert_eq!(
            hold_potential_sentinel_tail(&mut s2),
            "__ITSY_END_0123456789abcdef_0_"
        );
        assert_eq!(s2, "output\n");

        let mut s3 = String::from("__ITSY_END_0123456789abcdef_0_\r");
        assert_eq!(
            hold_potential_sentinel_tail(&mut s3),
            "__ITSY_END_0123456789abcdef_0_\r"
        );
        assert_eq!(s3, "");

        let mut complete = String::from("output\n__ITSY_END_0123456789abcdef_0_\n");
        assert_eq!(hold_potential_sentinel_tail(&mut complete), "");
        assert_eq!(complete, "output\n__ITSY_END_0123456789abcdef_0_\n");

        let mut partial_normal = String::from("working without newline...");
        assert_eq!(hold_potential_sentinel_tail(&mut partial_normal), "");
        assert_eq!(partial_normal, "working without newline...");

        let mut oversize = format!("__ITSY_END_{}", "x".repeat(80));
        let orig = oversize.clone();
        assert_eq!(hold_potential_sentinel_tail(&mut oversize), "");
        assert_eq!(oversize, orig);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_stdout_chunk_boundary_and_stderr_never_splits_sentinel() {
        let dir = tempfile::tempdir().unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        // Hit multiple stdout sizes right around the 8192-byte chunk boundary
        // while concurrently writing to stderr so an unprotected chunk read
        // would interleave stderr into the middle of `\n__ITSY_END_..._0_\n`.
        for pad in [8175usize, 8180, 8185, 8190, 8192, 8200] {
            let cmd = format!(
                "python3 -c 'import sys; sys.stdout.write(\"a\"*{pad}); sys.stdout.flush(); sys.stderr.write(\"ERR_MARKER\\n\"*20); sys.stderr.flush()'"
            );
            let res = shell.run(&cmd).await;
            assert!(!res.timed_out, "sentinel split/hung at pad={pad}: {res:?}");
            assert_eq!(res.exit_code, 0, "pad={pad}: {res:?}");
            assert!(res.stdout.contains("ERR_MARKER"), "stderr missing at pad={pad}");
        }
        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_temp_script_handles_quotes_relative_tmpdir_fallback_return_and_cleanup() {
        let base = tempfile::tempdir().unwrap();
        let work = base.path().join("work");
        let sub = work.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        // 1. Temp dir with spaces and single quotes + `return` + timeout cleanup.
        let quoted_tmp = base.path().join("tmp with 'quotes' dir");
        std::fs::create_dir_all(&quoted_tmp).unwrap();

        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: work.clone(),
            timeout: Duration::from_secs(5),
            ..Default::default()
        }));

        let r_ok = shell
            .run_with_timeout_unix_dir("cd sub && echo QUOTED_TMP_OK", Duration::from_secs(5), &quoted_tmp)
            .await;
        assert_eq!(r_ok.exit_code, 0, "quoted temp dir must work: {r_ok:?}");
        assert!(r_ok.stdout.contains("QUOTED_TMP_OK"), "got {:?}", r_ok.stdout);

        // `return` at top level of sourced script exits only the sourced file and
        // preserves persistent shell state.
        let r_ret = shell
            .run_with_timeout_unix_dir(
                "export RET_STATE=kept; return 7; echo unreachable",
                Duration::from_secs(5),
                &quoted_tmp,
            )
            .await;
        assert_eq!(r_ret.exit_code, 7, "return exit code must propagate: {r_ret:?}");
        assert!(!r_ret.stdout.contains("unreachable"));
        let r_after = shell
            .run_with_timeout_unix_dir("basename \"$PWD\"; echo \"$RET_STATE\"", Duration::from_secs(5), &quoted_tmp)
            .await;
        assert_eq!(r_after.exit_code, 0);
        assert!(r_after.stdout.contains("sub") && r_after.stdout.contains("kept"));

        // Timeout must not leak `.itsy-cmd-*.sh` temp files.
        let r_to = shell
            .run_with_timeout_unix_dir("sleep 5", Duration::from_millis(150), &quoted_tmp)
            .await;
        assert!(r_to.timed_out);
        let leaked: Vec<_> = std::fs::read_dir(&quoted_tmp)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".itsy-cmd-"))
            .collect();
        assert!(leaked.is_empty(), "temp script leaked after timeout: {leaked:?}");

        // 2. Relative temp dir must resolve to an absolute path so persistent
        // shell commands still succeed after `cd sub` (relative path targeting
        // `quoted_tmp` under /tmp so nothing is written inside the repo).
        let depth = std::env::current_dir().unwrap().components().count();
        let mut rel_tmp = PathBuf::new();
        for _ in 0..depth {
            rel_tmp.push("..");
        }
        rel_tmp.push(quoted_tmp.strip_prefix("/").unwrap());
        assert!(!rel_tmp.is_absolute(), "test path must be relative: {rel_tmp:?}");
        let r_rel_cd = shell
            .run_with_timeout_unix_dir("cd sub && echo REL_TMP_OK", Duration::from_secs(5), &rel_tmp)
            .await;
        assert_eq!(r_rel_cd.exit_code, 0, "relative temp dir after cd must work: {r_rel_cd:?}");
        assert!(r_rel_cd.stdout.contains("REL_TMP_OK"), "got {:?}", r_rel_cd.stdout);
        let r_rel_in_sub = shell
            .run_with_timeout_unix_dir("basename \"$PWD\"", Duration::from_secs(5), &rel_tmp)
            .await;
        assert_eq!(r_rel_in_sub.exit_code, 0, "relative temp dir inside sub must work: {r_rel_in_sub:?}");
        assert!(r_rel_in_sub.stdout.contains("sub"), "got {:?}", r_rel_in_sub.stdout);

        // 3. Unwritable/nonexistent temp dir forces fallback `{ ... } </dev/null`,
        // including empty commands and trailing line-continuation backslashes.
        let missing_tmp = base.path().join("does_not_exist_tmpdir");
        let r_empty = shell
            .run_with_timeout_unix_dir("   ", Duration::from_secs(5), &missing_tmp)
            .await;
        assert_eq!(r_empty.exit_code, 0, "empty fallback command must not syntax-error: {r_empty:?}");
        let r_bs = shell
            .run_with_timeout_unix_dir("echo BACKSLASH_OK \\", Duration::from_secs(5), &missing_tmp)
            .await;
        assert!(!r_bs.timed_out, "trailing backslash in fallback must not hang: {r_bs:?}");
        assert_eq!(r_bs.exit_code, 0, "trailing backslash fallback: {r_bs:?}");
        assert!(r_bs.stdout.contains("BACKSLASH_OK"), "got {:?}", r_bs.stdout);

        shell.stop();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn persistent_shell_reports_cwd_without_leaking_marker_into_stdout() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("inner dir");
        std::fs::create_dir_all(&sub).unwrap();
        let shell = Arc::new(ShellSession::new(ShellOptions {
            cwd: dir.path().to_path_buf(),
            timeout: Duration::from_secs(5),
            contain_cwd: false,
            max_output_bytes: 64 * 1024,
        }));
        let r1 = shell.run("printf 'no_newline'").await;
        assert_eq!(r1.exit_code, 0);
        assert_eq!(r1.stdout, "no_newline");
        assert!(
            r1.shell_cwd.as_deref().is_some_and(|p| Path::new(p) == dir.path()
                || std::fs::canonicalize(p).ok() == std::fs::canonicalize(dir.path()).ok()),
            "expected root shell_cwd, got {:?}",
            r1.shell_cwd
        );

        let r2 = shell.run("cd 'inner dir' && echo moved").await;
        assert_eq!(r2.exit_code, 0);
        assert_eq!(r2.stdout, "moved");
        assert!(
            !r2.stdout.contains("_CWD="),
            "CWD sentinel marker must never leak into stdout: {:?}",
            r2.stdout
        );
        assert!(
            r2.shell_cwd.as_deref().is_some_and(|p| p.ends_with("inner dir")),
            "expected updated shell_cwd after cd, got {:?}",
            r2.shell_cwd
        );

        shell.stop();
    }

    #[test]
    fn strip_cwd_sentinel_line_preserves_interleaved_trailing_output() {
        let mut raw = "hello\n__SENT_CWD=/app/sub\nlate stderr line".to_string();
        let cwd = strip_cwd_sentinel_line(&mut raw, "__SENT_CWD=");
        assert_eq!(cwd.as_deref(), Some("/app/sub"));
        assert_eq!(raw, "hello\nlate stderr line");

        let mut clean = "line1\n__SENT_CWD=/app/dir\r".to_string();
        let cwd2 = strip_cwd_sentinel_line(&mut clean, "__SENT_CWD=");
        assert_eq!(cwd2.as_deref(), Some("/app/dir"));
        assert_eq!(clean, "line1");
    }
}
