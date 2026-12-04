//! Auto git context.
//!
//! When the user mentions phrases like "fix tests", "fix the bug",
//! "what changed", etc., we automatically include recent git diff + log
//! context. Sub-process invocations use argv arrays (never a shell) so
//! repository paths with spaces or unusual characters are safe.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::security::sanitize_tool_output;

static TRIGGERS: Lazy<Vec<Regex>> = Lazy::new(|| {
    let raws: &[&str] = &[
        r"(?i)\b(fix|debug|broken|failing|error|bug)\b.*\b(test|spec|check)\b",
        r"(?i)\bwhat('s| is| did).*chang",
        r"(?i)\brecent (change|commit|edit|update)",
        r"(?i)\bfix (the|this|my)\b",
        r"(?i)\bwhy (is|does|did).*fail",
        r"(?i)\brevert\b",
        r"(?i)\blast (change|commit|edit)",
    ];
    raws.iter().map(|r| Regex::new(r).expect("valid regex literal")).collect()
});

/// Does this message imply the user wants context about recent changes?
pub fn should_inject_git_context(message: &str) -> bool {
    TRIGGERS.iter().any(|re| re.is_match(message))
}

/// Structured view of the repository state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GitContext {
    pub unstaged_stat: Option<String>,
    pub staged_stat: Option<String>,
    pub diff_excerpt: Option<String>,
    pub last_commit: Option<String>,
}

const MAX_GIT_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

fn read_pipe_capped<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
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

fn run_cmd_with_timeout(cmd: &mut Command, timeout: Duration) -> Option<String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().ok()?;
    let stdout_pipe = child.stdout.take();

    let out_handle = std::thread::spawn(move || {
        stdout_pipe
            .map(|s| read_pipe_capped(s, MAX_GIT_OUTPUT_BYTES))
            .unwrap_or_default()
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    #[cfg(unix)]
                    {
                        let pid = child.id();
                        let _ = nix::sys::signal::killpg(
                            nix::unistd::Pid::from_raw(pid as i32),
                            nix::sys::signal::Signal::SIGKILL,
                        );
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };

    if !status.success() {
        return None;
    }
    let stdout_bytes = out_handle.join().unwrap_or_default();
    Some(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

fn run_git(cwd: &Path, args: &[&str], timeout_secs: u64) -> Option<String> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(cwd)
        .env("GIT_OPTIONAL_LOCKS", "0");
    run_cmd_with_timeout(&mut cmd, Duration::from_secs(timeout_secs.max(1)))
}

fn is_repo(cwd: &Path) -> bool {
    run_git(cwd, &["rev-parse", "--git-dir"], 3).is_some()
}

/// Collect the structured git context for `cwd`. Returns `None` outside a repo.
pub fn collect_git_context(cwd: &Path) -> Option<GitContext> {
    if !is_repo(cwd) {
        return None;
    }
    let mut ctx = GitContext::default();

    if let Some(unstaged) = run_git(cwd, &["diff", "--stat", "--no-color"], 5) {
        let trimmed = unstaged.trim();
        if !trimmed.is_empty() {
            let lines: Vec<&str> = trimmed.lines().collect();
            let capped = if lines.len() > 40 {
                let mut s = lines[..40].join("\n");
                s.push_str(&format!("\n... ({} more files)", lines.len() - 40));
                s
            } else {
                trimmed.to_string()
            };
            ctx.unstaged_stat = Some(sanitize_tool_output(&capped));
        }
    }

    if let Some(staged) = run_git(cwd, &["diff", "--cached", "--stat", "--no-color"], 5) {
        let trimmed = staged.trim();
        if !trimmed.is_empty() {
            ctx.staged_stat = Some(sanitize_tool_output(trimmed));
        }
    }

    if let Some(commit) = run_git(cwd, &["log", "--oneline", "-1"], 3) {
        let trimmed = sanitize_tool_output(commit.trim());
        if !trimmed.is_empty() {
            ctx.last_commit = Some(trimmed);
        }
    }

    Some(ctx)
}

/// Build the formatted prompt block used by the agent loop. `max_diff_lines`
/// caps the inline diff excerpt size.
pub fn get_git_diff_context_full(cwd: &Path, max_diff_lines: usize) -> Option<String> {
    let mut ctx = collect_git_context(cwd)?;

    // Diff excerpt — fetched lazily because it can be huge.
    if ctx.unstaged_stat.is_some() {
        if let Some(full) = run_git(cwd, &["diff", "--no-color"], 5) {
            let lines: Vec<&str> = full.lines().collect();
            let total = lines.len();
            let take = max_diff_lines.min(total);
            let mut excerpt = lines[..take].join("\n");
            if total > take {
                excerpt.push_str(&format!("\n... ({} more lines)", total - take));
            }
            if !excerpt.is_empty() {
                ctx.diff_excerpt = Some(sanitize_tool_output(&excerpt));
            }
        }
    }

    Some(format_context(&ctx))
}

/// Back-compat helper used by older callers — defaults to 100 lines of diff.
pub fn get_git_diff_context(cwd: &Path) -> Option<String> {
    get_git_diff_context_full(cwd, 100)
}

fn format_context(ctx: &GitContext) -> String {
    let mut body = String::new();
    if let Some(s) = &ctx.unstaged_stat {
        body.push_str(&format!("Unstaged changes:\n{}\n\n", s));
    }
    if let Some(d) = &ctx.diff_excerpt {
        body.push_str(&format!("{}\n", d));
    }
    if let Some(s) = &ctx.staged_stat {
        body.push_str(&format!("\nStaged changes:\n{}\n", s));
    }
    if let Some(c) = &ctx.last_commit {
        body.push_str(&format!("\nLast commit: {}\n", c));
    }
    if body.trim().is_empty() {
        return String::new();
    }
    format!("\n\n--- Recent git changes ---\n{}\n", body.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triggers_match_known_phrases() {
        assert!(should_inject_git_context("can you fix the tests please"));
        assert!(should_inject_git_context("what changed in the last commit?"));
        assert!(should_inject_git_context("revert that"));
        assert!(should_inject_git_context("why does the build fail"));
        assert!(!should_inject_git_context("hello there"));
    }

    /// Triggers must NOT false-positive on unrelated text.
    /// Anti-regression: a casual mention of "test" shouldn't inject git diff.
    #[test]
    fn triggers_dont_match_neutral_text() {
        assert!(!should_inject_git_context("hi"));
        assert!(!should_inject_git_context("explain quantum mechanics"));
        assert!(!should_inject_git_context("what is 2+2"));
        assert!(!should_inject_git_context("write a sorting function"));
        assert!(!should_inject_git_context(
            "the test pattern is foo.*bar"),
            "casual 'test' mention without fix-intent must NOT trigger");
    }

    /// More fix-intent triggers — covers the broader regex set.
    #[test]
    fn triggers_match_more_fix_intents() {
        assert!(should_inject_git_context("debug failing spec"));
        assert!(should_inject_git_context("broken check after merge"));
        assert!(should_inject_git_context("recent commit"));
        assert!(should_inject_git_context("last edit"));
        assert!(should_inject_git_context("fix this"));
    }

    /// Empty / outside-repo cwd returns None — no panic, no fake context.
    #[test]
    fn collect_returns_none_outside_repo() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(collect_git_context(tmp.path()).is_none(),
            "non-git dir must return None");
        assert!(get_git_diff_context(tmp.path()).is_none(),
            "no prompt context for non-git dir");
    }

    /// `format_context` returns empty string when GitContext is empty (no
    /// recently-changed files): no useless "--- Recent git changes ---" header.
    #[test]
    fn format_empty_context_returns_empty_string() {
        let ctx = GitContext::default();
        assert_eq!(format_context(&ctx), "");
    }

    /// `format_context` includes the section headers when fields are set.
    #[test]
    fn format_context_includes_section_headers() {
        let ctx = GitContext {
            unstaged_stat: Some("a.rs | 5".into()),
            staged_stat: Some("b.rs | 3".into()),
            diff_excerpt: Some("@@ +1,3 @@\n+new line".into()),
            last_commit: Some("abc123 first".into()),
        };
        let out = format_context(&ctx);
        assert!(out.contains("Unstaged changes:"));
        assert!(out.contains("Staged changes:"));
        assert!(out.contains("Last commit:"));
        assert!(out.contains("Recent git changes"));
        assert!(out.contains("@@ +1,3 @@"),
            "diff excerpt must be embedded verbatim");
    }

    #[cfg(unix)]
    #[test]
    fn run_cmd_with_timeout_kills_slow_process_promptly() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 10 & wait"]);
        let started = Instant::now();
        let res = run_cmd_with_timeout(&mut cmd, Duration::from_millis(200));
        assert!(res.is_none(), "timed-out command must return None");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout must terminate slow process promptly; took {:?}",
            started.elapsed()
        );
    }
}
