//! Dispatches the 18+ built-in tools and forwards
//! plugin/MCP calls through the registered adapters.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::config::Flags;
use crate::mcp_bridge::McpBridge;
use crate::memory::MemoryStore;
use crate::security::{
    build_command, escape_shell_arg, safe_resolve_path, sanitize_tool_output,
    strip_ansi, PathOptions,
};
use crate::session::file_state::get_file_state_tracker;
use crate::session::snapshot::get_snapshot_manager;
use crate::session::file_state::FileStateTracker;
use crate::session::snapshot::SnapshotManager;
use crate::tools_impl::file_tree::format_smart_listing;
use crate::tools_impl::mcp_client::McpClient;
use crate::tools_impl::read_tracker::ReadTracker;
use crate::tools_impl::read_tracker::get_read_tracker;
use crate::tools_impl::shell_session::{get_shell, ShellOptions};
use crate::tools_impl::web_browse::{web_fetch, web_search};
use crate::Config;

/// Shared execution context handed to [`execute_tool`].
pub struct ExecCtx<'a> {
    pub config: &'a Config,
    pub flags: &'a Flags,
    pub memory: Arc<Mutex<MemoryStore>>,
    pub mcp_bridge: Option<Arc<McpBridge>>,
    pub mcp_client: Option<Arc<McpClient>>,
    pub fullscreen: Option<Arc<crate::fullscreen::Fullscreen>>,
    pub read_tracker: &'a ReadTracker,
    pub file_state: &'a FileStateTracker,
    pub snapshot_manager: &'a SnapshotManager,
}

const MAX_CONTENT_CHARS: usize = 8000;

/// Return the first `n` newline-terminated lines of `s`, or all of `s` if
/// it has fewer lines. Result is always a valid str slice of the input.
pub fn first_n_lines(s: &str, n: usize) -> &str {
    let mut count = 0;
    for (i, c) in s.char_indices() {
        if c == '\n' {
            count += 1;
            if count >= n {
                return &s[..i];
            }
        }
    }
    s
}

/// Cap a tool result to a context-aware character limit.
///
/// `context_ratio` is `last_prompt_tokens / detected_window` (0.0 = empty,
/// 1.0 = full). When truncating, return the first 30 lines plus an explicit
/// grep/offset directive.
pub fn cap_tool_result(content: &str, context_ratio: f32) -> String {
    let char_cap: usize = if context_ratio < 0.40 {
        16_000
    } else if context_ratio < 0.65 {
        8_000
    } else {
        4000usize
    };

    if content.len() <= char_cap {
        return content.to_string();
    }

    let head = first_n_lines(content, 30);
    let head = if head.len() > char_cap {
        let mut end = char_cap;
        while end > 0 && !content.is_char_boundary(end) {
            end -= 1;
        }
        &content[..end]
    } else {
        head
    };
    format!(
        "{head}\n\n\
         [Output truncated — {} chars total. \
         Use bash+grep or read_file with start_line/end_line to target a specific range. \
         Do not re-read the full result.]",
        content.len()
    )
}

/// Truncate a string to `n` chars, preserving char boundary.
pub fn truncate_short(s: &str, n: usize) -> String {
    if s.len() <= n {
        return s.to_string();
    }
    let mut end = n;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

pub async fn execute_tool(name: &str, mut args: Value, ctx: &ExecCtx<'_>) -> Value {
    sanitize_args(&mut args);
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match name {
        "read_file" => exec_read_file_with_ctx(&args, &cwd, Some(ctx)).await,
        "read_original" => exec_read_original_with_ctx(&args, &cwd, Some(ctx)).await,
        "write_file" => exec_write_file(&args, &cwd, ctx).await,
        "append_file" => exec_append_file_with_ctx(&args, &cwd, Some(ctx)).await,
        "patch" => exec_read_and_patch_with_ctx(&args, &cwd, Some(ctx)).await,
        "bash" => exec_bash(&args, &cwd, ctx).await,
        "search" => exec_search(&args, &cwd).await,
        "find_files" => exec_find_files(&args, &cwd).await,
        "list_projects" => exec_list_projects(ctx, &cwd).await,
        "graph_search" => exec_graph_search(&args, ctx, &cwd).await,
        "explain_symbol" => exec_explain_symbol(&args, ctx, &cwd).await,
        "read_and_patch" => exec_read_and_patch_with_ctx(&args, &cwd, Some(ctx)).await,
        "create_and_run" => exec_create_and_run_with_ctx(&args, &cwd, Some(ctx)).await,
        "find_and_read" => exec_find_and_read(&args, &cwd).await,
        "search_and_read" => exec_search_and_read(&args, &cwd).await,
        "run" => exec_run(&args, &cwd).await,
        "memory_load" | "memory_remember" | "memory_list" | "memory_forget" => {
            exec_memory(name, &args, ctx).await
        }
        "web_search" => exec_web_search(&args).await,
        "web_fetch" => exec_web_fetch(&args).await,
        "propose_contract" => exec_propose_contract(&args, &cwd, ctx.config).await,
        "mark_assertion" => exec_mark_assertion(&args, &cwd, ctx.config).await,
        "mark_feature" => exec_mark_feature(&args, &cwd).await,
        "contract_status" => exec_contract_status().await,
        "close_contract" => exec_close_contract(&args, &cwd, ctx.config).await,
        "select_category" => {
            let cat = args.get("category").and_then(|v| v.as_str()).unwrap_or("read");
            json!({"result": format!("Category: {cat}. Proceed with your tool call."), "category": cat})
        }
        _ => {
            if let Some(mcp) = &ctx.mcp_client {
                if mcp.is_mcp_tool(name) {
                    return match mcp.call_tool(name, args).await {
                        Ok(v) => json!({"result": v}),
                        Err(e) => json!({"error": e.to_string()}),
                    };
                }
            }
            json!({"error": format!("Unknown tool: {name}")})
        }
    }
}

fn sanitize_args(args: &mut Value) {
    if let Some(obj) = args.as_object_mut() {
        for (_, v) in obj.iter_mut() {
            if let Some(s) = v.as_str() {
                *v = Value::String(strip_ansi(s));
            }
        }
    }
}

#[cfg(test)]
async fn exec_read_file(args: &Value, cwd: &Path) -> Value {
    exec_read_file_with_ctx(args, cwd, None).await
}

async fn exec_read_file_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "read_file rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("read_file rejected: {e}")}),
    };
    if !safe.full_path.exists() {
        return json!({"error": format!("File not found: {path}")});
    }
    if let Some(c) = ctx {
        c.read_tracker.record_read(&safe.full_path, cwd);
    }
    get_read_tracker().record_read(&safe.full_path, cwd);
    let content = match fs::read_to_string(&safe.full_path) {
        Ok(c) => c,
        Err(e) => return json!({"error": e.to_string()}),
    };
    let lines: Vec<&str> = content.split('\n').collect();
    let total = lines.len();
    // Primary parameters are `start_line`/`end_line` (1-indexed); also tolerate
    // `offset`/`limit` as fallback aliases when a model supplies those instead.
    let start_opt = args.get("start_line").or_else(|| args.get("offset")).and_then(|v| v.as_u64());
    let end_opt = args.get("end_line").and_then(|v| v.as_u64()).or_else(|| {
        args.get("limit").and_then(|v| v.as_u64()).map(|lim| {
            let s = start_opt.unwrap_or(1).max(1);
            s.saturating_add(lim).saturating_sub(1)
        })
    });
    let start = start_opt.map(|n| n.saturating_sub(1) as usize).unwrap_or(0);
    let end = end_opt.map(|n| n as usize).unwrap_or(total);
    let slice = &lines[start.min(total)..end.min(total)];
    let safe_slice: Vec<String> = slice.iter().map(|l| sanitize_tool_output(l)).collect();
    let numbered: String = safe_slice
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>4}│ {l}", start + i + 1))
        .collect::<Vec<_>>()
        .join("\n");

    if start_opt.is_none() && end_opt.is_none() {
        let global_res = get_file_state_tracker().record(&safe.full_path, &content);
        let rec = if let Some(c) = ctx {
            c.file_state.record(&safe.full_path, &content)
        } else {
            global_res
        };
        match rec {
            crate::session::file_state::RecordResult::Unchanged => {
                return json!({"result": format!("{path} ({total} lines — unchanged since last read, no diff)")});
            }
            crate::session::file_state::RecordResult::Diff { diff, full_length } => {
                return json!({"result": format!("{path} changes since last read ({full_length} lines total):\n{}", sanitize_tool_output(&diff))});
            }
            _ => {}
        }

        // Summarize large files (>200 lines) via the features adapter.
        // Matches JS Feature 2: context savings on large files with no range.
        if total > 200 {
            if let Some(summary) = crate::runtime::features::summarize::summarize_file_compiled(path, &content, 600).await {
                if summary.len() > 50 {
                    return json!({"result": format!("{path} ({total} lines — summarized):\n{}", sanitize_tool_output(&summary))});
                }
            }
        }
    }
    json!({"result": format!("{path} ({total} lines):\n{numbered}")})
}

#[cfg(test)]
async fn exec_read_original(args: &Value, cwd: &Path) -> Value {
    exec_read_original_with_ctx(args, cwd, None).await
}

async fn exec_read_original_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "read_original rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("read_original rejected: {e}")}),
    };
    let orig = ctx
        .and_then(|c| c.file_state.get_original(&safe.full_path))
        .or_else(|| get_file_state_tracker().get_original(&safe.full_path));
    match orig {
        Some(content) => {
            let total = content.split('\n').count();
            let numbered: String = content
                .split('\n')
                .enumerate()
                .map(|(i, l)| format!("{:>4}│ {}", i + 1, sanitize_tool_output(l)))
                .collect::<Vec<_>>()
                .join("\n");
            json!({"result": format!("{path} (original, {total} lines):\n{numbered}")})
        }
        None => {
            json!({"error": format!(
                "No original content recorded for {path}. \
                read_original only works for files that were read with read_file earlier this session."
            )})
        }
    }
}

async fn exec_write_file(args: &Value, cwd: &Path, ctx: &ExecCtx<'_>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "write_file rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("write_file rejected: {e}")}),
    };
    // write_file is for creating new files only. Edits to existing files must
    // use read_and_patch so the model always works from current content.
    if safe.full_path.exists() {
        return json!({
            "error": format!(
                "write_file rejected: '{path}' already exists. \
                 Use read_and_patch to edit existing files — it reads the current content \
                 atomically so you never accidentally overwrite with stale data."
            )
        });
    }
    if let Some(dir) = safe.full_path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
    if content.len() > MAX_CONTENT_CHARS {
        return json!({
            "error": format!(
                "write_file: content too large ({} lines / {}KB). \
                 Keep each write_file under 60 lines; use append_file for additional sections.",
                content.split('\n').count(),
                content.len() / 1024,
            )
        });
    }
    ctx.snapshot_manager.note(&safe.full_path, None);
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, None);
    if let Err(e) = fs::write(&safe.full_path, content) {
        return json!({"error": e.to_string()});
    }
    ctx.read_tracker.record_write(&safe.full_path, cwd);
    get_read_tracker().record_write(&safe.full_path, cwd);
    ctx.file_state.record_write_with_original(&safe.full_path, Some(""), content);
    get_file_state_tracker().record_write_with_original(&safe.full_path, Some(""), content);
    let lines = content.split('\n').count();
    json!({"result": format!("Created {path} ({lines} lines)"), "action": "Created", "path": path, "lines": lines})
}

#[cfg(test)]
async fn exec_append_file(args: &Value, cwd: &Path) -> Value {
    exec_append_file_with_ctx(args, cwd, None).await
}

async fn exec_append_file_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "append_file rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("append_file rejected: {e}")}),
    };
    let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
    if content.len() > 8000 {
        return json!({"error": format!("append_file: chunk too large ({} KB). Keep each append under 60 lines.", content.len() / 1024)});
    }
    if !safe.full_path.exists() {
        return json!({"error": format!("append_file: file not found: {path}. Create it first with write_file.")});
    }
    let before = fs::read_to_string(&safe.full_path).unwrap_or_default();
    if let Some(c) = ctx {
        c.snapshot_manager.note(&safe.full_path, Some(before.clone()));
    }
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, Some(before.clone()));
    let sep = if !before.is_empty() && !before.ends_with('\n') { "\n" } else { "" };
    let new = format!("{before}{sep}{content}");
    if let Err(e) = fs::write(&safe.full_path, &new) {
        return json!({"error": e.to_string()});
    }
    if let Some(c) = ctx {
        c.file_state.record_write_with_original(&safe.full_path, Some(&before), &new);
        c.read_tracker.record_write(&safe.full_path, cwd);
    }
    get_file_state_tracker().record_write_with_original(&safe.full_path, Some(&before), &new);
    get_read_tracker().record_write(&safe.full_path, cwd);
    let total = new.split('\n').count();
    let added = content.split('\n').count();
    json!({"result": format!("Appended {added} lines to {path} (now {total} lines total)"), "action": "Appended", "path": path})
}

async fn exec_bash(args: &Value, cwd: &Path, _ctx: &ExecCtx<'_>) -> Value {
    let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
        return json!({"error": "bash: command missing"});
    };
    let command = rtk_rewrite(command);

    let blocking = regex::Regex::new(r"(?i)^(node|python|python3|ruby|php|go run|deno run|bun run)\s+.*\b(server\.(js|py|rb|php|ts)|app\.(js|py|rb|php|ts))\b").expect("valid regex literal");
    let explicit = regex::Regex::new(r"(?i)\b(uvicorn|gunicorn|rails\s+s|npm\s+start|yarn\s+start|npm\s+run\s+dev|python3?\s+-m\s+(flask|django|uvicorn|aiohttp\.web|fastapi)|puma|unicorn|passenger)\b").expect("valid regex literal");
    if (blocking.is_match(&command) || explicit.is_match(&command))
        && !command.contains("--check")
        && !command.contains("--version")
        && !command.contains("test")
    {
        return json!({
            "result": format!("Refused: \"{command}\" would start a long-running server that blocks. Use \"node --check <file>\" to verify syntax, or describe what you want to test and I'll use a non-blocking approach."),
            "error": "Blocking command detected",
            "command": command,
        });
    }
    // Interactive-stdin guard
    let script_re = regex::Regex::new(r#"(?:^|\s)(python3?|node|ruby)\s+["']?([^\s"']+)"#).expect("valid regex literal");
    if let Some(caps) = script_re.captures(&command) {
        let target_rel = caps[2].to_string();
        let target = cwd.join(&target_rel);
        if target.exists() && !command.contains("--check") && !command.contains("-c") && !command.contains("-m") {
            if let Ok(fc) = fs::read_to_string(&target) {
                if fc.contains("input(") || fc.contains("readline.question") || fc.contains("process.stdin.on") {
                    return json!({
                        "result": format!("Refused: \"{command}\" — file contains interactive input() calls that block in non-interactive mode. File created successfully. Verify syntax: python -m py_compile {target_rel}"),
                        "error": "Interactive script detected",
                        "command": command,
                    });
                }
            }
        }
    }

    let marker = create_bash_marker();

    let bash_timeout_secs = crate::settings::get().bash_timeout.max(1) as u64;
    let persistent = crate::settings::get().shell_persist;
    if persistent {
        let shell = get_shell(ShellOptions {
            cwd: cwd.to_path_buf(),
            timeout: std::time::Duration::from_secs(bash_timeout_secs),
            ..Default::default()
        });
        let result = shell.run(&command).await;
        let max_output = if crate::settings::get().detected_window < 64_000 { 1500 } else { 3000 };
        let trimmed = trim_output(&result.stdout, max_output);
        if result.timed_out {
            if let Some(ref m) = marker { let _ = fs::remove_file(m); }
            return json!({"result": if trimmed.is_empty() { "(no output before timeout)".to_string() } else { trimmed.clone() }, "error": format!("Timed out (killed after {bash_timeout_secs}s)"), "command": command});
        }
        if let Some(ref m) = marker { record_bash_mutations(m, cwd); let _ = fs::remove_file(m); }
        if let Some(err) = result.error {
            return json!({"result": trimmed, "error": err, "command": command});
        }
        if result.exit_code != 0 {
            // grep/rg exit 1 with no output = no matches found, not an error.
            if result.exit_code == 1 && trimmed.is_empty() && is_grep_command(&command) {
                return json!({"result": "(no matches found)", "command": command});
            }
            let body = if trimmed.is_empty() { "(no output)".to_string() } else { trimmed.clone() };
            let error_diagnosis = crate::settings::get().error_diagnosis;
            let with_hint = maybe_prepend_error_diagnosis(
                error_diagnosis,
                &command,
                &body,
                result.exit_code,
            )
            .await;
            return json!({"result": with_hint, "error": format!("Exit code {}", result.exit_code), "command": command});
        }
        return json!({"result": if trimmed.is_empty() { "(no output)".to_string() } else { trimmed }, "command": command});
    }

    // Fallback: one-shot with enforced timeout
    let timeout = std::time::Duration::from_secs(bash_timeout_secs);
    let output = run_shell_with_timeout(&command, cwd, timeout);
    if let Some(ref m) = marker { record_bash_mutations(m, cwd); let _ = fs::remove_file(m); }
    match output {
        Ok(combined) => {
            let trimmed = trim_output(&sanitize_tool_output(&combined), 3000);
            json!({"result": if trimmed.is_empty() { "(no output)".to_string() } else { trimmed }, "command": command})
        }
        Err((combined, code)) => {
            let trimmed = trim_output(&sanitize_tool_output(&combined), 3000);
            if code == 1 && trimmed.is_empty() && is_grep_command(&command) {
                return json!({"result": "(no matches found)", "command": command});
            }
            if code == 124 {
                return json!({"result": if trimmed.is_empty() { "(no output before timeout)".to_string() } else { trimmed }, "error": format!("Timed out (killed after {bash_timeout_secs}s)"), "command": command});
            }
            let error_diagnosis = crate::settings::get().error_diagnosis;
            let with_hint = maybe_prepend_error_diagnosis(
                error_diagnosis,
                &command,
                &trimmed,
                code,
            )
            .await;
            json!({"result": with_hint, "error": format!("Exit code {}", code), "command": command})
        }
    }
}

/// True when `cmd` is a pure grep/rg invocation (exit 1 = no matches, not error).
fn is_grep_command(cmd: &str) -> bool {
    let t = cmd.trim();
    // Walk the last statement in the command, handling `|`, `&&`, and `;` chains.
    // Examples: "grep foo bar", "pdflatex ... | grep Overfull",
    //           "cd /app && grep -n pattern file", "make build; grep err log"
    let after_pipe = t.rsplit('|').next().unwrap_or(t).trim();
    let last_stmt = after_pipe.rsplit("&&").next().unwrap_or(after_pipe).trim();
    let last_stmt = last_stmt.rsplit(';').next().unwrap_or(last_stmt).trim();
    let first_word = last_stmt.split_whitespace().next().unwrap_or("");
    matches!(first_word, "grep" | "rg" | "egrep" | "fgrep")
}

/// Call the LLM error-diagnosis prompt and prepend a `[ERROR-DIAGNOSIS]`
/// block to `body` if a useful hint comes back. Falls back silently
/// when the feature is disabled or the LLM call errors.
async fn maybe_prepend_error_diagnosis(
    enabled: bool,
    command: &str,
    output: &str,
    exit_code: i32,
) -> String {
    if !enabled {
        return output.to_string();
    }
    let Some(diag) = crate::runtime::features::diagnose::diagnose_error(command, output, exit_code).await else {
        return output.to_string();
    };
    let loc = match (&diag.file, diag.line) {
        (Some(f), Some(l)) => format!(" in {f}:{l}"),
        (Some(f), None) => format!(" in {f}"),
        _ => String::new(),
    };
    format!(
        "[ERROR-DIAGNOSIS] Type: {}{}. Fix: {}\n\n{}",
        diag.kind, loc, diag.suggestion, output
    )
}

fn rtk_rewrite(command: &str) -> String {
    if !crate::settings::get().rtk {
        return command.to_string();
    }
    if which::which("rtk").is_err() {
        return command.to_string();
    }
    let trimmed = command.trim_start();
    if trimmed.starts_with("rtk ") {
        return command.to_string();
    }
    let rewrites = [
        r"^git\s+(status|log|diff|add|commit|push|pull|fetch|branch|show)\b",
        r"^(cargo\s+test|jest|vitest|pytest|go\s+test|npm\s+test|yarn\s+test|pnpm\s+test|rake\s+test|rspec)\b",
        r"^(cargo\s+build|cargo\s+clippy|tsc\b|eslint|ruff\s+check|golangci-lint|rubocop)\b",
        r"^(ls|find\s|grep\s|rg\s)",
        r"^docker\s+(ps|images|logs|compose\s+ps)\b",
        r"^kubectl\s+(get\s+pods|logs|get\s+services)\b",
        r"^(npm\s+list|pnpm\s+list|yarn\s+list)\b",
    ];
    for pat in rewrites {
        if regex::Regex::new(pat).map(|r| r.is_match(trimmed)).unwrap_or(false) {
            return format!("rtk {trimmed}");
        }
    }
    command.to_string()
}

fn trim_output(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let head_len = max.saturating_sub(500);
    let head = crate::security::truncate_utf8(s, head_len);
    let tail = crate::security::tail_utf8(s, 300);
    format!("{head}\n...(truncated)...\n{tail}")
}

async fn exec_search(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    let path = args.get("path").and_then(|v| v.as_str()).map(|p| p.to_string());
    let safe_path: String = match path {
        Some(p) => match safe_resolve_path(&p, cwd, PathOptions::default()) {
            Ok(s) => s.full_path.to_string_lossy().into_owned(),
            Err(e) => return json!({"error": format!("search rejected: {e}")}),
        },
        None => ".".into(),
    };
    let cmd = format!(
        "{} -- {}",
        build_command("rg", &["--line-number", "--max-count", "10", "-C", "1", "-e"], &[pattern]),
        escape_shell_arg(&safe_path),
    );
    let out = run_shell(&cmd, cwd);
    json!({"result": truncate(&sanitize_tool_output(&out.unwrap_or_else(|_| "No matches found.".into())), 3000)})
}

async fn exec_find_files(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    if pattern.is_empty() || pattern == "*" || pattern == "**" {
        let hint = args.get("hint").and_then(|v| v.as_str()).unwrap_or("");
        let listing = format_smart_listing(cwd, hint, 50);
        return json!({"result": listing});
    }
    let cmd = format!(
        "rg --files {} {} {}",
        escape_shell_arg(&format!("--glob={pattern}")),
        escape_shell_arg("--glob=!node_modules"),
        escape_shell_arg("--glob=!.git"),
    );
    match run_shell(&cmd, cwd) {
        Ok(output) => {
            let files: Vec<&str> = output.lines().take(30).filter(|l| !l.is_empty()).collect();
            if files.is_empty() {
                json!({"result": "No files found."})
            } else {
                json!({"result": format!("Found {} files:\n{}", files.len(), files.join("\n"))})
            }
        }
        Err(_) => json!({"result": "No files found."}),
    }
}

async fn exec_list_projects(ctx: &ExecCtx<'_>, cwd: &Path) -> Value {
    // Native code graph: preferred path.
    if let Some(graph) = crate::code_graph::try_get_code_graph() {
        if let Ok(repos) = graph.list_repos() {
            if !repos.is_empty() {
                let mut out = format!("Workspace: {} indexed projects\n\n", repos.len());
                for r in &repos {
                    let langs = if r.languages.is_empty() {
                        "?".to_string()
                    } else {
                        r.languages.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
                    };
                    out.push_str(&format!(
                        "• {} — {} files, {} symbols, {}\n",
                        r.name, r.file_count, r.symbol_count, langs
                    ));
                }
                return json!({"result": out});
            }
        }
    }

    // Legacy MCP path: still honoured while the JS server is around.
    if let Some(bridge) = &ctx.mcp_bridge {
        if let Some(result) = bridge.call("tools/call", json!({"name": "list_repos", "arguments": {}})).await {
            if let Some(text) = result.pointer("/content/0/text").and_then(|t| t.as_str()) {
                if let Ok(data) = serde_json::from_str::<Value>(text) {
                    let repos = data.get("repos").and_then(|r| r.as_array()).cloned().unwrap_or_default();
                    if repos.is_empty() {
                        return json!({"result": "No projects indexed yet. The code graph is empty."});
                    }
                    let mut out = format!("Workspace: {} indexed projects\n\n", repos.len());
                    for r in &repos {
                        out.push_str(&format!(
                            "• {} — {} files, {} symbols, {}\n",
                            r.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                            r.get("file_count").and_then(|v| v.as_u64()).map(|n| n.to_string()).unwrap_or_else(|| "?".into()),
                            r.get("symbol_count").and_then(|v| v.as_u64()).map(|n| n.to_string()).unwrap_or_else(|| "?".into()),
                            r.get("languages").and_then(|v| v.as_array()).map(|arr| arr.iter().filter_map(|v| v.as_str()).take(4).collect::<Vec<_>>().join(", ")).unwrap_or_else(|| "?".into()),
                        ));
                    }
                    return json!({"result": out});
                }
            }
        }
    }
    json!({"result": format!("Files in {}:\n{}", cwd.display(), format_smart_listing(cwd, "", 40))})
}

async fn exec_graph_search(args: &Value, ctx: &ExecCtx<'_>, cwd: &Path) -> Value {
    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
    let max_tokens = args.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(4000);

    // Native code graph.
    if let Some(graph) = crate::code_graph::try_get_code_graph() {
        if let Ok(hits) = graph.search_graph(query, max_tokens as u32) {
            if !hits.is_empty() {
                let mut out = String::new();
                for h in &hits {
                    out.push_str(&format!("{} ({}, {}:{})\n", h.name, h.kind, h.file, h.line));
                    if let Some(sig) = &h.signature {
                        out.push_str(&format!("  {}\n", sig));
                    }
                    if let Some(snip) = &h.snippet {
                        out.push_str(snip);
                        if !snip.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                    out.push('\n');
                }
                return json!({"result": truncate(&sanitize_tool_output(&out), 3000)});
            }
        }
    }

    if let Some(bridge) = &ctx.mcp_bridge {
        if let Some(result) = bridge.call("tools/call", json!({"name": "search_graph", "arguments": {"query": query, "max_tokens": max_tokens}})).await {
            if let Some(content) = result.get("content").and_then(|c| c.as_array()) {
                let text: String = content.iter().filter_map(|c| c.get("text").and_then(|t| t.as_str()).map(String::from)).collect::<Vec<_>>().join("\n");
                return json!({"result": sanitize_tool_output(&text)});
            }
        }
    }
    let cmd = build_command("rg", &["--line-number", "--max-count", "5", "-e"], &[query]) + " -- .";
    let out = run_shell(&cmd, cwd).unwrap_or_else(|_| "No matches found in code graph or files.".into());
    json!({"result": truncate(&sanitize_tool_output(&out), 3000)})
}

async fn exec_explain_symbol(args: &Value, ctx: &ExecCtx<'_>, cwd: &Path) -> Value {
    let symbol = args.get("symbol").and_then(|v| v.as_str()).unwrap_or("");

    // Native code graph.
    if let Some(graph) = crate::code_graph::try_get_code_graph() {
        if let Ok(Some(exp)) = graph.explain_symbol(symbol) {
            let mut out = format!("{} ({}) at {}:{}\n", exp.name, exp.kind, exp.file, exp.line);
            if let Some(sig) = &exp.signature {
                out.push_str(&format!("Signature: {}\n", sig));
            }
            if exp.callers.is_empty() {
                out.push_str("Callers: (none)\n");
            } else {
                out.push_str("Callers:\n");
                for c in exp.callers.iter().take(10) {
                    out.push_str(&format!("  - {} ({}:{})\n", c.name, c.file, c.line));
                }
            }
            if exp.callees.is_empty() {
                out.push_str("Callees: (none)\n");
            } else {
                out.push_str("Callees:\n");
                for c in exp.callees.iter().take(10) {
                    out.push_str(&format!("  - {} ({}:{})\n", c.name, c.file, c.line));
                }
            }
            if let Some(snip) = &exp.snippet {
                out.push_str("Snippet:\n");
                out.push_str(snip);
                if !snip.ends_with('\n') {
                    out.push('\n');
                }
            }
            return json!({"result": sanitize_tool_output(&out)});
        }
    }

    if let Some(bridge) = &ctx.mcp_bridge {
        if let Some(result) = bridge.call("tools/call", json!({"name": "explain_symbol", "arguments": {"symbol": symbol}})).await {
            if let Some(content) = result.get("content").and_then(|c| c.as_array()) {
                let text: String = content.iter().filter_map(|c| c.get("text").and_then(|t| t.as_str()).map(String::from)).collect::<Vec<_>>().join("\n");
                return json!({"result": sanitize_tool_output(&text)});
            }
        }
    }
    let sym_re = regex::Regex::new(r"^[A-Za-z_][A-Za-z0-9_:.$-]*$").expect("valid regex literal");
    if !sym_re.is_match(symbol) {
        return json!({"result": format!("Symbol \"{symbol}\" is not a valid identifier.")});
    }
    let cmd = format!("rg --line-number {} . --max-count 10", escape_shell_arg(&format!(r"\b{symbol}\b")));
    let out = run_shell(&cmd, cwd).unwrap_or_default();
    json!({"result": sanitize_tool_output(&format!("References to {symbol}:\n{}", truncate(&out, 2000)))})
}

#[cfg(test)]
async fn exec_read_and_patch(args: &Value, cwd: &Path) -> Value {
    exec_read_and_patch_with_ctx(args, cwd, None).await
}

async fn exec_read_and_patch_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "read_and_patch rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("read_and_patch rejected: {e}")}),
    };
    if !safe.full_path.exists() {
        return json!({"error": format!("File not found: {path}")});
    }
    let content = match fs::read_to_string(&safe.full_path) {
        Ok(c) => c,
        Err(e) => return json!({"error": e.to_string()}),
    };
    let old_str = args.get("old_str").and_then(|v| v.as_str()).unwrap_or("");
    let new_str = args.get("new_str").and_then(|v| v.as_str()).unwrap_or("");
    if old_str.is_empty() {
        return json!({"error": "read_and_patch rejected: old_str must be non-empty"});
    }
    let count = content.matches(old_str).count();
    if count == 0 {
        return json!({"error": format!("old_str not found in {path}")});
    }
    if count > 1 {
        return json!({"error": format!("old_str matches {count} locations. Be more specific.")});
    }
    if let Some(c) = ctx {
        c.snapshot_manager.note(&safe.full_path, Some(content.clone()));
    }
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, Some(content.clone()));
    let new_content = content.replacen(old_str, new_str, 1);
    if let Err(e) = fs::write(&safe.full_path, &new_content) {
        return json!({"error": e.to_string()});
    }
    if let Some(c) = ctx {
        c.file_state.record_write_with_original(&safe.full_path, Some(&content), &new_content);
        c.read_tracker.record_write(&safe.full_path, cwd);
    }
    get_file_state_tracker().record_write_with_original(&safe.full_path, Some(&content), &new_content);
    get_read_tracker().record_write(&safe.full_path, cwd);
    let prefix = new_content.split(new_str).next().unwrap_or("");
    let line_num = prefix.split('\n').count();
    if let Some(fs_tui) = ctx.and_then(|c| c.fullscreen.as_ref()) {
        fs_tui.add_diff(path, old_str, new_str, line_num as u32);
    }
    json!({"result": format!("Read and patched {path} at line {line_num}"), "action": "Edited", "path": path, "line": line_num})
}

#[cfg(test)]
async fn exec_create_and_run(args: &Value, cwd: &Path) -> Value {
    exec_create_and_run_with_ctx(args, cwd, None).await
}

async fn exec_create_and_run_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return json!({"error": "create_and_run rejected: path missing"});
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("create_and_run rejected: {e}")}),
    };
    if let Some(dir) = safe.full_path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
    if content.len() > 8000 {
        return json!({"error": format!("create_and_run: content too large ({} lines). Use write_file (skeleton) + append_file (sections) + bash to run.", content.split('\n').count())});
    }
    let before = fs::read_to_string(&safe.full_path).ok();
    if let Some(c) = ctx {
        c.snapshot_manager.note(&safe.full_path, before.clone());
    }
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, before.clone());
    if let Err(e) = fs::write(&safe.full_path, content) {
        return json!({"error": e.to_string()});
    }
    let orig = before.as_deref().or(Some(""));
    if let Some(c) = ctx {
        c.file_state.record_write_with_original(&safe.full_path, orig, content);
        c.read_tracker.record_write(&safe.full_path, cwd);
    }
    get_file_state_tracker().record_write_with_original(&safe.full_path, orig, content);
    get_read_tracker().record_write(&safe.full_path, cwd);
    let lines = content.split('\n').count();
    let mut output = format!("Created {path} ({lines} lines)");
    let mut cmd_error = false;
    if let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
        let interactive = content.contains("input(")
            || content.contains("readline")
            || content.contains("process.stdin")
            || content.contains("Scanner(")
            || content.contains("gets")
            || content.contains("read()");
        if interactive {
            output.push_str("\n⚠ File contains interactive input calls. Skipping execution.");
            return json!({"result": output, "action": "Created", "path": path, "lines": lines});
        }
        match run_shell(cmd, cwd) {
            Ok(out) => output.push_str(&format!("\n$ {cmd}\n{}", truncate(&out, 2000))),
            Err(e) => {
                cmd_error = true;
                output.push_str(&format!("\n$ {cmd}\nFAILED:\n{}", truncate(&e, 2000)));
            }
        }
    }
    if cmd_error {
        json!({"result": output, "action": "Created", "path": path, "lines": lines, "error": "Command failed"})
    } else {
        json!({"result": output, "action": "Created", "path": path, "lines": lines})
    }
}

async fn exec_find_and_read(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    let cmd = format!(
        "rg --files {} {} {}",
        escape_shell_arg(&format!("--glob={pattern}")),
        escape_shell_arg("--glob=!node_modules"),
        escape_shell_arg("--glob=!.git"),
    );
    let found = match run_shell(&cmd, cwd) {
        Ok(s) => s,
        Err(_) => return json!({"result": format!("No files found matching: {pattern}")}),
    };
    let files: Vec<&str> = found.lines().filter(|l| !l.is_empty()).collect();
    if files.is_empty() {
        return json!({"result": format!("No files found matching: {pattern}")});
    }
    let target = files[0];
    let safe = match safe_resolve_path(target, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("find_and_read rejected: {e}")}),
    };
    let content = match fs::read_to_string(&safe.full_path) {
        Ok(c) => c,
        Err(e) => return json!({"error": e.to_string()}),
    };
    let max_lines = args.get("read_lines").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
    let lines: Vec<&str> = content.split('\n').take(max_lines).collect();
    let numbered: String = lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>4}| {}", i + 1, sanitize_tool_output(l)))
        .collect::<Vec<_>>()
        .join("\n");
    let mut output = format!(
        "Found {} files. Reading {target} ({} lines):\n{numbered}",
        files.len(),
        content.split('\n').count(),
    );
    if files.len() > 1 {
        output.push_str(&format!("\n\nOther matches: {}", files[1..5.min(files.len())].join(", ")));
    }
    json!({"result": output})
}

async fn exec_search_and_read(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    let read_ctx = args.get("read_context").and_then(|v| v.as_u64()).map(|n| n as usize).filter(|n| *n > 0 && *n < 200).unwrap_or(10);
    let cmd = format!(
        "{} {} {} -- .",
        build_command("rg", &["--line-number", "-C", &read_ctx.to_string(), "--max-count", "3", "-e"], &[pattern]),
        escape_shell_arg("--glob=!node_modules"),
        escape_shell_arg("--glob=!.git"),
    );
    let out = run_shell(&cmd, cwd).unwrap_or_default();
    let clean = sanitize_tool_output(&out);
    let result = if clean.trim().is_empty() {
        "No matches.".to_string()
    } else {
        truncate(&clean, 4000)
    };
    json!({"result": result})
}

async fn exec_run(args: &Value, cwd: &Path) -> Value {
    let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
        return json!({"error": "run: command missing"});
    };
    let script_re = regex::Regex::new(r#"^(python3?|node|ruby)\s+["']?([^\s"']+)"#).expect("valid regex literal");
    if let Some(caps) = script_re.captures(command) {
        let target = cwd.join(&caps[2]);
        if target.exists() {
            if let Ok(content) = fs::read_to_string(&target) {
                if content.contains("input(") || content.contains("readline") || content.contains("process.stdin") {
                    return json!({"result": format!("Refused: \"{command}\" — interactive input detected."), "error": "Interactive script", "command": command});
                }
            }
        }
    }
    let timeout = args.get("timeout").and_then(|v| v.as_u64()).unwrap_or(30);
    match run_shell_with_timeout(command, cwd, std::time::Duration::from_secs(timeout)) {
        Ok(out) => json!({"result": truncate(&sanitize_tool_output(&out), 3000), "command": command}),
        Err((out, code)) => json!({"result": format!("EXIT {code}: {}", truncate(&out, 2500)), "error": format!("Exit {code}"), "command": command}),
    }
}

async fn exec_memory(name: &str, args: &Value, ctx: &ExecCtx<'_>) -> Value {
    let mut store = ctx.memory.lock();
    match name {
        "memory_load" => {
            let task = args.get("task").and_then(|v| v.as_str()).unwrap_or("");
            let objects = store.load_for_task(task);
            if objects.is_empty() {
                return json!({"result": "No relevant memory found."});
            }
            let formatted: String = objects
                .iter()
                .map(|o| format!("[{}] {}: {}", o.kind, o.title, o.content))
                .collect::<Vec<_>>()
                .join("\n\n");
            let tokens_used = objects.len() * 50;
            json!({"result": format!("Loaded {} memories ({} tokens):\n\n{}", objects.len(), tokens_used, formatted)})
        }
        "memory_remember" => {
            let kind = args.get("type").and_then(|v| v.as_str()).unwrap_or("context");
            let title = args.get("title").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let tags: Vec<String> = args.get("tags").and_then(|v| v.as_array()).map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
            let obj = store.remember(kind, title, content, tags);
            json!({"result": format!("Remembered [{}] \"{}\" ({})", obj.kind, obj.title, obj.id)})
        }
        "memory_list" => {
            let kind = args.get("type").and_then(|v| v.as_str());
            let objects = match kind {
                Some(t) => store.by_type(t),
                None => store.all(),
            };
            if objects.is_empty() {
                return json!({"result": "No memory stored."});
            }
            let list = objects.iter().map(|o| format!("[{}] ({}) {}", o.id, o.kind, o.title)).collect::<Vec<_>>().join("\n");
            json!({"result": list})
        }
        "memory_forget" => {
            let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let ok = store.forget(id);
            json!({"result": if ok { format!("Deleted {id}") } else { format!("Not found: {id}") }})
        }
        _ => json!({"result": ""}),
    }
}

async fn exec_web_search(args: &Value) -> Value {
    if !crate::settings::get().web_browse {
        return json!({"error": "Web browsing disabled. Set `[tools].web_browse = true` (or pass --web-browse)."});
    }
    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
    match web_search(query, 5).await {
        Ok(results) => {
            if results.is_empty() {
                json!({"result": "No results found."})
            } else {
                let formatted = results
                    .iter()
                    .enumerate()
                    .map(|(i, r)| format!("{}. {}\n   {}\n   {}", i + 1, r.title, r.url, r.snippet))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                json!({"result": formatted})
            }
        }
        Err(e) => json!({"error": e.to_string()}),
    }
}

async fn exec_web_fetch(args: &Value) -> Value {
    if !crate::settings::get().web_browse {
        return json!({"error": "Web browsing disabled. Set `[tools].web_browse = true` (or pass --web-browse)."});
    }
    let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
    match web_fetch(url, 5).await {
        Ok(content) => json!({"result": content}),
        Err(e) => json!({"error": e.to_string()}),
    }
}

// ─── Bash write detection ───────────────────────────────────────────────────

/// Touch a temp marker file, run `f`, then use `find -newer marker` to discover
/// every file the bash command actually modified — regardless of how it did so.
/// Returns the marker path; caller must clean it up.
fn create_bash_marker() -> Option<PathBuf> {
    let mut builder = tempfile::Builder::new();
    let f = builder.prefix(".itsy-watch-").tempfile().ok()?;
    let (_, path) = f.keep().ok()?;
    Some(path)
}

/// After a bash command completes, find all files newer than `marker` under `cwd`
/// and mark them dirty in the read tracker so subsequent patch/write_file calls
/// know a re-read is required.
fn record_bash_mutations(marker: &Path, cwd: &Path) {
    let out = Command::new("find")
        .args([
            cwd.as_os_str(),
            std::ffi::OsStr::new("-newer"),
            marker.as_os_str(),
            std::ffi::OsStr::new("-not"),
            std::ffi::OsStr::new("-path"),
            std::ffi::OsStr::new("*/.git/*"),
            std::ffi::OsStr::new("-not"),
            std::ffi::OsStr::new("-path"),
            std::ffi::OsStr::new("*/node_modules/*"),
            std::ffi::OsStr::new("-type"),
            std::ffi::OsStr::new("f"),
        ])
        .output();
    if let Ok(out) = out {
        let tracker = get_read_tracker();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let line = line.trim();
            if !line.is_empty() {
                tracker.record_write(Path::new(line), cwd);
            }
        }
    }
}

// ─── Shell helpers ──────────────────────────────────────────────────────────

fn run_shell(cmd: &str, cwd: &Path) -> Result<String, String> {
    let secs = crate::settings::get().bash_timeout.max(1) as u64;
    run_shell_with_timeout(cmd, cwd, std::time::Duration::from_secs(secs)).map_err(|(out, _)| out)
}

fn run_shell_with_timeout(
    cmd: &str,
    cwd: &Path,
    timeout: std::time::Duration,
) -> Result<String, (String, i32)> {
    use std::io::Read;
    use std::process::Stdio;

    let (program, args): (&str, Vec<&str>) = if cfg!(windows) {
        ("cmd.exe", vec!["/C", cmd])
    } else {
        ("bash", vec!["-c", cmd])
    };
    let mut child = match Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return Err((e.to_string(), -1)),
    };

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });

    let start = std::time::Instant::now();
    loop {
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let out_bytes = out_handle.join().unwrap_or_default();
            let err_bytes = err_handle.join().unwrap_or_default();
            let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
            combined.push_str(&String::from_utf8_lossy(&err_bytes));
            return Err((combined, 124));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let out_bytes = out_handle.join().unwrap_or_default();
                let err_bytes = err_handle.join().unwrap_or_default();
                let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
                combined.push_str(&String::from_utf8_lossy(&err_bytes));
                if status.success() {
                    return Ok(combined);
                } else {
                    return Err((combined, status.code().unwrap_or(-1)));
                }
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(25)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err((e.to_string(), -1));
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

// ── contract tools ─────────────────────────────────────────────────────────

async fn exec_propose_contract(args: &Value, cwd: &Path, config: &Config) -> Value {
    use crate::session::contract;
    let title = match args.get("title").and_then(|v| v.as_str()) {
        Some(t) if !t.trim().is_empty() && t.len() <= 200 => t.to_string(),
        Some(_) => return json!({"error": "title must be 1-200 chars"}),
        None => return json!({"error": "missing `title`"}),
    };
    let brief = match args.get("brief").and_then(|v| v.as_str()) {
        Some(b) if b.trim().len() >= 20 => b.to_string(),
        Some(_) => {
            return json!({
                "error": "`brief` must be at least 20 characters — describe what you'll do and what done looks like"
            })
        }
        None => return json!({"error": "missing `brief`"}),
    };
    let assertions_val = args.get("assertions").and_then(|v| v.as_array());
    let Some(arr) = assertions_val else {
        return json!({"error": "missing `assertions` array (need at least one)"});
    };
    if arr.is_empty() {
        return json!({"error": "`assertions` must contain at least one item"});
    }
    if arr.len() > 24 {
        return json!({
            "error": "more than 24 assertions — too many to track. Group related ones or split the contract."
        });
    }
    let mut assertions: Vec<(String, String)> = Vec::with_capacity(arr.len());
    let mut seen_ids = std::collections::HashSet::new();
    for (i, a) in arr.iter().enumerate() {
        let id = match a.get("id").and_then(|v| v.as_str()) {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => return json!({"error": format!("assertions[{i}]: missing or empty `id`")}),
        };
        if !seen_ids.insert(id.clone()) {
            return json!({"error": format!("duplicate assertion id `{id}`")});
        }
        let text = match a.get("text").and_then(|v| v.as_str()) {
            Some(s) if s.trim().len() >= 5 && s.len() <= 200 => s.trim().to_string(),
            Some(_) => {
                return json!({
                    "error": format!("assertions[{i}].text must be 5-200 chars; keep it to one testable statement")
                })
            }
            _ => return json!({"error": format!("assertions[{i}]: missing `text`")}),
        };
        assertions.push((id, text));
    }
    let features = args
        .get("features")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|f| {
                    let id = f.get("id").and_then(|v| v.as_str())?.to_string();
                    let description = f.get("description").and_then(|v| v.as_str())?.to_string();
                    let fulfills: Vec<String> = f
                        .get("fulfills")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    Some((id, description, fulfills))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    // Dual-model negotiation: if a second-opinion model is configured, run an
    // independent assertion proposal + reconciliation loop before creating the
    // contract. Falls back to the main model's assertions on any failure.
    let (assertions, negotiated) =
        crate::runtime::features::contract_review::negotiate_assertions(&brief, &title, assertions, config).await;

    if assertions.is_empty() {
        return json!({"error": "assertion negotiation produced an empty list — please retry"});
    }

    match contract::create(cwd, title.clone(), brief, assertions, features) {
        Ok(c) => {
            let note = if negotiated {
                " Assertions were negotiated between main and second-opinion models."
            } else {
                ""
            };
            json!({
                "result": format!(
                    "Contract `{}` created with {} assertions.{} \
                     Work the assertions, marking each with mark_assertion as you go. \
                     Call close_contract(\"completed\") when every assertion is non-pending.",
                    c.id,
                    c.assertions.len(),
                    note
                ),
                "contract_id": c.id,
                "title": c.title,
                "assertion_ids": c.assertions.iter().map(|a| a.id.clone()).collect::<Vec<_>>(),
                "negotiated": negotiated,
            })
        }
        Err(e) => json!({"error": format!("propose_contract: {e}")}),
    }
}

async fn exec_mark_assertion(args: &Value, cwd: &Path, config: &Config) -> Value {
    use crate::session::contract::{self, AssertionState, CommandEvidence};
    let Some(id) = args.get("id").and_then(|v| v.as_str()) else {
        return json!({"error": "missing assertion `id`"});
    };
    let Some(state_s) = args.get("state").and_then(|v| v.as_str()) else {
        return json!({"error": "missing `state` (passed | failed)"});
    };
    let state = match state_s {
        "passed" => AssertionState::Passed,
        "failed" => AssertionState::Failed,
        "skipped" => return json!({"error": "`skipped` is not allowed — assertions must be passed or failed. If verification is genuinely impossible, keep trying or explain why in the `evidence` field and mark `failed`."}),
        _ => return json!({"error": "`state` must be `passed` or `failed`"}),
    };
    let evidence = match args.get("evidence").and_then(|v| v.as_str()) {
        Some(s) if s.trim().len() >= 10 => s.trim().to_string(),
        _ => {
            return json!({
                "error": "`evidence` must be at least 10 chars — describe how you verified"
            })
        }
    };
    // Optional command run details.
    let check = match (
        args.get("command").and_then(|v| v.as_str()),
        args.get("exit_code").and_then(|v| v.as_i64()),
        args.get("observation").and_then(|v| v.as_str()),
    ) {
        (Some(cmd), Some(ec), Some(obs)) if !cmd.is_empty() && obs.len() >= 5 => {
            let lower = obs.trim().to_lowercase();
            if matches!(
                lower.as_str(),
                "ok" | "passed" | "passes" | "done" | "good" | "success" | "tests passed"
            ) {
                return json!({
                    "error": format!(
                        "observation \"{obs}\" is too vague — write the specific output you saw"
                    )
                });
            }
            Some(CommandEvidence {
                command: cmd.to_string(),
                exit_code: ec,
                observation: obs.to_string(),
                timestamp: contract::now_iso(),
            })
        }
        _ => None,
    };
    // For `passed`, require either a verification command or substantive evidence.
    if state == AssertionState::Passed && check.is_none() && evidence.len() < 30 {
        return json!({
            "error": "marking `passed` without a verification command requires substantive evidence (≥30 chars). \
                     Re-run the check and include command + observation."
        });
    }

    // Second opinion: before accepting "passed", ask the second model to
    // independently verify the evidence. Catches the model lying to itself.
    if state == AssertionState::Passed {
        let assertion_text = contract::current()
            .and_then(|c| c.assertions.iter().find(|a| a.id == id).map(|a| a.text.clone()))
            .unwrap_or_default();
        if !assertion_text.is_empty() {
            let cmd_str = check.as_ref().map(|c| c.command.as_str());
            let ec = check.as_ref().map(|c| c.exit_code);
            let obs_str = check.as_ref().map(|c| c.observation.as_str());
            if let Some(reason) = crate::runtime::features::contract_review::verify_assertion_passed(
                &assertion_text,
                &evidence,
                cmd_str,
                ec,
                obs_str,
                config,
            )
            .await
            {
                return json!({
                    "error": format!(
                        "[SECOND OPINION] Assertion {id} may not be passed: {reason}. \
                         Re-verify with a concrete command and clear output before marking passed."
                    )
                });
            }
        }
    }

    match contract::mark_assertion(cwd, id, state, evidence, check) {
        Ok(c) => {
            let counts = c.counts();
            json!({
                "result": format!(
                    "Marked {id} as {} ({} passed / {} failed / {} pending).",
                    state.as_str(),
                    counts.passed,
                    counts.failed,
                    counts.pending,
                ),
                "remaining_pending": counts.pending,
            })
        }
        Err(e) => json!({"error": format!("mark_assertion: {e}")}),
    }
}

async fn exec_mark_feature(args: &Value, cwd: &Path) -> Value {
    use crate::session::contract::{self, FeatureState};
    let Some(id) = args.get("id").and_then(|v| v.as_str()) else {
        return json!({"error": "missing feature `id`"});
    };
    let Some(state_s) = args.get("state").and_then(|v| v.as_str()) else {
        return json!({"error": "missing `state` (in_progress | done | cancelled)"});
    };
    let state = match state_s {
        "in_progress" => FeatureState::InProgress,
        "done" => FeatureState::Done,
        "cancelled" => FeatureState::Cancelled,
        _ => return json!({"error": "`state` must be in_progress | done | cancelled"}),
    };
    match contract::mark_feature(cwd, id, state) {
        Ok(_) => json!({"result": format!("Feature {id} marked {}", state.as_str())}),
        Err(e) => json!({"error": format!("mark_feature: {e}")}),
    }
}

async fn exec_contract_status() -> Value {
    use crate::session::contract;
    match contract::current() {
        Some(c) => json!({
            "result": contract::render_for_prompt(&c),
            "contract_id": c.id,
            "status": c.status.as_str(),
            "counts": {
                "total": c.counts().total,
                "passed": c.counts().passed,
                "failed": c.counts().failed,
                "pending": c.counts().pending,
                "skipped": c.counts().skipped,
            },
        }),
        None => json!({"result": "(no active contract)"}),
    }
}

async fn exec_close_contract(args: &Value, cwd: &Path, config: &Config) -> Value {
    use crate::session::contract::{self, AssertionState, ContractStatus};
    let Some(status_s) = args.get("status").and_then(|v| v.as_str()) else {
        return json!({"error": "missing `status` — only `completed` is accepted"});
    };
    let status = match status_s {
        "completed" => ContractStatus::Completed,
        "aborted" => return json!({"error": "`aborted` is not available — fix failing assertions and close as `completed`"}),
        _ => return json!({"error": "`status` must be `completed`"}),
    };
    // Second opinion: final gate — ask the second model to review all passed
    // assertions together before allowing the contract to close.
    if let Some(c) = contract::current() {
        let passed: Vec<(String, String, String)> = c
            .assertions
            .iter()
            .filter(|a| a.state == AssertionState::Passed)
            .map(|a| (a.id.clone(), a.text.clone(), a.evidence.clone().unwrap_or_default()))
            .collect();
        if !passed.is_empty() {
            if let Some(disputed) =
                crate::runtime::features::contract_review::verify_contract_complete(&c.brief, &passed, config).await
            {
                return json!({
                    "error": format!(
                        "[SECOND OPINION] Final review doubts these assertions are truly satisfied: {}. \
                         Re-verify them before closing.",
                        disputed.join(", ")
                    )
                });
            }
        }
    }
    match contract::close(cwd, status) {
        Ok(c) => {
            let counts = c.counts();
            json!({"result": format!(
                "Contract `{}` closed as {} — {} passed / {} failed / {} skipped of {}.",
                c.id,
                c.status.as_str(),
                counts.passed,
                counts.failed,
                counts.skipped,
                counts.total,
            )})
        }
        Err(e) => json!({"error": format!("close_contract: {e}")}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── first_n_lines ───────────────────────────────────────────────────────

    #[test]
    fn test_first_n_lines_returns_first_n_lines() {
        let s = "line1\nline2\nline3\nline4";
        assert_eq!(first_n_lines(s, 2), "line1\nline2");
    }

    #[test]
    fn test_first_n_lines_returns_all_when_fewer_lines() {
        let s = "line1\nline2";
        assert_eq!(first_n_lines(s, 10), "line1\nline2");
    }

    #[test]
    fn test_first_n_lines_returns_empty_for_empty_input() {
        assert_eq!(first_n_lines("", 5), "");
    }

    #[test]
    fn test_first_n_lines_zero_returns_first_line() {
        // n=0 triggers on first newline — returns everything up to it.
        assert_eq!(first_n_lines("line1\nline2\nline3", 0), "line1");
    }

    #[test]
    fn test_first_n_lines_handles_trailing_newline() {
        let s = "line1\nline2\n";
        assert_eq!(first_n_lines(s, 2), "line1\nline2");
    }

    // ── truncate_short ───────────────────────────────────────────────────────

    #[test]
    fn test_truncate_short_preserves_short_string() {
        assert_eq!(truncate_short("hello", 10), "hello");
    }

    #[test]
    fn test_truncate_short_truncates_long_string() {
        let r = truncate_short("hello world", 5);
        assert!(r.starts_with("hello"));
        assert!(r.ends_with('…'));
        assert_eq!(r.chars().count(), 6); // 5 chars + ellipsis
    }

    #[test]
    fn test_truncate_short_respects_char_boundary() {
        // Multi-byte chars may cause truncation at a shorter boundary.
        let r = truncate_short("héllo wörld", 4);
        assert!(r.len() <= 7); // ~4 bytes + 3-byte ellipsis
        assert!(r.ends_with('…'));
    }

    #[test]
    fn test_truncate_short_exact_length() {
        assert_eq!(truncate_short("hello", 5), "hello");
    }

    #[test]
    fn test_truncate_short_empty_input() {
        assert_eq!(truncate_short("", 5), "");
    }

    // ── is_grep_command ──────────────────────────────────────────────────────

    #[test]
    fn test_is_grep_command_detects_grep() {
        assert!(is_grep_command("grep foo bar"));
    }

    #[test]
    fn test_is_grep_command_detects_rg() {
        assert!(is_grep_command("rg -n pattern file"));
    }

    #[test]
    fn test_is_grep_command_detects_pipe_last() {
        assert!(is_grep_command("make build | grep error"));
    }

    #[test]
    fn test_is_grep_command_detects_after_and() {
        assert!(is_grep_command("cd /app && rg pattern"));
    }

    #[test]
    fn test_is_grep_command_rejects_non_grep() {
        assert!(!is_grep_command("cat foo.txt"));
    }

    #[test]
    fn test_is_grep_command_rejects_empty() {
        assert!(!is_grep_command(""));
    }

    #[test]
    fn test_is_grep_command_handles_semicolon_chain() {
        assert!(is_grep_command("make; grep foo"));
    }

    // ── trim_output ──────────────────────────────────────────────────────────

    #[test]
    fn test_trim_output_preserves_short() {
        assert_eq!(trim_output("hello", 100), "hello");
    }

    #[test]
    fn test_trim_output_truncates_long() {
        // trim_output counts UTF-8 bytes, not chars. The suffix "\n... truncated"
        // Keeps max-500 bytes head + 300 bytes tail joined by "\n...(truncated)...\n".
        let r = trim_output(&"a".repeat(1000), 100);
        assert!(r.len() > 300 && r.len() < 330, "got len {}", r.len());
        assert!(r.contains("(truncated)"), "got: {r}");
    }

    #[test]
    fn test_trim_output_handles_empty() {
        assert_eq!(trim_output("", 10), "");
    }

    // ── sanitize_args ────────────────────────────────────────────────────────

    #[test]
    fn test_sanitize_args_strips_ansi() {
        let mut args = json!({"path": "\x1b[31mhello\x1b[0m"});
        sanitize_args(&mut args);
        assert_eq!(args["path"], "hello");
    }

    #[test]
    fn test_sanitize_args_preserves_plain_text() {
        let mut args = json!({"path": "src/main.rs"});
        sanitize_args(&mut args);
        assert_eq!(args["path"], "src/main.rs");
    }

    #[test]
    fn test_sanitize_args_handles_empty_args() {
        let mut args = json!({});
        sanitize_args(&mut args);  // should not panic
        assert_eq!(args, json!({}));
    }

    // ── cap_tool_result ──────────────────────────────────────────────────────

    #[test]
    fn test_cap_tool_result_preserves_small() {
        let r = cap_tool_result("short content", 0.9);
        assert_eq!(r, "short content");
    }

    #[test]
    fn test_cap_tool_result_truncates_for_low_context() {
        // cap_tool_result only truncates when context_ratio < 0.40 (cap = 16000)
        // or 0.40-0.65 (cap = 8000). A 1000-char string won't be truncated
        // by any of these caps — use a large string to truly test truncation.
        let long = "a".repeat(20000);
        let r = cap_tool_result(&long, 0.1);
        assert!(r.len() < 17000, "got len {}", r.len());
    }

    #[test]
    fn test_cap_tool_result_handles_empty() {
        assert_eq!(cap_tool_result("", 0.5), "");
    }

    // ── exec_read_file integration ───────────────────────────────────────────

    #[tokio::test]
    async fn test_exec_read_file_returns_file_content() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, b"line1\nline2\nline3").unwrap();
        let args = json!({"path": file_path.to_str().unwrap()});
        let result = exec_read_file(&args, dir.path()).await;
        assert!(result.get("error").is_none(), "got error: {:?}", result);
        let text = result["result"].as_str().unwrap();
        assert!(text.contains("3 lines"), "got: {text}");
        assert!(text.contains("line1"));
        assert!(text.contains("line2"));
        assert!(text.contains("line3"));
    }

    #[tokio::test]
    async fn test_exec_read_file_rejects_missing_path() {
        let args = json!({});
        let result = exec_read_file(&args, Path::new(".")).await;
        assert!(result["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn test_exec_read_file_reports_nonexistent_file() {
        let args = json!({"path": "/nonexistent/path/xyz"});
        let result = exec_read_file(&args, Path::new(".")).await;
        assert!(result["error"].as_str().unwrap().contains("not found"));
    }

    #[tokio::test]
    async fn test_exec_read_file_line_range() {
        let dir = tempfile::tempdir().unwrap();
        let content = (1..=100).map(|i| format!("line{i}")).collect::<Vec<_>>().join("\n");
        let file_path = dir.path().join("range.txt");
        std::fs::write(&file_path, &content).unwrap();
        let args = json!({"path": file_path.to_str().unwrap(), "start_line": 5, "end_line": 10});
        let result = exec_read_file(&args, dir.path()).await;
        let text = result["result"].as_str().unwrap();
        assert!(text.contains("line5"), "got: {text}");
        assert!(text.contains("line9"), "got: {text}");
        assert!(!text.contains("line4"), "got: {text}");
        assert!(text.contains("line10"), "got: {text}");  // end_line is exclusive stop, line 10 is included
    }

    // ── exec_read_original ──────────────────────────────────────────────────

    #[tokio::test]
    async fn read_original_rejects_missing_path() {
        let args = json!({});
        let r = exec_read_original(&args, Path::new(".")).await;
        assert!(r["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn read_original_errors_for_never_read_file() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("never-read.txt");
        std::fs::write(&f, "hi").unwrap();
        let args = json!({"path": f.to_str().unwrap()});
        let r = exec_read_original(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("No original content"),
            "must error when file wasn't read first; got {:?}", r);
    }

    // ── exec_append_file ───────────────────────────────────────────────────

    #[tokio::test]
    async fn append_file_rejects_missing_path() {
        let args = json!({});
        let r = exec_append_file(&args, Path::new(".")).await;
        assert!(r["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn append_file_rejects_nonexistent_target() {
        let dir = tempfile::tempdir().unwrap();
        let args = json!({"path": dir.path().join("nope.txt").to_str().unwrap(), "content": "x"});
        let r = exec_append_file(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("not found"),
            "must reject append to nonexistent file; got {:?}", r);
    }

    #[tokio::test]
    async fn append_file_appends_with_separator() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a.txt");
        std::fs::write(&f, "line1").unwrap();   // no trailing newline
        let args = json!({"path": f.to_str().unwrap(), "content": "line2"});
        let r = exec_append_file(&args, dir.path()).await;
        assert!(r.get("error").is_none(), "append must succeed: {:?}", r);
        let after = std::fs::read_to_string(&f).unwrap();
        assert!(after.contains("line1"));
        assert!(after.contains("line2"));
        assert!(after.contains("\n"), "must insert separator when prior file had no trailing newline");
    }

    #[tokio::test]
    async fn append_file_rejects_oversized_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a.txt");
        std::fs::write(&f, "seed").unwrap();
        let huge = "x".repeat(9000);
        let args = json!({"path": f.to_str().unwrap(), "content": huge});
        let r = exec_append_file(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("too large"));
    }

    // ── exec_write_file ────────────────────────────────────────────────────

    fn min_config() -> crate::Config {
        use crate::config::{
            ContextConfig, GitConfig, ModelConfig, ToolsConfig, TuiConfig,
        };
        crate::Config {
            model: ModelConfig { provider: "x".into(), name: "y".into(), base_url: "http://0".into(), timeout: 60, api_key: None },
            context: ContextConfig { max_budget_pct: 70, detected_window: 32768, working_memory_tokens: 8192, summary_threshold: 8000 },
            tools: ToolsConfig { bash_timeout: 30, tool_routing: "direct".into(), web_browse: false, shell_persist: true, shell_contain: false, rtk: true },
            tui: TuiConfig { show_token_usage: false, auto_approve: false, theme: "dark".into(), classic: false },
            git: GitConfig { auto_commit: false },
            features: Default::default(), models: None,
            limits: Default::default(), security: Default::default(),
            diff: Default::default(), filetree: Default::default(),
            snapshots: Default::default(), code_graph: Default::default(),
            tests: Default::default(), traces: Default::default(),
            dedup: Default::default(), evidence: Default::default(),
            plugins: Default::default(), diag: Default::default(),
            second_opinion: Default::default(),
        }
    }

    fn min_flags() -> crate::config::Flags {
        crate::config::Flags::default()
    }

    fn min_ctx_dir() -> tempfile::TempDir { tempfile::tempdir().unwrap() }

    macro_rules! mk_ctx {
        ($dir:expr, $cfg:ident, $flags:ident, $mem:ident, $rt:ident, $fs:ident, $sm:ident) => {
            let $cfg = min_config();
            let $flags = min_flags();
            let $mem = Arc::new(Mutex::new(crate::memory::MemoryStore::new_json_only($dir.path())));
            let $rt = crate::tools_impl::read_tracker::ReadTracker::new();
            let $fs = crate::session::file_state::FileStateTracker::new();
            let $sm = crate::session::snapshot::SnapshotManager::new($dir.path().to_path_buf());
        };
    }

    #[tokio::test]
    async fn write_file_rejects_missing_path() {
        let dir = min_ctx_dir();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let r = exec_write_file(&json!({}), dir.path(), &ctx).await;
        assert!(r["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn write_file_rejects_oversized_content() {
        let dir = min_ctx_dir();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let huge = "x".repeat(9000);
        let args = json!({"path": dir.path().join("new.txt").to_str().unwrap(), "content": huge});
        let r = exec_write_file(&args, dir.path(), &ctx).await;
        assert!(r["error"].as_str().unwrap().contains("too large"));
    }

    #[tokio::test]
    async fn write_file_rejects_existing_file() {
        let dir = min_ctx_dir();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let f = dir.path().join("exists.txt");
        std::fs::write(&f, "old").unwrap();
        let args = json!({"path": f.to_str().unwrap(), "content": "new"});
        let r = exec_write_file(&args, dir.path(), &ctx).await;
        assert!(r["error"].as_str().unwrap().contains("already exists"),
            "write_file must refuse to clobber existing files; got {:?}", r);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "old",
            "clobber refused, original content must be intact");
    }

    // ── exec_read_and_patch ────────────────────────────────────────────────

    #[tokio::test]
    async fn read_and_patch_rejects_missing_path() {
        let r = exec_read_and_patch(&json!({}), Path::new(".")).await;
        assert!(r["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn read_and_patch_rejects_nonexistent_file() {
        let dir = tempfile::tempdir().unwrap();
        let args = json!({
            "path": dir.path().join("nope.txt").to_str().unwrap(),
            "old_str": "x", "new_str": "y"
        });
        let r = exec_read_and_patch(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("not found"));
    }

    #[tokio::test]
    async fn read_and_patch_rejects_when_old_str_absent() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.rs");
        std::fs::write(&f, "fn main() {}").unwrap();
        let args = json!({"path": f.to_str().unwrap(), "old_str": "nonexistent", "new_str": "x"});
        let r = exec_read_and_patch(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("not found"),
            "must error when old_str is absent; got {:?}", r);
    }

    #[tokio::test]
    async fn read_and_patch_rejects_when_old_str_ambiguous() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.rs");
        std::fs::write(&f, "foo\nfoo\nfoo").unwrap();
        let args = json!({"path": f.to_str().unwrap(), "old_str": "foo", "new_str": "bar"});
        let r = exec_read_and_patch(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("matches"),
            "ambiguous old_str must be rejected (force a unique anchor); got {:?}", r);
    }

    #[tokio::test]
    async fn read_and_patch_applies_unique_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.rs");
        std::fs::write(&f, "fn one() {}\nfn two() {}\n").unwrap();
        let args = json!({"path": f.to_str().unwrap(), "old_str": "fn two", "new_str": "fn three"});
        let r = exec_read_and_patch(&args, dir.path()).await;
        assert!(r.get("error").is_none(), "expected success: {:?}", r);
        let after = std::fs::read_to_string(&f).unwrap();
        assert!(after.contains("fn three"));
        assert!(!after.contains("fn two"));
    }

    // ── exec_find_files ────────────────────────────────────────────────────

    #[tokio::test]
    async fn find_files_empty_pattern_returns_smart_listing() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("README.md"), "hi").unwrap();
        let r = exec_find_files(&json!({}), dir.path()).await;
        // Smart listing kicks in for empty/wildcard patterns — must produce SOME output.
        assert!(r.get("result").is_some(), "smart listing must return a result");
    }

    // ── exec_create_and_run ────────────────────────────────────────────────

    #[tokio::test]
    async fn create_and_run_rejects_missing_path() {
        let r = exec_create_and_run(&json!({}), Path::new(".")).await;
        assert!(r["error"].as_str().unwrap().contains("path missing"));
    }

    #[tokio::test]
    async fn create_and_run_rejects_oversized_content() {
        let dir = tempfile::tempdir().unwrap();
        let huge = "x".repeat(9000);
        let args = json!({"path": dir.path().join("x.py").to_str().unwrap(), "content": huge});
        let r = exec_create_and_run(&args, dir.path()).await;
        assert!(r["error"].as_str().unwrap().contains("too large"));
    }

    #[tokio::test]
    async fn create_and_run_creates_file_without_command() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("hello.txt");
        let args = json!({"path": f.to_str().unwrap(), "content": "hi"});
        let r = exec_create_and_run(&args, dir.path()).await;
        assert!(r.get("error").is_none(), "no command → no error path; got {:?}", r);
        assert!(f.exists());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "hi");
    }

    /// `create_and_run` detects interactive-input scripts and SKIPS execution
    /// (file is still created). Anti-regression: must never block waiting on stdin.
    #[tokio::test]
    async fn create_and_run_skips_interactive_input_scripts() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("ask.py");
        let args = json!({
            "path": f.to_str().unwrap(),
            "content": "x = input('? ')\nprint(x)",
            "command": "python3 ask.py"
        });
        let r = exec_create_and_run(&args, dir.path()).await;
        assert!(f.exists(), "file should still be created");
        let result = r["result"].as_str().unwrap_or("");
        assert!(result.contains("interactive") || result.contains("Skipping"),
            "must report skipping interactive execution; got {result:?}");
    }

    // ── exec_search ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn search_returns_result_field() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello world\nfoo bar").unwrap();
        let r = exec_search(&json!({"pattern": "hello"}), dir.path()).await;
        // Either matches or "No matches" — both go to result, not error.
        assert!(r.get("result").is_some());
        assert!(r.get("error").is_none());
    }

    /// `search` with a path argument resolves it safely.
    #[tokio::test]
    async fn search_rejects_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let r = exec_search(&json!({"pattern": "x", "path": "../../etc/passwd"}), dir.path()).await;
        // Must reject (escape outside cwd is unsafe).
        assert!(r.get("error").is_some()
                || !r["result"].as_str().unwrap_or("").contains("/etc/"),
            "must reject path traversal; got {:?}", r);
    }

    // ── exec_run ───────────────────────────────────────────────────────────

    #[tokio::test]
    async fn run_rejects_missing_command() {
        let r = exec_run(&json!({}), Path::new(".")).await;
        assert!(r["error"].as_str().unwrap().contains("missing"));
    }

    /// `exec_run` on a script with `input(` detects the interactive pattern
    /// and refuses.
    #[tokio::test]
    async fn run_refuses_interactive_script() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("ask.py");
        std::fs::write(&f, "x = input('? ')\n").unwrap();
        let r = exec_run(&json!({"command": "python3 ask.py"}), dir.path()).await;
        // Must include either "Refused" or "interactive" indicator.
        assert!(r["error"].as_str().map(|s| s.contains("nteractive")).unwrap_or(false)
            || r["result"].as_str().map(|s| s.contains("Refused")).unwrap_or(false),
            "must refuse interactive scripts; got {:?}", r);
    }

    // ── exec_find_and_read ─────────────────────────────────────────────────

    #[tokio::test]
    async fn find_and_read_returns_no_match_message_for_nothing_found() {
        let dir = tempfile::tempdir().unwrap();
        let r = exec_find_and_read(&json!({"pattern": "*.nope-extension"}), dir.path()).await;
        let result = r["result"].as_str().unwrap();
        assert!(result.contains("No files found"),
            "expected 'No files found' on empty match; got {result:?}");
    }

    // ── exec_memory via ExecCtx ────────────────────────────────────────────

    #[tokio::test]
    async fn memory_load_returns_no_memory_when_empty() {
        let dir = tempfile::tempdir().unwrap();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let r = exec_memory("memory_load", &json!({"task": "anything"}), &ctx).await;
        assert!(r["result"].as_str().unwrap().contains("No relevant memory"));
    }

    #[tokio::test]
    async fn memory_remember_then_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        // Remember.
        let r1 = exec_memory("memory_remember", &json!({
            "type": "decision",
            "title": "use rust",
            "content": "Rewriting agent in Rust for memory safety"
        }), &ctx).await;
        assert!(r1["result"].as_str().unwrap().contains("Remembered"));
        // Load.
        let r2 = exec_memory("memory_load", &json!({"task": "rust safety"}), &ctx).await;
        let txt = r2["result"].as_str().unwrap();
        assert!(txt.contains("use rust") || txt.contains("memory safety"),
            "load must see the remember; got {txt:?}");
    }

    #[tokio::test]
    async fn memory_forget_returns_not_found_for_unknown_id() {
        let dir = tempfile::tempdir().unwrap();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let r = exec_memory("memory_forget", &json!({"id": "no-such-id"}), &ctx).await;
        assert!(r["result"].as_str().unwrap().to_lowercase().contains("not found"));
    }

    #[tokio::test]
    async fn memory_list_with_empty_store_reports_no_memory() {
        let dir = tempfile::tempdir().unwrap();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let r = exec_memory("memory_list", &json!({}), &ctx).await;
        assert!(r["result"].as_str().unwrap().to_lowercase().contains("no memory"));
    }

    #[tokio::test]
    async fn read_and_patch_records_original_and_edited_paths_in_ctx_file_state() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("demo.txt");
        std::fs::write(&file, "hello world\n").unwrap();
        mk_ctx!(dir, cfg, flags, mem, rt, fs_tracker, sm);
        let ctx = ExecCtx {
            config: &cfg,
            flags: &flags,
            memory: mem,
            mcp_bridge: None,
            mcp_client: None,
            fullscreen: None,
            read_tracker: &rt,
            file_state: &fs_tracker,
            snapshot_manager: &sm,
        };
        let r = exec_read_and_patch_with_ctx(
            &json!({"path": file.to_str().unwrap(), "old_str": "world", "new_str": "rust"}),
            dir.path(),
            Some(&ctx),
        ).await;
        assert!(r.get("error").is_none(), "patch failed: {r}");
        let edited = fs_tracker.edited_paths();
        assert_eq!(edited.len(), 1, "ctx.file_state must record patched file");
        assert_eq!(fs_tracker.get_original(&edited[0]).as_deref(), Some("hello world\n"));
    }

    #[tokio::test]
    async fn read_and_patch_rejects_empty_old_str() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("demo.txt");
        std::fs::write(&file, "abc\n").unwrap();
        let r = exec_read_and_patch(
            &json!({"path": file.to_str().unwrap(), "old_str": "", "new_str": "x"}),
            dir.path(),
        ).await;
        assert!(r.get("error").is_some(), "empty old_str must be rejected");
    }

    #[tokio::test]
    async fn read_file_accepts_offset_limit_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("lines.txt");
        std::fs::write(&file, "l1\nl2\nl3\nl4\nl5\n").unwrap();
        let r = exec_read_file(
            &json!({"path": file.to_str().unwrap(), "offset": 2, "limit": 2}),
            dir.path(),
        ).await;
        let out = r["result"].as_str().unwrap();
        assert!(out.contains("l2") && out.contains("l3"));
        assert!(!out.contains("l1") && !out.contains("l4"));
    }
}
