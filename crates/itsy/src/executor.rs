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
    build_command, escape_shell_arg, safe_resolve_path, sanitize_lines_checked,
    sanitize_tool_output, sanitize_tool_output_checked, strip_ansi, PathOptions,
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

/// Collapse terminal `\r` progress-bar overwrites (keeping normal `\r\n` CRLF
/// intact) and deduplicate runs of >= 4 identical consecutive trimmed lines so
/// repetitive build/download/check output doesn't crowd out real errors.
fn compress_terminal_noise(s: &str) -> String {
    if !s.contains('\r') && !s.contains('\n') {
        return s.to_string();
    }
    let mut lines: Vec<String> = Vec::new();
    for raw in s.split('\n') {
        let had_crlf = raw.ends_with('\r');
        let body = raw.strip_suffix('\r').unwrap_or(raw);
        let cleaned = if body.contains('\r') {
            body.rsplit('\r')
                .find(|seg| !seg.trim().is_empty())
                .unwrap_or("")
        } else {
            body
        };
        if had_crlf {
            lines.push(format!("{cleaned}\r"));
        } else {
            lines.push(cleaned.to_string());
        }
    }
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    while i < lines.len() {
        let key = lines[i].trim();
        let mut j = i + 1;
        if !key.is_empty() {
            while j < lines.len() && lines[j].trim() == key {
                j += 1;
            }
        }
        let run = j - i;
        if run >= 4 {
            out.push(lines[i].clone());
            out.push(format!("... (previous line repeated {} more times)", run - 1));
        } else {
            for item in &lines[i..j] {
                out.push(item.clone());
            }
        }
        i = j;
    }
    out.join("\n")
}

/// Format the final `role: "tool"` text sent to the model by ensuring a
/// non-empty `error` (such as `"Exit code 1"`, `"Exit code 124"`, or
/// `"Timed out (killed after 30s)"`) is never silently swallowed when `result`
/// also contains stdout or `"(no output)"`.
pub fn format_tool_reply_with_error(capped_result: &str, error: Option<&str>) -> String {
    let Some(err) = error.map(str::trim).filter(|s| !s.is_empty()) else {
        return capped_result.to_string();
    };
    if capped_result.is_empty() {
        return err.to_string();
    }
    if capped_result.contains(err) || capped_result.starts_with("Refused:") {
        return capped_result.to_string();
    }
    if let Some(code_str) = err
        .strip_prefix("Exit code ")
        .or_else(|| err.strip_prefix("Exit "))
    {
        if let Ok(code) = code_str.trim().parse::<i32>() {
            return format!("{capped_result}\n[exit code: {code}]");
        }
    }
    format!("{capped_result}\n[error: {err}]")
}

/// Extract a compact structural symbol outline (line number + signature) from
/// the omitted middle slice `omit_start..omit_end` of a large (>400-line) file
/// so the model can jump directly to relevant `start_line..end_line` ranges
/// without blind sequential reads or extra `grep` turns.
fn extract_file_outline(
    path: &str,
    lines: &[&str],
    omit_start: usize,
    omit_end: usize,
    max_entries: usize,
) -> String {
    if omit_start >= omit_end || omit_end > lines.len() || max_entries == 0 {
        return String::new();
    }
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let is_doc = matches!(ext.as_deref(), Some("md" | "markdown" | "txt" | "rst"));
    let is_ini = matches!(ext.as_deref(), Some("toml" | "ini" | "cfg" | "conf"));

    static CODE_SYM_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(
            r"^(?:\s{0,4}(?:async\s+)?def\s+\w+|\s{0,4}class\s+\w+|(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl|mod)\s+\w+|(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type)\s+\w+|\s{0,2}func\s+(?:\([^)]*\)\s*)?\w+|type\s+\w+\s+(?:struct|interface)\b|module\s+[A-Z]\w*)",
        )
        .expect("valid regex literal")
    });
    static DOC_HEAD_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"^#{1,3}\s+\S").expect("valid regex literal")
    });
    static INI_SEC_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"^\[[A-Za-z0-9_.\-]+\]\s*$").expect("valid regex literal")
    });

    let mut matches: Vec<(usize, String)> = Vec::new();
    for (offset, raw) in lines[omit_start..omit_end].iter().enumerate() {
        let trimmed_end = raw.trim_end();
        if trimmed_end.is_empty() || trimmed_end.len() > 240 {
            continue;
        }
        let matched = if is_doc {
            DOC_HEAD_RE.is_match(trimmed_end)
        } else if is_ini {
            INI_SEC_RE.is_match(trimmed_end)
        } else {
            CODE_SYM_RE.is_match(trimmed_end)
        };
        if matched {
            let line_no = omit_start + offset + 1;
            let clean = sanitize_tool_output(trimmed_end);
            let compact: String = if clean.chars().count() > 76 {
                let mut s: String = clean.chars().take(73).collect();
                s.push_str("...");
                s
            } else {
                clean
            };
            matches.push((line_no, compact));
        }
    }
    if matches.is_empty() {
        return String::new();
    }

    // Uniformly sample across the omitted range when there are more symbols
    // than `max_entries` so late-file symbols stay visible too.
    let total_syms = matches.len();
    let selected: Vec<&(usize, String)> = if total_syms <= max_entries {
        matches.iter().collect()
    } else {
        (0..max_entries)
            .map(|i| {
                let idx = (i * (total_syms - 1)) / (max_entries - 1).max(1);
                &matches[idx]
            })
            .collect()
    };

    let mut out = String::new();
    for (line_no, text) in selected {
        out.push_str(&format!("\n  L{line_no:>4}: {text}"));
    }
    if total_syms > max_entries {
        out.push_str(&format!("\n  ... ({} total symbols in omitted range)", total_syms));
    }
    out
}

/// Inspect the omitted middle section of a truncated tool/shell output and
/// build a deterministic structural signpost summarizing omitted line count
/// plus up to `max_samples` unique high-signal diagnostic/error lines that
/// would otherwise be silently dropped between head and tail.
fn format_omitted_error_signpost(
    middle: &str,
    max_samples: usize,
    max_line_chars: usize,
) -> (usize, usize, String) {
    let omitted_lines = middle.bytes().filter(|&b| b == b'\n').count();
    const DIAG_MARKERS: &[&str] = &[
        "error:",
        "error[E",
        "ERROR:",
        "ERROR ",
        "FAILED",
        "FAIL:",
        "Traceback (most recent call last)",
        "AssertionError",
        "SyntaxError:",
        "TypeError:",
        "NameError:",
        "ImportError:",
        "ModuleNotFoundError:",
        "fatal:",
        "undefined reference",
        "Segmentation fault",
        "panicked at",
        "cannot find",
        "No such file or directory",
    ];
    let mut total_diag = 0usize;
    let mut samples: Vec<String> = Vec::new();
    for line in middle.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if DIAG_MARKERS.iter().any(|m| trimmed.contains(m)) {
            total_diag += 1;
            if samples.len() < max_samples {
                let clean = sanitize_tool_output(trimmed);
                let compact: String = if clean.chars().count() > max_line_chars {
                    let mut s: String = clean.chars().take(max_line_chars.saturating_sub(3)).collect();
                    s.push_str("...");
                    s
                } else {
                    clean
                };
                if !samples.iter().any(|existing| existing == &compact) {
                    samples.push(compact);
                }
            }
        }
    }
    let preview = if samples.is_empty() {
        String::new()
    } else {
        let mut s = String::new();
        for item in &samples {
            s.push_str(&format!("\n  ! {item}"));
        }
        s
    };
    (omitted_lines, total_diag, preview)
}

/// Cap a tool result to a context-aware character limit using line-aligned
/// head + tail truncation (favoring the tail where tracebacks, compiler errors,
/// and test summaries appear) so critical failure signals are never lost.
///
/// `context_ratio` is `last_prompt_tokens / detected_window` (0.0 = empty,
/// 1.0 = full).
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

    let head_budget = (char_cap * 32) / 100;
    let tail_budget = (char_cap * 54) / 100;
    let raw_head = crate::security::truncate_utf8(content, head_budget);
    let head = match raw_head.rfind('\n') {
        Some(pos) if pos >= head_budget / 2 => &raw_head[..pos],
        _ => raw_head,
    };
    let raw_tail = crate::security::tail_utf8(content, tail_budget);
    let tail = match raw_tail.find('\n') {
        Some(pos) if raw_tail.len().saturating_sub(pos + 1) >= tail_budget / 2 => {
            &raw_tail[pos + 1..]
        }
        _ => raw_tail,
    };
    let tail_start = content.len().saturating_sub(tail.len());
    let middle = if tail_start > head.len() {
        &content[head.len()..tail_start]
    } else {
        ""
    };
    let omitted_bytes = middle.len();
    let (omitted_lines, diag_count, diag_preview) =
        format_omitted_error_signpost(middle, 3, 76);
    let diag_note = if diag_count > 0 {
        format!("; {diag_count} error/failure line(s) in omitted section:{diag_preview}")
    } else {
        String::new()
    };
    format!(
        "{head}\n\n\
         [Output truncated — omitted {omitted_lines} lines / ~{omitted_bytes} of {} chars (showing head + tail){diag_note}. \
         Use bash+grep or read_file with start_line/end_line to inspect the middle.]\n\n\
         {tail}",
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
    normalize_tool_args(name, &mut args);
    let workdir = ctx.snapshot_manager.workdir();
    let cwd = if !workdir.as_os_str().is_empty() {
        workdir.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    };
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
        "select_category" => {
            let cat = args.get("category").and_then(|v| v.as_str()).unwrap_or("read");
            json!({"result": format!("Category: {cat}. Proceed with your tool call."), "category": cat})
        }
        _ => {
            if let Some(mcp) = &ctx.mcp_client {
                if mcp.is_mcp_tool(name) {
                    return match mcp.call_tool(name, args).await {
                        Ok(v) => v,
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

/// Normalize common tool-argument aliases emitted by different model families
/// (e.g. `file_path`/`file`/`filename` -> `path`, `cmd` -> `command`,
/// `old_string`/`new_string` -> `old_str`/`new_str`) for built-in tools only.
/// Removes the promoted alias key so canonical and aliased calls hash identically
/// in loop/cycle detection.
pub fn normalize_tool_args(name: &str, args: &mut Value) {
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    let promote = |obj: &mut serde_json::Map<String, Value>,
                   canonical: &str,
                   aliases: &[&str],
                   allow_empty: bool| {
        let has_canonical = obj
            .get(canonical)
            .and_then(|v| v.as_str())
            .is_some_and(|s| allow_empty || !s.is_empty());
        if has_canonical {
            return;
        }
        for alias in aliases {
            let found = obj
                .get(*alias)
                .and_then(|v| v.as_str())
                .filter(|s| allow_empty || !s.is_empty())
                .map(|s| s.to_string());
            if let Some(val) = found {
                obj.remove(*alias);
                obj.insert(canonical.to_string(), Value::String(val));
                return;
            }
        }
    };
    match name {
        "read_file" | "read_original" | "write_file" | "append_file" | "search" => {
            promote(obj, "path", &["file_path", "file", "filename"], false);
        }
        "create_and_run" => {
            promote(obj, "path", &["file_path", "file", "filename"], false);
            promote(obj, "command", &["cmd"], false);
        }
        "read_and_patch" | "patch" => {
            promote(obj, "path", &["file_path", "file", "filename"], false);
            promote(obj, "old_str", &["old_string"], false);
            promote(obj, "new_str", &["new_string"], true);
        }
        "bash" | "run" => {
            promote(obj, "command", &["cmd"], false);
        }
        _ => {}
    }
}

fn missing_path_error(tool: &str, args: &Value) -> Value {
    let keys: Vec<&str> = args
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    if keys.is_empty() {
        json!({"error": format!("{tool} rejected: path missing (expected {{\"path\": \"...\"}})")})
    } else {
        json!({"error": format!("{tool} rejected: path missing (got keys: [{}]; expected \"path\")", keys.join(", "))})
    }
}

fn extract_path_arg(args: &Value) -> Option<&str> {
    ["path", "file_path", "file", "filename"]
        .iter()
        .find_map(|k| args.get(*k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()))
}

fn extract_command_arg(args: &Value) -> Option<&str> {
    ["command", "cmd"]
        .iter()
        .find_map(|k| args.get(*k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()))
}

fn format_file_redaction_note(redacted_lines: &[usize]) -> String {
    if redacted_lines.is_empty() {
        return String::new();
    }
    let shown: Vec<String> = redacted_lines.iter().take(12).map(|n| n.to_string()).collect();
    let suffix = if redacted_lines.len() > 12 {
        format!(" (+{} more)", redacted_lines.len() - 12)
    } else {
        String::new()
    };
    format!(
        "\n\n[itsy security filter: redacted secret-pattern match(es) on line(s) {}{suffix} for display — \
         the file on disk still contains the original unredacted value(s), NOT the [REDACTED:...] text. \
         To remove or replace them on disk, edit those lines by line number via bash (e.g. sed/python) rather than matching [REDACTED:...].]",
        shown.join(", ")
    )
}

fn format_output_redaction_note(redacted_count: usize) -> String {
    if redacted_count == 0 {
        return String::new();
    }
    format!(
        "\n[itsy security filter: redacted {redacted_count} secret-pattern match(es) from this output for display — \
         the underlying file/stream still contains the original unredacted value(s), NOT the [REDACTED:...] text.]"
    )
}

#[cfg(test)]
async fn exec_read_file(args: &Value, cwd: &Path) -> Value {
    exec_read_file_with_ctx(args, cwd, None).await
}

async fn exec_read_file_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("read_file", args);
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
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let bytes = fs::metadata(&safe.full_path).map(|m| m.len()).unwrap_or(0);
            return json!({
                "error": format!(
                    "Cannot read binary/non-UTF-8 file '{path}' ({bytes} bytes) with read_file. Use bash (e.g. file/hexdump/python) to inspect binary or image files."
                )
            });
        }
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
    let start = start_opt.map(|n| n.saturating_sub(1) as usize).unwrap_or(0).min(total);
    let end = end_opt.map(|n| n as usize).unwrap_or(total).min(total).max(start);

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
                let (clean_diff, red_count) = sanitize_tool_output_checked(&diff);
                let note = format_output_redaction_note(red_count);
                return json!({"result": format!("{path} changes since last read ({full_length} lines total):\n{clean_diff}{note}")});
            }
            _ => {}
        }

        // For very large files (>400 lines) with no explicit range, return a
        // deterministic numbered head+tail preview instead of making a hidden
        // secondary LLM call (which evicts single-slot local KV caches and
        // hides exact source lines needed by read_and_patch).
        if total > 400 {
            let head_end = 250usize;
            let tail_start = total.saturating_sub(50);
            let omitted = tail_start.saturating_sub(head_end);
            let (head_clean, mut preview_redacted_lines) =
                sanitize_lines_checked(&lines, 0..head_end);
            let (tail_clean, tail_redacted) =
                sanitize_lines_checked(&lines, tail_start..total);
            preview_redacted_lines.extend(tail_redacted);
            let head_part: String = head_clean
                .iter()
                .enumerate()
                .map(|(i, clean)| format!("{:>4}│ {clean}", i + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let tail_part: String = tail_clean
                .iter()
                .enumerate()
                .map(|(i, clean)| format!("{:>4}│ {clean}", tail_start + i + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let outline = extract_file_outline(path, &lines, head_end, tail_start, 35);
            let divider = if outline.is_empty() {
                format!("... ({omitted} lines omitted) ...")
            } else {
                format!(
                    "... ({omitted} lines omitted — symbols in omitted range; pass start_line/end_line to inspect):{outline}\n... (end of outline) ..."
                )
            };
            let note = format_file_redaction_note(&preview_redacted_lines);
            return json!({
                "result": format!(
                    "{path} ({total} lines — showing lines 1-{head_end} and {}-{total}; {omitted} middle lines omitted, pass start_line/end_line to inspect):\n{head_part}\n{divider}\n{tail_part}{note}",
                    tail_start + 1
                )
            });
        }
    }
    let (safe_slice, redacted_lines) = sanitize_lines_checked(&lines, start..end);
    let numbered: String = safe_slice
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>4}│ {l}", start + i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    let note = format_file_redaction_note(&redacted_lines);
    json!({"result": format!("{path} ({total} lines):\n{numbered}{note}")})
}

#[cfg(test)]
async fn exec_read_original(args: &Value, cwd: &Path) -> Value {
    exec_read_original_with_ctx(args, cwd, None).await
}

async fn exec_read_original_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("read_original", args);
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

/// Returns true when `full_path` lives under an OS scratch directory (`/tmp`,
/// `/var/tmp`, or `std::env::temp_dir()`) AND is outside the active workspace
/// `cwd`. Scratch scripts created outside the project can be freely rewritten
/// with `write_file`, while existing workspace files (including workspaces
/// residing under `/tmp/...`) keep strict overwrite protection.
fn is_scratch_temp_path(full_path: &Path, cwd: &Path) -> bool {
    let cwd_canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    if full_path.starts_with(&cwd_canon) || full_path.starts_with(cwd) {
        return false;
    }
    let sys_tmp = std::env::temp_dir();
    let sys_tmp_canon = fs::canonicalize(&sys_tmp).unwrap_or_else(|_| sys_tmp.clone());
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut roots: Vec<PathBuf> = vec![sys_tmp, sys_tmp_canon];
    #[cfg(unix)]
    {
        for p in ["/tmp", "/var/tmp"] {
            let pb = PathBuf::from(p);
            if let Ok(canon) = fs::canonicalize(&pb) {
                roots.push(canon);
            }
            roots.push(pb);
        }
    }
    roots.iter().any(|root| full_path.starts_with(root) && full_path != root)
}

async fn exec_write_file(args: &Value, cwd: &Path, ctx: &ExecCtx<'_>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("write_file", args);
    };
    let safe = match safe_resolve_path(path, cwd, PathOptions::default()) {
        Ok(s) => s,
        Err(e) => return json!({"error": format!("write_file rejected: {e}")}),
    };
    // Refuse to clobber pre-existing repository files — those must use
    // read_and_patch so the model always works from current content.
    // However, allow overwriting files created from scratch during this session
    // OR scratch files under system temp dirs outside `cwd` (e.g. `/tmp/test.py`)
    // so rewriting a throwaway script doesn't waste a turn.
    let created_this_session = ctx
        .file_state
        .get_original(&safe.full_path)
        .as_deref()
        == Some("");
    let allow_scratch_overwrite = is_scratch_temp_path(&safe.full_path, cwd);
    let existing_before = if safe.full_path.exists() {
        if !created_this_session && !allow_scratch_overwrite {
            return json!({
                "error": format!(
                    "write_file rejected: '{path}' already exists. \
                     Use read_and_patch to edit existing files — it reads the current content \
                     atomically so you never accidentally overwrite with stale data."
                )
            });
        }
        fs::read_to_string(&safe.full_path).ok()
    } else {
        None
    };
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
    ctx.snapshot_manager.note(&safe.full_path, existing_before.clone());
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, existing_before.clone());
    if let Err(e) = fs::write(&safe.full_path, content) {
        return json!({"error": e.to_string()});
    }
    ctx.read_tracker.record_write(&safe.full_path, cwd);
    get_read_tracker().record_write(&safe.full_path, cwd);
    if existing_before.is_none() {
        ctx.file_state.record_created(&safe.full_path, content);
        get_file_state_tracker().record_created(&safe.full_path, content);
    } else {
        ctx.file_state.record_write_with_original(&safe.full_path, Some(""), content);
        get_file_state_tracker().record_write_with_original(&safe.full_path, Some(""), content);
    }
    let lines = content.split('\n').count();
    if existing_before.is_some() {
        json!({
            "result": format!("Overwrote {path} ({lines} lines; prefer read_and_patch for targeted edits)"),
            "action": "Edited",
            "path": path,
            "lines": lines
        })
    } else {
        json!({"result": format!("Created {path} ({lines} lines)"), "action": "Created", "path": path, "lines": lines})
    }
}

#[cfg(test)]
async fn exec_append_file(args: &Value, cwd: &Path) -> Value {
    exec_append_file_with_ctx(args, cwd, None).await
}

async fn exec_append_file_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("append_file", args);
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

/// Return `true` if `content` contains a genuine interactive-stdin prompt call
/// (such as Python's built-in `input(...)`, Node's `readline.question(...)` /
/// `process.stdin.on(...)`, or Ruby's `STDIN.gets`), without false-positiving
/// on user-defined functions or methods like `def read_input():`, `parse_input()`,
/// `obj.input()`, or `fh.read()`.
fn has_interactive_stdin_call(content: &str) -> bool {
    use std::sync::OnceLock;
    static RE_PY_INPUT: OnceLock<regex::Regex> = OnceLock::new();
    static RE_OTHER: OnceLock<regex::Regex> = OnceLock::new();

    let py_re = RE_PY_INPUT.get_or_init(|| {
        regex::Regex::new(r#"(?:^|[^a-zA-Z0-9_.])input\s*\("#).expect("valid regex")
    });
    let other_re = RE_OTHER.get_or_init(|| {
        regex::Regex::new(
            r#"\b(?:readline\.question\s*\(|process\.stdin\.on\s*\(|STDIN\.gets\b|sys\.stdin\.read(?:line)?\s*\(|Scanner\s*\(\s*System\.in\s*\))"#,
        )
        .expect("valid regex")
    });

    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with("def ")
            || trimmed.starts_with("async def ")
            || trimmed.starts_with("function ")
            || trimmed.starts_with("class ")
        {
            continue;
        }
        if other_re.is_match(trimmed) || py_re.is_match(trimmed) {
            return true;
        }
    }
    false
}

/// Return `true` if a script appears to inspect CLI arguments (meaning an
/// interactive stdin fallback like `sys.stdin.read()` or `input()` may only
/// execute when invoked without arguments).
fn script_accepts_cli_args(content: &str) -> bool {
    content.contains("sys.argv")
        || content.contains("argparse")
        || content.contains("optparse")
        || content.contains("process.argv")
        || content.contains("ARGV")
}

/// Return `true` if the shell clause after the matched script path passes at
/// least one non-redirection argument (e.g. `python3 interp.py /tmp/t.scm`).
fn command_passes_script_args(command: &str, match_end: usize) -> bool {
    let rest = &command[match_end.min(command.len())..];
    // Strip closing quote if the script path itself was quoted.
    let rest = rest.trim_start_matches(['"', '\'']);
    let clause_end = rest
        .find("&&")
        .into_iter()
        .chain(rest.find("||"))
        .chain(rest.find(';'))
        .chain(rest.find('|'))
        .chain(rest.find('\n'))
        .min()
        .unwrap_or(rest.len());
    let clause = &rest[..clause_end];
    let mut skip_next = false;
    for tok in clause.split_whitespace() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if tok == "&" {
            break;
        }
        // Skip shell redirections (`>`, `>>`, `2>&1`, `2>/dev/null`, `<`, `<<<`, `&>>`).
        if matches!(
            tok,
            ">" | ">>" | "<" | "<<<" | "1>" | "2>" | "1>>" | "2>>" | "&>" | "&>>"
        ) {
            skip_next = true;
            continue;
        }
        if tok.starts_with('>')
            || tok.starts_with('<')
            || tok.starts_with("1>")
            || tok.starts_with("2>")
            || tok.starts_with("&>")
        {
            continue;
        }
        return true;
    }
    false
}

/// Return `true` if the shell clause invoking a script supplies stdin via a
/// preceding pipe (`echo ... | python3 ...`) or input redirection (`<`, `<<<`).
fn command_supplies_stdin(command: &str, script_match_start: usize) -> bool {
    let before = &command[..script_match_start.min(command.len())];
    let clause_start = before
        .rfind("&&")
        .map(|i| i + 2)
        .into_iter()
        .chain(before.rfind("||").map(|i| i + 2))
        .chain(before.rfind(';').map(|i| i + 1))
        .max()
        .unwrap_or(0);
    if before[clause_start..].contains('|') {
        return true;
    }
    let rest = &command[script_match_start..];
    let clause_end = rest
        .find("&&")
        .into_iter()
        .chain(rest.find("||"))
        .chain(rest.find(';'))
        .min()
        .unwrap_or(rest.len());
    rest[..clause_end].contains('<')
}

/// Return `true` if a shell command backgrounds the process (`&`, `nohup`,
/// `setsid`) or bounds its lifetime with `timeout`, so it won't hang the tool.
fn command_is_backgrounded_or_timed(command: &str) -> bool {
    let cleaned = command
        .replace("2>&1", " ")
        .replace("1>&2", " ")
        .replace(">&2", " ")
        .replace("&>", " ");
    // Standalone `&` (not `&&`) backgrounds a command in POSIX sh/bash.
    let bytes = cleaned.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'&' {
            let prev_amp = i > 0 && bytes[i - 1] == b'&';
            let next_amp = i + 1 < bytes.len() && bytes[i + 1] == b'&';
            if !prev_amp && !next_amp {
                return true;
            }
        }
    }
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    words.iter().any(|&w| {
        let w = w.trim_start_matches('(');
        matches!(w, "nohup" | "setsid" | "timeout")
    })
}

/// Return `true` if a script's source contains a blocking infinite server loop
/// (`serve_forever(`, `wait_for_termination(`, `uvicorn.run(`, `run_forever(`)
/// that will hang until `bash_timeout` if invoked in the foreground.
fn has_blocking_server_loop(content: &str) -> bool {
    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        if trimmed.contains("serve_forever(")
            || trimmed.contains("wait_for_termination(")
            || trimmed.contains("uvicorn.run(")
            || trimmed.contains("run_forever(")
        {
            return true;
        }
    }
    false
}

/// Replace characters inside single- or double-quoted shell strings with spaces
/// (preserving newlines) so regex scans for command invocations do not match
/// text inside quoted string literals like `echo "; timeout 300"`.
fn mask_shell_quotes(command: &str) -> String {
    let mut out = String::with_capacity(command.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in command.chars() {
        if in_single {
            if ch == '\'' {
                in_single = false;
                out.push(' ');
            } else if ch == '\n' {
                out.push('\n');
            } else {
                out.push(' ');
            }
        } else if in_double {
            if escaped {
                escaped = false;
                out.push(' ');
            } else if ch == '\\' {
                escaped = true;
                out.push(' ');
            } else if ch == '"' {
                in_double = false;
                out.push(' ');
            } else if ch == '\n' {
                out.push('\n');
            } else {
                out.push(' ');
            }
        } else if escaped {
            escaped = false;
            out.push(ch);
        } else if ch == '\\' {
            escaped = true;
            out.push(ch);
        } else if ch == '\'' {
            in_single = true;
            out.push(' ');
        } else if ch == '"' {
            in_double = true;
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Strip heredoc bodies and mask characters inside single/double-quoted shell
/// strings so command/timeout/background regexes never match literal text
/// inside heredoc file writes or quoted string arguments.
fn mask_command_for_scan(command: &str) -> String {
    let no_heredoc = crate::tools_impl::dedup::strip_heredoc_bodies(command);
    mask_shell_quotes(&no_heredoc)
}

/// Parse an explicit GNU `timeout [flags] <duration> <cmd>` duration (in seconds)
/// from a shell command so `itsy` does not prematurely kill a user/agent command
/// that already asked for a longer bounded timeout (capped at 300s).
fn parse_explicit_timeout_secs(command: &str) -> Option<u64> {
    static RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(
            r"(?:^|[;&|\n(]\s*)timeout\s+(?:(?:-v|--verbose|--foreground|--preserve-status)\s+|(?:-[ks]|--kill-after|--signal)(?:=|\s+)\S+\s+|-[ks]\S+\s+)*(\d+(?:\.\d+)?)([smhd])?\b",
        )
        .expect("valid regex literal")
    });
    let masked = mask_command_for_scan(command);
    let mut max_secs: Option<u64> = None;
    for caps in RE.captures_iter(&masked) {
        let Ok(n) = caps[1].parse::<f64>() else {
            continue;
        };
        if !n.is_finite() || n <= 0.0 {
            continue;
        }
        let mult = match caps.get(2).map(|m| m.as_str()) {
            Some("m") => 60.0,
            Some("h") => 3600.0,
            Some("d") => 86400.0,
            _ => 1.0,
        };
        let raw = (n * mult).ceil();
        let secs = if raw >= u64::MAX as f64 {
            u64::MAX
        } else {
            raw as u64
        };
        if secs > 0 {
            max_secs = Some(max_secs.map_or(secs, |cur| cur.max(secs)));
        }
    }
    max_secs
}

/// Find a unique line-aligned slice of `content` matching `needle` when trailing
/// horizontal whitespace (`' '`, `'\t'`) on each line is ignored. Returns the
/// exact original slice from `content` iff there is a single unique match.
fn find_unique_trailing_ws_match<'a>(content: &'a str, needle: &str) -> Option<&'a str> {
    fn trim_hws(s: &str) -> &str {
        s.trim_end_matches([' ', '\t', '\r'])
    }

    let has_trailing_nl = needle.ends_with('\n');
    let needle_body = needle.strip_suffix('\n').unwrap_or(needle);
    // Only match needles that contain at least one non-whitespace line.
    let needle_lines: Vec<&str> = needle_body.split('\n').collect();
    if needle_lines.is_empty() || needle_lines.iter().all(|l| l.trim().is_empty()) {
        return None;
    }
    // Split `content` into `(byte_start, byte_end, line_without_nl)` tuples.
    let mut file_lines: Vec<(usize, usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for raw in content.split('\n') {
        let start = offset;
        let end = start + raw.len();
        file_lines.push((start, end, raw));
        offset = end + 1;
    }
    let win_len = needle_lines.len();
    if file_lines.len() < win_len {
        return None;
    }
    let mut found: Option<(usize, usize)> = None;
    for start in 0..=file_lines.len() - win_len {
        let matches = (0..win_len)
            .all(|j| trim_hws(file_lines[start + j].2) == trim_hws(needle_lines[j]));
        if !matches {
            continue;
        }
        let byte_start = file_lines[start].0;
        let last_line = file_lines[start + win_len - 1];
        let mut byte_end = last_line.1;
        if has_trailing_nl {
            if content.as_bytes().get(byte_end) != Some(&b'\n') {
                continue;
            }
            byte_end += 1;
        } else if !needle.ends_with('\r') && last_line.2.ends_with('\r') {
            // Preserve the CRLF line ending's `\r` outside the matched slice
            // so replacing with an LF-style `new_str` never strips `\r` before `\n`.
            byte_end -= 1;
        }
        if found.is_some() {
            return None; // Ambiguous — refuse fuzzy replacement.
        }
        found = Some((byte_start, byte_end));
    }
    found.map(|(s, e)| &content[s..e])
}

async fn exec_bash(args: &Value, cwd: &Path, ctx: &ExecCtx<'_>) -> Value {
    let Some(command) = extract_command_arg(args) else {
        return json!({"error": "bash: command missing"});
    };
    let command = rtk_rewrite(command);

    static BLOCKING_SERVER_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"(?i)(?:^|[;&|\n]\s*)(?:(?:[A-Za-z_]\w*=\S+\s+|exec\s+)*)(node|python|python3|ruby|php|go run|deno run|bun run)\s+[^;&|\n]*\b(server\.(js|py|rb|php|ts)|app\.(js|py|rb|php|ts))\b")
            .expect("valid regex literal")
    });
    static EXPLICIT_SERVER_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"(?i)(?:^|[;&|\n]\s*)(?:(?:[A-Za-z_]\w*=\S+\s+|exec\s+)*)(uvicorn|gunicorn|rails\s+s|npm\s+start|yarn\s+start|npm\s+run\s+dev|python3?\s+-m\s+(http\.server|flask|django|uvicorn|aiohttp\.web|fastapi)|puma|unicorn|passenger|http-server|live-server|redis-server|caddy\s+run)\b")
            .expect("valid regex literal")
    });
    static SCRIPT_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r#"(?:^|\s)(python3?|node|ruby)\s+["']?([^\s"';|&<>]+)"#)
            .expect("valid regex literal")
    });
    static CD_PREFIX_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r#"(?:^|[;&|\n]\s*)cd\s+["']?([^\s"';|&<>]+)"#)
            .expect("valid regex literal")
    });

    let masked_command = mask_command_for_scan(&command);
    let is_bg_or_timed = command_is_backgrounded_or_timed(&masked_command);
    if !is_bg_or_timed
        && (BLOCKING_SERVER_RE.is_match(&masked_command)
            || EXPLICIT_SERVER_RE.is_match(&masked_command))
        && !masked_command.contains("--check")
        && !masked_command.contains("--version")
        && !masked_command.contains("--help")
        && !masked_command.contains(" -h")
        && !masked_command.contains("test")
    {
        return json!({
            "result": format!("Refused: \"{command}\" would start a long-running foreground server that blocks until timeout. Run it in the background with output redirected (e.g. `nohup ... > /tmp/server.log 2>&1 &`), or verify syntax with `--check` / `python3 -m py_compile`."),
            "error": "Blocking command detected",
            "command": command,
        });
    }
    // Interactive-stdin and blocking-server-loop guard on target scripts
    if let Some(caps) = SCRIPT_RE.captures(&command) {
        let match_start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let match_end = caps.get(0).map(|m| m.end()).unwrap_or(command.len());
        let target_rel = caps[2].to_string();
        let mut target = cwd.join(&target_rel);
        if !target.exists() {
            let mut cur_dir = cwd.to_path_buf();
            let mut saw_cd = false;
            for cd_caps in CD_PREFIX_RE.captures_iter(&command[..match_start]) {
                cur_dir = cur_dir.join(&cd_caps[1]);
                saw_cd = true;
            }
            if saw_cd {
                let alt = cur_dir.join(&target_rel);
                if alt.exists() {
                    target = alt;
                }
            }
        }
        if target.exists()
            && !command.contains("--check")
            && !command.contains("-c")
            && !command.contains("-m")
        {
            if let Ok(fc) = fs::read_to_string(&target) {
                if !is_bg_or_timed && !command.contains("test") && has_blocking_server_loop(&fc) {
                    return json!({
                        "result": format!("Refused: \"{command}\" runs '{target_rel}' in the foreground, which contains a blocking server loop (serve_forever / wait_for_termination) and will hang until timeout. Start it in the background with output redirected (e.g. `nohup {command} > /tmp/server.log 2>&1 &`) or check syntax with `python3 -m py_compile {target_rel}`."),
                        "error": "Blocking command detected",
                        "command": command,
                    });
                }
                if !is_bg_or_timed
                    && !command_supplies_stdin(&command, match_start)
                    && !(script_accepts_cli_args(&fc) && command_passes_script_args(&command, match_end))
                    && has_interactive_stdin_call(&fc)
                {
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

    let base_timeout_secs = crate::settings::get().bash_timeout.max(1) as u64;
    let bash_timeout_secs = compute_bash_timeout_secs(&command, base_timeout_secs);
    let persistent = crate::settings::get().shell_persist;
    if persistent {
        let shell = get_shell(ShellOptions {
            cwd: cwd.to_path_buf(),
            timeout: std::time::Duration::from_secs(base_timeout_secs),
            ..Default::default()
        });
        let result = shell
            .run_with_timeout(&command, std::time::Duration::from_secs(bash_timeout_secs))
            .await;
        if let Some(ref m) = marker {
            record_bash_mutations_async(m.0.clone(), cwd.to_path_buf(), Some(ctx.read_tracker)).await;
        }
        let win = crate::settings::get().detected_window;
        let max_output = if win < 16_000 {
            2000
        } else if win < 64_000 {
            4000
        } else {
            6000
        };
        let trimmed = trim_output(&result.stdout, max_output);
        let red_note = format_output_redaction_note(result.redacted_count);
        let placeholder_note = format_redaction_placeholder_hint(&command);
        let cwd_note = format_shell_cwd_drift_note(result.shell_cwd.as_deref(), cwd);
        if result.timed_out {
            return json!({
                "result": format!("{}{red_note}{placeholder_note}", format_bash_timeout_output(&trimmed)),
                "error": format!("Timed out (killed after {bash_timeout_secs}s)"),
                "command": command,
            });
        }
        if let Some(err) = result.error {
            let body = if trimmed.is_empty() {
                format!("(shell error: {err} — shell restarted; check quoting/syntax or avoid bare `exit`){placeholder_note}")
            } else {
                format!("{trimmed}{red_note}{placeholder_note}\n[shell error: {err} — shell restarted]")
            };
            return json!({"result": body, "error": err, "command": command});
        }
        if result.exit_code != 0 {
            // grep/rg exit 1 with no output = no matches found, not an error.
            if result.exit_code == 1 && trimmed.is_empty() && is_grep_command(&command) {
                return json!({"result": format!("(no matches found){placeholder_note}{cwd_note}"), "command": command});
            }
            let body = if trimmed.is_empty() {
                format!("(no output){placeholder_note}{cwd_note}")
            } else {
                format!("{trimmed}{red_note}{placeholder_note}{cwd_note}")
            };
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
        return json!({
            "result": if trimmed.is_empty() { format!("(no output){placeholder_note}{cwd_note}") } else { format!("{trimmed}{red_note}{placeholder_note}{cwd_note}") },
            "command": command
        });
    }

    // Fallback: one-shot with enforced timeout (run off the async reactor thread).
    let timeout = std::time::Duration::from_secs(bash_timeout_secs);
    let cmd_owned = command.clone();
    let cwd_owned = cwd.to_path_buf();
    let output = tokio::task::spawn_blocking(move || run_shell_with_timeout(&cmd_owned, &cwd_owned, timeout))
        .await
        .unwrap_or_else(|e| Err((e.to_string(), -1)));
    if let Some(ref m) = marker {
        record_bash_mutations_async(m.0.clone(), cwd.to_path_buf(), Some(ctx.read_tracker)).await;
    }
    let placeholder_note = format_redaction_placeholder_hint(&command);
    match output {
        Ok(combined) => {
            let (clean, red_count) = sanitize_tool_output_checked(&combined);
            let trimmed = trim_output(&clean, 4000);
            let red_note = format_output_redaction_note(red_count);
            json!({
                "result": if trimmed.is_empty() { format!("(no output){placeholder_note}") } else { format!("{trimmed}{red_note}{placeholder_note}") },
                "command": command
            })
        }
        Err((combined, code)) => {
            let (clean, red_count) = sanitize_tool_output_checked(&combined);
            let trimmed = trim_output(&clean, 4000);
            let red_note = format_output_redaction_note(red_count);
            if code == 1 && trimmed.is_empty() && is_grep_command(&command) {
                return json!({"result": format!("(no matches found){placeholder_note}"), "command": command});
            }
            if code == 124 {
                return json!({
                    "result": format!("{}{red_note}{placeholder_note}", format_bash_timeout_output(&trimmed)),
                    "error": format!("Timed out (killed after {bash_timeout_secs}s)"),
                    "command": command,
                });
            }
            let body = format!("{trimmed}{red_note}{placeholder_note}");
            let error_diagnosis = crate::settings::get().error_diagnosis;
            let with_hint = maybe_prepend_error_diagnosis(
                error_diagnosis,
                &command,
                &body,
                code,
            )
            .await;
            json!({"result": with_hint, "error": format!("Exit code {}", code), "command": command})
        }
    }
}

/// Emit a one-line warning ONLY when the model passes `itsy`'s own display
/// redaction placeholder (`[REDACTED:...]`) back into a shell command or patch
/// needle — that placeholder only exists in redacted display text, never in the
/// actual file on disk.
fn format_redaction_placeholder_hint(input: &str) -> &'static str {
    if input.contains("[REDACTED:") {
        "\n[itsy note: your input references itsy's display placeholder [REDACTED:...], which is not stored on disk. Match/replace the underlying secret by key name, prefix regex, or line number instead.]"
    } else {
        ""
    }
}

/// Append `\n[cwd: <dir>]` ONLY when the persistent shell's current working
/// directory has drifted away from the session workspace root `session_cwd`.
/// Zero extra tokens when the shell remains in the workspace root.
fn format_shell_cwd_drift_note(shell_cwd: Option<&str>, session_cwd: &Path) -> String {
    let Some(raw) = shell_cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return String::new();
    };
    let shell_path = Path::new(raw);
    let shell_canon = fs::canonicalize(shell_path).unwrap_or_else(|_| shell_path.to_path_buf());
    let sess_canon = fs::canonicalize(session_cwd).unwrap_or_else(|_| session_cwd.to_path_buf());
    if shell_canon == sess_canon {
        String::new()
    } else {
        format!("\n[cwd: {}]", sanitize_tool_output(raw))
    }
}

fn compute_bash_timeout_secs(command: &str, base_timeout_secs: u64) -> u64 {
    match parse_explicit_timeout_secs(command) {
        Some(req) if req.saturating_add(5) > base_timeout_secs => {
            req.min(300).saturating_add(5).max(base_timeout_secs)
        }
        _ => base_timeout_secs,
    }
}

fn format_bash_timeout_output(trimmed: &str) -> String {
    const KILLED_NOTE: &str = "[note: the timed-out command and its child processes were killed and are no longer running — do not sleep waiting for them. For genuinely slow builds/installs (>60s), wrap the command with an explicit `timeout 180 <cmd>` (honored up to 300s) or drop buffering pipes like `| tail` to see live progress.]";
    if trimmed.is_empty() {
        format!(
            "(no output before timeout — note: pipes like `| tail` buffer output until EOF, and foreground servers block until timeout; background daemons with `>/tmp/out.log 2>&1 </dev/null &`)\n{KILLED_NOTE}"
        )
    } else {
        format!("{trimmed}\n{KILLED_NOTE}")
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
    static REWRITES: once_cell::sync::Lazy<Vec<regex::Regex>> = once_cell::sync::Lazy::new(|| {
        [
            r"^git\s+(status|log|diff|add|commit|push|pull|fetch|branch|show)\b",
            r"^(cargo\s+test|jest|vitest|pytest|go\s+test|npm\s+test|yarn\s+test|pnpm\s+test|rake\s+test|rspec)\b",
            r"^(cargo\s+build|cargo\s+clippy|tsc\b|eslint|ruff\s+check|golangci-lint|rubocop)\b",
            r"^(ls|find\s|grep\s|rg\s)",
            r"^docker\s+(ps|images|logs|compose\s+ps)\b",
            r"^kubectl\s+(get\s+pods|logs|get\s+services)\b",
            r"^(npm\s+list|pnpm\s+list|yarn\s+list)\b",
        ]
        .iter()
        .map(|p| regex::Regex::new(p).expect("valid regex literal"))
        .collect()
    });
    if REWRITES.iter().any(|r| r.is_match(trimmed)) {
        return format!("rtk {trimmed}");
    }
    command.to_string()
}

fn trim_output(s: &str, max: usize) -> String {
    let compressed = compress_terminal_noise(s);
    if compressed.len() <= max {
        return compressed;
    }
    // Favor the tail (~60%) over the head (~35%) on line boundaries so failing
    // test summaries, compiler errors, and Python/Rust tracebacks at the end of
    // long command output survive intact.
    let tail_len = (max * 3 / 5).clamp(300, 2400);
    let head_len = max.saturating_sub(tail_len + 200);
    let raw_head = crate::security::truncate_utf8(&compressed, head_len);
    let head = match raw_head.rfind('\n') {
        Some(pos) if head_len > 0 && pos >= head_len / 2 => &raw_head[..pos],
        _ => raw_head,
    };
    let raw_tail = crate::security::tail_utf8(&compressed, tail_len);
    let tail = match raw_tail.find('\n') {
        Some(pos) if raw_tail.len().saturating_sub(pos + 1) >= tail_len / 2 => {
            &raw_tail[pos + 1..]
        }
        _ => raw_tail,
    };
    let tail_start = compressed.len().saturating_sub(tail.len());
    let middle = if tail_start > head.len() {
        &compressed[head.len()..tail_start]
    } else {
        ""
    };
    let (omitted_lines, diag_count, diag_preview) =
        format_omitted_error_signpost(middle, 4, 90);
    if diag_count > 0 {
        format!(
            "{head}\n...({omitted_lines} lines truncated; {diag_count} error/failure line(s) in omitted section:{diag_preview}\n)...\n{tail}"
        )
    } else if omitted_lines > 0 {
        format!("{head}\n...({omitted_lines} lines truncated)...\n{tail}")
    } else {
        format!("{head}\n...(truncated)...\n{tail}")
    }
}

fn search_single_file(
    re: &regex::Regex,
    path: &Path,
    cwd: &Path,
    max_file_bytes: u64,
    max_per_file: usize,
    max_total_out: usize,
    out: &mut String,
) {
    if fs::metadata(path).map(|m| m.len()).unwrap_or(u64::MAX) > max_file_bytes {
        return;
    }
    let Ok(bytes) = fs::read(path) else {
        return;
    };
    // Skip binary files quickly via NUL byte check.
    if bytes.iter().take(1024).any(|&b| b == 0) {
        return;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return;
    };
    let lines: Vec<&str> = text.lines().collect();
    let display = path
        .strip_prefix(cwd)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    let mut match_indices: Vec<usize> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if re.is_match(line) {
            match_indices.push(idx);
            if match_indices.len() >= max_per_file {
                break;
            }
        }
    }
    if match_indices.is_empty() {
        return;
    }
    let match_set: std::collections::HashSet<usize> = match_indices.iter().copied().collect();
    let mut emitted_up_to: Option<usize> = None;
    for idx in match_indices {
        if out.len() >= max_total_out {
            break;
        }
        let lo = idx.saturating_sub(1);
        let hi = (idx + 1).min(lines.len().saturating_sub(1));
        let start = emitted_up_to.map(|last| (last + 1).max(lo)).unwrap_or(lo);
        for (cur, text_line) in lines.iter().enumerate().take(hi + 1).skip(start) {
            let sep = if match_set.contains(&cur) { ':' } else { '-' };
            out.push_str(&format!("{display}{}{}{sep}{text_line}\n", sep, cur + 1));
            emitted_up_to = Some(cur);
        }
    }
}

fn search_native_fallback(pattern: &str, target: &Path, cwd: &Path) -> String {
    let Ok(re) = regex::Regex::new(pattern) else {
        return format!("Invalid regex pattern: {pattern}");
    };
    const MAX_FILES: usize = 4_000;
    const MAX_FILE_BYTES: u64 = 1024 * 1024;
    const MAX_PER_FILE: usize = 10;
    const MAX_TOTAL_OUT: usize = 3_200;

    let mut out = String::new();
    // If the caller explicitly targeted a single file (including a hidden file
    // such as `.github/workflows/ci.yml` or `.env.example`), search it directly
    // just like `rg` does instead of letting directory hidden-file filters skip it.
    if target.is_file() {
        search_single_file(&re, target, cwd, MAX_FILE_BYTES, MAX_PER_FILE, MAX_TOTAL_OUT, &mut out);
        return if out.is_empty() {
            "No matches found.".to_string()
        } else {
            out
        };
    }

    let mut scanned = 0usize;
    let walker = ignore::WalkBuilder::new(target)
        .hidden(true)
        .git_ignore(true)
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !matches!(
                name.as_ref(),
                ".git" | "node_modules" | "target" | ".venv" | "venv" | "__pycache__"
            )
        })
        .build();

    for entry in walker.flatten() {
        if scanned >= MAX_FILES || out.len() >= MAX_TOTAL_OUT {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        scanned += 1;
        search_single_file(&re, path, cwd, MAX_FILE_BYTES, MAX_PER_FILE, MAX_TOTAL_OUT, &mut out);
    }
    if out.is_empty() {
        "No matches found.".to_string()
    } else {
        out
    }
}

fn find_files_native_fallback(pattern: &str, cwd: &Path) -> Vec<String> {
    let mut builder = ignore::overrides::OverrideBuilder::new(cwd);
    let _ = builder.add("!.git/**");
    let _ = builder.add("!node_modules/**");
    let _ = builder.add("!target/**");
    let _ = builder.add(pattern);
    let Ok(overrides) = builder.build() else {
        return Vec::new();
    };
    let mut files = Vec::new();
    let walker = ignore::WalkBuilder::new(cwd)
        .hidden(true)
        .git_ignore(true)
        .overrides(overrides)
        .build();
    for entry in walker.flatten() {
        if files.len() >= 30 {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let rel = path
            .strip_prefix(cwd)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        if !rel.is_empty() {
            files.push(rel);
        }
    }
    files
}

async fn exec_search(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    let path = extract_path_arg(args).map(|p| p.to_string());
    let safe_resolved = match path {
        Some(p) => match safe_resolve_path(&p, cwd, PathOptions::default()) {
            Ok(s) => Some(s),
            Err(e) => return json!({"error": format!("search rejected: {e}")}),
        },
        None => None,
    };
    let raw = if which::which("rg").is_ok() {
        let safe_path = safe_resolved
            .as_ref()
            .map(|s| s.full_path.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".".into());
        let cmd = format!(
            "{} -- {}",
            build_command("rg", &["--line-number", "--max-count", "10", "-C", "1", "-e"], &[pattern]),
            escape_shell_arg(&safe_path),
        );
        let out = run_shell_async(cmd, cwd.to_path_buf()).await;
        out.unwrap_or_else(|_| "No matches found.".into())
    } else {
        let target = safe_resolved
            .map(|s| s.full_path)
            .unwrap_or_else(|| cwd.to_path_buf());
        let pat_owned = pattern.to_string();
        let cwd_owned = cwd.to_path_buf();
        tokio::task::spawn_blocking(move || search_native_fallback(&pat_owned, &target, &cwd_owned))
            .await
            .unwrap_or_else(|_| "No matches found.".into())
    };
    let (clean, red_count) = sanitize_tool_output_checked(&raw);
    let red_note = format_output_redaction_note(red_count);
    json!({"result": format!("{}{red_note}", truncate(&clean, 3000))})
}

async fn exec_find_files(args: &Value, cwd: &Path) -> Value {
    let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
    if pattern.is_empty() || pattern == "*" || pattern == "**" {
        let hint = args.get("hint").and_then(|v| v.as_str()).unwrap_or("");
        let listing = format_smart_listing(cwd, hint, 50);
        return json!({"result": listing});
    }
    if which::which("rg").is_ok() {
        let cmd = format!(
            "rg --files {} {} {}",
            escape_shell_arg(&format!("--glob={pattern}")),
            escape_shell_arg("--glob=!node_modules"),
            escape_shell_arg("--glob=!.git"),
        );
        match run_shell_async(cmd, cwd.to_path_buf()).await {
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
    } else {
        let pat_owned = pattern.to_string();
        let cwd_owned = cwd.to_path_buf();
        let files = tokio::task::spawn_blocking(move || find_files_native_fallback(&pat_owned, &cwd_owned))
            .await
            .unwrap_or_default();
        if files.is_empty() {
            json!({"result": "No files found."})
        } else {
            json!({"result": format!("Found {} files:\n{}", files.len(), files.join("\n"))})
        }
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
    let out = run_shell_async(cmd, cwd.to_path_buf())
        .await
        .unwrap_or_else(|_| "No matches found in code graph or files.".into());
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
    static SYM_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"^[A-Za-z_][A-Za-z0-9_:.$-]*$").expect("valid regex literal")
    });
    if !SYM_RE.is_match(symbol) {
        return json!({"result": format!("Symbol \"{symbol}\" is not a valid identifier.")});
    }
    let cmd = format!("rg --line-number {} . --max-count 10", escape_shell_arg(&format!(r"\b{symbol}\b")));
    let out = run_shell_async(cmd, cwd.to_path_buf()).await.unwrap_or_default();
    json!({"result": sanitize_tool_output(&format!("References to {symbol}:\n{}", truncate(&out, 2000)))})
}

#[cfg(test)]
async fn exec_read_and_patch(args: &Value, cwd: &Path) -> Value {
    exec_read_and_patch_with_ctx(args, cwd, None).await
}

/// Strip a single line's `read_file` gutter prefix (`   12│ text` or `│ text`).
fn strip_line_gutter(line: &str) -> Option<&str> {
    let trimmed_start = line.trim_start_matches(' ');
    let digit_len = trimmed_start
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    let after_digits = &trimmed_start[digit_len..];
    if let Some(rest) = after_digits.strip_prefix("│ ") {
        Some(rest)
    } else {
        after_digits.strip_prefix('│')
    }
}

/// If every non-empty line in `s` carries `itsy`'s `read_file` line-number
/// gutter (`   12│ text` or `    │ text`), strip the gutter so small models
/// that copy guttered lines into `old_str` still patch cleanly.
fn strip_read_file_gutter(s: &str) -> Option<String> {
    let mut matched = 0usize;
    let mut out_lines: Vec<&str> = Vec::new();
    for line in s.split('\n') {
        if line.is_empty() {
            out_lines.push("");
            continue;
        }
        let rest = strip_line_gutter(line)?;
        out_lines.push(rest);
        matched += 1;
    }
    if matched == 0 {
        None
    } else {
        Some(out_lines.join("\n"))
    }
}

/// Return `true` if `s` contains at least one line carrying a *numbered*
/// `read_file` gutter prefix (e.g. `   12│ text`), distinguishing real
/// `read_file` excerpts from normal box-drawing text starting with `│`.
fn has_numbered_gutter_line(s: &str) -> bool {
    s.split('\n').any(|line| {
        let trimmed = line.trim_start_matches(' ');
        let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        digit_len > 0 && trimmed[digit_len..].starts_with('│')
    })
}

/// Partial-gutter fallback: when a model copies a multi-line block from
/// `read_file` and omits the gutter on line 1 while leaving `│ ` or `   2│ ` on
/// subsequent lines, strip the gutter from whichever lines carry it. Callers
/// must only accept the result when raw `old_str` failed and the stripped
/// text uniquely matches the file (`count == 1`).
fn strip_partial_read_file_gutter(s: &str) -> Option<String> {
    let mut matched = 0usize;
    let mut out_lines: Vec<&str> = Vec::new();
    for line in s.split('\n') {
        if let Some(rest) = strip_line_gutter(line) {
            out_lines.push(rest);
            matched += 1;
        } else {
            out_lines.push(line);
        }
    }
    if matched == 0 {
        None
    } else {
        Some(out_lines.join("\n"))
    }
}

/// Slice a display snippet around the first differing character index so long
/// lines (>140 chars) always show the actual divergence instead of an identical
/// truncated prefix.
fn mismatch_window(s: &str, diff_char_idx: usize, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let start = diff_char_idx.saturating_sub(35).min(chars.len());
    let end = (start + max_chars).min(chars.len());
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.extend(&chars[start..end]);
    if end < chars.len() {
        out.push_str("...");
    }
    out
}

/// Format a compact 1-indexed numbered window of `content` around
/// `[start_line_1..=end_line_1]` with `context_lines` of surrounding lines
/// (capped at `max_lines`), passing all lines through `sanitize_lines_checked`
/// so secret patterns are always redacted cleanly.
fn format_numbered_window(
    content: &str,
    start_line_1: usize,
    end_line_1: usize,
    context_lines: usize,
    max_lines: usize,
) -> String {
    let lines: Vec<&str> = content.split('\n').collect();
    if lines.is_empty() || max_lines == 0 {
        return String::new();
    }
    let total = lines.len();
    let s1 = start_line_1.max(1).min(total);
    let e1 = end_line_1.max(s1).min(total);
    let lo = s1.saturating_sub(1).saturating_sub(context_lines);
    let hi = (e1 + context_lines).min(total);
    let show_hi = hi.min(lo + max_lines);
    let (clean_slice, redacted_lines) = sanitize_lines_checked(&lines, lo..show_hi);
    let mut out: String = clean_slice
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>4}│ {l}", lo + i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    if hi > show_hi {
        out.push_str(&format!("\n... (+{} more edited lines)", hi - show_hi));
    }
    let note = format_file_redaction_note(&redacted_lines);
    if !note.is_empty() {
        out.push_str(&note);
    }
    out
}

/// Constant indentation delta between a file block and `old_str` when every
/// non-empty line differs only by a uniform leading prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
enum IndentShift {
    /// File lines carry `extra` leading whitespace before `old_str`'s indent.
    Add(String),
    /// `old_str` lines carry `extra` leading whitespace before the file's indent.
    Remove(String),
}

impl IndentShift {
    fn apply_to_block(&self, block: &str) -> String {
        block
            .split('\n')
            .map(|line| {
                let (body, cr) = match line.strip_suffix('\r') {
                    Some(b) => (b, "\r"),
                    None => (line, ""),
                };
                if body.trim().is_empty() {
                    return line.to_string();
                }
                match self {
                    IndentShift::Add(extra) => format!("{extra}{body}{cr}"),
                    IndentShift::Remove(extra) => {
                        let stripped = body.strip_prefix(extra.as_str()).unwrap_or(body);
                        format!("{stripped}{cr}")
                    }
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Find a single unique contiguous line-aligned byte span of `content` matching
/// `needle` modulo a uniform leading-indentation shift (preserving relative
/// indentation between every line in the block, refusing mixed tab/space shifts
/// and refusing ambiguous matches). Returns `(byte_start, byte_end, shift)` so
/// callers replace the exact matched lines rather than an earlier substring.
fn find_unique_indent_shifted_match(
    content: &str,
    needle: &str,
) -> Option<(usize, usize, IndentShift)> {
    fn trim_hws(s: &str) -> &str {
        s.trim_end_matches([' ', '\t', '\r'])
    }
    fn leading_ws(s: &str) -> &str {
        let idx = s
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        &s[..idx]
    }

    let has_trailing_nl = needle.ends_with('\n');
    let needle_body = needle.strip_suffix('\n').unwrap_or(needle);
    let needle_lines: Vec<&str> = needle_body.split('\n').collect();
    let first_non_empty = needle_lines.iter().position(|l| !l.trim().is_empty())?;
    let non_empty_count = needle_lines.iter().filter(|l| !l.trim().is_empty()).count();
    // Require either multi-line context or a substantial single line (>= 12 chars)
    // so tiny tokens like `return` never fuzzy-match across nesting levels.
    if needle_lines.len() < 2
        && (non_empty_count == 0 || needle_lines[first_non_empty].trim().len() < 12)
    {
        return None;
    }

    let mut file_lines: Vec<(usize, usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for raw in content.split('\n') {
        let start = offset;
        let end = start + raw.len();
        file_lines.push((start, end, raw));
        offset = end + 1;
    }
    let win_len = needle_lines.len();
    if file_lines.len() < win_len {
        return None;
    }

    let mut found: Option<(usize, usize, IndentShift)> = None;
    for start in 0..=file_lines.len() - win_len {
        let anchor_file = trim_hws(file_lines[start + first_non_empty].2);
        let anchor_needle = trim_hws(needle_lines[first_non_empty]);
        let fl_ws = leading_ws(anchor_file);
        let nl_ws = leading_ws(anchor_needle);
        if anchor_file[fl_ws.len()..] != anchor_needle[nl_ws.len()..] {
            continue;
        }
        let shift = if fl_ws == nl_ws {
            continue; // No indentation shift (already handled by exact / trailing-ws pass).
        } else if let Some(extra) = fl_ws.strip_prefix(nl_ws) {
            IndentShift::Add(extra.to_string())
        } else if let Some(extra) = nl_ws.strip_prefix(fl_ws) {
            IndentShift::Remove(extra.to_string())
        } else {
            continue; // Mixed tabs/spaces — never guess.
        };

        let all_match = (0..win_len).all(|j| {
            let fl = trim_hws(file_lines[start + j].2);
            let nl = trim_hws(needle_lines[j]);
            if nl.trim().is_empty() {
                return fl.trim().is_empty();
            }
            if fl.trim().is_empty() {
                return false;
            }
            let f_ws = leading_ws(fl);
            let n_ws = leading_ws(nl);
            if fl[f_ws.len()..] != nl[n_ws.len()..] {
                return false;
            }
            match &shift {
                IndentShift::Add(extra) => {
                    f_ws.strip_prefix(extra.as_str()) == Some(n_ws)
                }
                IndentShift::Remove(extra) => {
                    n_ws.strip_prefix(extra.as_str()) == Some(f_ws)
                }
            }
        });
        if !all_match {
            continue;
        }

        let byte_start = file_lines[start].0;
        let last_line = file_lines[start + win_len - 1];
        let mut byte_end = last_line.1;
        if has_trailing_nl {
            if content.as_bytes().get(byte_end) != Some(&b'\n') {
                continue;
            }
            byte_end += 1;
        } else if !needle.ends_with('\r') && last_line.2.ends_with('\r') {
            byte_end -= 1;
        }
        if found.is_some() {
            return None; // Ambiguous — refuse fuzzy indentation replacement.
        }
        found = Some((byte_start, byte_end, shift));
    }

    found
}

/// Shortest leading horizontal whitespace (`' '` / `'\t'`) among all non-empty
/// lines in `s`, or `None` if `s` has no non-empty lines.
fn min_non_empty_indent(s: &str) -> Option<&str> {
    let mut best: Option<&str> = None;
    for line in s.split('\n') {
        let body = line.strip_suffix('\r').unwrap_or(line);
        if body.trim().is_empty() {
            continue;
        }
        let ws_len = body
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        let ws = &body[..ws_len];
        best = match best {
            None => Some(ws),
            Some(prev) if ws.len() < prev.len() => Some(ws),
            Some(prev) => Some(prev),
        };
    }
    best
}

/// True when `a` and `b` have the exact same sequence of trimmed non-empty
/// lines (meaning the patch is purely changing indentation/whitespace).
fn trimmed_non_empty_lines_equal(a: &str, b: &str) -> bool {
    let mut ia = a.split('\n').map(str::trim).filter(|l| !l.is_empty());
    let mut ib = b.split('\n').map(str::trim).filter(|l| !l.is_empty());
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return true,
            (Some(la), Some(lb)) if la == lb => continue,
            _ => return false,
        }
    }
}

/// Guard against applying `IndentShift` when `new_str` already carries a
/// different base indent (which would double-shift it and allow runaway
/// repeated patches), when the edit is a pure re-indentation, or when
/// `Remove(extra)` cannot strip `extra` cleanly from every non-empty line.
fn can_apply_indent_shift(old: &str, new: &str, shift: &IndentShift) -> bool {
    if trimmed_non_empty_lines_equal(old, new) {
        return false;
    }
    let Some(new_min) = min_non_empty_indent(new) else {
        return true;
    };
    if min_non_empty_indent(old) != Some(new_min) {
        return false;
    }
    if let IndentShift::Remove(extra) = shift {
        let all_have_prefix = new.split('\n').all(|line| {
            let body = line.strip_suffix('\r').unwrap_or(line);
            body.trim().is_empty() || body.starts_with(extra.as_str())
        });
        if !all_have_prefix {
            return false;
        }
    }
    true
}

/// Find the 1-indexed starting line numbers of up to `limit` occurrences of
/// `needle` in `content`.
fn find_match_lines(content: &str, needle: &str, limit: usize) -> Vec<usize> {
    if needle.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut from = 0usize;
    let mut line_no = 1usize;
    while lines.len() < limit {
        let Some(rel) = content[from..].find(needle) else {
            break;
        };
        let match_start = from + rel;
        line_no += content[from..match_start].bytes().filter(|&b| b == b'\n').count();
        lines.push(line_no);
        let next_from = match_start + needle.len();
        line_no += content[match_start..next_from].bytes().filter(|&b| b == b'\n').count();
        from = next_from;
    }
    lines
}

fn format_multi_match_previews(content: &str, match_lines: &[usize], max_previews: usize) -> String {
    let mut blocks = Vec::new();
    for (idx, &line_no) in match_lines.iter().take(max_previews).enumerate() {
        let win_start = line_no.saturating_sub(2).max(1);
        let win_end = line_no + 1;
        let snippet = format_numbered_window(content, win_start, win_end, 0, 4);
        if !snippet.is_empty() {
            blocks.push(format!("Match {} (line {line_no}):\n{snippet}", idx + 1));
        }
    }
    blocks.join("\n")
}

/// Build an actionable mismatch diagnostic when `old_str` isn't found in `content`,
/// showing the closest matching window, exact first diverging line + column, and
/// a numbered context window so the model can self-correct without an extra read.
fn diagnose_patch_mismatch(path: &str, content: &str, old_str: &str, can_overwrite: bool) -> String {
    let file_lines: Vec<&str> = content.split('\n').collect();
    let old_lines: Vec<&str> = old_str.split('\n').collect();
    let mut msg = format!("old_str not found in {path}.");
    let mut showed_window = false;

    if !old_lines.is_empty() && !file_lines.is_empty() && file_lines.len() <= 2000 {
        let win_len = old_lines.len().min(file_lines.len());
        let mut best_start = 0usize;
        let mut best_score = 0usize;
        let mut best_non_empty_hits = 0usize;
        for start in 0..=file_lines.len().saturating_sub(win_len) {
            let mut score = 0usize;
            let mut non_empty_hits = 0usize;
            for j in 0..win_len {
                let fl = file_lines[start + j];
                let ol = old_lines[j];
                let ol_t = ol.trim();
                let fl_t = fl.trim();
                if ol_t.is_empty() && fl_t.is_empty() {
                    // Blank-line agreement is a weak tie-breaker only; never
                    // let empty lines fabricate a false match on unrelated text.
                    score += 1;
                } else if !ol_t.is_empty() && fl == ol {
                    score += 4;
                    non_empty_hits += 1;
                } else if !ol_t.is_empty() && fl_t == ol_t {
                    score += 3;
                    non_empty_hits += 1;
                } else if !ol_t.is_empty()
                    && !fl_t.is_empty()
                    && (fl.contains(ol_t) || ol.contains(fl_t))
                {
                    score += 1;
                    non_empty_hits += 1;
                }
            }
            if non_empty_hits > 0
                && (score > best_score
                    || (score == best_score && non_empty_hits > best_non_empty_hits))
            {
                best_score = score;
                best_start = start;
                best_non_empty_hits = non_empty_hits;
            }
        }
        // Require a real non-empty match signal (`>= 3`, or `>= 1` on single-line
        // needles with substantial overlap) so blank lines or stray short tokens
        // never point at an unrelated line.
        let min_score = if win_len == 1 { 1 } else { 3 };
        let strong_single = win_len > 1
            || best_score >= 3
            || (best_score >= 1 && old_lines[0].trim().len() >= 6);
        if best_non_empty_hits >= 1 && best_score >= min_score && strong_single {
            // If `old_lines` omitted 1+ lines in the middle, the sliding window
            // can align on the longer suffix and shift `best_start` downward,
            // producing a bogus mismatch on `old_lines[0]`. Re-anchor to an
            // exact/trimmed match of `old_lines[0]` just above `best_start` so
            // `first mismatch` pinpoints the actual missing/diverging line.
            let mut cmp_start = best_start;
            let first_ol_t = old_lines[0].trim();
            if best_start > 0
                && !first_ol_t.is_empty()
                && file_lines[best_start].trim() != first_ol_t
            {
                let search_lo = best_start.saturating_sub(8);
                if let Some(anchor) = (search_lo..best_start)
                    .find(|&k| file_lines[k].trim() == first_ol_t)
                {
                    cmp_start = anchor;
                }
            }
            let cmp_len = old_lines.len().min(file_lines.len() - cmp_start);
            if let Some(j) = (0..cmp_len).find(|&j| file_lines[cmp_start + j] != old_lines[j]) {
                let line_no = cmp_start + j + 1;
                let fl = file_lines[cmp_start + j];
                let ol = old_lines[j];
                let diff_idx = fl
                    .chars()
                    .zip(ol.chars())
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| fl.chars().count().min(ol.chars().count()));
                let f_show = sanitize_tool_output(&mismatch_window(fl, diff_idx, 140));
                let o_show = sanitize_tool_output(&mismatch_window(ol, diff_idx, 140));
                let ws_note = if fl.trim_end() == ol.trim_end() {
                    " (differs only in trailing whitespace)"
                } else if fl.trim_start() == ol.trim_start() {
                    " (differs only in leading indentation)"
                } else {
                    ""
                };
                msg.push_str(&format!(
                    "\nClosest match starts at line {}; first mismatch at line {line_no}, col {}{ws_note}:\n  file:    {:?}\n  old_str: {:?}",
                    cmp_start + 1,
                    diff_idx + 1,
                    f_show,
                    o_show
                ));
            }
            let (win_s, win_e, win_ctx, win_cap) = if file_lines.len() <= 20 {
                (1, file_lines.len(), 0, 20)
            } else {
                (cmp_start + 1, (cmp_start + cmp_len).max(best_start + win_len), 2, 14)
            };
            let snippet = format_numbered_window(content, win_s, win_e, win_ctx, win_cap);
            if !snippet.is_empty() {
                msg.push_str(&format!("\nCurrent lines around closest match:\n{snippet}"));
                showed_window = true;
            }
        }
    }

    if !showed_window && !file_lines.is_empty() && file_lines.len() <= 40 {
        let snippet = format_numbered_window(content, 1, file_lines.len(), 0, 40);
        if !snippet.is_empty() {
            msg.push_str(&format!("\nCurrent {path} ({} lines):\n{snippet}", file_lines.len()));
        }
    }

    if can_overwrite && file_lines.len() <= 40 {
        msg.push_str(&format!(
            "\nTip: {path} is only {} lines (created this session) — you can also overwrite it directly with write_file.",
            file_lines.len()
        ));
    }
    msg
}

async fn exec_read_and_patch_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("read_and_patch", args);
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
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let bytes = fs::metadata(&safe.full_path).map(|m| m.len()).unwrap_or(0);
            return json!({
                "error": format!(
                    "Cannot patch binary/non-UTF-8 file '{path}' ({bytes} bytes) as text. Use bash/python to modify binary files."
                )
            });
        }
        Err(e) => return json!({"error": e.to_string()}),
    };
    let raw_old = ["old_str", "old_string"]
        .iter()
        .find_map(|k| args.get(*k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()))
        .unwrap_or("");
    let raw_new = ["new_str", "new_string"]
        .iter()
        .find_map(|k| args.get(*k).and_then(|v| v.as_str()))
        .unwrap_or("");
    if raw_old.is_empty() {
        return json!({"error": "read_and_patch rejected: old_str must be non-empty"});
    }

    let mut eff_old = raw_old.to_string();
    let mut eff_new = raw_new.to_string();
    let mut count = content.matches(&eff_old).count();
    let stripped_old =
        strip_read_file_gutter(raw_old).or_else(|| strip_partial_read_file_gutter(raw_old));
    let strip_new_gutter = |s: &str| {
        strip_read_file_gutter(s)
            .or_else(|| {
                if has_numbered_gutter_line(s) {
                    strip_partial_read_file_gutter(s)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| s.to_string())
    };
    let normalize_crlf = |s: &str| s.replace("\r\n", "\n").replace('\n', "\r\n");

    // Small models often copy `read_file`'s line-number gutter (`   1│ ...`)
    // directly into `old_str` (either on every line or on lines 2+ after
    // trimming line 1). Strip the gutter and retry if it yields a unique match.
    if count == 0 {
        if let Some(ref so) = stripped_old {
            let sc = content.matches(so).count();
            if sc == 1 {
                eff_old = so.clone();
                eff_new = strip_new_gutter(raw_new);
                count = sc;
            }
        }
    }

    // Handle CRLF files when the model sends LF line endings in `old_str`
    // (including when `old_str` also carried a `read_file` gutter).
    if count == 0 && content.contains("\r\n") {
        if !eff_old.contains("\r\n") {
            let crlf_old = eff_old.replace('\n', "\r\n");
            let cc = content.matches(&crlf_old).count();
            if cc == 1 {
                eff_old = crlf_old;
                eff_new = normalize_crlf(&eff_new);
                count = cc;
            }
        }
        if count == 0 {
            if let Some(ref so) = stripped_old {
                let crlf_so = normalize_crlf(so);
                let cc = content.matches(&crlf_so).count();
                if cc == 1 {
                    eff_old = crlf_so;
                    eff_new = normalize_crlf(&strip_new_gutter(raw_new));
                    count = cc;
                }
            }
        }
    }

    // Legacy files often contain trailing spaces on blank/indented lines that
    // models omit in `old_str`. Fall back to trailing-whitespace-insensitive
    // line matching ONLY when it yields a single unique span in the file.
    if count == 0 {
        let matched = find_unique_trailing_ws_match(&content, &eff_old)
            .map(|m| (m, false))
            .or_else(|| {
                stripped_old
                    .as_deref()
                    .and_then(|so| find_unique_trailing_ws_match(&content, so))
                    .map(|m| (m, true))
            });
        if let Some((matched_slice, used_gutter)) = matched {
            eff_old = matched_slice.to_string();
            if used_gutter {
                eff_new = strip_new_gutter(raw_new);
            }
            if content.contains("\r\n") {
                eff_new = normalize_crlf(&eff_new);
            }
            count = 1;
        }
    }

    // Indentation-resilient fallback (OpenHands FileEditor pattern): if every
    // non-empty line differs only by a uniform leading indentation shift and
    // matches a single unique block in the file, adapt `new_str` by the exact
    // same indentation delta rather than failing and forcing a re-read loop.
    let mut used_indent_shift = false;
    let mut exact_match_span: Option<(usize, usize)> = None;
    if count == 0 {
        let shifted = find_unique_indent_shifted_match(&content, &eff_old)
            .map(|(s, e, sh)| (s, e, sh, false))
            .or_else(|| {
                stripped_old
                    .as_deref()
                    .and_then(|so| find_unique_indent_shifted_match(&content, so))
                    .map(|(s, e, sh)| (s, e, sh, true))
            });
        if let Some((byte_start, byte_end, shift, used_gutter)) = shifted {
            let cand_old = if used_gutter {
                stripped_old.as_deref().unwrap_or(&eff_old)
            } else {
                eff_old.as_str()
            };
            let cand_new = if used_gutter {
                strip_new_gutter(raw_new)
            } else {
                eff_new.clone()
            };
            if can_apply_indent_shift(cand_old, &cand_new, &shift) {
                eff_old = content[byte_start..byte_end].to_string();
                eff_new = shift.apply_to_block(&cand_new);
                if content.contains("\r\n") {
                    eff_new = normalize_crlf(&eff_new);
                }
                exact_match_span = Some((byte_start, byte_end));
                used_indent_shift = true;
                count = 1;
            }
        }
    }

    if count == 0 {
        // Forget the read-dedup entry so an immediate follow-up `read_file`
        // returns fresh numbered lines instead of "unchanged since last read".
        if let Some(c) = ctx {
            c.file_state.forget(&safe.full_path);
        }
        get_file_state_tracker().forget(&safe.full_path);
        let diag_old = strip_read_file_gutter(raw_old)
            .or_else(|| strip_partial_read_file_gutter(raw_old))
            .unwrap_or_else(|| raw_old.to_string());
        let can_overwrite = ctx
            .and_then(|c| c.file_state.get_original(&safe.full_path))
            .as_deref()
            == Some("");
        let mut diag = diagnose_patch_mismatch(path, &content, &diag_old, can_overwrite);
        let red_hint = format_redaction_placeholder_hint(raw_old);
        if !red_hint.is_empty() {
            diag.push_str(red_hint);
        }
        return json!({"error": diag});
    }
    if count > 1 {
        let match_lines = find_match_lines(&content, &eff_old, 6);
        let loc_hint = if match_lines.is_empty() {
            String::new()
        } else {
            let shown: Vec<String> = match_lines.iter().map(|n| n.to_string()).collect();
            let more = if count > match_lines.len() { ", ..." } else { "" };
            format!(" (lines {}{more})", shown.join(", "))
        };
        let previews = format_multi_match_previews(&content, &match_lines, 3);
        let preview_block = if previews.is_empty() {
            String::new()
        } else {
            format!("\n{previews}")
        };
        return json!({
            "error": format!(
                "old_str matches {count} locations in {path}{loc_hint}. Include 1-2 surrounding lines to make old_str unique.{preview_block}"
            )
        });
    }
    if eff_old == eff_new {
        let line_num = content
            .find(&eff_old)
            .map(|idx| content[..idx].bytes().filter(|&b| b == b'\n').count() + 1)
            .unwrap_or(1);
        let end_line = line_num + eff_old.bytes().filter(|&b| b == b'\n').count();
        let snippet = format_numbered_window(&content, line_num, end_line, 1, 6);
        let ctx_note = if snippet.is_empty() {
            String::new()
        } else {
            format!("\nCurrent content at line {line_num}:\n{snippet}")
        };
        let can_overwrite = ctx
            .and_then(|c| c.file_state.get_original(&safe.full_path))
            .as_deref()
            == Some("");
        let total_lines = content.split('\n').count();
        let overwrite_tip = if can_overwrite && total_lines <= 40 {
            format!(" You can also overwrite this {total_lines}-line session-created file directly with write_file.")
        } else {
            String::new()
        };
        return json!({
            "error": format!(
                "read_and_patch rejected: new_str is identical to old_str (no change to apply). Modify the target line(s) in new_str and keep old_str minimal (2-5 lines around the change).{overwrite_tip}{ctx_note}"
            )
        });
    }
    if let Some(c) = ctx {
        c.snapshot_manager.note(&safe.full_path, Some(content.clone()));
    }
    get_snapshot_manager(cwd.to_path_buf()).note(&safe.full_path, Some(content.clone()));
    let (line_num, new_content) = if let Some((s, e)) = exact_match_span {
        let ln = content[..s].bytes().filter(|&b| b == b'\n').count() + 1;
        let mut updated = String::with_capacity(content.len() - (e - s) + eff_new.len());
        updated.push_str(&content[..s]);
        updated.push_str(&eff_new);
        updated.push_str(&content[e..]);
        (ln, updated)
    } else {
        let ln = content
            .find(&eff_old)
            .map(|idx| content[..idx].bytes().filter(|&b| b == b'\n').count() + 1)
            .unwrap_or(1);
        (ln, content.replacen(&eff_old, &eff_new, 1))
    };
    if let Err(e) = fs::write(&safe.full_path, &new_content) {
        return json!({"error": e.to_string()});
    }
    if let Some(c) = ctx {
        c.file_state.record_write_with_original(&safe.full_path, Some(&content), &new_content);
        c.read_tracker.record_write(&safe.full_path, cwd);
    }
    get_file_state_tracker().record_write_with_original(&safe.full_path, Some(&content), &new_content);
    get_read_tracker().record_write(&safe.full_path, cwd);
    if let Some(fs_tui) = ctx.and_then(|c| c.fullscreen.as_ref()) {
        fs_tui.add_diff(path, &eff_old, &eff_new, line_num as u32);
    }
    let end_line = line_num + eff_new.bytes().filter(|&b| b == b'\n').count();
    let snippet = format_numbered_window(&new_content, line_num, end_line, 3, 24);
    let shift_note = if used_indent_shift {
        " (matched ignoring indentation shift)"
    } else {
        ""
    };
    let result_msg = if snippet.is_empty() {
        format!("Read and patched {path} at line {line_num}{shift_note}")
    } else {
        format!("Read and patched {path} at line {line_num}{shift_note}:\n{snippet}")
    };
    json!({"result": result_msg, "action": "Edited", "path": path, "line": line_num})
}

#[cfg(test)]
async fn exec_create_and_run(args: &Value, cwd: &Path) -> Value {
    exec_create_and_run_with_ctx(args, cwd, None).await
}

async fn exec_create_and_run_with_ctx(args: &Value, cwd: &Path, ctx: Option<&ExecCtx<'_>>) -> Value {
    let Some(path) = extract_path_arg(args) else {
        return missing_path_error("create_and_run", args);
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
    if let Some(cmd) = extract_command_arg(args) {
        if has_interactive_stdin_call(content) && !command_supplies_stdin(cmd, 0) {
            output.push_str("\n⚠ File contains interactive input calls. Skipping execution.");
            return json!({"result": output, "action": "Created", "path": path, "lines": lines});
        }
        let safe_cmd = sanitize_tool_output(cmd);
        match run_shell_async(cmd.to_string(), cwd.to_path_buf()).await {
            Ok(out) => {
                let clean = sanitize_tool_output(&out);
                output.push_str(&format!("\n$ {safe_cmd}\n{}", truncate(&clean, 2000)));
            }
            Err(e) => {
                cmd_error = true;
                let clean = sanitize_tool_output(&e);
                output.push_str(&format!("\n$ {safe_cmd}\nFAILED:\n{}", truncate(&clean, 2000)));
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
    let found = match run_shell_async(cmd, cwd.to_path_buf()).await {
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
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let bytes = fs::metadata(&safe.full_path).map(|m| m.len()).unwrap_or(0);
            return json!({
                "error": format!(
                    "Cannot read binary/non-UTF-8 file '{target}' ({bytes} bytes) as text. Use bash (e.g. file/hexdump/python) to inspect binary or image files."
                )
            });
        }
        Err(e) => return json!({"error": e.to_string()}),
    };
    let max_lines = args.get("read_lines").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
    let all_lines: Vec<&str> = content.split('\n').collect();
    let show_end = max_lines.min(all_lines.len());
    let (safe_lines, redacted_lines) = sanitize_lines_checked(&all_lines, 0..show_end);
    let numbered: String = safe_lines
        .iter()
        .enumerate()
        .map(|(i, clean)| format!("{:>4}| {clean}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    let mut output = format!(
        "Found {} files. Reading {target} ({} lines):\n{numbered}{}",
        files.len(),
        all_lines.len(),
        format_file_redaction_note(&redacted_lines),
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
    let out = run_shell_async(cmd, cwd.to_path_buf()).await.unwrap_or_default();
    let (clean, red_count) = sanitize_tool_output_checked(&out);
    let result = if clean.trim().is_empty() {
        "No matches.".to_string()
    } else {
        format!("{}{}", truncate(&clean, 4000), format_output_redaction_note(red_count))
    };
    json!({"result": result})
}

async fn exec_run(args: &Value, cwd: &Path) -> Value {
    let Some(command) = extract_command_arg(args) else {
        return json!({"error": "run: command missing"});
    };
    static RUN_SCRIPT_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r#"(?:^|\s)(python3?|node|ruby)\s+["']?([^\s"';|&<>]+)"#)
            .expect("valid regex literal")
    });
    if let Some(caps) = RUN_SCRIPT_RE.captures(command) {
        let match_start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let match_end = caps.get(0).map(|m| m.end()).unwrap_or(command.len());
        let masked_run = mask_command_for_scan(command);
        let target = cwd.join(&caps[2]);
        if target.exists()
            && !command_is_backgrounded_or_timed(&masked_run)
            && !command_supplies_stdin(command, match_start)
        {
            if let Ok(content) = fs::read_to_string(&target) {
                if !(script_accepts_cli_args(&content)
                    && command_passes_script_args(command, match_end))
                    && has_interactive_stdin_call(&content)
                {
                    return json!({"result": format!("Refused: \"{command}\" — interactive input detected."), "error": "Interactive script", "command": command});
                }
            }
        }
    }
    let timeout = args.get("timeout").and_then(|v| v.as_u64()).unwrap_or(30).max(1);
    let cmd_owned = command.to_string();
    let cwd_owned = cwd.to_path_buf();
    let res = tokio::task::spawn_blocking(move || {
        run_shell_with_timeout(&cmd_owned, &cwd_owned, std::time::Duration::from_secs(timeout))
    })
    .await
    .unwrap_or_else(|e| Err((e.to_string(), -1)));
    match res {
        Ok(out) => {
            let (clean, red_count) = sanitize_tool_output_checked(&out);
            let red_note = format_output_redaction_note(red_count);
            json!({"result": format!("{}{red_note}", truncate(&clean, 3000)), "command": command})
        }
        Err((out, code)) => {
            let (clean, red_count) = sanitize_tool_output_checked(&out);
            let red_note = format_output_redaction_note(red_count);
            json!({"result": format!("EXIT {code}: {}{red_note}", truncate(&clean, 2500)), "error": format!("Exit {code}"), "command": command})
        }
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

/// RAII guard that removes the temporary bash watch marker on drop, even if
/// the enclosing async future is cancelled or returns early.
struct BashMarkerGuard(PathBuf);

impl Drop for BashMarkerGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Touch a temp marker file, run `f`, then use `find -newer marker` to discover
/// every file the bash command actually modified — regardless of how it did so.
fn create_bash_marker() -> Option<BashMarkerGuard> {
    let mut builder = tempfile::Builder::new();
    let f = builder.prefix(".itsy-watch-").tempfile().ok()?;
    let (_, path) = f.keep().ok()?;
    Some(BashMarkerGuard(path))
}

/// After a bash command completes, find all files newer than `marker` under `cwd`
/// (pruning `.git`, `node_modules`, and `target`) on a blocking thread and mark
/// them dirty in the read tracker so subsequent patch/write_file calls know a
/// re-read is required.
async fn record_bash_mutations_async(
    marker: PathBuf,
    cwd: PathBuf,
    ctx_tracker: Option<&crate::tools_impl::read_tracker::ReadTracker>,
) {
    let cwd_for_find = cwd.clone();
    let paths: Vec<PathBuf> = tokio::task::spawn_blocking(move || {
        let out = Command::new("find")
            .args([
                cwd_for_find.as_os_str(),
                std::ffi::OsStr::new("("),
                std::ffi::OsStr::new("-name"),
                std::ffi::OsStr::new(".git"),
                std::ffi::OsStr::new("-o"),
                std::ffi::OsStr::new("-name"),
                std::ffi::OsStr::new("node_modules"),
                std::ffi::OsStr::new("-o"),
                std::ffi::OsStr::new("-name"),
                std::ffi::OsStr::new("target"),
                std::ffi::OsStr::new(")"),
                std::ffi::OsStr::new("-prune"),
                std::ffi::OsStr::new("-o"),
                std::ffi::OsStr::new("-type"),
                std::ffi::OsStr::new("f"),
                std::ffi::OsStr::new("-newer"),
                marker.as_os_str(),
                std::ffi::OsStr::new("-print"),
            ])
            .output();
        match out {
            Ok(out) => String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(PathBuf::from)
                .collect(),
            Err(_) => Vec::new(),
        }
    })
    .await
    .unwrap_or_default();

    let tracker = get_read_tracker();
    for p in paths {
        if let Some(ct) = ctx_tracker {
            ct.record_write(&p, &cwd);
        }
        tracker.record_write(&p, &cwd);
    }
}

// ─── Shell helpers ──────────────────────────────────────────────────────────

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

async fn run_shell_async(cmd: String, cwd: PathBuf) -> Result<String, String> {
    tokio::task::spawn_blocking(move || run_shell(&cmd, &cwd))
        .await
        .unwrap_or_else(|e| Err(e.to_string()))
}

fn run_shell(cmd: &str, cwd: &Path) -> Result<String, String> {
    let secs = crate::settings::get().bash_timeout.max(1) as u64;
    run_shell_with_timeout(cmd, cwd, std::time::Duration::from_secs(secs)).map_err(|(out, _)| out)
}

const MAX_SHELL_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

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

fn run_shell_with_timeout(
    cmd: &str,
    cwd: &Path,
    timeout: std::time::Duration,
) -> Result<String, (String, i32)> {
    use std::process::Stdio;

    let (program, args): (&str, Vec<&str>) = if cfg!(windows) {
        ("cmd.exe", vec!["/C", cmd])
    } else {
        ("bash", vec!["-c", cmd])
    };
    let mut command = Command::new(program);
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
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return Err((e.to_string(), -1)),
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        stdout_pipe
            .map(|p| read_pipe_capped(p, MAX_SHELL_OUTPUT_BYTES))
            .unwrap_or_default()
    });
    let err_handle = std::thread::spawn(move || {
        stderr_pipe
            .map(|p| read_pipe_capped(p, MAX_SHELL_OUTPUT_BYTES))
            .unwrap_or_default()
    });

    let start = std::time::Instant::now();
    loop {
        if start.elapsed() >= timeout {
            kill_std_child_tree(&mut child);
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
                kill_std_child_tree(&mut child);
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
            dedup: Default::default(),
            plugins: Default::default(), diag: Default::default(),
            updates: Default::default(),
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

    #[tokio::test]
    async fn write_file_allows_overwriting_session_created_file() {
        let dir = min_ctx_dir();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let f = dir.path().join("fresh.py");
        let r1 = exec_write_file(&json!({"path": f.to_str().unwrap(), "content": "v1\n"}), dir.path(), &ctx).await;
        assert!(r1.get("error").is_none(), "initial create must succeed: {r1:?}");
        let r2 = exec_write_file(&json!({"path": f.to_str().unwrap(), "content": "v2\n"}), dir.path(), &ctx).await;
        assert!(r2.get("error").is_none(), "rewriting a session-created file must succeed: {r2:?}");
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "v2\n");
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

    #[test]
    fn interactive_stdin_detector_avoids_word_boundary_false_positives() {
        // Real interactive calls are caught.
        assert!(has_interactive_stdin_call("x = input('prompt: ')\n"));
        assert!(has_interactive_stdin_call("input()\n"));
        assert!(has_interactive_stdin_call("data = sys.stdin.read()\n"));
        assert!(has_interactive_stdin_call("rl.readline.question('?', cb)\n"));
        assert!(has_interactive_stdin_call("process.stdin.on('data', fn)\n"));
        // Helper functions and file reads must NOT be flagged.
        assert!(!has_interactive_stdin_call("def read_input():\n    return open('x').read()\n"));
        assert!(!has_interactive_stdin_call("val = parse_input(raw)\n"));
        assert!(!has_interactive_stdin_call("obj.input('value')\n"));
        assert!(!has_interactive_stdin_call("# input() in a comment\nprint('ok')\n"));

        // Stdin-supplied commands are allowed; downstream pipes are still caught.
        let cmd1 = "echo hello | python3 ask.py";
        assert!(command_supplies_stdin(cmd1, cmd1.find("python3").unwrap()));
        let cmd2 = "cd /app && python3 ask.py < input.txt";
        assert!(command_supplies_stdin(cmd2, cmd2.find("python3").unwrap()));
        let cmd3 = "python3 ask.py | head -5";
        assert!(!command_supplies_stdin(cmd3, cmd3.find("python3").unwrap()));
    }

    #[test]
    fn blocking_server_loop_and_background_detection_work_accurately() {
        assert!(has_blocking_server_loop("httpd.serve_forever()\n"));
        assert!(has_blocking_server_loop("server.wait_for_termination()\n"));
        assert!(!has_blocking_server_loop("# httpd.serve_forever()\nprint('done')\n"));

        assert!(!command_is_backgrounded_or_timed("cd /app && python3 build_and_serve.py 2>&1"));
        assert!(command_is_backgrounded_or_timed("cd /app && nohup python3 build_and_serve.py > /tmp/s.log 2>&1 &"));
        assert!(command_is_backgrounded_or_timed("cd /app && python3 build_and_serve.py &"));
        assert!(command_is_backgrounded_or_timed("timeout 5 python3 build_and_serve.py"));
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

    #[tokio::test]
    async fn read_and_patch_auto_strips_read_file_gutter_prefixes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("about.md");
        std::fs::write(&file, "line one\nline two\nline three\n").unwrap();
        let r = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": "   1│ line one\n    │ line two",
                "new_str": "line ONE\nline TWO"
            }),
            dir.path(),
        )
        .await;
        assert!(r.get("error").is_none(), "expected gutter strip patch to succeed: {r}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "line ONE\nline TWO\nline three\n");
    }

    #[tokio::test]
    async fn read_and_patch_mismatch_reports_exact_diverging_column_on_long_lines() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("conflict.md");
        let long_prefix = "x".repeat(180);
        let file_line = format!("{long_prefix}healthrhythms.com)");
        let old_line = format!("{long_prefix}healthrhythm");
        std::fs::write(&file, format!("<<<<<<< HEAD\n{file_line}\n>>>>>>> branch\n")).unwrap();
        let r = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": format!("<<<<<<< HEAD\n{old_line}\n>>>>>>> branch"),
                "new_str": "resolved"
            }),
            dir.path(),
        )
        .await;
        let err = r["error"].as_str().expect("must error");
        assert!(err.contains("first mismatch at line 2, col 193"), "got: {err}");
        assert!(err.contains("healthrhythms.com)"), "must show diverging tail of file line: {err}");
        assert!(err.contains("healthrhythm\""), "must show diverging tail of old_str: {err}");
        assert!(!err.contains("write_file"), "must not suggest write_file for pre-existing files: {err}");
    }

    #[tokio::test]
    async fn read_file_handles_inverted_or_zero_line_ranges_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample.txt");
        std::fs::write(&file, "line 1\nline 2\nline 3\n").unwrap();

        let r1 = exec_read_file(
            &json!({"path": file.to_str().unwrap(), "start_line": 10, "end_line": 2}),
            dir.path(),
        )
        .await;
        assert!(r1.get("error").is_none(), "inverted range must not panic or error: {r1}");

        let r2 = exec_read_file(
            &json!({"path": file.to_str().unwrap(), "start_line": 2, "end_line": 0}),
            dir.path(),
        )
        .await;
        assert!(r2.get("error").is_none(), "end_line=0 must not panic or error: {r2}");
    }

    #[tokio::test]
    async fn read_and_patch_reports_exact_line_for_deletions_and_duplicate_new_str() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("lines.txt");
        std::fs::write(&file, "dup\nl2\nl3\ntarget\nl5\n").unwrap();

        // Replace line 4 with "dup" (which already appears on line 1): must report line 4, not 1.
        let r1 = exec_read_and_patch(
            &json!({"path": file.to_str().unwrap(), "old_str": "target", "new_str": "dup"}),
            dir.path(),
        )
        .await;
        assert_eq!(r1["line"], 4, "must report matched line 4, not earlier occurrence: {r1}");

        // Delete line 5 (new_str == ""): must report line 5, not line 1.
        let r2 = exec_read_and_patch(
            &json!({"path": file.to_str().unwrap(), "old_str": "l5", "new_str": ""}),
            dir.path(),
        )
        .await;
        assert_eq!(r2["line"], 5, "deletion must report matched line 5, not 1: {r2}");
    }

    #[cfg(unix)]
    #[test]
    fn run_shell_with_timeout_kills_grandchild_without_hanging() {
        let dir = tempfile::tempdir().unwrap();
        let start = std::time::Instant::now();
        // Spawn a background grandchild inheriting stdout/stderr; without process-group
        // killing, waiting on reader threads would block for the full 15s sleep.
        let res = run_shell_with_timeout(
            "echo started; sleep 15 & wait",
            dir.path(),
            std::time::Duration::from_millis(500),
        );
        let elapsed = start.elapsed();
        assert!(elapsed < std::time::Duration::from_secs(3), "timeout hung on grandchild: {elapsed:?}");
        let (out, code) = res.expect_err("command must time out");
        assert_eq!(code, 124);
        assert!(out.contains("started"), "partial stdout before timeout should be kept: {out:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn create_and_run_sanitizes_ansi_and_secrets_in_command_output() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("emit.sh");
        let res = exec_create_and_run(
            &json!({
                "path": script.to_str().unwrap(),
                "content": "#!/bin/sh\necho 'ok'\n",
                "command": "printf '\\033[31mred\\033[0m sk-1234567890abcdefghijklmnop\\n'"
            }),
            dir.path(),
        )
        .await;
        let out = res["result"].as_str().unwrap_or("");
        assert!(!out.contains('\x1b'), "ANSI escapes must be stripped: {out:?}");
        assert!(
            !out.contains("sk-1234567890abcdefghijklmnop"),
            "secrets in create_and_run output must be redacted: {out:?}"
        );
        assert!(out.contains("REDACTED"), "expected redaction marker in: {out:?}");
    }

    #[tokio::test]
    async fn execute_tool_uses_ctx_snapshot_manager_workdir_for_relative_paths() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("workspace_only.txt"), "hello from custom cwd\n").unwrap();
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
        let res = execute_tool("read_file", json!({"path": "workspace_only.txt"}), &ctx).await;
        assert!(
            res.get("error").is_none(),
            "execute_tool must resolve relative paths against ctx.snapshot_manager.workdir(); got {res:?}"
        );
        assert!(
            res["result"].as_str().unwrap_or("").contains("hello from custom cwd"),
            "expected file contents from custom workdir; got {res:?}"
        );
    }

    #[tokio::test]
    async fn read_and_patch_strips_partial_read_file_gutter() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("about.md");
        std::fs::write(&file, "<<<<<<< HEAD\nOld line two\n>>>>>>> branch\n").unwrap();
        let args = json!({
            "path": "about.md",
            "old_str": "<<<<<<< HEAD\n│ Old line two\n   3│ >>>>>>> branch",
            "new_str": "New bio line"
        });
        let res = exec_read_and_patch(&args, dir.path()).await;
        assert!(res.get("error").is_none(), "partial gutter should strip cleanly: {res:?}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "New bio line\n");
    }

    #[tokio::test]
    async fn read_and_patch_mismatch_unblocks_immediate_reread() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("note.txt");
        std::fs::write(&file, "alpha\nbeta\n").unwrap();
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
        let first = execute_tool("read_file", json!({"path": "note.txt"}), &ctx).await;
        assert!(first["result"].as_str().unwrap().contains("alpha"));

        let miss = execute_tool(
            "read_and_patch",
            json!({"path": "note.txt", "old_str": "does_not_exist", "new_str": "x"}),
            &ctx,
        )
        .await;
        assert!(miss.get("error").is_some());

        let reread = execute_tool("read_file", json!({"path": "note.txt"}), &ctx).await;
        let text = reread["result"].as_str().unwrap_or("");
        assert!(
            text.contains("alpha") && !text.contains("unchanged since last read"),
            "follow-up read_file after patch mismatch must show fresh lines; got {text:?}"
        );
    }

    #[tokio::test]
    async fn exec_bash_blocks_chained_foreground_servers_but_allows_help_and_background() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("srv");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("daemon.py"), "server.wait_for_termination()\n").unwrap();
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

        let r1 = exec_bash(&json!({"command": "cd srv && python3 server.py"}), dir.path(), &ctx).await;
        assert_eq!(r1.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));

        let r2 = exec_bash(&json!({"command": "cd srv && python3 -m http.server 8080"}), dir.path(), &ctx).await;
        assert_eq!(r2.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));

        let r3 = exec_bash(&json!({"command": "cd srv && python3 daemon.py"}), dir.path(), &ctx).await;
        assert_eq!(r3.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));

        // Multiline commands and chained `cd` prefixes must also be detected.
        let r5 = exec_bash(&json!({"command": "cd srv\npython3 server.py"}), dir.path(), &ctx).await;
        assert_eq!(r5.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));

        let r6 = exec_bash(&json!({"command": "cd . && cd srv && python3 daemon.py"}), dir.path(), &ctx).await;
        assert_eq!(r6.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));

        // Non-server mentions and --help flags must NOT be refused.
        let r4 = exec_bash(&json!({"command": "echo uvicorn && echo http-server"}), dir.path(), &ctx).await;
        assert_ne!(r4.get("error").and_then(|v| v.as_str()), Some("Blocking command detected"));
    }

    #[tokio::test]
    async fn read_and_patch_matches_unique_block_ignoring_trailing_whitespace() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("legacy.py");
        // Line 2 has 8 trailing spaces — common in legacy codebases.
        std::fs::write(&file, "def f():\n        \n    return 1\n").unwrap();
        let args = json!({
            "path": "legacy.py",
            "old_str": "def f():\n\n    return 1",
            "new_str": "def f():\n    return 2"
        });
        let res = exec_read_and_patch(&args, dir.path()).await;
        assert!(res.get("error").is_none(), "trailing whitespace mismatch should resolve uniquely: {res:?}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "def f():\n    return 2\n");
    }

    #[tokio::test]
    async fn read_and_patch_preserves_crlf_and_strips_new_gutter_on_fallbacks() {
        let dir = tempfile::tempdir().unwrap();
        // CRLF file with trailing spaces on line 1, patched with LF needle (no trailing \n).
        let crlf_file = dir.path().join("win.py");
        std::fs::write(&crlf_file, "foo  \r\nbar\r\nbaz\r\n").unwrap();
        let res = exec_read_and_patch(
            &json!({
                "path": "win.py",
                "old_str": "foo\nbar",
                "new_str": "FOO\nBAR"
            }),
            dir.path(),
        )
        .await;
        assert!(res.get("error").is_none(), "CRLF trailing-ws patch must succeed: {res:?}");
        assert_eq!(
            std::fs::read_to_string(&crlf_file).unwrap(),
            "FOO\r\nBAR\r\nbaz\r\n",
            "CRLF line endings must stay intact on every line"
        );

        // Trailing-whitespace + gutter in both old_str and new_str must strip new_str gutter too.
        let gutter_file = dir.path().join("gutter.py");
        std::fs::write(&gutter_file, "alpha   \nbeta\n").unwrap();
        let res2 = exec_read_and_patch(
            &json!({
                "path": "gutter.py",
                "old_str": "   1│ alpha\n   2│ beta",
                "new_str": "   1│ ALPHA\n   2│ BETA"
            }),
            dir.path(),
        )
        .await;
        assert!(res2.get("error").is_none(), "gutter + trailing-ws patch must succeed: {res2:?}");
        assert_eq!(
            std::fs::read_to_string(&gutter_file).unwrap(),
            "ALPHA\nBETA\n",
            "new_str must not leak read_file gutter prefixes"
        );

        // CRLF + gutter in both old_str and new_str must preserve CRLF and strip gutter.
        let crlf_gutter = dir.path().join("win_gutter.py");
        std::fs::write(&crlf_gutter, "one\r\ntwo\r\n").unwrap();
        let res3 = exec_read_and_patch(
            &json!({
                "path": "win_gutter.py",
                "old_str": "   1│ one\n   2│ two",
                "new_str": "   1│ ONE\n   2│ TWO"
            }),
            dir.path(),
        )
        .await;
        assert!(res3.get("error").is_none(), "CRLF + gutter patch must succeed: {res3:?}");
        assert_eq!(
            std::fs::read_to_string(&crlf_gutter).unwrap(),
            "ONE\r\nTWO\r\n"
        );
    }

    #[test]
    fn parse_explicit_timeout_secs_parses_seconds_minutes_and_flags() {
        assert_eq!(parse_explicit_timeout_secs("timeout 180 python3 test.py"), Some(180));
        assert_eq!(parse_explicit_timeout_secs("cd /tmp && timeout -k 10 300s make"), Some(300));
        assert_eq!(parse_explicit_timeout_secs("timeout 2m cargo build"), Some(120));
        assert_eq!(parse_explicit_timeout_secs("cd /app\ntimeout 180 python3 test.py"), Some(180));
        assert_eq!(parse_explicit_timeout_secs("timeout -v --signal=KILL -k10 1.5m cmd"), Some(90));
        assert_eq!(parse_explicit_timeout_secs("timeout --foreground 1h cmd"), Some(3600));
        assert_eq!(parse_explicit_timeout_secs("timeout 0 python3 test.py"), None);
        assert_eq!(parse_explicit_timeout_secs(r#"echo "hint; timeout 300 cmd""#), None);
        assert_eq!(parse_explicit_timeout_secs(r#"python3 -c 'print("; timeout 300")'"#), None);
        assert_eq!(parse_explicit_timeout_secs("python3 test.py"), None);
    }

    #[tokio::test]
    async fn exec_bash_allows_cli_arg_scripts_and_timed_scripts_with_stdin_fallback() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("cli.py"),
            "import sys\nif len(sys.argv) > 1:\n    print('arg:', sys.argv[1])\nelse:\n    print(sys.stdin.read())\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("ask.py"),
            "name = input('Name: ')\nprint(name)\n",
        )
        .unwrap();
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

        // Passing a CLI arg to a script using sys.argv must NOT be refused as interactive.
        let r_arg = exec_bash(&json!({"command": "python3 cli.py hello 2>&1"}), dir.path(), &ctx).await;
        assert_ne!(
            r_arg.get("error").and_then(|v| v.as_str()),
            Some("Interactive script detected"),
            "CLI-arg invocation must not be blocked: {r_arg:?}"
        );

        // Bare invocation of ask.py with no args, no stdin, and no timeout MUST still be refused.
        let r_bare = exec_bash(&json!({"command": "python3 ask.py 2>&1"}), dir.path(), &ctx).await;
        assert_eq!(
            r_bare.get("error").and_then(|v| v.as_str()),
            Some("Interactive script detected"),
            "bare interactive script must still be refused: {r_bare:?}"
        );

        // Explicit `timeout` bounds execution and must NOT be refused.
        let r_timed = exec_bash(&json!({"command": "timeout 2 python3 cli.py </dev/null"}), dir.path(), &ctx).await;
        assert_ne!(
            r_timed.get("error").and_then(|v| v.as_str()),
            Some("Interactive script detected"),
            "timeout-bounded invocation must not be blocked: {r_timed:?}"
        );
    }

    #[tokio::test]
    async fn read_file_reports_clear_error_for_binary_non_utf8_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("img.png"), [0x89, 0x50, 0x4e, 0x47, 0xff, 0xfe]).unwrap();
        let res = exec_read_file(&json!({"path": "img.png"}), dir.path()).await;
        let err = res.get("error").and_then(|v| v.as_str()).unwrap_or("");
        assert!(
            err.contains("binary/non-UTF-8") && err.contains("6 bytes"),
            "binary read_file error must guide away from text reading; got {err:?}"
        );
    }

    #[tokio::test]
    async fn exec_bash_ignores_server_and_timeout_mentions_inside_heredocs_and_quotes() {
        let dir = tempfile::tempdir().unwrap();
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

        // Writing a script containing `uvicorn` or `npm start` via heredoc must NOT be refused.
        let heredoc_srv = "cat > run_srv.sh <<'EOF'\n#!/bin/sh\nuvicorn app:app --port 8000\nnpm start\nEOF";
        let r1 = exec_bash(&json!({"command": heredoc_srv}), dir.path(), &ctx).await;
        assert_ne!(
            r1.get("error").and_then(|v| v.as_str()),
            Some("Blocking command detected"),
            "heredoc containing server command must not be blocked: {r1:?}"
        );

        // Quoted multiline string mentioning a server command must NOT be refused.
        let quoted_srv = "python3 -c 'print(\"start:\\nnpm start\")'";
        let r2 = exec_bash(&json!({"command": quoted_srv}), dir.path(), &ctx).await;
        assert_ne!(
            r2.get("error").and_then(|v| v.as_str()),
            Some("Blocking command detected"),
            "quoted server mention must not be blocked: {r2:?}"
        );

        // Quoted `&` must NOT bypass the foreground-server guard!
        let bypass_attempt = "echo \"a & b\" && python3 server.py";
        let r3 = exec_bash(&json!({"command": bypass_attempt}), dir.path(), &ctx).await;
        assert_eq!(
            r3.get("error").and_then(|v| v.as_str()),
            Some("Blocking command detected"),
            "quoted ampersand must not bypass foreground server guard: {r3:?}"
        );

        // Heredoc containing `timeout 300` must NOT stretch explicit timeout.
        assert_eq!(
            parse_explicit_timeout_secs("cat > bench.sh <<'EOF'\ntimeout 300 ./run\nEOF"),
            None
        );

        // `&>> /tmp/out` redirect must not count as a CLI argument.
        let cmd_redir = "python3 ask.py &>> /tmp/out.log";
        let end = cmd_redir.find("ask.py").unwrap() + "ask.py".len();
        assert!(!command_passes_script_args(cmd_redir, end));
    }

    #[tokio::test]
    async fn read_and_patch_preserves_legitimate_box_drawing_bar_in_new_str() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("box.txt");
        std::fs::write(&file, "header\nold cell\nfooter\n").unwrap();
        let res = exec_read_and_patch(
            &json!({
                "path": "box.txt",
                "old_str": "   1│ header\n   2│ old cell\n   3│ footer",
                "new_str": "header\n│ new cell │\nfooter"
            }),
            dir.path(),
        )
        .await;
        assert!(res.get("error").is_none(), "patch should succeed: {res:?}");
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "header\n│ new cell │\nfooter\n",
            "legitimate leading box-drawing bar in new_str must NOT be stripped"
        );
    }

    #[tokio::test]
    async fn read_and_patch_rejects_noop_identical_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app.py");
        std::fs::write(&file, "x = 1\ny = 2\n").unwrap();
        let res = exec_read_and_patch(
            &json!({
                "path": "app.py",
                "old_str": "x = 1",
                "new_str": "x = 1"
            }),
            dir.path(),
        )
        .await;
        assert!(
            res.get("error").is_some(),
            "no-op patch must return an error rather than claiming Edited: {res:?}"
        );
        assert!(
            res.get("action").is_none(),
            "no-op patch must not report action=Edited: {res:?}"
        );
    }

    #[test]
    fn compute_bash_timeout_gives_grace_margin_when_equal_or_near_base() {
        assert_eq!(compute_bash_timeout_secs("timeout 60 slow_cmd", 60), 65);
        assert_eq!(compute_bash_timeout_secs("timeout 58 slow_cmd", 60), 63);
        assert_eq!(compute_bash_timeout_secs("timeout 30 fast_cmd", 60), 60);
        assert_eq!(compute_bash_timeout_secs("timeout 120 build", 60), 125);
        assert_eq!(compute_bash_timeout_secs("timeout 999 build", 60), 305);
        assert_eq!(compute_bash_timeout_secs("ls -la", 60), 60);
    }

    #[tokio::test]
    async fn exec_run_allows_cli_arg_script_with_interactive_fallback() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("cli.py"),
            "import sys\nif len(sys.argv) > 1:\n    print('arg:', sys.argv[1])\nelse:\n    print(input('prompt: '))\n",
        )
        .unwrap();
        let res = exec_run(&json!({"command": "python3 cli.py hello"}), dir.path()).await;
        assert_ne!(
            res.get("error").and_then(|v| v.as_str()),
            Some("Interactive script"),
            "exec_run must allow CLI-arg scripts just like exec_bash: {res:?}"
        );
    }

    #[tokio::test]
    async fn read_file_and_bash_disclose_live_secret_redaction_only_when_triggered() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("clean.txt"),
            "hello world\nno secrets here\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("cfg.yaml"),
            "name: app\nexport AWS_ACCESS_KEY_ID=AKIA1234567890123456\nmode: prod\n",
        )
        .unwrap();

        let clean_res = exec_read_file(&json!({"path": "clean.txt"}), dir.path()).await;
        let clean_out = clean_res["result"].as_str().unwrap();
        assert!(
            !clean_out.contains("itsy security filter"),
            "clean read_file must not append redaction disclosure: {clean_out:?}"
        );

        let secret_res = exec_read_file(&json!({"path": "cfg.yaml"}), dir.path()).await;
        let secret_out = secret_res["result"].as_str().unwrap();
        assert!(!secret_out.contains("AKIA1234567890123456"));
        assert!(secret_out.contains("[REDACTED:"));
        assert!(
            secret_out.contains("itsy security filter") && secret_out.contains("line(s) 2"),
            "redacted read_file must disclose exact line numbers still present on disk: {secret_out:?}"
        );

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
        let bash_clean = exec_bash(&json!({"command": "echo safe_line"}), dir.path(), &ctx).await;
        assert!(
            !bash_clean["result"].as_str().unwrap().contains("itsy security filter"),
            "clean bash output must not append redaction disclosure"
        );
        let bash_sec = exec_bash(
            &json!({"command": "cat cfg.yaml"}),
            dir.path(),
            &ctx,
        )
        .await;
        let bash_out = bash_sec["result"].as_str().unwrap();
        assert!(!bash_out.contains("AKIA1234567890123456"));
        assert!(
            bash_out.contains("itsy security filter"),
            "redacted bash output must disclose redaction: {bash_out:?}"
        );
    }

    #[tokio::test]
    async fn normalize_tool_args_accepts_common_aliases_without_touching_unknown_tools() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), "alpha\nbeta\n").unwrap();

        let r_read = exec_read_file(&json!({"file_path": "note.txt"}), dir.path()).await;
        assert!(
            r_read.get("error").is_none() && r_read["result"].as_str().unwrap().contains("alpha"),
            "read_file must accept file_path alias: {r_read:?}"
        );

        let r_patch = exec_read_and_patch(
            &json!({"file_path": "note.txt", "old_string": "beta", "new_string": "gamma"}),
            dir.path(),
        )
        .await;
        assert!(r_patch.get("error").is_none(), "read_and_patch must accept aliases: {r_patch:?}");
        assert_eq!(std::fs::read_to_string(dir.path().join("note.txt")).unwrap(), "alpha\ngamma\n");

        let mut custom = json!({"file_path": "keep_me"});
        normalize_tool_args("mcp_custom_tool", &mut custom);
        assert!(custom.get("path").is_none(), "unknown/MCP tools must not be rewritten");

        let mut canonical = json!({"path": "real.txt", "file_path": "ignored.txt"});
        normalize_tool_args("read_file", &mut canonical);
        assert_eq!(canonical["path"], "real.txt", "canonical key must take precedence");

        // Empty or non-string canonical key must fall back to valid alias, and
        // promoted aliases must be removed so canonical/aliased args hash identically.
        let mut empty_canon = json!({"path": "", "file_path": "note.txt"});
        normalize_tool_args("read_file", &mut empty_canon);
        assert_eq!(empty_canon, json!({"path": "note.txt"}));

        let mut null_canon = json!({"path": null, "file_path": "note.txt"});
        let r_null = exec_read_file(&null_canon, dir.path()).await;
        assert!(r_null.get("error").is_none(), "null canonical path must fall back to file_path: {r_null:?}");
        normalize_tool_args("read_file", &mut null_canon);
        assert_eq!(null_canon, json!({"path": "note.txt"}));

        // Empty `new_string` (code deletion) must still promote to `new_str`.
        let mut del_patch = json!({"file_path": "note.txt", "old_string": "gamma\n", "new_string": ""});
        normalize_tool_args("read_and_patch", &mut del_patch);
        assert_eq!(del_patch, json!({"path": "note.txt", "old_str": "gamma\n", "new_str": ""}));
        let r_del = exec_read_and_patch(&del_patch, dir.path()).await;
        assert!(r_del.get("error").is_none(), "deletion via new_string='' must succeed: {r_del:?}");
        assert_eq!(std::fs::read_to_string(dir.path().join("note.txt")).unwrap(), "alpha\n");

        // `create_and_run` must also promote `cmd` -> `command`.
        let mut cr = json!({"file_path": "hi.py", "content": "print(1)\n", "cmd": "python3 hi.py"});
        normalize_tool_args("create_and_run", &mut cr);
        assert_eq!(cr["path"], "hi.py");
        assert_eq!(cr["command"], "python3 hi.py");
        assert!(cr.get("cmd").is_none());
    }

    #[tokio::test]
    async fn read_file_and_patch_mismatch_never_leak_multiline_pem_or_aws_secrets() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("key.pem"),
            "comment\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretkeybody123456\n-----END RSA PRIVATE KEY-----\nafter\n",
        )
        .unwrap();
        let pem_res = exec_read_file(&json!({"path": "key.pem"}), dir.path()).await;
        let pem_out = pem_res["result"].as_str().unwrap();
        assert!(
            !pem_out.contains("MIIEpAIBAAKCAQEAsecretkeybody123456"),
            "multi-line PEM body must be redacted in read_file: {pem_out:?}"
        );
        assert!(
            pem_out.contains("line(s) 2, 3, 4") && pem_out.contains("   5│ after"),
            "line numbering and disclosure must remain exact: {pem_out:?}"
        );

        std::fs::write(
            dir.path().join("env.yaml"),
            "name: app\nexport AWS_ACCESS_KEY_ID=AKIA1234567890123456\n",
        )
        .unwrap();
        let miss = exec_read_and_patch(
            &json!({
                "path": "env.yaml",
                "old_str": "name: app\nexport AWS_ACCESS_KEY_ID=WRONG",
                "new_str": "name: app\nexport AWS_ACCESS_KEY_ID=<placeholder>"
            }),
            dir.path(),
        )
        .await;
        let err = miss["error"].as_str().unwrap();
        assert!(
            !err.contains("AKIA1234567890123456"),
            "diagnose_patch_mismatch must redact secrets in mismatch snippet: {err:?}"
        );
        assert!(err.contains("[REDACTED:aws_key]"), "got {err:?}");
    }

    #[test]
    fn format_bash_timeout_output_clarifies_process_killed_and_explicit_timeout_option() {
        let empty = format_bash_timeout_output("");
        assert!(empty.contains("were killed"), "got {empty:?}");
        assert!(empty.contains("timeout 180"), "got {empty:?}");
        let partial = format_bash_timeout_output("Compiling foo...");
        assert!(partial.starts_with("Compiling foo..."), "got {partial:?}");
        assert!(partial.contains("were killed"), "got {partial:?}");
    }

    #[tokio::test]
    async fn read_and_patch_returns_numbered_post_edit_snippet_with_secret_redaction() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("app.py");
        std::fs::write(
            &f,
            "line1\nAWS_KEY = \"AKIA1234567890123456\"\ndef run():\n    return 1\nline5\n",
        )
        .unwrap();
        let res = exec_read_and_patch(
            &json!({"path": "app.py", "old_str": "    return 1", "new_str": "    return 42"}),
            dir.path(),
        )
        .await;
        assert!(res.get("error").is_none(), "got {res:?}");
        let out = res["result"].as_str().unwrap();
        assert!(out.contains("Read and patched app.py at line 4"), "got {out:?}");
        assert!(out.contains("   4│     return 42"), "must show edited line in post-edit window: {out:?}");
        assert!(out.contains("   3│ def run():"), "must show surrounding context: {out:?}");
        assert!(!out.contains("AKIA1234567890123456"), "must redact secrets in post-edit window: {out:?}");
        assert!(out.contains("[REDACTED:aws_key]"), "got {out:?}");
    }

    #[tokio::test]
    async fn read_and_patch_handles_unique_indentation_shift_and_refuses_ambiguous_or_mixed_tabs() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("nested.py");
        std::fs::write(
            &f,
            "class A:\n    def f(self, x):\n        if x > 0:\n            return x + 1\n        return 0\n",
        )
        .unwrap();
        // Model under-indents by 4 spaces (4/8 instead of 8/12) — unique block must shift cleanly.
        let res = exec_read_and_patch(
            &json!({
                "path": "nested.py",
                "old_str": "    if x > 0:\n        return x + 1",
                "new_str": "    if x > 0:\n        return x * 2"
            }),
            dir.path(),
        )
        .await;
        assert!(res.get("error").is_none(), "expected unique indent-shift match: {res:?}");
        assert!(
            res["result"].as_str().unwrap().contains("matched ignoring indentation shift"),
            "got {res:?}"
        );
        let after = std::fs::read_to_string(&f).unwrap();
        assert!(
            after.contains("        if x > 0:\n            return x * 2\n"),
            "new_str must preserve file's 8/12 indentation: {after:?}"
        );

        // Ambiguous shifted block must be rejected.
        let amb = dir.path().join("amb.py");
        std::fs::write(&amb, "    if ok:\n        run()\n        if ok:\n            run()\n").unwrap();
        let res_amb = exec_read_and_patch(
            &json!({
                "path": "amb.py",
                "old_str": "if ok:\n    run()",
                "new_str": "if ok:\n    stop()"
            }),
            dir.path(),
        )
        .await;
        assert!(res_amb.get("error").is_some(), "ambiguous indent shift must be rejected: {res_amb:?}");

        // Mixed tabs vs spaces must NOT fuzzy-match.
        let mk = dir.path().join("Makefile");
        std::fs::write(&mk, "all:\n\techo hello\n\techo world\n").unwrap();
        let res_tab = exec_read_and_patch(
            &json!({
                "path": "Makefile",
                "old_str": "    echo hello\n    echo world",
                "new_str": "    echo hi\n    echo world"
            }),
            dir.path(),
        )
        .await;
        assert!(res_tab.get("error").is_some(), "mixed tab/space shift must be rejected: {res_tab:?}");
    }

    #[tokio::test]
    async fn read_and_patch_reports_match_lines_and_mismatch_context_window() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("dup.py");
        std::fs::write(&f, "def a():\n    x = 1\n\ndef b():\n    x = 1\n").unwrap();
        let multi = exec_read_and_patch(
            &json!({"path": "dup.py", "old_str": "    x = 1", "new_str": "    x = 2"}),
            dir.path(),
        )
        .await;
        let err = multi["error"].as_str().unwrap();
        assert!(err.contains("lines 2, 5"), "multi-match error must report line numbers: {err:?}");

        // Mismatch must include current numbered lines so model doesn't need an extra read_file.
        let miss = exec_read_and_patch(
            &json!({"path": "dup.py", "old_str": "def b():\n    x = 999", "new_str": "def b():\n    x = 2"}),
            dir.path(),
        )
        .await;
        let merr = miss["error"].as_str().unwrap();
        assert!(merr.contains("   4│ def b():"), "mismatch must show surrounding numbered lines: {merr:?}");
        assert!(merr.contains("   5│     x = 1"), "got {merr:?}");

        // Identical no-op must show current line content.
        let noop = exec_read_and_patch(
            &json!({"path": "dup.py", "old_str": "def a():\n    x = 1", "new_str": "def a():\n    x = 1"}),
            dir.path(),
        )
        .await;
        let nerr = noop["error"].as_str().unwrap();
        assert!(nerr.contains("Current content at line 1"), "got {nerr:?}");
    }

    #[test]
    fn cap_tool_result_preserves_failure_tail_and_trim_output_compresses_noise() {
        let mut big = String::new();
        for i in 0..300 {
            big.push_str(&format!("[CHECK {i:03}] PASS ok payload line padding text here\n"));
        }
        big.push_str("=== FAILURES ===\nFAIL inline_comments: assertion error at tail\n");
        let capped = cap_tool_result(&big, 0.70); // cap = 4000
        assert!(capped.len() <= 4300, "got len {}", capped.len());
        assert!(
            capped.contains("FAIL inline_comments: assertion error at tail"),
            "cap_tool_result must preserve failure tail: {capped}"
        );
        assert!(capped.contains("[CHECK 000]"), "must also keep head: {capped}");

        // Progress bar `\r` overwrites + repeated identical lines must collapse cleanly.
        let noisy = format!(
            "Downloading 10%\rDownloading 50%\rDownloading 100%\n{}ERROR: build failed at final step\n",
            "warning: unused variable x\n".repeat(40)
        );
        let trimmed = trim_output(&noisy, 4000);
        assert!(trimmed.contains("Downloading 100%"), "got {trimmed:?}");
        assert!(!trimmed.contains("Downloading 10%"), "got {trimmed:?}");
        assert!(trimmed.contains("repeated 39 more times"), "got {trimmed:?}");
        assert!(trimmed.contains("ERROR: build failed at final step"), "got {trimmed:?}");
    }

    #[tokio::test]
    async fn multi_match_error_includes_context_previews_and_scratch_tmp_allows_overwrite() {
        let workspace = tempfile::tempdir().unwrap();
        let f = workspace.path().join("machines.py");
        std::fs::write(
            &f,
            "class TicketMachine:\n    def run(self):\n        if self.state == 'open':\n            return 1\n\nclass OrderMachine:\n    def run(self):\n        if self.state == 'open':\n            return 2\n",
        )
        .unwrap();
        let multi = exec_read_and_patch(
            &json!({"path": "machines.py", "old_str": "        if self.state == 'open':", "new_str": "        if self.state == 'ready':"}),
            workspace.path(),
        )
        .await;
        let err = multi["error"].as_str().unwrap();
        assert!(err.contains("Match 1 (line 3):"), "got {err:?}");
        assert!(err.contains("class TicketMachine:"), "preview must expose enclosing context: {err:?}");
        assert!(err.contains("Match 2 (line 8):"), "got {err:?}");
        assert!(err.contains("class OrderMachine:"), "preview must expose second enclosing context: {err:?}");

        // Existing workspace file (even though workspace lives under /tmp) MUST still reject write_file.
        mk_ctx!(workspace, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let ws_reject = exec_write_file(
            &json!({"path": "machines.py", "content": "# clobber\n"}),
            workspace.path(),
            &ctx,
        )
        .await;
        assert!(
            ws_reject.get("error").and_then(|v| v.as_str()).is_some_and(|e| e.contains("already exists")),
            "workspace file under temp dir must still reject overwrite: {ws_reject:?}"
        );

        // External scratch file in system temp dir outside cwd MAY be overwritten cleanly.
        let scratch_dir = tempfile::tempdir().unwrap();
        let scratch_file = scratch_dir.path().join("probe.py");
        std::fs::write(&scratch_file, "print(1)\n").unwrap();
        let scratch_ok = exec_write_file(
            &json!({"path": scratch_file.to_string_lossy(), "content": "print(2)\n"}),
            workspace.path(),
            &ctx,
        )
        .await;
        assert!(
            scratch_ok.get("error").is_none(),
            "external scratch file in temp dir should allow overwrite: {scratch_ok:?}"
        );
        assert_eq!(std::fs::read_to_string(&scratch_file).unwrap(), "print(2)\n");
    }

    #[tokio::test]
    async fn large_file_read_includes_symbol_outline_and_tool_reply_preserves_exit_code() {
        // 1. Large (>400-line) source file exposes symbol outline in omitted middle range.
        let dir = tempfile::tempdir().unwrap();
        let big = dir.path().join("big_mod.py");
        let mut src = String::new();
        for i in 1..=260 {
            src.push_str(&format!("# filler line {i}\n"));
        }
        src.push_str("class TargetEngine:\n    def compute_hash(self, key):\n        return key\n");
        for i in 1..=180 {
            src.push_str(&format!("# tail filler {i}\n"));
        }
        std::fs::write(&big, &src).unwrap();
        let res = exec_read_file(&json!({"path": "big_mod.py"}), dir.path()).await;
        let text = res["result"].as_str().unwrap();
        assert!(text.contains("symbols in omitted range"), "got {text}");
        assert!(text.contains("L 261: class TargetEngine:"), "got {text}");
        assert!(text.contains("L 262:     def compute_hash(self, key):"), "got {text}");

        // 2. format_tool_reply_with_error surfaces hidden exit codes & errors cleanly.
        assert_eq!(
            format_tool_reply_with_error("(no output)", Some("Exit code 1")),
            "(no output)\n[exit code: 1]"
        );
        assert_eq!(
            format_tool_reply_with_error("Task started.", Some("Exit code 124")),
            "Task started.\n[exit code: 124]"
        );
        assert_eq!(
            format_tool_reply_with_error("all ok", None),
            "all ok"
        );
        assert_eq!(
            format_tool_reply_with_error("Refused: blocking server", Some("Blocking command detected")),
            "Refused: blocking server"
        );
        assert_eq!(
            format_tool_reply_with_error("", Some("File not found: x.py")),
            "File not found: x.py"
        );

        // 3. Persistent shell CWD drift note is silent at workspace root and explicit after `cd`.
        let sub = dir.path().join("nested_sub");
        std::fs::create_dir_all(&sub).unwrap();
        assert_eq!(
            format_shell_cwd_drift_note(Some(dir.path().to_str().unwrap()), dir.path()),
            ""
        );
        let drift = format_shell_cwd_drift_note(Some(sub.to_str().unwrap()), dir.path());
        assert!(drift.contains("[cwd:") && drift.contains("nested_sub"), "got {drift:?}");
    }

    #[test]
    fn truncated_outputs_rescue_buried_middle_errors_and_native_search_works_without_rg() {
        // 1. An error buried right in the middle of a huge compiler/test log must
        // survive truncation inside the structural signpost of both `trim_output`
        // and `cap_tool_result`.
        let mut log = String::new();
        for i in 0..80 {
            log.push_str(&format!("[BUILD {i:03}] compiling module_{i}.c with standard flags\n"));
        }
        log.push_str("src/parser.c:42:5: error: expected ';' before 'return'\n");
        for i in 80..220 {
            log.push_str(&format!("[BUILD {i:03}] note: cascading check pass on file_{i}.c\n"));
        }
        let trimmed = trim_output(&log, 2000);
        assert!(
            trimmed.contains("error: expected ';' before 'return'"),
            "trim_output must rescue error buried in omitted middle: {trimmed}"
        );
        let capped = cap_tool_result(&log, 0.70);
        assert!(
            capped.contains("error: expected ';' before 'return'"),
            "cap_tool_result must rescue error buried in omitted middle: {capped}"
        );

        // 2. Native `ignore`+`regex` fallbacks work with zero external `rg` binary.
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("pkg")).unwrap();
        std::fs::write(dir.path().join("pkg/calc.py"), "def compute():\n    return 42\n").unwrap();
        std::fs::write(dir.path().join("pkg/bin.dat"), [0u8, 1, 2, 3, 4]).unwrap();

        let search_out = search_native_fallback("return 42", dir.path(), dir.path());
        assert!(search_out.contains("pkg/calc.py") && search_out.contains("return 42"), "got {search_out:?}");

        let found = find_files_native_fallback("**/*.py", dir.path());
        assert_eq!(found, vec!["pkg/calc.py".to_string()]);
    }

    #[tokio::test]
    async fn read_and_patch_indent_shift_refuses_reindent_and_mixed_base_indent() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("prog.py");
        let original = "def run():\n    if True:\n        x = 1\n        y = 2\n";
        std::fs::write(&file, original).unwrap();

        // 1. Pure re-indentation (old_str at 4 spaces, new_str at 8 spaces, same trimmed lines)
        // must NOT double-shift to 12 spaces.
        let r_reindent = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": "    x = 1\n    y = 2",
                "new_str": "        x = 1\n        y = 2"
            }),
            dir.path(),
        )
        .await;
        assert!(r_reindent.get("error").is_some(), "pure re-indent must not double-shift: {r_reindent}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), original);

        // 2. Mixed base indent (old_str at 4 spaces, new_str already at file's 8 spaces)
        // must NOT double-shift new_str to 12 spaces.
        let r_mixed = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": "    x = 1\n    y = 2",
                "new_str": "        x = 10\n        y = 2"
            }),
            dir.path(),
        )
        .await;
        assert!(r_mixed.get("error").is_some(), "mixed base indent must be rejected instead of double-shifting: {r_mixed}");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), original);

        // 3. Partial Remove prefix: file at 4 spaces, old_str at 8 spaces, new_str has a
        // line at 4 spaces (cannot strip 4 spaces cleanly from every line) -> must refuse.
        let file2 = dir.path().join("dedent.py");
        let orig2 = "def f():\n    a = 1\n    b = 2\n";
        std::fs::write(&file2, orig2).unwrap();
        let r_partial = exec_read_and_patch(
            &json!({
                "path": file2.to_str().unwrap(),
                "old_str": "        a = 1\n        b = 2",
                "new_str": "        a = 2\n    b = 3"
            }),
            dir.path(),
        )
        .await;
        assert!(r_partial.get("error").is_some(), "partial remove shift must be rejected: {r_partial}");
        assert_eq!(std::fs::read_to_string(&file2).unwrap(), orig2);
    }

    #[tokio::test]
    async fn read_and_patch_mismatch_ignores_blank_matches_and_realigns_anchor() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("about.md");
        std::fs::write(
            &file,
            "<<<<<<< HEAD\nOld bio line.\n\n Extra line.\n=======\nNew bio line.\n\nShared line. \n>>>>>>> deadbeef\n",
        )
        .unwrap();

        // 1. Unrelated old_str containing a blank line must NOT falsely match blank line 3.
        let r_unrelated = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": "### Research Interests\n\nSome other text",
                "new_str": "updated"
            }),
            dir.path(),
        )
        .await;
        let err1 = r_unrelated["error"].as_str().expect("must error");
        assert!(
            !err1.contains("Closest match starts at line"),
            "blank line alone must not fabricate a closest match: {err1}"
        );
        assert!(err1.contains("Current "), "tiny file must still print full content: {err1}");

        // 2. old_str that matches line 1 but omits lines 3-4 must re-anchor to line 1 and
        // report the actual first missing/diverging line (line 3), NOT "line 3: old_str: <<<<<<< HEAD".
        let r_omitted = exec_read_and_patch(
            &json!({
                "path": file.to_str().unwrap(),
                "old_str": "<<<<<<< HEAD\nOld bio line.\n=======\nNew bio line.\n\nShared line.\n>>>>>> deadbeef",
                "new_str": "New bio line."
            }),
            dir.path(),
        )
        .await;
        let err2 = r_omitted["error"].as_str().expect("must error");
        assert!(err2.contains("Closest match starts at line 1; first mismatch at line 3"), "got: {err2}");
        assert!(err2.contains("old_str: \"=======\""), "got: {err2}");
    }

    #[tokio::test]
    async fn write_file_allows_overwrite_after_delete_and_recreate() {
        let dir = min_ctx_dir();
        mk_ctx!(dir, cfg, flags, mem, rt, fs, sm);
        let ctx = ExecCtx { config: &cfg, flags: &flags, memory: mem, mcp_bridge: None, mcp_client: None, fullscreen: None, read_tracker: &rt, file_state: &fs, snapshot_manager: &sm };
        let f = dir.path().join("setup.py");
        // Pre-existing file gets patched (recording non-empty original), then deleted externally.
        std::fs::write(&f, "name = 'old'\n").unwrap();
        let p = exec_read_and_patch_with_ctx(
            &json!({"path": f.to_str().unwrap(), "old_str": "old", "new_str": "mid"}),
            dir.path(),
            Some(&ctx),
        )
        .await;
        assert!(p.get("error").is_none(), "patch should succeed: {p}");
        std::fs::remove_file(&f).unwrap();

        // Now write_file creates it fresh from scratch; a subsequent write_file overwrite must succeed.
        let w1 = exec_write_file(&json!({"path": f.to_str().unwrap(), "content": "v1\n"}), dir.path(), &ctx).await;
        assert!(w1.get("error").is_none(), "fresh create must succeed: {w1}");
        let w2 = exec_write_file(&json!({"path": f.to_str().unwrap(), "content": "v2\n"}), dir.path(), &ctx).await;
        assert!(w2.get("error").is_none(), "re-overwriting newly created file must succeed: {w2}");
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "v2\n");
    }

    #[tokio::test]
    async fn redaction_placeholder_in_patch_or_bash_emits_actionable_note() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join(".env");
        std::fs::write(&f, "AWS_SECRET_ACCESS_KEY=supersecretvalue123456\n").unwrap();
        let r = exec_read_and_patch(
            &json!({
                "path": f.to_str().unwrap(),
                "old_str": "AWS_SECRET_ACCESS_KEY=[REDACTED:env_value]",
                "new_str": "AWS_SECRET_ACCESS_KEY=<your-key>"
            }),
            dir.path(),
        )
        .await;
        let err = r["error"].as_str().expect("must error");
        assert!(
            err.contains("display placeholder [REDACTED:...]"),
            "must explain why [REDACTED:...] failed to match on disk: {err}"
        );
        assert!(
            format_redaction_placeholder_hint("sed 's/[REDACTED:env_value]/x/' .env")
                .contains("not stored on disk")
        );
        assert_eq!(format_redaction_placeholder_hint("echo normal command"), "");
    }

    #[tokio::test]
    async fn indent_shift_replaces_exact_matched_span_not_earlier_substring() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("mod.py");
        let initial = "\
doc = \"\"\"    x = compute_value(1)
    y = 2\"\"\"

def run():
    x = compute_value(1)
    y = 2
";
        std::fs::write(&f, initial).unwrap();
        let res = exec_read_and_patch(
            &json!({
                "path": f.to_str().unwrap(),
                "old_str": "  x = compute_value(1)\n  y = 2",
                "new_str": "  x = compute_value(99)\n  y = 2"
            }),
            dir.path(),
        )
        .await;
        assert!(res.get("error").is_none(), "expected indent-shift patch to succeed: {res}");
        assert_eq!(res["line"].as_u64(), Some(5), "must report real matched line 5, not line 1");
        let after = std::fs::read_to_string(&f).unwrap();
        assert!(
            after.starts_with("doc = \"\"\"    x = compute_value(1)\n    y = 2\"\"\"\n"),
            "earlier substring inside docstring must stay untouched:\n{after}"
        );
        assert!(
            after.contains("def run():\n    x = compute_value(99)\n    y = 2\n"),
            "actual matched block at line 5 must be updated:\n{after}"
        );
    }

    #[test]
    fn search_native_fallback_handles_explicit_hidden_file_and_dedups_adjacent_context() {
        let dir = tempfile::tempdir().unwrap();
        let wf_dir = dir.path().join(".github/workflows");
        std::fs::create_dir_all(&wf_dir).unwrap();
        let ci = wf_dir.join("ci.yml");
        std::fs::write(&ci, "name: CI\non: push\nrun: cargo test\nrun: cargo clippy\nend: true\n").unwrap();

        let hit = search_native_fallback("run: cargo", &ci, dir.path());
        assert!(
            hit.contains(".github/workflows/ci.yml:3:run: cargo test"),
            "explicit hidden file target must be searched: {hit}"
        );
        assert!(
            hit.contains(".github/workflows/ci.yml:4:run: cargo clippy"),
            "adjacent match must be included: {hit}"
        );
        let line3_count = hit.lines().filter(|l| l.contains(":3:") || l.contains("-3-")).count();
        let line4_count = hit.lines().filter(|l| l.contains(":4:") || l.contains("-4-")).count();
        assert_eq!(line3_count, 1, "overlapping -C 1 context must not duplicate line 3:\n{hit}");
        assert_eq!(line4_count, 1, "overlapping -C 1 context must not duplicate line 4:\n{hit}");

        // High-ratio cap_tool_result stays cleanly bounded even with error signposts.
        let long_s = (0..120).map(|i| format!("line {i} error: boom\n")).collect::<String>();
        let capped_high = cap_tool_result(&long_s.repeat(4), 0.80);
        assert!(capped_high.len() <= 4_100, "high-ratio cap should stay near 4000 bytes, got {}", capped_high.len());
    }
}
