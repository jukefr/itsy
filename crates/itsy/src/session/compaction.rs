//! Context compaction and mid-turn eviction.
//!
//! These functions manage the conversation history budget during an agent turn.
//! [`maybe_compact`] trims oldest non-system messages between turns.
//! [`mid_turn_evict`] truncates large arguments and evicts tool results mid-turn.

use serde_json::{json, Value};

use crate::session::tokens::estimate_history_tokens;

/// Format a concise one-line summary of an assistant message's `tool_calls`
/// when `content` is empty (typical of tool-using turns).
fn summarize_tool_calls(msg: &Value) -> Option<String> {
    let calls = msg.get("tool_calls").and_then(|v| v.as_array())?;
    if calls.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for tc in calls.iter().take(4) {
        let name = tc
            .pointer("/function/name")
            .and_then(|v| v.as_str())
            .unwrap_or("tool");
        let target = tc
            .pointer("/function/arguments")
            .and_then(|v| v.as_str())
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .and_then(|v| {
                v.get("path")
                    .or_else(|| v.get("command"))
                    .or_else(|| v.get("pattern"))
                    .and_then(|t| t.as_str())
                    .map(|t| {
                        let one_line: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
                        crate::security::truncate_utf8(&one_line, 48).to_string()
                    })
            });
        match target {
            Some(t) if !t.is_empty() => parts.push(format!("{name}({t})")),
            _ => parts.push(name.to_string()),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

/// Map each `tool_call_id` emitted by assistant messages in `history` to a
/// concise `tool(target)` label (e.g. `read_file(src/lib.rs)` or `bash(cargo test)`)
/// so evicted observation stubs and compaction artifact trails preserve exact
/// action-observation correspondence (JetBrains / Factory pattern).
fn build_tool_call_label_map(messages: &[Value]) -> std::collections::HashMap<String, (String, String)> {
    let mut map = std::collections::HashMap::new();
    for msg in messages {
        let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in calls {
            let Some(id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
                continue;
            };
            let name = tc
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool");
            let target = tc
                .pointer("/function/arguments")
                .and_then(|v| v.as_str())
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .and_then(|v| {
                    v.get("path")
                        .or_else(|| v.get("file_path"))
                        .or_else(|| v.get("command"))
                        .or_else(|| v.get("cmd"))
                        .or_else(|| v.get("pattern"))
                        .and_then(|t| t.as_str())
                        .map(|t| {
                            let one_line: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
                            crate::security::truncate_utf8(&one_line, 48).to_string()
                        })
                })
                .unwrap_or_default();
            map.insert(id.to_string(), (name.to_string(), target));
        }
    }
    map
}

/// Extract a deterministic, zero-LLM artifact trail (modified file paths +
/// most recent failure snippet) from dropped messages and prior summary bullets.
fn build_artifact_trail(dropped: &[Value], prior_bullets: &[String]) -> Vec<String> {
    let call_map = build_tool_call_label_map(dropped);
    let mut modified_files: Vec<String> = Vec::new();
    for b in prior_bullets {
        if let Some(rest) = b.strip_prefix("- Modified files: ") {
            for p in rest.split(", ") {
                let p = p.trim();
                if !p.is_empty() && !modified_files.iter().any(|x| x == p) {
                    modified_files.push(p.to_string());
                }
            }
        }
    }

    let mut last_failure: Option<String> = None;
    for msg in dropped {
        if msg.get("role").and_then(|r| r.as_str()) != Some("tool") {
            continue;
        }
        let id = msg.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
        let content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("").trim();
        let Some((name, target)) = call_map.get(id) else {
            continue;
        };
        let is_edit_tool = matches!(
            name.as_str(),
            "write_file" | "read_and_patch" | "patch" | "append_file" | "create_and_run"
        );
        let looks_like_err = content.starts_with("Error:")
            || content.contains("Exit code ")
            || content.contains("[exit code: ")
            || content.contains("[error: ")
            || content.contains("rejected:")
            || content.contains("not found in ")
            || content.contains("FAILED")
            || content.contains("Traceback (most recent call last)");
        if is_edit_tool
            && !target.is_empty()
            && !looks_like_err
            && !content.starts_with("[evicted:")
            && !modified_files.iter().any(|x| x == target)
        {
            modified_files.push(target.clone());
        }
        if looks_like_err && !content.starts_with("[evicted:") {
            let err_line = content
                .lines()
                .rev()
                .find(|l| {
                    let t = l.trim();
                    !t.is_empty()
                        && !t.starts_with("[note:")
                        && !t.starts_with("[exit code:")
                        && !t.starts_with("[cwd:")
                })
                .unwrap_or(content)
                .trim();
            let clean = crate::security::sanitize_tool_output(err_line);
            let label = if target.is_empty() {
                name.clone()
            } else {
                format!("{name}({target})")
            };
            last_failure = Some(format!(
                "- Recent failure: {label} -> {}",
                crate::security::truncate_utf8(&clean, 100)
            ));
        }
    }

    let mut out = Vec::new();
    if !modified_files.is_empty() {
        let shown: Vec<&str> = modified_files.iter().take(12).map(String::as_str).collect();
        let suffix = if modified_files.len() > 12 {
            format!(" (+{} more)", modified_files.len() - 12)
        } else {
            String::new()
        };
        out.push(format!("- Modified files: {}{suffix}", shown.join(", ")));
    }
    if let Some(fail) = last_failure {
        out.push(fail);
    }
    out
}

/// Build a compact digest of dropped conversation messages (optionally carrying
/// forward highlights from an earlier compressed summary) so the model retains
/// earlier goals, file actions, artifact trails, and decisions after compaction.
fn build_compact_summary_with_prior(
    dropped: &[Value],
    prior_bullets: &[String],
    header: &str,
) -> String {
    let mut lines = vec![format!("[Compressed context: {header}]")];
    let artifact_trail = build_artifact_trail(dropped, prior_bullets);
    let mut kept_bullets = 0usize;
    // Carry forward up to 4 most recent non-artifact bullets from any earlier
    // compaction so multi-compaction turns retain key earlier actions and decisions.
    let regular_prior: Vec<&String> = prior_bullets
        .iter()
        .filter(|b| !b.starts_with("- Modified files: ") && !b.starts_with("- Recent failure: "))
        .collect();
    let prior_skip = regular_prior.len().saturating_sub(4);
    for b in regular_prior.iter().skip(prior_skip) {
        if kept_bullets >= 4 {
            break;
        }
        lines.push((*b).clone());
        kept_bullets += 1;
    }
    for msg in dropped {
        if kept_bullets >= 12 {
            break;
        }
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let raw = match msg.get("content") {
            Some(Value::String(s)) => s.trim(),
            _ => "",
        };
        if role == "user" || role == "assistant" {
            let bullet = if !raw.is_empty() {
                let one_line: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                let snippet = crate::security::truncate_utf8(&one_line, 110);
                let label = if role == "user" { "User" } else { "Assistant" };
                format!("- {label}: {snippet}")
            } else if role == "assistant" {
                let Some(tools_str) = summarize_tool_calls(msg) else {
                    continue;
                };
                format!("- Tools: {tools_str}")
            } else {
                continue;
            };
            if lines.last() != Some(&bullet) {
                lines.push(bullet);
                kept_bullets += 1;
            }
        }
    }
    lines.extend(artifact_trail);
    lines.join("\n")
}

/// Build a compact digest of dropped conversation messages so the model retains
/// earlier goals and decisions after compaction.
fn build_compact_summary(dropped: &[Value], header: &str) -> String {
    build_compact_summary_with_prior(dropped, &[], header)
}

/// Auto-compact: compress oldest non-system messages into a summary once the
/// budget is exceeded.
pub fn maybe_compact(history: &mut Vec<Value>) -> bool {
    let estimated = estimate_history_tokens(history);
    let s = crate::settings::get();
    let max_ctx_tokens =
        (s.detected_window as f64) * (s.max_budget_pct as f64 / 100.0);
    if (estimated as f64) <= max_ctx_tokens * 0.8 && history.len() <= 30 {
        return false;
    }
    let target = max_ctx_tokens * 0.7;
    let mut dropped_msgs: Vec<Value> = Vec::new();
    while history.len() > 6 {
        let est = estimate_history_tokens(history) as f64;
        if est < target {
            break;
        }
        let remove_idx = history
            .iter()
            .position(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"));
        let Some(idx) = remove_idx else { break };
        dropped_msgs.push(history.remove(idx));
    }
    // Never leave orphaned leading `role: "tool"` messages whose matching
    // assistant `tool_calls` message was just compacted away (strict APIs
    // reject orphaned tool replies with HTTP 400).
    if !dropped_msgs.is_empty() {
        while let Some(idx) = history
            .iter()
            .position(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
        {
            if history[idx].get("role").and_then(|r| r.as_str()) == Some("tool") {
                dropped_msgs.push(history.remove(idx));
            } else {
                break;
            }
        }
    }
    if !dropped_msgs.is_empty() {
        let summary = build_compact_summary(
            &dropped_msgs,
            &format!(
                "{} earlier messages compacted to fit {} token budget",
                dropped_msgs.len(),
                max_ctx_tokens as u32
            ),
        );
        history.insert(0, json!({"role": "system", "content": summary}));
        return true;
    }
    false
}

/// Manual compaction (`/compact`): compress everything older than the most
/// recent `keep_last` messages into a single `[Compressed context: ...]` summary.
/// Returns `Some(dropped_count)` if compaction ran, or `None` if history was too short.
pub fn compact_keeping_recent(history: &mut Vec<Value>, keep_last: usize) -> Option<usize> {
    let non_sys_count = history
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
        .count();
    if non_sys_count <= keep_last + 2 {
        return None;
    }
    let to_drop = non_sys_count.saturating_sub(keep_last);
    let mut dropped: Vec<Value> = Vec::new();
    for _ in 0..to_drop {
        let Some(idx) = history
            .iter()
            .position(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
        else {
            break;
        };
        dropped.push(history.remove(idx));
    }
    // Drain any leading orphaned `role: "tool"` messages whose matching
    // assistant `tool_calls` message was just dropped.
    while let Some(idx) = history
        .iter()
        .position(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
    {
        if history[idx].get("role").and_then(|r| r.as_str()) == Some("tool") {
            dropped.push(history.remove(idx));
        } else {
            break;
        }
    }
    if dropped.is_empty() {
        return None;
    }
    let count = dropped.len();
    let summary = build_compact_summary(&dropped, &format!("{count} earlier messages"));
    history.insert(0, json!({"role": "system", "content": summary}));
    Some(count)
}

/// Estimate how many tokens in `history` come from compressed/compacted
/// summaries and evicted tool stubs (used to color the compressed segment of
/// the TUI context bar separately from the active conversation).
pub fn estimate_compressed_tokens(history: &[Value]) -> u32 {
    let mut chars = 0usize;
    for msg in history {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
        let is_compressed = (role == "system"
            && (content.starts_with("[Compressed context")
                || content.starts_with("[Context compacted")))
            || (role == "tool" && content.starts_with("[evicted:"));
        if is_compressed {
            chars += content.len() + 16;
        }
    }
    if chars == 0 {
        0
    } else {
        (chars.div_ceil(4) as u32).max(1)
    }
}

fn is_internal_steer_content(s: &str) -> bool {
    s.starts_with("[SYSTEM]")
        || s.starts_with("[AUTO-")
        || s.starts_with("[DECOMPOSE]")
        || s.starts_with("[SEMANTIC-REVIEW]")
}

fn is_compressed_summary_msg(m: &Value) -> bool {
    m.get("role").and_then(|r| r.as_str()) == Some("system")
        && m.get("content")
            .and_then(|c| c.as_str())
            .map(|s| s.starts_with("[Compressed context:"))
            .unwrap_or(false)
}

/// Mid-turn compaction: when a single long turn approaches the context window
/// ceiling even after tool-output eviction, drop older messages while
/// preserving non-summary system messages, the active turn's real user task
/// prompt, and the most recent `keep_recent` messages. Never leaves orphaned
/// leading `role: "tool"` messages and never wipes the recent tail on large
/// parallel tool batches.
pub fn compact_mid_turn(history: &mut Vec<Value>, keep_recent: usize) -> Option<usize> {
    // Locate the MOST RECENT real `role: "user"` message (the active turn's
    // task prompt) so multi-turn sessions never erase the current task goal.
    let active_user_idx = history.iter().rposition(|m| {
        m.get("role").and_then(|r| r.as_str()) == Some("user")
            && m.get("content")
                .and_then(|c| c.as_str())
                .map(|s| !is_internal_steer_content(s))
                .unwrap_or(true)
    })?;

    let tail_start_min = active_user_idx + 1;
    let remaining = history.len().saturating_sub(tail_start_min);

    // Choose where the kept tail after `active_user_idx` begins.
    let mut cut = if remaining > keep_recent.saturating_add(2) {
        history.len().saturating_sub(keep_recent).max(tail_start_min)
    } else {
        tail_start_min
    };

    // Never split an assistant(tool_calls) -> tool(...) exchange at `cut`.
    // Prefer walking backward to include the owning assistant message so a
    // large recent parallel tool batch is preserved rather than wiped.
    if cut > tail_start_min
        && cut < history.len()
        && history[cut].get("role").and_then(|r| r.as_str()) == Some("tool")
    {
        let mut back = cut;
        while back > tail_start_min
            && history[back].get("role").and_then(|r| r.as_str()) == Some("tool")
        {
            back -= 1;
        }
        if history[back].get("role").and_then(|r| r.as_str()) == Some("assistant") {
            cut = back;
        } else {
            while cut < history.len()
                && history[cut].get("role").and_then(|r| r.as_str()) == Some("tool")
            {
                cut += 1;
            }
            if cut >= history.len() {
                cut = tail_start_min;
            }
        }
    }

    // Collect earlier non-system messages before `active_user_idx` (prior turns)
    // plus middle messages in `tail_start_min..cut`, while preserving prior
    // compressed-summary bullets and any non-summary system messages.
    let mut prior_bullets: Vec<String> = Vec::new();
    let mut preserved_system: Vec<Value> = Vec::new();
    let mut dropped: Vec<Value> = Vec::new();
    for m in &history[..active_user_idx] {
        if is_compressed_summary_msg(m) {
            if let Some(text) = m.get("content").and_then(|c| c.as_str()) {
                for line in text.lines() {
                    if line.starts_with("- ") {
                        prior_bullets.push(line.to_string());
                    }
                }
            }
        } else if m.get("role").and_then(|r| r.as_str()) == Some("system") {
            preserved_system.push(m.clone());
        } else {
            dropped.push(m.clone());
        }
    }
    if cut > tail_start_min {
        for m in &history[tail_start_min..cut] {
            if is_compressed_summary_msg(m) {
                if let Some(text) = m.get("content").and_then(|c| c.as_str()) {
                    for line in text.lines() {
                        if line.starts_with("- ") {
                            prior_bullets.push(line.to_string());
                        }
                    }
                }
            } else {
                dropped.push(m.clone());
            }
        }
    }

    if dropped.is_empty() {
        return None;
    }

    let count = dropped.len();
    let summary = build_compact_summary_with_prior(
        &dropped,
        &prior_bullets,
        &format!("{count} earlier mid-turn messages compacted"),
    );

    let active_user = history[active_user_idx].clone();
    let kept_tail: Vec<Value> = history[cut..]
        .iter()
        .filter(|m| !is_compressed_summary_msg(m))
        .cloned()
        .collect();

    history.clear();
    history.push(json!({"role": "system", "content": summary}));
    history.extend(preserved_system);
    history.push(active_user);
    history.extend(kept_tail);
    Some(count)
}

/// Mid-turn eviction: omit oversized arguments in older assistant messages and
/// replace tool results with stubs.
pub fn mid_turn_evict(history: &mut [Value]) -> u32 {
    mid_turn_evict_with_tokens(history, None)
}

/// Mid-turn eviction aware of server-reported `observed_prompt_tokens` so
/// dense outputs (assembly, hex, code, tool schemas) that tokenize at fewer
/// than 4 chars/token still trigger eviction before mid-turn compaction fires.
pub fn mid_turn_evict_with_tokens(
    history: &mut [Value],
    observed_prompt_tokens: Option<u64>,
) -> u32 {
    let s = crate::settings::get();
    let max_budget = (s.detected_window as f64) * 0.6;
    let est = estimate_history_tokens(history);
    let effective = observed_prompt_tokens.map_or(est, |obs| est.max(obs));
    if (effective as f64) <= max_budget {
        return 0;
    }
    let scale = if est > 0 {
        (effective as f64 / est as f64).clamp(1.0, 3.5)
    } else {
        1.0
    };
    let mut projected = effective as f64;
    let target = max_budget * 0.7;

    // Keep the most recent 4 assistant tool-call messages completely intact so
    // the model always has exact recent commands, paths, and edits in context.
    let assistant_indices: Vec<usize> = history
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("tool_calls").is_some())
        .map(|(i, _)| i)
        .collect();
    let protected_from = if assistant_indices.len() > 4 {
        assistant_indices[assistant_indices.len() - 4]
    } else {
        0
    };

    let mut evicted = 0u32;

    // First pass: omit genuinely large string args (> 600 chars) in older
    // assistant tool_calls using an unmistakable non-executable placeholder
    // (never truncating commands mid-string with `…`, which causes models to
    // copy-paste broken compiler flags or unclosed quotes).
    for m in history.iter_mut().take(protected_from) {
        let Some(calls) = m.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for tc in calls.iter_mut() {
            let Some(args) = tc.pointer_mut("/function/arguments") else { continue };
            let Some(s) = args.as_str() else { continue };
            if s.len() <= 600 {
                continue;
            }
            let old_len = s.len();
            let replacement = match serde_json::from_str::<Value>(s) {
                Ok(v) => v.as_object().and_then(|obj| {
                    let mut out = serde_json::Map::new();
                    let mut changed = false;
                    for (k, v) in obj.iter() {
                        match v {
                            Value::String(val) if val.len() > 600 => {
                                changed = true;
                                let placeholder = if k == "command" {
                                    format!(
                                        "[omitted {} chars from earlier shell command — re-specify full command if needed]",
                                        val.len()
                                    )
                                } else {
                                    format!("[omitted {} chars from earlier call]", val.len())
                                };
                                out.insert(k.clone(), Value::String(placeholder));
                            }
                            other => {
                                out.insert(k.clone(), other.clone());
                            }
                        }
                    }
                    changed.then(|| Value::Object(out).to_string())
                }),
                // Malformed non-JSON >600 chars (e.g. broken earlier call):
                // compact safely instead of leaving dead tokens in history.
                Err(_) => Some("{}".to_string()),
            };
            if let Some(m_str) = replacement {
                let saved = old_len.saturating_sub(m_str.len());
                *args = Value::String(m_str);
                evicted += 1;
                projected -= (saved as f64 / 4.0) * scale;
            }
        }
    }

    // Second pass: evict older tool results (first half, or up to the
    // 4-turn protected window so dense outputs get reclaimed before compacting),
    // tagging each stub with the owning tool + target so the model retains
    // action-observation alignment without re-reading blindly.
    let call_labels = build_tool_call_label_map(history);
    let evict_limit = (history.len() / 2).max(protected_from).min(history.len());
    let mut i = 0;
    while i < evict_limit {
        if projected <= target {
            break;
        }
        let role = history[i].get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "tool" {
            let content = history[i]
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            if !content.starts_with("[evicted:") {
                let old_len = content.len();
                let approx = (old_len / 4) as u64;
                let call_id = history[i]
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let stub = match call_labels.get(call_id) {
                    Some((name, target)) if !target.is_empty() => {
                        format!("[evicted: {name}({target}), ~{approx} tokens]")
                    }
                    Some((name, _)) => format!("[evicted: {name}, ~{approx} tokens]"),
                    None => format!("[evicted: {approx} tokens]"),
                };
                let saved = old_len.saturating_sub(stub.len());
                history[i]["content"] = json!(stub);
                evicted += 1;
                projected -= (saved as f64 / 4.0) * scale;
            }
        }
        i += 1;
        if observed_prompt_tokens.is_none()
            && (estimate_history_tokens(history) as f64) <= target
        {
            break;
        }
    }
    evicted
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Once;

    static SETTINGS_INIT: Once = Once::new();

    /// Tests share a global settings singleton — initialize it once with
    /// a tight 4k window so the compaction logic actually fires in tests.
    fn init_test_settings() {
        SETTINGS_INIT.call_once(|| {
            let mut s = crate::settings::Settings::defaults();
            s.detected_window = 4096;
            s.max_budget_pct = 70;
            crate::settings::init(s);
        });
    }

    fn user_msg(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn assistant_msg(text: &str) -> Value {
        json!({"role": "assistant", "content": text})
    }

    fn system_msg(text: &str) -> Value {
        json!({"role": "system", "content": text})
    }

    fn tool_msg(content: &str) -> Value {
        json!({"role": "tool", "tool_call_id": "x", "content": content})
    }

    /// Empty / short history is left alone — compaction is a no-op.
    #[test]
    fn maybe_compact_short_history_is_noop() {
        init_test_settings();
        let mut h = vec![system_msg("sys"), user_msg("hi"), assistant_msg("hello")];
        let before = h.len();
        let dropped = maybe_compact(&mut h);
        assert!(!dropped, "short history must not compact");
        assert_eq!(h.len(), before, "short history length must be preserved");
    }

    /// When compaction fires, the system message must remain (it's the
    /// only role that's not removable). Invariant: at least one system
    /// message at index 0 after compaction.
    #[test]
    fn maybe_compact_preserves_system_role() {
        init_test_settings();
        // Build a long history with a huge user message to blow past budget.
        let huge = "x".repeat(60_000);
        let mut h = vec![system_msg("sys-prompt")];
        for i in 0..40 {
            h.push(user_msg(&format!("u{i}: {huge}")));
            h.push(assistant_msg(&format!("a{i}")));
        }

        let dropped = maybe_compact(&mut h);
        assert!(dropped, "huge history must trigger compaction");
        assert_eq!(h[0].get("role").and_then(|r| r.as_str()), Some("system"),
            "head of history must still be a system role after compaction");
    }

    /// Compaction must not panic on a history without any non-system
    /// messages (degenerate case).
    #[test]
    fn maybe_compact_handles_only_system_messages() {
        init_test_settings();
        let mut h = vec![system_msg("a"), system_msg("b"), system_msg("c")];
        let _ = maybe_compact(&mut h); // Must not panic.
        assert!(h.iter().all(|m| m.get("role").and_then(|r| r.as_str()) == Some("system")));
    }

    /// `mid_turn_evict` returns 0 when under budget — no churn for small
    /// histories.
    #[test]
    fn mid_turn_evict_returns_zero_under_budget() {
        init_test_settings();
        let mut h = vec![system_msg("s"), user_msg("hi"), assistant_msg("ok")];
        assert_eq!(mid_turn_evict(&mut h), 0,
            "under-budget history must produce zero evictions");
    }

    /// When over budget, `mid_turn_evict` replaces tool results in the
    /// first half with stubs (preserves role + tool_call_id, mutates content).
    #[test]
    fn mid_turn_evict_replaces_tool_content_with_stub() {
        init_test_settings();
        let big = "Z".repeat(40_000); // ~10k tokens
        let mut h: Vec<Value> = Vec::new();
        h.push(system_msg("s"));
        for _ in 0..20 {
            h.push(assistant_msg("calling tool"));
            h.push(tool_msg(&big));
        }
        // Add a fresh assistant message at the end so older content is "old".
        h.push(assistant_msg("latest"));

        let evicted = mid_turn_evict(&mut h);
        assert!(evicted > 0, "over-budget history must evict tool messages");

        // Some tool message in the first half must now have an `[evicted: ...]` stub.
        let stub_count = h.iter()
            .filter(|m| m.get("content").and_then(|c| c.as_str())
                .map(|s| s.starts_with("[evicted:"))
                .unwrap_or(false))
            .count();
        assert!(stub_count > 0, "expected at least one [evicted: ...] stub");
        assert!(estimate_compressed_tokens(&h) > 0);
    }

    #[test]
    fn compact_keeping_recent_creates_compressed_summary() {
        let mut h: Vec<Value> = (0..12)
            .map(|i| user_msg(&format!("user question number {i}")))
            .collect();
        assert_eq!(estimate_compressed_tokens(&h), 0);
        let dropped = compact_keeping_recent(&mut h, 6);
        assert_eq!(dropped, Some(6));
        assert_eq!(h.len(), 7); // 1 compressed summary + 6 recent messages
        assert!(estimate_compressed_tokens(&h) > 0);
    }

    #[test]
    fn compact_keeping_recent_never_leaves_orphaned_leading_tool_messages() {
        let mut h = vec![
            user_msg("turn 1"),
            assistant_msg("reply 1"),
            user_msg("turn 2"),
            json!({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "file body 1"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "file body 2"}),
            assistant_msg("done"),
            user_msg("next"),
            assistant_msg("reply"),
        ];
        // 9 non-system msgs, keep_last = 5 -> drops 4 msgs (indexes 0..4), ending
        // right on the assistant tool_calls msg, which would leave the two
        // role:"tool" replies orphaned unless drained.
        let dropped = compact_keeping_recent(&mut h, 5);
        assert_eq!(dropped, Some(6), "4 older + 2 orphaned tool replies must be dropped");
        let first_non_sys = h
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
            .unwrap();
        assert_ne!(
            first_non_sys.get("role").and_then(|r| r.as_str()),
            Some("tool"),
            "compaction must not leave orphaned leading tool replies: {h:?}"
        );
    }

    #[test]
    fn mid_turn_evict_skips_already_evicted_stubs() {
        init_test_settings();
        let big = "Z".repeat(40_000);
        let mut h = vec![
            system_msg("s"),
            json!({"role": "tool", "tool_call_id": "old", "content": "[evicted: 5000 tokens]"}),
            tool_msg(&big),
            tool_msg(&big),
            assistant_msg("latest"),
        ];
        let _ = mid_turn_evict(&mut h);
        assert_eq!(h[1]["content"], "[evicted: 5000 tokens]");
    }

    #[test]
    fn mid_turn_evict_preserves_normal_commands_and_avoids_ellipsis_corruption() {
        init_test_settings();
        let big_out = "Z".repeat(20_000);
        let cmd_normal = "g++ -std=c++17 -o /tmp/t_release /app/main.cpp /app/user.cpp -O2 -DNDEBUG -Wall -Wextra -Werror && /tmp/t_release --verify";
        assert!(cmd_normal.len() > 100 && cmd_normal.len() < 600);
        let cmd_huge = format!("python3 -c '{}'", "x=1;".repeat(250));
        assert!(cmd_huge.len() > 600);

        let mut h = vec![
            system_msg("s"),
            user_msg("fix build"),
            json!({"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "bash", "arguments": json!({"command": cmd_normal}).to_string()}}]}),
            tool_msg(&big_out),
            json!({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json!({"command": cmd_huge}).to_string()}}]}),
            tool_msg(&big_out),
        ];
        // Add 5 more recent assistant tool-call turns so c0 and c1 fall before the 4-turn protected window.
        for i in 2..7 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "bash", "arguments": json!({"command": format!("echo step {i}")}).to_string()}}]}));
            h.push(tool_msg(&big_out));
        }

        let _ = mid_turn_evict(&mut h);

        // Normal (<600 char) command must stay completely verbatim (no `…` corruption).
        let args0 = h[2].pointer("/tool_calls/0/function/arguments").and_then(|v| v.as_str()).unwrap();
        let parsed0: Value = serde_json::from_str(args0).unwrap();
        assert_eq!(parsed0["command"], cmd_normal);

        // Oversized (>600 char) command must use a clear placeholder without trailing `…`.
        let args1 = h[4].pointer("/tool_calls/0/function/arguments").and_then(|v| v.as_str()).unwrap();
        let parsed1: Value = serde_json::from_str(args1).unwrap();
        let omitted = parsed1["command"].as_str().unwrap();
        assert!(omitted.starts_with("[omitted "), "got {omitted:?}");
        assert!(!omitted.contains('…'), "placeholder must never embed Unicode ellipsis");
    }

    #[test]
    fn compact_mid_turn_preserves_initial_user_goal_and_recent_tail_without_orphans() {
        let mut h = vec![
            user_msg("ORIGINAL TASK GOAL: fix all tests"),
        ];
        for i in 0..15 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("id_{i}"), "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("id_{i}"), "content": format!("out {i}")}));
        }

        let dropped = compact_mid_turn(&mut h, 6);
        assert!(dropped.is_some());
        assert_eq!(h[0]["role"], "system");
        assert!(h[0]["content"].as_str().unwrap().starts_with("[Compressed context:"));
        assert_eq!(h[1]["role"], "user");
        assert_eq!(h[1]["content"], "ORIGINAL TASK GOAL: fix all tests");
        // Message right after original user prompt must NOT be an orphaned `tool` reply.
        assert_ne!(h[2]["role"], "tool", "kept tail must not begin with orphaned tool message");
    }

    #[test]
    fn mid_turn_evict_with_tokens_evicts_dense_outputs_when_char_estimate_undercounts() {
        init_test_settings(); // detected_window = 4096 -> max_budget = 2457
        // Each tool output is 800 bytes (~200 char-estimated tokens), total ~1600 est tokens
        // which is BELOW 2457, yet server-reported prompt_tokens is 3400 (83% of 4096).
        let dense = "0x401a00: mov eax, ebx; add rcx, 0x10;\n".repeat(20);
        let mut h = vec![user_msg("reverse binary")];
        for i in 0..8 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "bash", "arguments": json!({"command": format!("objdump {i}")}).to_string()}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": dense}));
        }
        assert!(estimate_history_tokens(&h) < 2457);
        assert_eq!(mid_turn_evict(&mut h), 0, "char-only estimate is below budget");

        let evicted = mid_turn_evict_with_tokens(&mut h, Some(3400));
        assert!(
            evicted >= 2,
            "observed prompt_tokens near window ceiling must trigger eviction; evicted={evicted}"
        );
        // Most recent tool output must remain intact.
        assert_eq!(h.last().unwrap()["content"], dense);
    }

    #[test]
    fn mid_turn_evict_counts_pass1_omissions_and_compacts_malformed_json_args() {
        init_test_settings();
        let huge_malformed = format!("{{\"command\": \"{}", "a".repeat(2000));
        let mut h = vec![
            user_msg("edit files"),
            json!({"role": "assistant", "tool_calls": [{"id": "bad", "type": "function", "function": {"name": "bash", "arguments": huge_malformed}}]}),
            tool_msg("[evicted: 10 tokens]"),
        ];
        // Add 5 more recent turns with already-evicted tool outputs so Pass 2 evicts 0.
        for i in 0..5 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("r{i}"), "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}));
            h.push(tool_msg("[evicted: 10 tokens]"));
        }
        let evicted = mid_turn_evict_with_tokens(&mut h, Some(3500));
        assert!(evicted >= 1, "Pass 1 omission must increment evicted count");
        assert_eq!(
            h[1].pointer("/tool_calls/0/function/arguments").and_then(|v| v.as_str()),
            Some("{}"),
            "malformed oversized non-JSON arguments must be safely compacted to {{}}"
        );
    }

    #[test]
    fn compact_mid_turn_multi_turn_preserves_active_user_goal_not_turn1() {
        let mut h = vec![
            user_msg("TURN 1 OLD QUESTION: explain readme"),
            assistant_msg("Readme explains setup."),
            user_msg("TURN 2 ACTIVE GOAL: implement retry logic in client.rs"),
        ];
        for i in 0..12 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("t{i}"), "type": "function", "function": {"name": "read_file", "arguments": json!({"path": format!("src/f{i}.rs")}).to_string()}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("t{i}"), "content": format!("file {i}")}));
        }
        // Append an internal steer that must NOT be mistaken for the user goal.
        h.push(user_msg("[AUTO-FIX] check compiler error"));

        let dropped = compact_mid_turn(&mut h, 6).expect("must compact");
        assert!(dropped > 0);
        assert_eq!(h[0]["role"], "system");
        assert_eq!(h[1]["role"], "user");
        assert_eq!(
            h[1]["content"],
            "TURN 2 ACTIVE GOAL: implement retry logic in client.rs",
            "must preserve the ACTIVE turn user goal, not Turn 1 or an internal steer"
        );
        assert_ne!(h[2]["role"], "tool");
        // Earlier turn & tool calls must appear in the compressed summary.
        let summary = h[0]["content"].as_str().unwrap();
        assert!(summary.contains("TURN 1 OLD QUESTION"), "summary={summary}");
        assert!(summary.contains("read_file(src/f0.rs)"), "summary={summary}");
    }

    #[test]
    fn compact_mid_turn_large_parallel_tool_batch_does_not_wipe_kept_tail() {
        let mut h = vec![
            user_msg("GOAL: inspect all modules"),
            json!({"role": "assistant", "tool_calls": [{"id": "old", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "old", "content": "a b c"}),
        ];
        // A single recent assistant turn with 18 parallel tool calls straddling keep_recent=16.
        let calls: Vec<Value> = (0..18)
            .map(|i| json!({"id": format!("p{i}"), "type": "function", "function": {"name": "read_file", "arguments": json!({"path": format!("m{i}.rs")}).to_string()}}))
            .collect();
        h.push(json!({"role": "assistant", "tool_calls": calls}));
        for i in 0..18 {
            h.push(json!({"role": "tool", "tool_call_id": format!("p{i}"), "content": format!("body {i}")}));
        }

        let dropped = compact_mid_turn(&mut h, 16);
        assert_eq!(dropped, Some(2), "must drop only the earlier pair, not wipe the 18-call batch");
        assert_eq!(h[1]["content"], "GOAL: inspect all modules");
        assert_eq!(h[2]["role"], "assistant", "must walk backward to include owning assistant");
        assert_eq!(h.len(), 21, "summary + user + assistant + all 18 tool results must survive");
    }

    #[test]
    fn compact_mid_turn_multi_compaction_carries_forward_prior_summary_and_tools() {
        let mut h = vec![user_msg("GOAL: refactor parser")];
        for i in 0..10 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("a{i}"), "type": "function", "function": {"name": "write_file", "arguments": json!({"path": format!("/tmp/stage_{i}.rs")}).to_string()}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("a{i}"), "content": format!("ok {i}")}));
        }
        assert!(compact_mid_turn(&mut h, 6).is_some());
        let first_summary = h[0]["content"].as_str().unwrap().to_string();
        assert!(first_summary.contains("write_file(/tmp/stage_0.rs)"), "first_summary={first_summary}");

        // Add another 10 tool calls and compact a second time.
        for i in 10..20 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("a{i}"), "type": "function", "function": {"name": "read_and_patch", "arguments": json!({"path": format!("src/step_{i}.rs")}).to_string()}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("a{i}"), "content": format!("ok {i}")}));
        }
        assert!(compact_mid_turn(&mut h, 6).is_some());
        let second_summary = h[0]["content"].as_str().unwrap();
        assert!(
            second_summary.contains("write_file(/tmp/stage_"),
            "second compaction must carry forward prior summary highlights: {second_summary}"
        );
        assert!(
            second_summary.contains("read_and_patch(src/step_"),
            "second compaction must summarize newly dropped tool actions: {second_summary}"
        );
        assert!(
            second_summary.contains("- Modified files:") && second_summary.contains("/tmp/stage_0.rs"),
            "artifact trail must preserve modified files across compactions: {second_summary}"
        );
    }

    #[test]
    fn mid_turn_evict_labels_stubs_with_tool_target_and_compaction_records_recent_failure() {
        init_test_settings();
        let big = "Z".repeat(20_000);
        let mut h = vec![
            user_msg("fix parser"),
            json!({"role": "assistant", "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/parser.rs\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "r1", "content": big}),
            json!({"role": "assistant", "tool_calls": [{"id": "b1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"cargo test\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "b1", "content": "test failed\nExit code 101: expected 42 got 0"}),
        ];
        for i in 0..6 {
            h.push(json!({"role": "assistant", "tool_calls": [{"id": format!("t{i}"), "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo hi\"}"}}]}));
            h.push(json!({"role": "tool", "tool_call_id": format!("t{i}"), "content": "hi"}));
        }

        let evicted = mid_turn_evict(&mut h);
        assert!(evicted >= 1);
        let stub = h[2]["content"].as_str().unwrap();
        assert!(
            stub.starts_with("[evicted: read_file(src/parser.rs),"),
            "evicted stub must include action label: {stub}"
        );

        let _ = compact_mid_turn(&mut h, 4).expect("must compact");
        let summary = h[0]["content"].as_str().unwrap();
        assert!(
            summary.contains("- Recent failure: bash(cargo test) -> Exit code 101"),
            "compaction summary must preserve deterministic recent failure: {summary}"
        );
    }
}
