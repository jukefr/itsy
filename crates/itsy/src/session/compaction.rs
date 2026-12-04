//! Context compaction and mid-turn eviction.
//!
//! These functions manage the conversation history budget during an agent turn.
//! [`maybe_compact`] trims oldest non-system messages between turns.
//! [`mid_turn_evict`] truncates large arguments and evicts tool results mid-turn.

use serde_json::{json, Value};

use crate::session::tokens::estimate_history_tokens;

/// Build a compact digest of dropped conversation messages so the model retains
/// earlier goals and decisions after compaction.
fn build_compact_summary(dropped: &[Value], header: &str) -> String {
    let mut lines = vec![format!("[Compressed context: {header}]")];
    let mut kept_bullets = 0usize;
    for msg in dropped {
        if kept_bullets >= 12 {
            break;
        }
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let raw = match msg.get("content") {
            Some(Value::String(s)) => s.trim(),
            _ => "",
        };
        if raw.is_empty() {
            continue;
        }
        if role == "user" || role == "assistant" {
            let one_line: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            let snippet = crate::security::truncate_utf8(&one_line, 110);
            let label = if role == "user" { "User" } else { "Assistant" };
            lines.push(format!("- {label}: {snippet}"));
            kept_bullets += 1;
        }
    }
    lines.join("\n")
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

/// Mid-turn eviction: truncate large arguments in old assistant messages and
/// replace tool results with stubs. JS lines 786-863.
pub fn mid_turn_evict(history: &mut [Value]) -> u32 {
    let s = crate::settings::get();
    let max_budget = (s.detected_window as f64) * 0.6;
    if (estimate_history_tokens(history) as f64) <= max_budget {
        return 0;
    }
    // Find last assistant index with tool_calls — we won't touch that one.
    let last_assistant_idx = history
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("tool_calls").is_some())
        .map(|(i, _)| i)
        .next_back()
        .unwrap_or(0);
    // First pass: truncate huge args in older assistant tool_calls.
    for m in history.iter_mut().take(last_assistant_idx) {
        let Some(calls) = m.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for tc in calls.iter_mut() {
            let Some(args) = tc.pointer_mut("/function/arguments") else { continue };
            let Some(s) = args.as_str() else { continue };
            if s.len() <= 200 {
                continue;
            }
            let minimal = serde_json::from_str::<Value>(s)
                .ok()
                .and_then(|v| {
                    let obj = v.as_object()?;
                    let mut out = serde_json::Map::new();
                    for (k, v) in obj.iter() {
                        match v {
                            Value::String(s) if s.len() > 100 => {
                                out.insert(
                                    k.clone(),
                                    Value::String(format!("{}…", crate::security::truncate_utf8(s, 80))),
                                );
                            }
                            other => {
                                out.insert(k.clone(), other.clone());
                            }
                        }
                    }
                    Some(Value::Object(out).to_string())
                })
                .unwrap_or_else(|| "{}".into());
            *args = Value::String(minimal);
        }
    }
    // Second pass: evict tool results in the first half.
    let half = history.len() / 2;
    let mut evicted = 0u32;
    let mut i = 0;
    while i < half && i < history.len() {
        let role = history[i].get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "tool" {
            let content = history[i]
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            if !content.starts_with("[evicted:") {
                let approx = (content.len() / 4) as u64;
                history[i]["content"] = json!(format!("[evicted: {approx} tokens]"));
                evicted += 1;
            }
        }
        i += 1;
        if (estimate_history_tokens(history) as f64) <= max_budget * 0.7 {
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
}
