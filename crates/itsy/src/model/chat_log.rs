//! Raw per-call chat-completion logging.
//!
//! Captures the full request body + full response JSON for every chat
//! call. The response includes whatever the upstream model emits
//! verbatim — `reasoning_content`, `<think>...</think>` blocks inside
//! `content`, finish_reason, usage stats — so we can actually inspect
//! what the model was doing instead of guessing from the parsed summary.
//!
//! Output goes to the always-on session log via `session_log::log`. One
//! `[chat] {compact-json}` line per call. Same file as everything else
//! (tool events, errors, etc.), so a single grep over the session log
//! gives you the full picture.
//!
//! Disable with `[traces].disable = true`.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Persist one request/response pair as a single JSON line in the session
/// log. Best-effort — failure to serialise is logged once to stderr and
/// otherwise ignored.
pub fn record(request: &Value, response: &Value, attempt: u32) {
    if crate::settings::get().traces_disable {
        return;
    }
    let n = CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ").to_string();
    let body = build_redacted_entry(n, &ts, request, response, attempt);
    match serde_json::to_string(&body) {
        Ok(line) => crate::session_log::log(&format!("[chat] {line}")),
        Err(e) => {
            static WARNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if WARNED.set(()).is_ok() && !crate::fullscreen::is_active() {
                eprintln!("[chat-log] failed to serialise call #{n}: {e}");
            }
        }
    }
}

fn build_redacted_entry(
    n: u64,
    ts: &str,
    request: &Value,
    response: &Value,
    attempt: u32,
) -> Value {
    json!({
        "n": n,
        "timestamp": ts,
        "attempt": attempt,
        "request": crate::security::redact_value(request),
        "response": crate::security::redact_value(response),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_log_entry_redacts_secrets_in_request_and_response() {
        let req = json!({
            "api_key": "sk-proj-1234567890abcdefghijklmnop",
            "messages": [{"role": "user", "content": "token is ghp_1234567890abcdefghijklmnopqrstuvwxyz"}]
        });
        let resp = json!({
            "choices": [{"message": {"content": "Bearer abcdefghijklmnopqrstuvwxyz123456"}}]
        });
        let entry = build_redacted_entry(1, "2026-01-01T00:00:00Z", &req, &resp, 1);
        let serialized = serde_json::to_string(&entry).unwrap();
        assert!(!serialized.contains("sk-proj-1234567890"));
        assert!(!serialized.contains("ghp_1234567890"));
        assert!(!serialized.contains("abcdefghijklmnopqrstuvwxyz123456"));
        assert!(serialized.contains("[REDACTED"));
    }
}
