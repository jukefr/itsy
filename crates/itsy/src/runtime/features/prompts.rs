//! Features-layer prompt dispatcher — ported from
//! upstream JS `features/prompts.js`. Self-contained: uses env config +
//! direct OpenAI-compatible HTTP, with an in-memory TTL cache. The 9 prompts
//! here back the per-feature modules under
//! [`crate::runtime::features`] (`repair`, `summarize`, `clarify`, …).

use std::collections::HashMap;
use std::env;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use parking_lot::Mutex;
use reqwest::header::HeaderMap;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const VERIFY_AND_FIX: &str = include_str!("../../assets/prompts/verify_and_fix.txt");
pub const ERROR_DIAGNOSIS: &str = include_str!("../../assets/prompts/error_diagnosis.txt");

// ─── Config helpers (reads global Settings, falls back to env for tests) ────

fn base_url() -> String {
    let from_settings = crate::settings::get().base_url.clone();
    let raw = if !from_settings.trim().is_empty() {
        from_settings
    } else {
        env::var("ITSY_BASE_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| env::var("OLLAMA_HOST").ok().map(|h| format!("{h}/v1")))
            .unwrap_or_else(|| "http://localhost:1234/v1".to_string())
    };
    crate::config::normalize_base_url(&raw)
}

fn model_name() -> Option<String> {
    let from_settings = crate::settings::get().model_name.clone();
    if !from_settings.trim().is_empty() {
        return Some(from_settings);
    }
    env::var("ITSY_MODEL").ok().filter(|s| !s.is_empty())
}

fn build_headers(api_key: Option<&str>, base_url: &str) -> HeaderMap {
    crate::config::build_auth_headers_for(api_key, base_url)
}

static HTTP_CLIENT: once_cell::sync::Lazy<reqwest::Client> = once_cell::sync::Lazy::new(|| {
    reqwest::Client::builder()
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
});

const MAX_CACHE_ENTRIES: usize = 256;

fn apply_helper_body_fields(body: &mut Value, base_url: &str, model: &str) {
    let url_lower = base_url.to_ascii_lowercase();
    let model_lower = model.to_ascii_lowercase();
    let is_openai_reasoning = url_lower.contains("api.openai.com")
        && (model_lower.starts_with("o1")
            || model_lower.starts_with("o3")
            || model_lower.starts_with("o4")
            || model_lower.starts_with("gpt-5")
            || model_lower.contains("/o1")
            || model_lower.contains("/o3")
            || model_lower.contains("/o4"));
    if is_openai_reasoning {
        body["max_completion_tokens"] = json!(512);
    } else {
        body["temperature"] = json!(0.1);
        body["max_tokens"] = json!(512);
    }
    // Disable thinking on tiny 1-line helper calls so reasoning models don't
    // burn the entire 512-token cap on scratchpad before answering.
    crate::model::thinking_budget::apply_thinking_budget(body, base_url, 0, true);
}

// ─── In-memory cache (sha256(name + rendered) → value with TTL) ─────────────

struct CacheEntry {
    value: String,
    expires: Instant,
}

static CACHE: once_cell::sync::Lazy<Mutex<HashMap<String, CacheEntry>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

fn cache_get(key: &str) -> Option<String> {
    let mut g = CACHE.lock();
    if let Some(entry) = g.get(key) {
        if Instant::now() < entry.expires {
            return Some(entry.value.clone());
        }
        g.remove(key);
    }
    None
}

fn cache_put(key: String, value: String, ttl: Duration) {
    let now = Instant::now();
    let mut g = CACHE.lock();
    if g.len() >= MAX_CACHE_ENTRIES {
        g.retain(|_, entry| now < entry.expires);
    }
    if g.len() >= MAX_CACHE_ENTRIES && !g.contains_key(&key) {
        if let Some(oldest_key) = g
            .iter()
            .min_by_key(|(_, entry)| entry.expires)
            .map(|(k, _)| k.clone())
        {
            g.remove(&oldest_key);
        }
    }
    g.insert(key, CacheEntry { value, expires: now + ttl });
}

fn derive_key(name: &str, rendered: &str) -> String {
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(b":");
    h.update(rendered.as_bytes());
    let hex = format!("{:x}", h.finalize());
    hex[..32].to_string()
}

// ─── Templates ──────────────────────────────────────────────────────────────

fn render(name: &str, input: &Value) -> Result<String> {
    let s = |k: &str| input.get(k).and_then(|v| v.as_str()).unwrap_or_default().to_string();
    let n = |k: &str| input.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
    Ok(match name {
        "repair_tool_call" => format!(
            "The following tool call failed. Fix the JSON and return ONLY the corrected JSON tool call arguments.\n\nOriginal call: {}\nError: {}\nTool schema: {}\n\nReturn ONLY valid JSON.",
            s("original_call"), s("error"), s("tool_schema")
        ),
        "summarize_file" => format!(
            "Summarize this {} file to function signatures and key logic. Be concise, max {} tokens.\n\n{}",
            s("file_path"), n("target_tokens"), s("content")
        ),
        "validate_edit" => format!(
            "Review this edit to {}. Task was: {}. Does the code look correct? Reply with 'ok' if it looks good, or describe any issues.\n\n{}",
            s("file_path"), s("original_task"), s("content")
        ),
        "intent_clarifier" => {
            let msg: String = s("user_message").replace('"', "\\\"").chars().take(300).collect();
            format!(
                "Is this coding task request clear enough to act on, or is it too vague?\n\nA request is VAGUE if it lacks a specific target (e.g. \"fix it\", \"make it better\", \"do the thing\").\nA request is CLEAR if it specifies what to do, even if brief (e.g. \"run tests\", \"fix the null check in auth.js\", \"add logging\").\n\nReply with ONLY one word: \"clear\" or \"vague\"\n\nRequest: \"{msg}\""
            )
        }
        "commit_message" => {
            let task: String = s("task").chars().take(200).collect();
            let files: String = s("changed_files").chars().take(300).collect();
            format!(
                "Generate a git commit message for this change.\n\nTask: {task}\nChanged files: {files}\n\nRules:\n- Start with a type: feat|fix|docs|refactor|test|chore|style\n- Format: type: short description (under 72 chars total)\n- No period at end, no quotes\n- Be specific about what changed\n\nReply with ONLY the commit message, nothing else."
            )
        }
        "error_diagnosis" => {
            let stderr_trunc: String = s("stderr").chars().take(1500).collect();
            format!(
                "Analyze this command failure.\n\nCommand: {}\nExit code: {}\nOutput:\n{stderr_trunc}\n\nReturn JSON only: {{\"type\":\"syntax|runtime|permission|notfound|timeout|unknown\",\"file\":\"<path or null>\",\"line\":<number or null>,\"suggestion\":\"<one line fix>\"}}",
                s("command"), s("exit_code")
            )
        }
        "decompose_task" => {
            let task: String = s("task").chars().take(300).collect();
            let errs: String = s("errors").chars().take(500).collect();
            let ctx: String = s("file_context").chars().take(1000).collect();
            format!(
                "A coding task has failed after multiple attempts. Suggest a decomposition strategy.\n\nTask: {task}\nErrors: {errs}\nFile context: {ctx}\n\nReturn JSON: {{\"strategy\":\"split_file|one_error_at_a_time|rewrite_section|extract_function\",\"reason\":\"<why>\",\"instruction\":\"<2-3 sentence instruction for the model>\"}}"
            )
        }
        other => return Err(anyhow!("Unknown prompt: {other}")),
    })
}

fn ttl_for(name: &str) -> Duration {
    match name {
        "summarize_file" => Duration::from_secs(3600),
        "intent_clarifier" => Duration::from_secs(1800),
        "commit_message" => Duration::from_secs(3600),
        "error_diagnosis" => Duration::from_secs(300),
        "decompose_task" => Duration::from_secs(300),
        _ => Duration::from_secs(600),
    }
}

fn timeout_for(name: &str) -> Duration {
    Duration::from_millis(if name == "repair_tool_call" { 15_000 } else { 20_000 })
}

// ─── Chat call ──────────────────────────────────────────────────────────────

async fn chat_with_endpoint(
    rendered: &str,
    model: &str,
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<String> {
    let normalized = crate::config::normalize_base_url(base_url);
    crate::runtime::providers::ssrf_guard::assert_endpoint_allowed(&normalized)
        .map_err(|e| anyhow!(e))?;
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": rendered}],
    });
    apply_helper_body_fields(&mut body, &normalized, model);
    let url = format!("{normalized}/chat/completions");
    let display_base = crate::config::redact_url_credentials(&normalized);
    let display_url = crate::config::redact_url_credentials(&url);
    let res = HTTP_CLIENT
        .post(&url)
        .timeout(timeout)
        .headers(build_headers(api_key, &normalized))
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            let msg = crate::security::redact_string(&e.to_string())
                .replace(&url, &display_url)
                .replace(&normalized, &display_base);
            anyhow!("POST {display_url}: {msg}")
        })?;
    if !res.status().is_success() {
        let status = res.status().as_u16();
        let text = crate::security::redact_string(&res.text().await.unwrap_or_default());
        return Err(anyhow!(
            "API {status}: {}",
            crate::security::truncate_utf8(&text, 200)
        ));
    }
    let data: Value = res.json().await.with_context(|| format!("decode response from {display_url}"))?;
    let content = data
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("Empty response from model"))?
        .to_string();
    Ok(content)
}

async fn chat(rendered: &str, timeout: Duration) -> Result<String> {
    let base = base_url();
    let model = model_name().ok_or_else(|| anyhow!("No model configured — cannot call helper prompt"))?;
    let api_key = crate::settings::get().api_key.clone();
    chat_with_endpoint(rendered, &model, &base, api_key.as_deref(), timeout).await
}

// ─── Public dispatcher ──────────────────────────────────────────────────────

/// Dispatch a features-layer prompt by name. Returns the raw string response.
/// Caches on a sha256(name + rendered) key with per-prompt TTL.
pub async fn call_prompt(name: &str, input: Value) -> Result<String> {
    let rendered = render(name, &input)?;
    let key = derive_key(name, &rendered);
    if let Some(hit) = cache_get(&key) {
        return Ok(hit);
    }
    let value = chat(&rendered, timeout_for(name)).await?;
    cache_put(key, value.clone(), ttl_for(name));
    Ok(value)
}

/// Like `call_prompt` but uses an explicit model name and base URL instead of
/// reading from env vars. Used by validate_edits when a second-opinion model
/// is configured.
pub async fn call_prompt_with_endpoint(
    name: &str,
    input: Value,
    model: &str,
    base_url: &str,
) -> Result<String> {
    let api_key = {
        let s = crate::settings::get();
        if crate::config::same_endpoint_origin(base_url, &s.base_url) {
            s.api_key.clone()
        } else {
            None
        }
    };
    call_prompt_with_endpoint_and_key(name, input, model, base_url, api_key.as_deref()).await
}

/// Like [`call_prompt_with_endpoint`] with an explicit optional API key.
pub async fn call_prompt_with_endpoint_and_key(
    name: &str,
    input: Value,
    model: &str,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<String> {
    let rendered = render(name, &input)?;
    let normalized = crate::config::normalize_base_url(base_url);
    let cache_key = derive_key(&format!("{name}:{model}:{normalized}"), &rendered);
    if let Some(hit) = cache_get(&cache_key) {
        return Ok(hit);
    }
    let content = chat_with_endpoint(&rendered, model, &normalized, api_key, timeout_for(name)).await?;
    cache_put(cache_key, content.clone(), ttl_for(name));
    Ok(content)
}

pub fn known_prompts() -> &'static [&'static str] {
    &[
        "repair_tool_call",
        "summarize_file",
        "validate_edit",
        "intent_clarifier",
        "commit_message",
        "error_diagnosis",
        "decompose_task",
    ]
}

// ─── Helpers shared by the runtime::features::* prompt modules ──────────────

/// Truncate `s` to at most `n` bytes, respecting UTF-8 char boundaries.
pub(crate) fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        return s.to_string();
    }
    let mut end = n;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

/// Strip surrounding markdown code fences (```` ```json … ``` ````,
/// ```` ```JSON … ``` ````, or ```` ``` … ``` ````) from a model response.
pub(crate) fn strip_fences(s: &str) -> String {
    let trimmed = s.trim();
    let body = if let Some(rest) = trimmed.strip_prefix("```") {
        // Strip optional language info-string up to the first newline (e.g.
        // `json`, `JSON`, `jsonc`), without eating inline `{...}` JSON.
        if let Some(nl) = rest.find('\n') {
            let info = rest[..nl].trim();
            if info
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '+')
            {
                &rest[nl + 1..]
            } else {
                rest
            }
        } else {
            rest
        }
    } else {
        trimmed
    };
    body.trim().trim_end_matches("```").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// All known prompt names render successfully with empty input.
    /// Anti-regression: a new prompt added to `known_prompts` but not to `render`
    /// would fall through to the Err arm — catch that immediately.
    #[test]
    fn every_known_prompt_renders() {
        for name in known_prompts() {
            let r = render(name, &json!({}));
            assert!(r.is_ok(), "known prompt {name} must render, got {:?}", r);
        }
    }

    /// Unknown prompt returns Err — never silently produces an empty prompt.
    #[test]
    fn unknown_prompt_returns_error() {
        let r = render("nonexistent_xyz", &json!({}));
        assert!(r.is_err());
        assert!(r.unwrap_err().to_string().contains("Unknown prompt"));
    }

    /// `summarize_file` interpolates the file path, content, and target token cap.
    #[test]
    fn summarize_file_includes_inputs() {
        let r = render("summarize_file", &json!({
            "file_path": "src/foo.rs",
            "target_tokens": 1000,
            "content": "fn foo() {}"
        })).unwrap();
        assert!(r.contains("src/foo.rs"));
        assert!(r.contains("1000"));
        assert!(r.contains("fn foo() {}"));
    }

    /// `repair_tool_call` instructs the model to return only corrected JSON.
    #[test]
    fn repair_tool_call_demands_json_only() {
        let r = render("repair_tool_call", &json!({
            "original_call": "bad json",
            "error": "missing brace",
            "tool_schema": "{}"
        })).unwrap();
        assert!(r.contains("Return ONLY valid JSON"),
            "must instruct JSON-only reply");
    }

    /// `intent_clarifier` truncates very long user messages to ~300 chars.
    /// (The prompt template itself may include the letter 'x' a couple times.)
    #[test]
    fn intent_clarifier_truncates_message() {
        let huge_msg = "x".repeat(2000);
        let r = render("intent_clarifier", &json!({"user_message": huge_msg})).unwrap();
        let xs = r.matches('x').count();
        // 300 from user_message + maybe a couple stray 'x' in the prompt template.
        assert!(xs <= 305, "user_message must be capped near 300 chars; got {xs} xs");
        assert!(xs >= 300, "user_message should be 300 chars after truncation; got {xs}");
    }

    /// `commit_message` requires conventional-commit format.
    #[test]
    fn commit_message_specifies_conventional_format() {
        let r = render("commit_message", &json!({
            "task": "fix the bug",
            "changed_files": "a.rs, b.rs"
        })).unwrap();
        assert!(r.contains("feat|fix|docs"),
            "must enumerate the allowed conventional-commit types");
        assert!(r.contains("under 72 chars"),
            "must impose subject-line length limit");
    }

    /// `error_diagnosis` truncates very long stderr.
    #[test]
    fn error_diagnosis_truncates_stderr() {
        let huge = "X".repeat(5000);
        let r = render("error_diagnosis", &json!({
            "command": "cargo test",
            "exit_code": 1,
            "stderr": huge
        })).unwrap();
        let xs = r.matches('X').count();
        assert!(xs <= 1500, "stderr must be capped at 1500 chars; got {xs}");
        assert!(r.contains("syntax|runtime|permission"),
            "must enumerate diagnosis categories");
    }

    /// `decompose_task` lists the four known strategy types.
    #[test]
    fn decompose_task_lists_strategies() {
        let r = render("decompose_task", &json!({
            "task": "fix it", "errors": "x", "file_context": "y"
        })).unwrap();
        assert!(r.contains("split_file"));
        assert!(r.contains("one_error_at_a_time"));
        assert!(r.contains("rewrite_section"));
        assert!(r.contains("extract_function"));
    }

    // ── TTLs ────────────────────────────────────────────────────────────────

    /// `ttl_for` returns longer TTLs for stable prompts, shorter for volatile ones.
    #[test]
    fn ttl_ordering_reflects_volatility() {
        // Summarize/commit are stable — long TTL.
        assert!(ttl_for("summarize_file") >= Duration::from_secs(1800));
        assert!(ttl_for("commit_message") >= Duration::from_secs(1800));
        // Error diagnosis and decompose are volatile — short TTL.
        assert!(ttl_for("error_diagnosis") < Duration::from_secs(1800));
        // Unknown gets a sensible default (600s).
        assert_eq!(ttl_for("anything_else"), Duration::from_secs(600));
    }

    /// `timeout_for` gives repair_tool_call 15s, everything else 20s.
    #[test]
    fn repair_tool_call_has_tighter_timeout() {
        assert_eq!(timeout_for("repair_tool_call"), Duration::from_millis(15_000));
        assert_eq!(timeout_for("summarize_file"), Duration::from_millis(20_000));
        assert_eq!(timeout_for("other"), Duration::from_millis(20_000));
    }

    /// `derive_key` is stable for same name + rendered text, and differs for
    /// distinct inputs.
    #[test]
    fn derive_key_is_content_addressed() {
        let k1 = derive_key("p", "hello");
        let k2 = derive_key("p", "hello");
        let k3 = derive_key("p", "world");
        let k4 = derive_key("q", "hello");
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
    }

    /// `cache_put` then `cache_get` round-trips when not yet expired.
    #[test]
    fn cache_put_then_get_round_trips() {
        let key = format!("test-key-{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        cache_put(key.clone(), "value".into(), Duration::from_secs(60));
        assert_eq!(cache_get(&key).as_deref(), Some("value"));
    }

    /// Expired entries return None and don't surface stale data.
    #[test]
    fn cache_expired_entries_return_none() {
        let key = format!("expired-{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        cache_put(key.clone(), "stale".into(), Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(10));
        assert!(cache_get(&key).is_none(),
            "expired entry must NOT be returned");
    }

    // ── strip_fences ────────────────────────────────────────────────────────

    #[test]
    fn strip_fences_handles_json_fence() {
        assert_eq!(strip_fences("```json\n{\"a\":1}\n```"), "{\"a\":1}");
    }

    #[test]
    fn strip_fences_handles_bare_fence() {
        assert_eq!(strip_fences("```\ndata\n```"), "data");
    }

    #[test]
    fn strip_fences_passes_through_unfenced() {
        assert_eq!(strip_fences("plain text"), "plain text");
        assert_eq!(strip_fences("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn strip_fences_handles_empty() {
        assert_eq!(strip_fences(""), "");
        assert_eq!(strip_fences("   "), "");
    }

    // ── truncate ────────────────────────────────────────────────────────────

    #[test]
    fn truncate_short_strings_pass_through() {
        assert_eq!(truncate("hello", 10), "hello");
    }

    #[test]
    fn truncate_long_strings_cap_at_n() {
        let s = "x".repeat(100);
        assert_eq!(truncate(&s, 20).len(), 20);
    }

    #[test]
    fn truncate_respects_utf8_boundaries() {
        // 'é' is 2 bytes; cutting at 5 in "héllo" needs to land on a char boundary.
        let r = truncate("héllo wörld", 5);
        assert!(r.len() <= 5);
        assert!(r.chars().count() > 0);
    }

    #[test]
    fn cache_evicts_expired_and_enforces_max_entries() {
        let prefix = format!(
            "cap-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        for i in 0..(MAX_CACHE_ENTRIES + 40) {
            cache_put(format!("{prefix}-{i}"), format!("v{i}"), Duration::from_secs(60));
        }
        assert!(
            CACHE.lock().len() <= MAX_CACHE_ENTRIES,
            "prompt cache must stay bounded at <= {MAX_CACHE_ENTRIES}; got {}",
            CACHE.lock().len()
        );
    }

    #[tokio::test]
    async fn call_prompt_with_endpoint_checks_ssrf_and_redacts_errors() {
        // Metadata endpoint with embedded credentials must be rejected and redacted.
        let blocked = call_prompt_with_endpoint(
            "intent_clarifier",
            json!({"user_message": "fix it"}),
            "m",
            "http://alice:supersecret@169.254.169.254/v1",
        )
        .await;
        let blocked_err = blocked.unwrap_err().to_string();
        assert!(
            !blocked_err.contains("supersecret"),
            "credentials in rejected endpoint URL must be redacted; got: {blocked_err}"
        );

        // Error response containing a secret token must be redacted, and
        // schemeless localhost endpoint must be normalized.
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(
                wiremock::ResponseTemplate::new(500)
                    .set_body_string("upstream leaked sk-proj-abcdefghijklmnopqrstuvwxyz123456"),
            )
            .mount(&server)
            .await;

        let schemeless = server.uri().trim_start_matches("http://").to_string();
        let err = call_prompt_with_endpoint_and_key(
            "intent_clarifier",
            json!({"user_message": "unique-redaction-check"}),
            "mock-model",
            &schemeless,
            Some("test-key"),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("API 500"), "expected 500 error, got: {err}");
        assert!(
            !err.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"),
            "secret in API error body must be redacted; got: {err}"
        );
    }

    #[test]
    fn strip_fences_handles_uppercase_and_various_lang_tags() {
        assert_eq!(strip_fences("```JSON\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fences("```jsonc\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fences("```\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fences("```{\"a\":1}```"), "{\"a\":1}");
        assert_eq!(strip_fences("  {\"a\":1}  "), "{\"a\":1}");
    }
}
