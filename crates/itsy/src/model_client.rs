//! Talks to OpenAI-compatible endpoints for
//! chat completions (non-streaming) and streaming final responses, plus the
//! per-file `runValidation` helper.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use futures::StreamExt;
use once_cell::sync::Lazy;
use serde::Serialize;
use serde_json::{json, Value};

static HTTP_CLIENT: Lazy<reqwest::Client> = Lazy::new(|| {
    reqwest::Client::builder()
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
});

use crate::config::build_auth_headers_for;
use crate::governor::early_stop::EarlyStopDetector;
use crate::session::images::{extract_images, format_images_for_api, model_supports_vision};
use crate::Config;

pub struct ChatContext<'a> {
    pub model_name: &'a str,
    pub base_url: &'a str,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub temp_adapt: bool,
    pub conversation: &'a [Value],
    pub tools: Vec<Value>,
    pub current_task_type: Option<&'a str>,
    pub system_prompt: String,
    pub force_disable_thinking: bool,
    /// Optional one-shot temperature override (e.g. elevated temperature on
    /// stuck-loop recovery to break greedy repetition attractors).
    pub temperature_override: Option<f64>,
}

/// Emit diagnostic/error text to stderr only when the fullscreen Ratatui TUI
/// does NOT own the terminal (otherwise raw stderr bytes bleed over the UI).
fn emit_client_stderr(msg: &str) {
    crate::session_log::log(msg);
    if !crate::fullscreen::is_active() {
        eprintln!("{msg}");
    }
}

/// Strip internal UI metadata and prior-turn reasoning fields before sending
/// conversation history back to an OpenAI-compatible API.
///
/// Providers such as DeepSeek reject `reasoning_content` in input messages with
/// HTTP 400, `_itsy_thinking_blocks` is internal to the TUI, and re-injecting
/// prior turns' raw `reasoning` into Qwen3/MiMo/Ollama chat templates wastes
/// context tokens and induces repetition loops.
pub fn sanitize_outgoing_message(msg: &Value) -> Value {
    let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
    if role != "assistant" {
        return msg.clone();
    }
    let Some(obj) = msg.as_object() else {
        return msg.clone();
    };
    if !obj.contains_key("_itsy_thinking_blocks")
        && !obj.contains_key("reasoning")
        && !obj.contains_key("reasoning_content")
    {
        return msg.clone();
    }
    let mut cleaned = obj.clone();
    cleaned.remove("_itsy_thinking_blocks");
    cleaned.remove("reasoning");
    cleaned.remove("reasoning_content");
    Value::Object(cleaned)
}

/// Make a chat completion request (non-streaming, for tool use).
pub async fn chat_completion(ctx: &ChatContext<'_>) -> Option<Value> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let processed: Vec<Value> = ctx
        .conversation
        .iter()
        .map(|msg| {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if role != "user" {
                return sanitize_outgoing_message(msg);
            }
            let Some(content) = msg.get("content").and_then(|c| c.as_str()) else {
                return msg.clone();
            };
            let images = extract_images(content, &cwd);
            if images.is_empty() || !model_supports_vision(ctx.model_name) {
                return msg.clone();
            }
            let mut parts = vec![json!({"type": "text", "text": content})];
            parts.extend(format_images_for_api(&images));
            json!({"role": "user", "content": parts})
        })
        .collect();

    let mut messages = vec![json!({"role": "system", "content": ctx.system_prompt})];
    messages.extend(processed);
    let messages = consolidate_system_messages(messages);

    // Adaptive temperature: bumps with repair history if enabled.
    let temperature = if let Some(t) = ctx.temperature_override {
        t
    } else if ctx.temp_adapt {
        let task = ctx.current_task_type.unwrap_or("coding");
        crate::model::adaptive_temp::adaptive_temperature(task, 0)
    } else {
        0.1
    };

    // Provider-gated reasoning fields (Anthropic `thinking`, OpenAI
    // `reasoning_effort`, Qwen / llama.cpp `chat_template_kwargs`).
    let task = ctx.current_task_type.unwrap_or("coding");
    let last_user_len = ctx
        .conversation
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .map(|s| s.len())
        .unwrap_or(0);
    let tokens = crate::model::thinking_budget::thinking_budget(task, last_user_len);

    // max_tokens. Upstream uses a fixed 4096, but that's not enough
    // headroom for thinking models. With a thinking_budget of N, the
    // model can spend up to N tokens on reasoning; we need additional
    // room for the actual response (tool call args or text). +4096 gives
    // enough room for a write_file with a 200-line file (~3000 tokens).
    // +1024 was too tight — bench runs with --thinking-budget=8000 would
    // hit finish_reason:length mid-thinking, producing zero tool calls.
    // Non-thinking models: tokens=0 → max(0+4096, 4096) = 4096 (same as
    // upstream's fixed value).
    //
    // INTENTIONAL deviation from upstream: necessary for thinking
    // models like Qwen3; without it, the model overflows its budget
    // mid-thinking and returns empty content.
    let explicit_cap = crate::settings::get().max_output_tokens;
    let is_reasoning = crate::model::thinking_budget::is_reasoning_model(ctx.model_name);
    let max_tokens = if explicit_cap > 0 {
        explicit_cap
    } else if ctx.force_disable_thinking {
        4096
    } else {
        tokens.saturating_add(4096).max(if is_reasoning { 6144 } else { 4096 })
    };

    let url = format!("{}/chat/completions", ctx.base_url);

    let mut body = json!({
        "model": ctx.model_name,
        "messages": messages,
    });
    apply_token_and_temp_fields(&mut body, ctx.base_url, ctx.model_name, max_tokens, temperature);
    // INTENTIONAL: only include `tools` when the list is non-empty.
    // Qwen3 via llama-server interprets `"tools": []` as "tool use
    // enabled with no tools", which still triggers the tool-call
    // path in the chat template and causes the model to emit
    // `<tool_call>` XML even for conversational turns. Omitting
    // the key entirely disables tool use for those turns (e.g.
    // the `respond` routing category that handles greetings).
    if !ctx.tools.is_empty() {
        body["tools"] = json!(ctx.tools);
    }
    // INTENTIONAL: apply provider-gated reasoning fields (Anthropic
    // `thinking`, OpenAI `reasoning_effort`, llama.cpp
    // `chat_template_kwargs`). Required for Qwen3-style thinking
    // models; upstream JS doesn't have this because its target
    // providers (Anthropic/OpenAI) handle it differently.
    crate::model::thinking_budget::apply_thinking_budget(
        &mut body,
        ctx.base_url,
        tokens,
        /* disable = */ ctx.force_disable_thinking,
    );

    // For reasoning models, stream SSE internally so runaway thinking spirals
    // AND repetitive output/tool-arg degeneration loops can be aborted
    // client-side (closing the socket to cancel local GPU inference immediately)
    // instead of burning all `max_tokens` waiting for `finish_reason=length`.
    // Non-SSE JSON responses are still parsed transparently.
    let use_sse_stream = tokens > 0 && is_reasoning;
    let reasoning_char_cap = if use_sse_stream && !ctx.force_disable_thinking {
        compute_reasoning_char_cap(tokens, max_tokens)
    } else {
        0
    };
    if use_sse_stream {
        body["stream"] = json!(true);
        let url_lower = ctx.base_url.to_ascii_lowercase();
        if !url_lower.contains("anthropic.com") && !url_lower.contains("claude") {
            body["stream_options"] = json!({"include_usage": true});
        }
    }

    // Retry transient server/rate-limit errors (429, 5xx) up to 2 times and
    // transient transport errors once. Permanent client errors (400/401/403/404)
    // fail immediately without wasting backoff time.
    const MAX_TRANSIENT_RETRIES: u32 = 2;
    let mut attempt: u32 = 0;
    let mut net_retries: u32 = 0;
    let mut length_retried = false;
    let mut output_loop_retried = false;
    let mut thinking_overflowed = false;
    loop {
        attempt += 1;
        let res = match HTTP_CLIENT
            .post(&url)
            .timeout(ctx.timeout)
            .headers(build_auth_headers_for(ctx.api_key.as_deref(), ctx.base_url))
            .json(&body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                if net_retries < MAX_TRANSIENT_RETRIES
                    && (e.is_timeout() || e.is_connect() || e.is_request())
                {
                    net_retries += 1;
                    let backoff_ms = if net_retries == 1 { 500 } else { 1500 };
                    crate::runtime::logger::debug(
                        "model_client",
                        &format!(
                            "transient transport error ({e}), retry {net_retries}/{MAX_TRANSIENT_RETRIES} in {backoff_ms}ms"
                        ),
                    );
                    tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                    continue;
                }
                emit_client_stderr(&format!("  \x1b[31m✗ {e}\x1b[0m"));
                return None;
            }
        };

        if !res.status().is_success() {
            let status = res.status().as_u16();
            let retry_after_ms = res
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|secs| secs.min(5) * 1000);
            let text = res.text().await.unwrap_or_default();
            let is_transient = status == 429 || (500..600).contains(&status);
            if is_transient && attempt <= MAX_TRANSIENT_RETRIES {
                // If a local server aborts generation due to token repetition
                // (e.g. Ollama's "prediction aborted, token repeat limit reached"),
                // raise temperature on retry so sampling escapes the same loop.
                if text.to_ascii_lowercase().contains("repeat") {
                    if let Some(temp) = body.get("temperature").and_then(|v| v.as_f64()) {
                        let bumped = (temp + 0.3).min(0.9);
                        body["temperature"] = json!(bumped);
                    }
                }
                let backoff_ms = retry_after_ms.unwrap_or(if attempt == 1 { 500 } else { 1500 });
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                continue;
            }
            let redacted = crate::security::redact_string(&text);
            emit_client_stderr(&format!(
                "  \x1b[31m✗ API error {status}: {}\x1b[0m",
                crate::security::truncate_utf8(&redacted, 200)
            ));
            return None;
        }

        let requested_stream = body.get("stream") == Some(&json!(true));
        let ct_lower = res
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| ct.to_ascii_lowercase())
            .unwrap_or_default();
        let is_sse_resp = ct_lower.contains("text/event-stream")
            || (requested_stream && !ct_lower.contains("application/json"));

        let mut value: Value = if is_sse_resp {
            let cap = if length_retried { 0 } else { reasoning_char_cap };
            let detect_output_loop = !output_loop_retried;
            match read_sse_completion(res, &body, ctx.model_name, cap, detect_output_loop, &mut |_| {}).await {
                Some(SseCompletion::Complete(v)) => v,
                Some(SseCompletion::ThinkingBudgetExceeded {
                    reasoning_chars,
                    is_looping,
                    partial_reasoning,
                }) if !length_retried => {
                    length_retried = true;
                    thinking_overflowed = true;
                    let label = if is_looping {
                        "thinking degeneration loop detected"
                    } else {
                        "thinking exceeded budget"
                    };
                    emit_client_stderr(&format!(
                        "  \x1b[33m⚠ {label} (~{} tokens with no output) — \
                         retrying with thinking disabled\x1b[0m",
                        reasoning_chars / 4
                    ));
                    let carry = (!is_looping).then_some(partial_reasoning.as_str());
                    prepare_thinking_disabled_retry(&mut body, ctx.base_url, tokens, true, carry);
                    continue;
                }
                Some(SseCompletion::StalledStream { elapsed_secs }) if !length_retried => {
                    length_retried = true;
                    emit_client_stderr(&format!(
                        "  \x1b[33m⚠ stream stalled for {elapsed_secs}s with no output — \
                         retrying with thinking disabled\x1b[0m"
                    ));
                    prepare_thinking_disabled_retry(&mut body, ctx.base_url, tokens, false, None);
                    continue;
                }
                Some(SseCompletion::OutputLoopDetected { chars }) if !output_loop_retried => {
                    output_loop_retried = true;
                    emit_client_stderr(&format!(
                        "  \x1b[33m⚠ output degeneration loop detected (~{} tokens) — \
                         retrying at higher temperature\x1b[0m",
                        chars / 4
                    ));
                    prepare_output_loop_retry(&mut body, ctx.base_url, tokens);
                    continue;
                }
                _ => return None,
            }
        } else {
            res.json().await.ok()?
        };

        // INTENTIONAL: persist raw request + response for inspection.
        // No behaviour change; just observability.
        crate::model::chat_log::record(&body, &value, attempt);

        // If the model was cut off mid-thinking (finish_reason=length),
        // retry once with thinking disabled so it gets a real response out.
        // This happens when max_tokens is tight relative to the thinking budget.
        let finish_reason = value
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if finish_reason == "length"
            && tokens > 0
            && !ctx.force_disable_thinking
            && !length_retried
        {
            length_retried = true;
            thinking_overflowed = true;
            emit_client_stderr(
                "  \x1b[33m⚠ finish_reason=length with thinking enabled — \
                 retrying with thinking disabled\x1b[0m",
            );
            let partial = value
                .pointer("/choices/0/message/reasoning_content")
                .or_else(|| value.pointer("/choices/0/message/reasoning"))
                .and_then(|v| v.as_str())
                .filter(|r| !reasoning_is_looping(r));
            prepare_thinking_disabled_retry(&mut body, ctx.base_url, tokens, true, partial);
            continue;
        }

        // Log thinking token usage so we can verify the budget cap is honored.
        // llama-server puts thinking in reasoning_content (not completion_tokens_details).
        {
            let completion = value
                .pointer("/usage/completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let thinking_chars = value
                .pointer("/choices/0/message/reasoning_content")
                .or_else(|| value.pointer("/choices/0/message/reasoning"))
                .and_then(|v| v.as_str())
                .map(|s| s.len())
                .unwrap_or(0);
            if thinking_chars > 0 {
                let thinking_est = thinking_chars / 4; // rough chars-to-tokens estimate
                emit_client_stderr(&format!(
                    "  \x1b[90m[tokens] completion={completion} thinking~{thinking_est} ({thinking_chars}chars)\x1b[0m"
                ));
            }
        }

        // INTENTIONAL: Qwen3 models served via llama-server sometimes emit
        // tool calls as raw `<tool_call>` XML in the content field instead of
        // structured `tool_calls`. When that happens llama-server's OpenAI
        // adapter doesn't convert them. We normalise here as a fallback so
        // the rest of the harness never sees the raw XML.
        //
        // Also strip stray `<think>…</think>` / `</think>` fragments that
        // occasionally leak into the content field when the model interleaves
        // reasoning and response text.
        if let Some(msg) = value.pointer_mut("/choices/0/message") {
            extract_xml_tool_calls(msg);
            // Capture thinking blocks separately so the agent loop can surface
            // them in the TUI (Ctrl+T toggle) — they're stripped from
            // `content` for the model side regardless.
            let blocks = extract_think_blocks(msg);
            if !blocks.is_empty() {
                if let Some(obj) = msg.as_object_mut() {
                    obj.insert(
                        "_itsy_thinking_blocks".into(),
                        Value::Array(blocks.into_iter().map(Value::String).collect()),
                    );
                }
            }
            // Issue #49: promote final answers stuck in `reasoning_content`
            // ONLY on non-tool conversational turns (`ctx.tools.is_empty()`).
            // During active tool-calling turns, empty `content` + empty
            // `tool_calls` with only `reasoning_content` means the model
            // stalled in its scratchpad and forgot to call a tool — leaving
            // `content` empty lets the empty-response retry recover cleanly.
            if ctx.tools.is_empty() {
                recover_reasoning_answer(msg);
            }
        }

        if thinking_overflowed {
            value["_itsy_thinking_aborted"] = json!(true);
        }
        return Some(value);
    }
}

/// One stream event from [`chat_completion_streaming`]. Callers can update
/// the TUI in real time as each token arrives.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A visible text fragment (model's user-facing reply).
    Content(String),
    /// A reasoning / thinking fragment. Emitted both for:
    /// - provider-supplied `delta.reasoning_content` (Anthropic-style)
    /// - inline `<think>...</think>` blocks inside `delta.content`
    Thinking(String),
}

/// Streaming variant of [`chat_completion`] — emits per-token callbacks as
/// the model responds, and returns the same final `Value` shape so the
/// agent loop doesn't need branching. When the upstream fails or stream
/// is unsupported, this falls back to [`chat_completion`] internally.
///
/// `on_event` is called for every content / thinking chunk. Tool-call
/// chunks are accumulated silently and surfaced in the returned `Value`.
pub async fn chat_completion_streaming(
    ctx: &ChatContext<'_>,
    mut on_event: impl FnMut(StreamEvent),
) -> Option<Value> {
    // Build request body (same shape as chat_completion, with stream=true).
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let processed: Vec<Value> = ctx.conversation.iter().map(|msg| {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role != "user" { return sanitize_outgoing_message(msg); }
        let Some(content) = msg.get("content").and_then(|c| c.as_str()) else { return msg.clone(); };
        let images = extract_images(content, &cwd);
        if images.is_empty() || !model_supports_vision(ctx.model_name) { return msg.clone(); }
        let mut parts = vec![json!({"type": "text", "text": content})];
        parts.extend(format_images_for_api(&images));
        json!({"role": "user", "content": parts})
    }).collect();

    let mut messages = vec![json!({"role": "system", "content": ctx.system_prompt})];
    messages.extend(processed);
    let messages = consolidate_system_messages(messages);

    let temperature = if let Some(t) = ctx.temperature_override {
        t
    } else if ctx.temp_adapt {
        let task = ctx.current_task_type.unwrap_or("coding");
        crate::model::adaptive_temp::adaptive_temperature(task, 0)
    } else {
        0.1
    };
    let task = ctx.current_task_type.unwrap_or("coding");
    let last_user_len = ctx
        .conversation
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .map(|s| s.len())
        .unwrap_or(0);
    let tokens = crate::model::thinking_budget::thinking_budget(task, last_user_len);
    let explicit_cap = crate::settings::get().max_output_tokens;
    let is_reasoning = crate::model::thinking_budget::is_reasoning_model(ctx.model_name);
    let max_tokens = if explicit_cap > 0 {
        explicit_cap
    } else if ctx.force_disable_thinking {
        4096
    } else {
        tokens.saturating_add(4096).max(if is_reasoning { 6144 } else { 4096 })
    };

    let mut body = json!({
        "model": ctx.model_name,
        "messages": messages,
        "stream": true,
    });
    // Request token usage in the final SSE chunk so OpenAI-compatible servers
    // (Ollama, OpenAI, vLLM, LM Studio, llama.cpp) report live context size.
    let url_lower = ctx.base_url.to_ascii_lowercase();
    if !url_lower.contains("anthropic.com") && !url_lower.contains("claude") {
        body["stream_options"] = json!({"include_usage": true});
    }
    apply_token_and_temp_fields(&mut body, ctx.base_url, ctx.model_name, max_tokens, temperature);
    if !ctx.tools.is_empty() {
        body["tools"] = json!(ctx.tools);
    }
    crate::model::thinking_budget::apply_thinking_budget(
        &mut body, ctx.base_url, tokens, ctx.force_disable_thinking,
    );

    let reasoning_char_cap = if tokens > 0 && !ctx.force_disable_thinking && is_reasoning {
        compute_reasoning_char_cap(tokens, max_tokens)
    } else {
        0
    };

    let url = format!("{}/chat/completions", ctx.base_url);
    let mut thinking_retried = false;
    let mut output_loop_retried = false;
    let mut thinking_overflowed = false;

    let mut value = loop {
        let res = match HTTP_CLIENT
            .post(&url)
            .timeout(ctx.timeout)
            .headers(build_auth_headers_for(ctx.api_key.as_deref(), ctx.base_url))
            .json(&body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(_) => {
                return fallback_non_streaming(ctx, &mut on_event).await;
            }
        };
        if !res.status().is_success() {
            let status = res.status().as_u16();
            // Transient server/rate-limit errors or servers that reject `stream: true`
            // fall back cleanly to `chat_completion` (which includes transient retry).
            if status == 429 || (500..600).contains(&status) || matches!(status, 400 | 405 | 501) {
                return fallback_non_streaming(ctx, &mut on_event).await;
            }
            let text = res.text().await.unwrap_or_default();
            let redacted = crate::security::redact_string(&text);
            emit_client_stderr(&format!(
                "  \x1b[31m✗ API error {status}: {}\x1b[0m",
                crate::security::truncate_utf8(&redacted, 200)
            ));
            return None;
        }

        let cap = if thinking_retried { 0 } else { reasoning_char_cap };
        let detect_output_loop = !output_loop_retried;
        match read_sse_completion(res, &body, ctx.model_name, cap, detect_output_loop, &mut on_event).await {
            Some(SseCompletion::Complete(v)) => break v,
            Some(SseCompletion::ThinkingBudgetExceeded {
                reasoning_chars,
                is_looping,
                partial_reasoning,
            }) if !thinking_retried => {
                thinking_retried = true;
                thinking_overflowed = true;
                let label = if is_looping {
                    "thinking degeneration loop detected"
                } else {
                    "thinking exceeded budget"
                };
                emit_client_stderr(&format!(
                    "  \x1b[33m⚠ {label} (~{} tokens with no output) — \
                     retrying with thinking disabled\x1b[0m",
                    reasoning_chars / 4
                ));
                let carry = (!is_looping).then_some(partial_reasoning.as_str());
                prepare_thinking_disabled_retry(&mut body, ctx.base_url, tokens, false, carry);
                continue;
            }
            Some(SseCompletion::StalledStream { elapsed_secs }) if !thinking_retried => {
                thinking_retried = true;
                emit_client_stderr(&format!(
                    "  \x1b[33m⚠ stream stalled for {elapsed_secs}s with no output — \
                     retrying with thinking disabled\x1b[0m"
                ));
                prepare_thinking_disabled_retry(&mut body, ctx.base_url, tokens, false, None);
                continue;
            }
            Some(SseCompletion::OutputLoopDetected { chars }) if !output_loop_retried => {
                output_loop_retried = true;
                emit_client_stderr(&format!(
                    "  \x1b[33m⚠ output degeneration loop detected (~{} tokens) — \
                     retrying at higher temperature\x1b[0m",
                    chars / 4
                ));
                prepare_output_loop_retry(&mut body, ctx.base_url, tokens);
                continue;
            }
            _ => return None,
        }
    };

    // Same normalisation chat_completion does — handle Qwen3 XML tool calls
    // and promote final answers stuck in reasoning_content on non-tool turns.
    if let Some(msg) = value.pointer_mut("/choices/0/message") {
        extract_xml_tool_calls(msg);
        if ctx.tools.is_empty() && recover_reasoning_answer(msg) {
            if let Some(promoted) = msg.get("content").and_then(|v| v.as_str()) {
                on_event(StreamEvent::Content(promoted.to_string()));
            }
        }
    }

    let attempts = 1 + u32::from(thinking_retried) + u32::from(output_loop_retried);
    crate::model::chat_log::record(&body, &value, attempts);
    if thinking_overflowed {
        value["_itsy_thinking_aborted"] = json!(true);
    }
    Some(value)
}

/// Mutate an outgoing chat-completion request body for a one-shot retry after
/// thinking exceeded its budget or hit `finish_reason=length`.
///
/// Disables thinking, gently raises greedy temperatures to at least `0.3`
/// (only when the body already carries `temperature`, preserving endpoints
/// that forbid it), and appends a transient `[SYSTEM]` steer telling the model
/// not to repeat its immediately preceding tool call. When genuine non-looping
/// `partial_reasoning` is supplied, its concise tail is carried over inside
/// the transient steer so the retry executes the reasoning it just completed
/// instead of restarting cold.
fn prepare_thinking_disabled_retry(
    body: &mut Value,
    base_url: &str,
    tokens: u32,
    strip_stream: bool,
    partial_reasoning: Option<&str>,
) {
    if strip_stream {
        if let Some(obj) = body.as_object_mut() {
            obj.remove("stream");
            obj.remove("stream_options");
        }
    }
    crate::model::thinking_budget::apply_thinking_budget(
        body,
        base_url,
        tokens,
        /* disable = */ true,
    );
    if let Some(temp) = body.get("temperature").and_then(|v| v.as_f64()) {
        if temp < 0.35 {
            body["temperature"] = json!(0.35);
        }
    }
    cap_retry_max_tokens(body, 2560);
    if let Some(msgs) = body.get_mut("messages").and_then(|v| v.as_array_mut()) {
        let already_steered = msgs
            .last()
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .map(|s| s.starts_with("[SYSTEM]"))
            .unwrap_or(false);
        if !already_steered {
            let carryover = partial_reasoning
                .map(str::trim)
                .filter(|r| !r.is_empty() && has_lexical_variety(r.as_bytes()))
                .map(|r| {
                    let raw_tail = crate::security::tail_utf8(r, 1_500);
                    let clean_tail = if raw_tail.len() < r.len() {
                        raw_tail
                            .find('\n')
                            .or_else(|| raw_tail.find(' '))
                            .map(|idx| raw_tail[idx + 1..].trim())
                            .filter(|s| !s.is_empty())
                            .unwrap_or(raw_tail)
                    } else {
                        raw_tail
                    };
                    format!(
                        "\nHere is where your reasoning left off:\n<partial_reasoning>\n{clean_tail}\n</partial_reasoning>\n"
                    )
                })
                .unwrap_or_default();
            msgs.push(json!({
                "role": "user",
                "content": format!(
                    "[SYSTEM] Your internal reasoning exceeded the step budget before producing an action, so thinking is disabled for this retry.{carryover} Do NOT repeat your previous tool call. Take the next concrete step now (edit a file, run a different command, or give your final answer)."
                ),
            }));
        }
    }
}

/// Cap `max_tokens` / `max_completion_tokens` on a thinking-disabled retry so
/// a degenerate follow-up cannot burn 6k+ tokens.
fn cap_retry_max_tokens(body: &mut Value, ceiling: u64) {
    for key in ["max_tokens", "max_completion_tokens"] {
        if let Some(cur) = body.get(key).and_then(|v| v.as_u64()) {
            if cur > ceiling {
                body[key] = json!(ceiling);
            }
        }
    }
}

/// Mutate an outgoing request body for a streaming retry after visible content
/// or tool-call arguments entered a repetitive token degeneration loop.
/// Keeps `stream: true` active so the retry stays guarded, raises sampling
/// temperature to escape the greedy repetition attractor, and disables thinking.
fn prepare_output_loop_retry(body: &mut Value, base_url: &str, tokens: u32) {
    crate::model::thinking_budget::apply_thinking_budget(
        body,
        base_url,
        tokens,
        /* disable = */ true,
    );
    if let Some(temp) = body.get("temperature").and_then(|v| v.as_f64()) {
        let bumped = (temp + 0.45).clamp(0.6, 0.85);
        body["temperature"] = json!(bumped);
    }
    cap_retry_max_tokens(body, 2560);
    if let Some(msgs) = body.get_mut("messages").and_then(|v| v.as_array_mut()) {
        let already_steered = msgs
            .last()
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .map(|s| s.starts_with("[SYSTEM]"))
            .unwrap_or(false);
        if !already_steered {
            msgs.push(json!({
                "role": "user",
                "content": "[SYSTEM] Your previous generation entered a repetitive token loop and was aborted. Do NOT repeat the same pattern or command. Emit one clean, concise tool call or give your final answer.",
            }));
        }
    }
}

#[derive(Debug)]
enum SseCompletion {
    Complete(Value),
    ThinkingBudgetExceeded {
        reasoning_chars: usize,
        is_looping: bool,
        partial_reasoning: String,
    },
    StalledStream { elapsed_secs: u64 },
    OutputLoopDetected { chars: usize },
}

/// Return true if `bytes` contains at least `min_distinct` distinct
/// non-whitespace byte values.
fn has_distinct_non_ws(bytes: &[u8], min_distinct: usize) -> bool {
    let mut seen = [false; 256];
    let mut distinct = 0usize;
    for &b in bytes {
        if !b.is_ascii_whitespace() && !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
            if distinct >= min_distinct {
                return true;
            }
        }
    }
    false
}

/// Return true if `bytes` contains at least `min_distinct` distinct
/// ASCII alphabetic letters (case-insensitive). Filters out numeric arrays
/// (`0, 0, ...`), hex arrays (`0x00, ...`), binary escape padding (`\x00...`),
/// and Markdown table rules (`| --- |`).
fn has_distinct_ascii_alpha(bytes: &[u8], min_distinct: usize) -> bool {
    let mut seen = [false; 26];
    let mut distinct = 0usize;
    for &b in bytes {
        let lower = b.to_ascii_lowercase();
        if lower.is_ascii_lowercase() {
            let idx = (lower - b'a') as usize;
            if !seen[idx] {
                seen[idx] = true;
                distinct += 1;
                if distinct >= min_distinct {
                    return true;
                }
            }
        }
    }
    false
}

/// Return true if `bytes` contains at least 6 distinct non-whitespace ASCII/UTF-8
/// byte values (filtering out single-character runs, zero-padding, dashes, or
/// fixed-width record diagrams like `"000000..."` or `"    ..."`).
fn has_lexical_variety(bytes: &[u8]) -> bool {
    has_distinct_non_ws(bytes, 6)
}

/// Detect repetitive token degeneration in visible `content` or streamed
/// `tool_calls` arguments (e.g. `|port|port|port|port...` or a repeated
/// sentence/JSON key). Checks only the tail of `text` so it is O(1) per chunk
/// and avoids false positives on normal code, numeric/hex/null arrays,
/// Markdown tables, or whitespace/ASCII dividers.
fn output_is_degenerating(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n < 240 {
        return false;
    }
    // Short token loops (4..=31 bytes, e.g. `|port`, `,"x":1`): require at least
    // 12 contiguous back-to-back repeats spanning >= 240 bytes with >= 3 distinct
    // non-whitespace bytes and >= 2 distinct ASCII letters so numeric/hex/null
    // arrays (`0, 0, ...`, `0x00, ...`, `\x00...`), Markdown table rules
    // (`| --- |`), and short boolean/None lists never false-trigger.
    for win in 4..=31usize {
        let needed = 240usize.div_ceil(win).max(12);
        if n < win * needed {
            continue;
        }
        let unit = &bytes[n - win..n];
        if !has_distinct_non_ws(unit, 3) || !has_distinct_ascii_alpha(unit, 2) {
            continue;
        }
        let mut ok = true;
        for k in 2..=needed {
            if &bytes[n - k * win..n - (k - 1) * win] != unit {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    // Medium/long phrase loops (32..=160 bytes): >= 5 contiguous repeats spanning
    // >= 240 bytes with real lexical & alphabetic variety so 4 identical code or
    // table lines never false-trigger.
    for win in 32..=160usize {
        let needed = 240usize.div_ceil(win).max(5);
        if n < win * needed {
            continue;
        }
        let unit = &bytes[n - win..n];
        if !has_lexical_variety(unit) || !has_distinct_ascii_alpha(unit, 3) {
            continue;
        }
        let mut ok = true;
        for k in 2..=needed {
            if &bytes[n - k * win..n - (k - 1) * win] != unit {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// Compute the destructive client-side SSE reasoning abort ceiling (in bytes).
///
/// Unlike server-side soft budgets (which cleanly close `</think>` and preserve
/// the reasoning for the tool call), a client-side SSE abort discards the
/// partial reasoning and retries with thinking disabled. We allow ~1.5× the
/// soft `tokens` budget (floor 6,400 bytes ≈ 1,600 tokens, clamped below
/// `max_tokens * 3`) so genuine 1000–1500 token planning turns finish cleanly
/// without burning 40+ seconds on true runaways, while [`reasoning_is_looping`]
/// catches contiguous degeneration spirals as early as 2,000 bytes (~500 tokens).
fn compute_reasoning_char_cap(tokens: u32, max_tokens: u32) -> usize {
    let generous = (tokens as usize).saturating_mul(6).max(6_400);
    let max_safe = (max_tokens as usize).saturating_mul(3).max(6_400);
    generous.min(max_safe)
}

/// Count non-overlapping occurrences of `needle` inside `haystack`.
fn count_non_overlapping(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        if &haystack[i..i + needle.len()] == needle {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

/// Detect true degeneration loops inside reasoning text, catching both short
/// sentence loops and paragraph-length / prefix-varied loops (e.g. repeating a
/// 220-500 byte thought verbatim or alternating `"Wait, ..."` / `"Hmm, ..."`
/// around an identical 120+ byte core 3+ times), while avoiding false positives
/// when the model legitimately quotes a traceback or before/after code block
/// twice during analysis.
fn reasoning_is_looping(reasoning: &str) -> bool {
    if reasoning.len() < 1500 {
        return false;
    }
    let bytes = reasoning.as_bytes();
    let n = bytes.len();

    // Pass A: exact 3× contiguous tail repeat (32..=600 bytes).
    for win in 32..=600usize {
        if n < win * 3 {
            break;
        }
        let a = &bytes[n - win..n];
        let b = &bytes[n - 2 * win..n - win];
        let c = &bytes[n - 3 * win..n - 2 * win];
        if a == b && b == c && has_lexical_variety(a) {
            return true;
        }
    }

    // Pass B: exact 2× contiguous tail repeat for long paragraphs (220..=1200 bytes).
    for win in 220..=1200usize {
        if n < win * 2 {
            break;
        }
        let a = &bytes[n - win..n];
        let b = &bytes[n - 2 * win..n - win];
        if a == b && has_lexical_variety(a) && has_distinct_ascii_alpha(a, 8) {
            return true;
        }
    }

    // Pass C: non-contiguous / prefix-varied paragraph loops in the tail window.
    // Require 3× occurrences of a 120-byte lexical core in the last 2400 bytes
    // so quoting a traceback or code snippet twice (e.g. before vs after patch)
    // never false-triggers while 3× "Wait, ..." / "Hmm, ..." / "Actually, ..."
    // loops are still caught promptly.
    let tail2400 = &bytes[n.saturating_sub(2400)..n];
    for offset in [0usize, 50] {
        let end = n.saturating_sub(offset);
        if end < 120 {
            continue;
        }
        let anchor = &bytes[end - 120..end];
        if has_lexical_variety(anchor)
            && has_distinct_ascii_alpha(anchor, 8)
            && count_non_overlapping(tail2400, anchor) >= 3
        {
            return true;
        }
    }

    // Pass D: non-verbatim paraphrase loops & RLVR self-doubt spirals
    // ("Wait, ..." / "Actually, ..." / "Hmm, ..." spinning wheels without exact
    // 120-byte repetition). Uses 3-word shingle overlap between the preceding
    // ~1400 bytes and trailing ~1000 bytes plus backtracking-cue density.
    reasoning_trigram_collapse(reasoning)
}

fn fnv1a_word_trigram(a: &[u8], b: &[u8], c: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut h = OFFSET;
    for part in [a, b, c] {
        for &byte in part {
            h ^= byte.to_ascii_lowercase() as u64;
            h = h.wrapping_mul(PRIME);
        }
        h ^= 0xff;
        h = h.wrapping_mul(PRIME);
    }
    h
}

fn ascii_words(s: &str) -> Vec<&[u8]> {
    let bytes = s.as_bytes();
    let mut words = Vec::with_capacity(bytes.len() / 5);
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i > start {
            words.push(&bytes[start..i]);
        }
    }
    words
}

fn reasoning_trigram_collapse(reasoning: &str) -> bool {
    let n = reasoning.len();
    if n < 2_400 {
        return false;
    }
    let mut start = n - 2_400;
    while start < n && !reasoning.is_char_boundary(start) {
        start += 1;
    }
    let mut mid = n - 1_000;
    while mid < n && !reasoning.is_char_boundary(mid) {
        mid += 1;
    }
    if mid <= start || mid >= n {
        return false;
    }
    let prev = &reasoning[start..mid];
    let recent = &reasoning[mid..n];
    if !has_lexical_variety(recent.as_bytes()) || !has_distinct_ascii_alpha(recent.as_bytes(), 10) {
        return false;
    }
    let prev_words = ascii_words(prev);
    let recent_words = ascii_words(recent);
    if prev_words.len() < 3 || recent_words.len() < 52 {
        return false;
    }
    let mut prev_tris = std::collections::HashSet::with_capacity(prev_words.len());
    for w in prev_words.windows(3) {
        prev_tris.insert(fnv1a_word_trigram(w[0], w[1], w[2]));
    }
    let recent_total = recent_words.len() - 2;
    let hits = recent_words
        .windows(3)
        .filter(|w| prev_tris.contains(&fnv1a_word_trigram(w[0], w[1], w[2])))
        .count();
    let overlap = hits as f64 / recent_total as f64;
    if overlap >= 0.78 {
        return true;
    }
    if overlap >= 0.30 {
        let low = recent.to_ascii_lowercase();
        const BACKTRACK_CUES: &[&str] = &[
            "wait,",
            "wait.",
            "wait \u{2014}",
            "wait -",
            "actually,",
            "hmm,",
            "hmm.",
            "hold on",
            "let me check again",
            "let me double check",
            "let me double-check",
            "let me reconsider",
            "on second thought",
        ];
        let cue_count: usize = BACKTRACK_CUES
            .iter()
            .map(|cue| low.matches(cue).count())
            .sum();
        if cue_count >= 7 {
            return true;
        }
    }
    false
}

/// Consume an OpenAI-compatible SSE chat-completion response into a standard
/// `chat/completions` JSON Value. Aborts early with `ThinkingBudgetExceeded`
/// if pure reasoning exceeds `reasoning_char_cap` (or loops) with zero content
/// and zero tool calls.
async fn read_sse_completion(
    res: reqwest::Response,
    body: &Value,
    fallback_model: &str,
    reasoning_char_cap: usize,
    detect_output_loop: bool,
    on_event: &mut impl FnMut(StreamEvent),
) -> Option<SseCompletion> {
    const FIRST_CHUNK_STALL_SECS: u64 = 60;
    const MID_STREAM_STALL_SECS: u64 = 45;
    read_sse_completion_with_stall_limits(
        res,
        body,
        fallback_model,
        reasoning_char_cap,
        detect_output_loop,
        Duration::from_secs(FIRST_CHUNK_STALL_SECS),
        Duration::from_secs(MID_STREAM_STALL_SECS),
        on_event,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn read_sse_completion_with_stall_limits(
    res: reqwest::Response,
    body: &Value,
    fallback_model: &str,
    reasoning_char_cap: usize,
    detect_output_loop: bool,
    first_chunk_stall: Duration,
    mid_stream_stall: Duration,
    on_event: &mut impl FnMut(StreamEvent),
) -> Option<SseCompletion> {
    let mut stream = res.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    let mut raw_fallback: Vec<u8> = Vec::new();
    let mut saw_sse_data = false;
    let mut saw_progress = false;
    let mut last_progress = std::time::Instant::now();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls_acc: std::collections::BTreeMap<u64, ToolCallAcc> = Default::default();
    let mut think_state = ThinkSplitter::default();
    let mut usage: Option<Value> = None;
    let mut finish_reason: Option<String> = None;
    let mut model_name: Option<String> = None;

    // Progress-aware idle guard when `reasoning_char_cap > 0` (attempt 1 only;
    // attempt 2 passes `cap = 0` so genuinely slow CPU servers still complete
    // under the full request timeout). Tracks real non-empty token/tool progress
    // rather than raw TCP/SSE frame arrivals, catching servers like Ollama that
    // emit empty `delta: {"content":""}` keepalive frames while silently
    // buffering a degenerate/unclosed `<tool_call>` block for 60+ seconds.
    'sse: loop {
        let next_item = if reasoning_char_cap > 0 {
            let budget = if saw_progress {
                mid_stream_stall
            } else {
                first_chunk_stall
            };
            let remaining = budget.saturating_sub(last_progress.elapsed());
            if remaining.is_zero() {
                drop(stream);
                return Some(SseCompletion::StalledStream {
                    elapsed_secs: budget.as_secs().max(1),
                });
            }
            match tokio::time::timeout(remaining, stream.next()).await {
                Ok(item) => item,
                Err(_) => {
                    drop(stream);
                    return Some(SseCompletion::StalledStream {
                        elapsed_secs: budget.as_secs().max(1),
                    });
                }
            }
        } else {
            stream.next().await
        };
        let eof = match next_item {
            Some(Ok(bytes)) => {
                if !saw_sse_data && raw_fallback.len() < 262_144 {
                    let take = (262_144 - raw_fallback.len()).min(bytes.len());
                    raw_fallback.extend_from_slice(&bytes[..take]);
                }
                buffer.extend_from_slice(&bytes);
                false
            }
            _ => {
                if !buffer.is_empty() && !buffer.ends_with(b"\n") {
                    buffer.push(b'\n');
                }
                true
            }
        };
        while let Some(nl) = buffer.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = buffer.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let line = line.trim();
            let Some(payload) = line
                .strip_prefix("data:")
                .map(|s| s.strip_prefix(' ').unwrap_or(s))
            else {
                continue;
            };
            saw_sse_data = true;
            if payload == "[DONE]" {
                break 'sse;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
                if model_name.is_none() {
                    model_name = Some(m.to_string());
                }
            }
            if let Some(u) = chunk.get("usage") {
                if !u.is_null() {
                    usage = Some(u.clone());
                }
            }
            if let Some(fr) = chunk.pointer("/choices/0/finish_reason").and_then(|v| v.as_str()) {
                finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = chunk.pointer("/choices/0/delta") {
                let mut made_progress = false;
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    let (vis, think) = think_state.feed(c);
                    if !vis.is_empty() {
                        content.push_str(&vis);
                        on_event(StreamEvent::Content(vis));
                        made_progress = true;
                    }
                    if !think.is_empty() {
                        reasoning.push_str(&think);
                        on_event(StreamEvent::Thinking(think));
                        made_progress = true;
                    }
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|v| v.as_str())
                {
                    if !r.is_empty() {
                        reasoning.push_str(r);
                        on_event(StreamEvent::Thinking(r.to_string()));
                        made_progress = true;
                    }
                }
                if let Some(tc_arr) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tc_arr {
                        let idx = if let Some(explicit) = tc.get("index").and_then(|v| v.as_u64()) {
                            explicit
                        } else if let Some(tc_id) =
                            tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
                        {
                            tool_calls_acc
                                .iter()
                                .find(|(_, acc)| acc.id == tc_id)
                                .map(|(&k, _)| k)
                                .unwrap_or_else(|| {
                                    tool_calls_acc
                                        .keys()
                                        .next_back()
                                        .map(|&k| k + 1)
                                        .unwrap_or(0)
                                })
                        } else if tc
                            .pointer("/function/name")
                            .and_then(|v| v.as_str())
                            .is_some_and(|n| !n.is_empty())
                        {
                            match tool_calls_acc.iter().next_back() {
                                Some((&last_k, acc))
                                    if !acc.name.is_empty() && !acc.arguments.is_empty() =>
                                {
                                    last_k + 1
                                }
                                Some((&last_k, _)) => last_k,
                                None => 0,
                            }
                        } else {
                            tool_calls_acc.keys().next_back().copied().unwrap_or(0)
                        };
                        let entry = tool_calls_acc.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            if !id.is_empty() {
                                entry.id = id.to_string();
                                made_progress = true;
                            }
                        }
                        if let Some(fname) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
                            if !fname.is_empty() {
                                entry.name.push_str(fname);
                                made_progress = true;
                            }
                        }
                        if let Some(fargs) =
                            tc.pointer("/function/arguments").and_then(|v| v.as_str())
                        {
                            if !fargs.is_empty() {
                                entry.arguments.push_str(fargs);
                                made_progress = true;
                            }
                        }
                    }
                }
                if made_progress {
                    saw_progress = true;
                    last_progress = std::time::Instant::now();
                }
            }

            if reasoning_char_cap > 0
                && content.trim().is_empty()
                && tool_calls_acc.is_empty()
            {
                let is_looping = reasoning_is_looping(&reasoning);
                if reasoning.len() > reasoning_char_cap || is_looping {
                    drop(stream);
                    let partial_reasoning = if is_looping {
                        String::new()
                    } else {
                        reasoning.clone()
                    };
                    return Some(SseCompletion::ThinkingBudgetExceeded {
                        reasoning_chars: reasoning.len(),
                        is_looping,
                        partial_reasoning,
                    });
                }
            }

            if detect_output_loop {
                if output_is_degenerating(&content) {
                    drop(stream);
                    return Some(SseCompletion::OutputLoopDetected {
                        chars: content.len(),
                    });
                }
                if let Some(bad_len) = tool_calls_acc
                    .values()
                    .find(|tc| output_is_degenerating(&tc.arguments))
                    .map(|tc| tc.arguments.len())
                {
                    drop(stream);
                    return Some(SseCompletion::OutputLoopDetected { chars: bad_len });
                }
            }
        }
        if eof {
            break 'sse;
        }
    }

    // If the server ignored `stream: true` and returned a single JSON payload,
    // parse it transparently AND emit StreamEvent callbacks so fullscreen TUI
    // displays the reply instead of rendering a blank turn.
    if !saw_sse_data {
        let fallback_str = String::from_utf8_lossy(&raw_fallback);
        if let Ok(mut v) = serde_json::from_str::<Value>(fallback_str.trim()) {
            if v.get("choices").is_some() {
                if let Some(msg) = v.pointer_mut("/choices/0/message") {
                    let think_blocks = extract_think_blocks(msg);
                    if !think_blocks.is_empty() {
                        for b in &think_blocks {
                            if !b.is_empty() {
                                on_event(StreamEvent::Thinking(b.clone()));
                            }
                        }
                        msg["_itsy_thinking_blocks"] = json!(think_blocks);
                    } else if let Some(rc) = msg
                        .get("reasoning_content")
                        .and_then(|r| r.as_str())
                        .or_else(|| msg.get("reasoning").and_then(|r| r.as_str()))
                    {
                        if !rc.is_empty() {
                            on_event(StreamEvent::Thinking(rc.to_string()));
                        }
                    }
                    if let Some(c) = msg.get("content").and_then(|c| c.as_str()) {
                        if !c.is_empty() {
                            on_event(StreamEvent::Content(c.to_string()));
                        }
                    }
                }
                return Some(SseCompletion::Complete(v));
            }
        }
    }

    let (tail_vis, tail_think) = think_state.flush();
    if !tail_vis.is_empty() {
        content.push_str(&tail_vis);
        on_event(StreamEvent::Content(tail_vis));
    }
    if !tail_think.is_empty() {
        reasoning.push_str(&tail_think);
        on_event(StreamEvent::Thinking(tail_think));
    }

    let tool_calls: Vec<Value> = tool_calls_acc
        .into_values()
        .enumerate()
        .map(|(i, t)| {
            let id = if t.id.is_empty() {
                format!("call_{i}")
            } else {
                t.id
            };
            json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": t.name,
                    "arguments": if t.arguments.is_empty() { "{}".into() } else { t.arguments },
                }
            })
        })
        .collect();

    let est_completion_chars = content.len()
        + reasoning.len()
        + tool_calls
            .iter()
            .filter_map(|tc| tc.pointer("/function/arguments").and_then(|v| v.as_str()))
            .map(|s| s.len())
            .sum::<usize>();

    let mut message = json!({"role": "assistant"});
    if !content.is_empty() {
        message["content"] = Value::String(content);
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reasoning.clone());
        message["_itsy_thinking_blocks"] = Value::Array(vec![Value::String(reasoning)]);
    }

    let mut value = json!({
        "model": model_name.unwrap_or_else(|| fallback_model.into()),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason.unwrap_or_else(|| "stop".into()),
        }],
    });
    if let Some(u) = usage {
        value["usage"] = u;
    } else {
        let prompt_bytes = serde_json::to_string(&body["messages"])
            .map(|s| s.len())
            .unwrap_or(0)
            + body
                .get("tools")
                .and_then(|t| serde_json::to_string(t).ok())
                .map(|s| s.len())
                .unwrap_or(0);
        let pt = (prompt_bytes / 4).max(1) as u64;
        let ct = (est_completion_chars / 4).max(1) as u64;
        value["usage"] = json!({
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        });
    }
    Some(SseCompletion::Complete(value))
}

async fn fallback_non_streaming(
    ctx: &ChatContext<'_>,
    on_event: &mut impl FnMut(StreamEvent),
) -> Option<Value> {
    let val = chat_completion(ctx).await?;
    if let Some(msg) = val.pointer("/choices/0/message") {
        if let Some(blocks) = msg.get("_itsy_thinking_blocks").and_then(|v| v.as_array()) {
            for b in blocks {
                if let Some(s) = b.as_str() {
                    if !s.is_empty() {
                        on_event(StreamEvent::Thinking(s.to_string()));
                    }
                }
            }
        }
        if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
            if !c.is_empty() {
                on_event(StreamEvent::Content(c.to_string()));
            }
        }
    }
    Some(val)
}

#[derive(Debug, Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// State machine that splits a streamed content string into (visible, thinking)
/// fragments based on `<think>...</think>` markers. Handles fragments that
/// span multiple chunks (e.g. `<thi` arrives, then `nk>...`).
#[derive(Debug, Default)]
struct ThinkSplitter {
    /// Are we currently inside a `<think>` block?
    inside: bool,
    /// Bytes pending while we wait for a possible partial tag to complete.
    pending: String,
}

impl ThinkSplitter {
    /// Drain any remaining pending bytes once the stream is done.
    /// Returns (visible, thinking) for the held-back tail. Critical for the
    /// last chunk — without this, the safety buffer (≤ len("</think>") bytes)
    /// would never reach the caller.
    fn flush(&mut self) -> (String, String) {
        let drained = std::mem::take(&mut self.pending);
        if self.inside {
            (String::new(), drained)
        } else {
            (drained, String::new())
        }
    }

    /// Feed a chunk of content; return (visible, thinking) extracted from it.
    /// Anything that could be the start of a future `<think>` / `</think>`
    /// tag is held in `pending` and re-fed on the next call.
    fn feed(&mut self, chunk: &str) -> (String, String) {
        self.pending.push_str(chunk);
        let mut vis = String::new();
        let mut think = String::new();
        loop {
            if self.inside {
                if let Some(idx) = self.pending.find("</think>") {
                    think.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + "</think>".len());
                    self.inside = false;
                    continue;
                }
                // No close tag yet — hold back the last few bytes on a UTF-8
                // char boundary since they could be the start of "</think>".
                let raw_tail = self.pending.len().saturating_sub("</think>".len() - 1);
                let safe_tail = crate::security::truncate_utf8(&self.pending, raw_tail).len();
                think.push_str(&self.pending[..safe_tail]);
                self.pending.drain(..safe_tail);
                break;
            } else if let Some(idx) = self.pending.find("<think>") {
                vis.push_str(&self.pending[..idx]);
                self.pending.drain(..idx + "<think>".len());
                self.inside = true;
                continue;
            } else {
                // Hold back the trailing bytes (on a UTF-8 char boundary) that could start "<think>".
                let raw_tail = self.pending.len().saturating_sub("<think>".len() - 1);
                let safe_tail = crate::security::truncate_utf8(&self.pending, raw_tail).len();
                vis.push_str(&self.pending[..safe_tail]);
                self.pending.drain(..safe_tail);
                break;
            }
        }
        (vis, think)
    }
}

/// Stream a final text response (no tools, just summarize).
pub async fn stream_final_response(
    model_name: &str,
    base_url: &str,
    api_key: Option<&str>,
    timeout_secs: u64,
    conversation: &[Value],
    early_stop: Option<&mut EarlyStopDetector>,
    mut on_token: impl FnMut(&str),
) -> Option<String> {
    let system = json!({"role": "system", "content": "You are itsy, a coding assistant. Summarize what you just did in 1-2 sentences. Be concise."});
    let mut messages = vec![system];
    let mut start = conversation.len().saturating_sub(6);
    // Never start the tail slice on an orphaned `role: "tool"` reply whose
    // matching assistant `tool_calls` message fell before `start` (HTTP 400).
    while start < conversation.len()
        && conversation[start].get("role").and_then(|r| r.as_str()) == Some("tool")
    {
        start += 1;
    }
    messages.extend(conversation[start..].iter().cloned());
    let messages = consolidate_system_messages(messages);

    let body = json!({
        "model": model_name,
        "messages": messages,
        "stream": true,
        "temperature": 0.1,
        "max_tokens": 256,
    });

    let url = format!("{}/chat/completions", base_url);
    let res = HTTP_CLIENT
        .post(&url)
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .headers(build_auth_headers_for(api_key, base_url))
        .json(&body)
        .send()
        .await
        .ok()?;
    if !res.status().is_success() {
        return None;
    }
    let mut stream = res.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    let mut full = String::new();
    let mut saw_sse_data = false;
    let mut stream_err = false;
    let mut early_stop = early_stop;
    loop {
        let eof = match stream.next().await {
            Some(Ok(bytes)) => {
                buffer.extend_from_slice(&bytes);
                false
            }
            Some(Err(_)) => {
                stream_err = true;
                if !buffer.is_empty() && !buffer.ends_with(b"\n") {
                    buffer.push(b'\n');
                }
                true
            }
            None => {
                if !buffer.is_empty() && !buffer.ends_with(b"\n") {
                    buffer.push(b'\n');
                }
                true
            }
        };
        while let Some(nl) = buffer.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = buffer.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let line = line.trim();
            let Some(payload) = line
                .strip_prefix("data:")
                .map(|s| s.strip_prefix(' ').unwrap_or(s))
            else {
                continue;
            };
            saw_sse_data = true;
            if payload == "[DONE]" {
                return Some(full);
            }
            let Ok(chunk) = serde_json::from_str::<Value>(payload) else { continue };
            if let Some(delta) = chunk.pointer("/choices/0/delta/content").and_then(|v| v.as_str()) {
                on_token(delta);
                full.push_str(delta);
                if let Some(es) = early_stop.as_deref_mut() {
                    if let Some(_signal) = es.check_repetition(&full) {
                        return Some(full);
                    }
                }
            }
        }
        if eof {
            break;
        }
    }
    if stream_err && !saw_sse_data && full.is_empty() {
        return None;
    }
    Some(full)
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct ValidationOutcome {
    pub passed: bool,
    pub errors: Vec<String>,
}

const VALIDATION_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_VALIDATION_OUTPUT_BYTES: usize = 256 * 1024;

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

fn run_validation_cmd_with_timeout(
    cmd: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> Result<(bool, String), String> {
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
        stdout_pipe
            .map(|p| read_pipe_capped(p, MAX_VALIDATION_OUTPUT_BYTES))
            .unwrap_or_default()
    });
    let err_handle = std::thread::spawn(move || {
        stderr_pipe
            .map(|p| read_pipe_capped(p, MAX_VALIDATION_OUTPUT_BYTES))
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
                        let pid = child.id() as i32;
                        if pid > 0 {
                            let _ = nix::sys::signal::killpg(
                                nix::unistd::Pid::from_raw(pid),
                                nix::sys::signal::Signal::SIGKILL,
                            );
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("validation timed out after {}s", timeout.as_secs().max(1)));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e.to_string());
            }
        }
    };
    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out_bytes),
        String::from_utf8_lossy(&err_bytes)
    );
    Ok((status.success(), combined))
}

/// Mirror of `runValidation` — per-language compile/lint checks.
pub fn run_validation(file_path: &str) -> Option<ValidationOutcome> {
    let cwd = std::env::current_dir().ok()?;
    run_validation_in(file_path, &cwd)
}

/// Like [`run_validation`] but resolves paths and runs validators inside `cwd`
/// with a bounded subprocess timeout.
pub fn run_validation_in(file_path: &str, cwd: &Path) -> Option<ValidationOutcome> {
    // Mirror JS: reject hostile filePaths with embedded null bytes early.
    if file_path.contains('\0') {
        return Some(ValidationOutcome { passed: false, errors: vec!["invalid filePath".into()] });
    }
    let ext = Path::new(file_path).extension().and_then(|s| s.to_str()).unwrap_or("");
    let p = cwd.join(file_path);

    let run_args = |cmd: &str, args: &[&str], parser: fn(&str, &str) -> Vec<String>| -> ValidationOutcome {
        match run_validation_cmd_with_timeout(cmd, args, cwd, VALIDATION_TIMEOUT) {
            Ok((true, _)) => ValidationOutcome { passed: true, errors: Vec::new() },
            Ok((false, combined)) => {
                let errors = parser(&combined, file_path);
                if errors.is_empty() {
                    ValidationOutcome { passed: true, errors: Vec::new() }
                } else {
                    ValidationOutcome { passed: false, errors }
                }
            }
            Err(e) => ValidationOutcome { passed: false, errors: vec![e] },
        }
    };

    if (ext == "ts" || ext == "tsx") && cwd.join("tsconfig.json").exists() {
        return Some(run_args("npx", &["tsc", "--noEmit", "--pretty", "false"], |out, fp| {
            out.lines()
                .filter(|l| l.contains(fp) && l.contains("error"))
                .take(5)
                .map(String::from)
                .collect()
        }));
    }
    if ext == "py" {
        let py_bin = if which::which("python3").is_ok() {
            "python3"
        } else {
            "python"
        };
        return Some(run_args(py_bin, &["-m", "py_compile", file_path], |out, _| {
            if out.trim().is_empty() {
                Vec::new()
            } else {
                vec![out.trim().to_string()]
            }
        }));
    }
    if ext == "rs" && cwd.join("Cargo.toml").exists() {
        return Some(run_args("cargo", &["check", "--message-format", "short"], |out, _| {
            out.lines()
                .filter(|l| l.starts_with("error") || l.contains(": error"))
                .take(5)
                .map(String::from)
                .collect()
        }));
    }
    if ext == "go" && cwd.join("go.mod").exists() {
        return Some(run_args("go", &["build", "./..."], |out, fp| {
            out.lines().filter(|l| l.contains(fp)).take(5).map(String::from).collect()
        }));
    }
    if ext == "js" || ext == "mjs" {
        return Some(run_args("node", &["--check", file_path], |out, _| {
            if out.trim().is_empty() {
                Vec::new()
            } else {
                vec![out.trim().to_string()]
            }
        }));
    }
    if ext == "json" {
        let content = fs::read_to_string(&p).ok()?;
        return Some(match serde_json::from_str::<Value>(&content) {
            Ok(_) => ValidationOutcome { passed: true, errors: Vec::new() },
            Err(e) => ValidationOutcome { passed: false, errors: vec![e.to_string()] },
        });
    }
    None
}

/// Strip Qwen3-style `<think>…</think>` fragments from the content field.
///
/// llama-server normally moves thinking into `reasoning_content`, but
/// occasionally a stray closing `</think>` or a full `<think>…</think>` block
/// leaks into content. Remove them so the TUI never shows raw reasoning XML.
#[allow(dead_code)] // Kept for tests and library callers; `chat_completion`
                    // uses `extract_think_blocks` directly to surface thinking.
fn strip_think_tags(msg: &mut Value) {
    let _ = extract_think_blocks(msg);
}

/// Like [`strip_think_tags`] but also returns the extracted reasoning so
/// callers (e.g. the agent loop) can route it to the UI as a separate
/// `Thinking` chat line. Returns the list of `<think>…</think>` block
/// contents in document order.
pub fn extract_think_blocks(msg: &mut Value) -> Vec<String> {
    let content = match msg.get("content").and_then(|v| v.as_str()) {
        Some(c) if c.contains("</think>") || c.contains("<think>") => c.to_string(),
        _ => return Vec::new(),
    };

    let mut s = content.clone();
    let mut blocks: Vec<String> = Vec::new();
    loop {
        if let Some(a) = s.find("<think>") {
            if let Some(rel) = s[a..].find("</think>") {
                let block_start = a + "<think>".len();
                let block_end = a + rel;
                let block: String = s[block_start..block_end].trim().to_string();
                if !block.is_empty() { blocks.push(block); }
                s.drain(a..a + rel + "</think>".len());
                continue;
            } else {
                // Orphan opener: everything after is treated as thinking.
                let block: String = s[a + "<think>".len()..].trim().to_string();
                if !block.is_empty() { blocks.push(block); }
                s.drain(a..);
                break;
            }
        }
        while let Some(pos) = s.find("</think>") {
            s.drain(pos..pos + "</think>".len());
        }
        break;
    }

    let clean = s.trim().to_string();
    if let Some(obj) = msg.as_object_mut() {
        if clean.is_empty() {
            obj.remove("content");
        } else if clean != content.trim() {
            obj.insert("content".into(), Value::String(clean));
        }
    }
    blocks
}

/// Normalise Qwen3-style `<tool_call>` XML that leaks into the content field
/// when llama-server's OpenAI adapter doesn't convert it. Handles two formats:
///
///   - JSON:  `<tool_call>\n{"name":"fn","arguments":{...}}\n</tool_call>`
///   - Attr:  `<tool_call><function=fn>\n<parameter=k>v</parameter>\n</function></tool_call>`
///
/// Also strips `<tool_call>…</tool_call>` blocks from `content` so they
/// never leak to the TUI.  Only populates `tool_calls` on the message when
/// the message doesn't already carry structured tool calls from the server —
/// that way we never duplicate a call that was already parsed upstream.
///
/// Always strips `<tool_call>…</tool_call>` blocks from `content` so they
/// never leak to the TUI.  Only populates `tool_calls` on the message when
/// the message doesn't already carry structured tool calls from the server —
/// that way we never duplicate a call that was already parsed upstream.
fn extract_xml_tool_calls(msg: &mut Value) {
    let content = match msg.get("content").and_then(|v| v.as_str()) {
        Some(c) if c.contains("<tool_call>") => c.to_string(),
        _ => return,
    };

    // When the server already provided structured tool_calls we still need to
    // strip the XML from content, but we must not add duplicate entries.
    let strip_only = msg
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tc_id: u32 = 0;
    let mut remaining = content.as_str();

    while let Some(start) = remaining.find("<tool_call>") {
        remaining = &remaining[start + "<tool_call>".len()..];
        let end = remaining.find("</tool_call>").unwrap_or(remaining.len());
        let inner = remaining[..end].trim();
        remaining = if end < remaining.len() {
            &remaining[end + "</tool_call>".len()..]
        } else {
            ""
        };

        if strip_only {
            // Don't bother parsing — we only need the stripping pass below.
            continue;
        }

        tc_id += 1;
        let id = format!("call_{tc_id}");

        // JSON format: {"name":"fn","arguments":{...}} (also tolerates trailing commas)
        let parsed_obj = serde_json::from_str::<Value>(inner)
            .or_else(|_| serde_json::from_str::<Value>(&strip_trailing_json_commas(inner)));
        if let Ok(obj) = parsed_obj {
            if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                let args = obj.get("arguments").cloned().unwrap_or(json!({}));
                let args_str = match args {
                    Value::String(s) => s,
                    other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                };
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str}
                }));
                continue;
            }
        }

        // Attribute format: <function=NAME>\n<parameter=K>V</parameter>…\n</function>
        if let Some(fn_off) = inner.find("<function=") {
            let after = &inner[fn_off + "<function=".len()..];
            let name_end = after.find('>').unwrap_or(after.len());
            let fn_name = after[..name_end].trim().trim_end_matches('/');
            let fn_body = if name_end < after.len() { &after[name_end + 1..] } else { "" };

            let mut params = serde_json::Map::new();
            let mut p = fn_body;
            while let Some(pp) = p.find("<parameter=") {
                p = &p[pp + "<parameter=".len()..];
                let ke = p.find('>').unwrap_or(p.len());
                let key = p[..ke].trim();
                p = if ke < p.len() { &p[ke + 1..] } else { "" };
                let ve = p.find("</parameter>").unwrap_or(p.len());
                let val = p[..ve].trim();
                p = if ve < p.len() { &p[ve + "</parameter>".len()..] } else { "" };
                params.insert(key.to_string(), parse_xml_param_value(val));
            }

            if !fn_name.is_empty() {
                let args_str = serde_json::to_string(&Value::Object(params))
                    .unwrap_or_else(|_| "{}".into());
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": args_str}
                }));
            }
        }
    }

    // Always strip <tool_call>…</tool_call> blocks from content.
    let clean = {
        let mut s = content.clone();
        while let Some(a) = s.find("<tool_call>") {
            if let Some(rel) = s[a..].find("</tool_call>") {
                s.drain(a..a + rel + "</tool_call>".len());
            } else {
                s.drain(a..);
                break;
            }
        }
        s.trim().to_string()
    };

    if let Some(obj) = msg.as_object_mut() {
        if !strip_only && !tool_calls.is_empty() {
            obj.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        if clean.is_empty() {
            obj.remove("content");
        } else {
            obj.insert("content".into(), Value::String(clean));
        }
    }
}

/// Recover a final answer placed in `reasoning_content` (or extracted
/// `_itsy_thinking_blocks`) when `content` is empty and no `tool_calls` were
/// emitted (upstream #49 `d29699f`). Mutates `msg` in place and returns `true`
/// when a promotion happened.
pub fn recover_reasoning_answer(msg: &mut Value) -> bool {
    let has_tool_calls = msg
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if has_tool_calls {
        return false;
    }
    let content_non_empty = msg
        .get("content")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if content_non_empty {
        return false;
    }
    let reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            msg.get("_itsy_thinking_blocks")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join("\n")
                        .trim()
                        .to_string()
                })
                .filter(|s| !s.is_empty())
        });
    let Some(answer) = reasoning else {
        return false;
    };
    if let Some(obj) = msg.as_object_mut() {
        obj.insert("content".into(), Value::String(answer));
        return true;
    }
    false
}

/// Collapse all `role: "system"` messages into a single leading message at
/// index 0 (preserving order and deduplicating consecutive identical blocks).
///
/// Strict Jinja chat templates (Qwen3 / Mistral / Gemma under `llama-server
/// --jinja`) return HTTP 400 when a `system` message appears past index 0.
/// No-op when there is at most one `system` message already at index 0.
/// Ports upstream smallcode #62 (`e923c9d`).
pub fn consolidate_system_messages(messages: Vec<Value>) -> Vec<Value> {
    let sys_count = messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .count();
    let first_is_system = messages
        .first()
        .and_then(|m| m.get("role").and_then(|r| r.as_str()))
        == Some("system");
    if sys_count == 0 || (sys_count == 1 && first_is_system) {
        return messages;
    }

    let mut sys_parts: Vec<String> = Vec::new();
    let mut rest: Vec<Value> = Vec::with_capacity(messages.len());
    for msg in messages {
        if msg.get("role").and_then(|r| r.as_str()) == Some("system") {
            let content = msg
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .trim();
            if !content.is_empty() && sys_parts.last().map(|s| s.as_str()) != Some(content) {
                sys_parts.push(content.to_string());
            }
        } else {
            rest.push(msg);
        }
    }

    if sys_parts.is_empty() {
        return rest;
    }
    let mut out = Vec::with_capacity(rest.len() + 1);
    out.push(json!({"role": "system", "content": sys_parts.join("\n\n")}));
    out.extend(rest);
    out
}

/// Apply `max_tokens` / `max_completion_tokens` and `temperature` according to
/// OpenAI cloud reasoning-model requirements (`o1`, `o3`, `o4`, `gpt-5` reject
/// `max_tokens` and custom `temperature` with HTTP 400). Local servers and
/// other providers receive standard `max_tokens` + `temperature`.
fn apply_token_and_temp_fields(
    body: &mut Value,
    base_url: &str,
    model_name: &str,
    max_tokens: u32,
    temperature: f64,
) {
    let url_lower = base_url.to_ascii_lowercase();
    let model_lower = model_name.to_ascii_lowercase();
    let is_openai_cloud = url_lower.contains("api.openai.com");
    let is_openai_reasoning = is_openai_cloud
        && (model_lower.starts_with("o1")
            || model_lower.starts_with("o3")
            || model_lower.starts_with("o4")
            || model_lower.starts_with("gpt-5")
            || model_lower.contains("/o1")
            || model_lower.contains("/o3")
            || model_lower.contains("/o4"));
    if is_openai_reasoning {
        body["max_completion_tokens"] = json!(max_tokens);
    } else {
        body["temperature"] = json!(temperature);
        body["max_tokens"] = json!(max_tokens);
    }
}

fn strip_trailing_json_commas(input: &str) -> String {
    static TRAILING_COMMA_RE: once_cell::sync::Lazy<regex::Regex> =
        once_cell::sync::Lazy::new(|| {
            regex::Regex::new(r",(\s*[}\]])").expect("valid regex literal")
        });
    TRAILING_COMMA_RE.replace_all(input, "$1").into_owned()
}

fn parse_xml_param_value(val: &str) -> Value {
    if val == "true" {
        return Value::Bool(true);
    }
    if val == "false" {
        return Value::Bool(false);
    }
    if (val.starts_with('{') && val.ends_with('}'))
        || (val.starts_with('[') && val.ends_with(']'))
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(val) {
            return parsed;
        }
    }
    let is_valid_int = val == "0"
        || (!val.is_empty()
            && !val.starts_with('0')
            && val.chars().all(|c| c.is_ascii_digit()))
        || (val.starts_with('-')
            && val.len() > 1
            && !val[1..].starts_with('0')
            && val[1..].chars().all(|c| c.is_ascii_digit()));
    if is_valid_int {
        if let Ok(n) = val.parse::<i64>() {
            return Value::Number(n.into());
        }
    }
    Value::String(val.to_string())
}

/// Build the canonical system prompt used by [`chat_completion`].
/// Mirror of upstream `buildCompactSystemPrompt` (bin/smallcode.js).
///
/// ### Upstream vs port — deviations
/// INTENTIONAL:
///   - Agent name is "itsy" not "SmallCode" — product name.
///   - Bootstrap detector omitted — Rust-side feature not yet ported; upstream
///     injects a compact project summary (runtime, build/test commands, entry
///     point) so the model doesn't burn tool calls on discovery. Marked
///     UNVERIFIED until ported or confirmed not needed.
///   - BoneScript `backend` task hint omitted — `bone_check`/`bone_compile`
///     tools are not implemented in itsy; including the hint would cause the
///     model to call non-existent tools.
///   - `taskType !== 'explanation'` guard kept (matches upstream).
///
/// ACCIDENTAL (fixed in 3322058):
///   - Previous port had verbose IMPORTANT headers and bullet lists instead of
///     upstream's compact single-paragraph Rules line. Verbose prompts degrade
///     small-model behaviour — the model reads more text and acts less.
///   - Missing "ACT immediately" directive — upstream explicitly tells the
///     model not to ask for confirmation; absence caused hesitation loops.
///   - Missing large-file write_file cap (60 lines / ~8KB) — upstream warns
///     that llama.cpp JSON parser crashes on large tool calls.
///   - Working directory was appended after the rules instead of inline in the
///     first line, matching upstream's `Working directory: ${process.cwd()}`.
///
/// UNVERIFIED:
///   - Bootstrap detector prompt line (upstream: `_bootstrapDetector.formatForPrompt()`).
pub fn build_system_prompt(
    _config: &Config,
    memory_context: &str,
    skill_context: &str,
    plugin_context: &str,
    current_task_type: Option<&str>,
) -> String {
    let os = if cfg!(windows) { "Windows" } else if cfg!(target_os = "macos") { "macOS" } else { "Linux" };
    let os_hint = if cfg!(windows) {
        "\nUse \"dir\" not \"ls\", \"type\" not \"cat\". No bash-only commands."
    } else {
        ""
    };
    let cwd = std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();

    let mut prompt = format!(
        include_str!("assets/prompts/system.txt"),
        cwd = cwd,
        os = os,
        os_hint = os_hint,
    );

    // Keep the base system prompt KV-cache invariant across `task_type` so
    // switching between explanation/coding turns never invalidates prefix cache.
    let _ = current_task_type;
    prompt.push_str("\nUse graph_search for \"how does X work\" questions.");
    prompt.push_str(memory_context);
    prompt.push_str(skill_context);
    prompt.push_str(plugin_context);
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── strip_think_tags ────────────────────────────────────────────────────

    #[test]
    fn test_strip_think_tags_removes_think_block() {
        let mut msg = json!({"role": "assistant", "content": "Hello <think>I should help</think> world"});
        strip_think_tags(&mut msg);
        assert_eq!(msg["content"], "Hello  world");
    }

    #[test]
    fn test_strip_think_tags_removes_orphan_close() {
        let mut msg = json!({"role": "assistant", "content": "Hello </think> world"});
        strip_think_tags(&mut msg);
        assert_eq!(msg["content"], "Hello  world");
    }

    #[test]
    fn test_strip_think_tags_preserves_no_think() {
        let mut msg = json!({"role": "assistant", "content": "Hello world"});
        strip_think_tags(&mut msg);
        assert_eq!(msg["content"], "Hello world");
    }

    #[test]
    fn test_strip_think_tags_removes_missing_content_key() {
        let mut msg = json!({"role": "system"});
        strip_think_tags(&mut msg);  // should not panic
        assert!(msg.get("content").is_none());
    }

    #[test]
    fn test_strip_think_tags_handles_only_think() {
        let mut msg = json!({"role": "assistant", "content": "  <think>only thinking</think>  "});
        strip_think_tags(&mut msg);
        // content may be removed or set to whitespace — either is acceptable.
        assert!(msg.get("content").map(|v| v.as_str().unwrap().trim().is_empty()).unwrap_or(true));
    }

    #[test]
    fn test_strip_think_tags_multiple_blocks() {
        let mut msg = json!({"role": "assistant", "content": "a<think>one</think>b<think>two</think>c"});
        strip_think_tags(&mut msg);
        assert_eq!(msg["content"], "abc");
    }

    // ── extract_xml_tool_calls ───────────────────────────────────────────────

    #[test]
    fn test_extract_tool_calls_json_format() {
        let content = "Let me check.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"}}\n</tool_call>";
        let mut msg = json!({"role": "assistant", "content": content});
        extract_xml_tool_calls(&mut msg);
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "read_file");
        // XML should be stripped from content.
        assert!(!msg["content"].as_str().unwrap().contains("<tool_call>"));
    }

    #[test]
    fn test_extract_tool_calls_attr_format() {
        let content = "<tool_call>\n<function=read_and_patch>\n<parameter=path>src/main.rs</parameter>\n<parameter=old_str>foo</parameter>\n<parameter=new_str>bar</parameter>\n</function>\n</tool_call>";
        let mut msg = json!({"role": "assistant", "content": content});
        extract_xml_tool_calls(&mut msg);
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "read_and_patch");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "src/main.rs");
    }

    #[test]
    fn test_extract_tool_calls_strip_only_when_server_provided() {
        let content = "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"x\"}}\n</tool_call>";
        let mut msg = json!({
            "role": "assistant",
            "content": content,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
        });
        extract_xml_tool_calls(&mut msg);
        // Should not add duplicate tool_calls.
        assert_eq!(msg.get("tool_calls").and_then(|v| v.as_array()).map(|a| a.len()), Some(1));
        // Content is fully consumed by the tool_call XML — may be removed entirely.
        assert!(msg.get("content").map(|v| !v.as_str().unwrap_or("").contains("<tool_call>")).unwrap_or(true));
    }

    #[test]
    fn test_extract_tool_calls_handles_no_tool_call() {
        let mut msg = json!({"role": "assistant", "content": "Just text, no tool calls."});
        extract_xml_tool_calls(&mut msg);
        assert!(msg.get("tool_calls").is_none());
        assert_eq!(msg["content"], "Just text, no tool calls.");
    }

    // ── run_validation (JSON path — no subprocess needed) ────────────────────

    #[test]
    fn test_run_validation_json_invalid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.json");
        std::fs::write(&path, b"{invalid json}").unwrap();
        let result = run_validation(path.to_str().unwrap());
        assert!(result.is_some());
        assert!(!result.unwrap().passed);
    }

    #[test]
    fn test_run_validation_json_valid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("good.json");
        std::fs::write(&path, b"{\"key\": \"value\"}").unwrap();
        let result = run_validation(path.to_str().unwrap());
        assert!(result.is_some());
        assert!(result.unwrap().passed);
    }

    #[test]
    fn test_run_validation_rejects_null_bytes() {
        let result = run_validation("bad\0file.json");
        assert!(result.is_some());
        assert!(!result.unwrap().passed);
    }

    // ── chat_completion via wiremock ──────────────────────────────────────
    //
    // These tests drive the real `chat_completion` function against a fake
    // OpenAI-compatible HTTP server. They pin retry behavior, transient-error
    // recovery, tool-call extraction, and finish_reason=length retry — all
    // logic that would otherwise only get exercised against a live llama-server.

    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Boilerplate to build a ChatContext pointing at a wiremock server.
    fn chat_ctx<'a>(base_url: &'a str, tools: Vec<Value>, conversation: &'a [Value]) -> ChatContext<'a> {
        ChatContext {
            model_name: "test-model",
            base_url,
            api_key: None,
            timeout: Duration::from_secs(5),
            temp_adapt: false,
            conversation,
            tools,
            current_task_type: Some("coding"),
            system_prompt: "You are a test agent.".into(),
            force_disable_thinking: false,
            temperature_override: None,
        }
    }

    /// Successful 200 with a normal tool_calls response is parsed and returned.
    #[tokio::test]
    async fn chat_completion_returns_parsed_response_on_200() {
        let server = MockServer::start().await;
        let response = json!({
            "id": "x", "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role":"assistant","content":"hello","tool_calls":[]},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        });
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&response))
            .mount(&server).await;

        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;
        let v = r.expect("must return Some on 200");
        assert_eq!(v["choices"][0]["message"]["content"], "hello");
    }

    /// Transient 5xx error triggers retry and recovers when the server comes back.
    #[tokio::test]
    async fn chat_completion_retries_on_5xx() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .up_to_n_times(1)
            .mount(&server).await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop"}]
            })))
            .mount(&server).await;

        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;
        let v = r.expect("must recover after transient 503");
        assert_eq!(v["choices"][0]["message"]["content"], "recovered");
    }

    /// Permanent 4xx client error (400/401/404) fails immediately without retry.
    #[tokio::test]
    async fn chat_completion_does_not_retry_permanent_4xx() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string("bad request"))
            .expect(1)
            .mount(&server).await;
        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;
        assert!(r.is_none(), "permanent 400 must return None without retry");
    }

    /// Sustained 429 retries up to MAX_TRANSIENT_RETRIES (3 total calls) then returns None.
    #[tokio::test]
    async fn chat_completion_returns_none_after_429_retries_exhausted() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
            .expect(3)
            .mount(&server).await;
        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;
        assert!(r.is_none());
    }

    /// Network connect error returns None — model_client never panics on transport failure.
    #[tokio::test]
    async fn chat_completion_returns_none_on_network_error() {
        // Port 1 should reject connections immediately.
        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx("http://127.0.0.1:1", vec![], &convo)).await;
        assert!(r.is_none());
    }

    /// Request body must NOT include a `tools` key when tools list is empty
    /// (avoids Qwen3 misinterpreting `tools: []` as tool-mode-with-no-tools).
    /// We assert this by capturing the request body via wiremock's matcher.
    #[tokio::test]
    async fn chat_completion_omits_tools_key_when_list_empty() {
        let server = MockServer::start().await;

        // Match a POST whose body does NOT contain "tools".
        Mock::given(method("POST")).and(path("/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({"model":"test-model"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
            })))
            .mount(&server).await;

        let convo = vec![json!({"role": "user", "content": "hi"})];
        let _ = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;

        // Inspect the captured request to confirm "tools" was NOT serialised.
        let received = server.received_requests().await.expect("requests captured");
        let req = received.iter().find(|r| r.url.path().contains("chat/completions")).expect("hit chat endpoint");
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert!(body.get("tools").is_none(),
            "body must omit `tools` key entirely when list is empty; got body={body}");
    }

    /// Tools key IS present (as array) when ctx.tools is non-empty.
    #[tokio::test]
    async fn chat_completion_includes_tools_when_list_non_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"stop"}]
            })))
            .mount(&server).await;

        let tools = vec![json!({"type":"function","function":{"name":"bash","parameters":{}}})];
        let convo = vec![json!({"role": "user", "content": "hi"})];
        let _ = chat_completion(&chat_ctx(&server.uri(), tools, &convo)).await;

        let received = server.received_requests().await.unwrap();
        let req = &received[0];
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        let body_tools = body.get("tools").and_then(|v| v.as_array()).expect("tools must be present");
        assert!(!body_tools.is_empty(), "non-empty input list must serialise to non-empty tools");
    }

    /// Authorization header is set from api_key.
    #[tokio::test]
    async fn chat_completion_sends_bearer_token() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"stop"}]
            })))
            .mount(&server).await;

        let convo = vec![json!({"role": "user", "content": "hi"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.api_key = Some("sk-test-secret".into());
        let _ = chat_completion(&ctx).await;

        let received = server.received_requests().await.unwrap();
        let req = &received[0];
        let auth = req.headers.get("authorization");
        // Env may inject API keys; we only assert when env is clean.
        if std::env::var("OPENAI_API_KEY").is_err()
            && std::env::var("ANTHROPIC_API_KEY").is_err()
            && std::env::var("DEEPSEEK_API_KEY").is_err() {
            assert!(auth.is_some(), "must send Authorization header");
            assert!(auth.unwrap().to_str().unwrap().starts_with("Bearer "));
        }
    }

    /// Invalid JSON in 200 response returns None (parse failure).
    /// Anti-regression: an upstream that returns malformed JSON must not crash.
    #[tokio::test]
    async fn chat_completion_returns_none_on_invalid_json_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json {{"))
            .mount(&server).await;
        let convo = vec![json!({"role": "user", "content": "hi"})];
        let r = chat_completion(&chat_ctx(&server.uri(), vec![], &convo)).await;
        assert!(r.is_none());
    }

    // ── stream_final_response ──────────────────────────────────────────────

    /// SSE stream is parsed and `on_token` is called per delta. The final
    /// concatenated string is returned.
    #[tokio::test]
    async fn stream_response_accumulates_tokens() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"hi"})];
        let mut tokens: Vec<String> = Vec::new();
        let r = stream_final_response("test-model", &server.uri(), None, 5, &convo, None,
            |t| tokens.push(t.to_string())).await;
        assert_eq!(r, Some("Hello world".into()));
        assert_eq!(tokens, vec!["Hello".to_string(), " world".to_string()]);
    }

    /// 4xx on streaming endpoint returns None (no panic on non-200).
    #[tokio::test]
    async fn stream_response_returns_none_on_4xx() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429))
            .mount(&server).await;
        let convo = vec![json!({"role":"user","content":"hi"})];
        let r = stream_final_response("test", &server.uri(), None, 5, &convo, None, |_| {}).await;
        assert!(r.is_none());
    }

    /// Lines without the `data:` prefix are ignored.
    #[tokio::test]
    async fn stream_response_ignores_non_data_lines() {
        let server = MockServer::start().await;
        let sse = ": comment line\n\
                   event: something\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;
        let convo = vec![json!({"role":"user","content":"x"})];
        let r = stream_final_response("test", &server.uri(), None, 5, &convo, None, |_| {}).await;
        assert_eq!(r, Some("hi".into()));
    }

    /// Malformed JSON lines are skipped (logged) without aborting the stream.
    /// Anti-regression: one bad chunk shouldn't lose the whole response.
    #[tokio::test]
    async fn stream_response_skips_bad_json_chunks() {
        let server = MockServer::start().await;
        let sse = "data: not a json\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"survives\"}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;
        let convo = vec![json!({"role":"user","content":"x"})];
        let r = stream_final_response("test", &server.uri(), None, 5, &convo, None, |_| {}).await;
        assert_eq!(r, Some("survives".into()));
    }

    // ── ThinkSplitter unit tests ────────────────────────────────────────

    /// Plain text with no tags must emit verbatim once flushed.
    #[test]
    fn think_splitter_passes_plain_text() {
        let mut ts = ThinkSplitter::default();
        let (vis, think) = ts.feed("hello world");
        let (tail_vis, tail_think) = ts.flush();
        let total_vis = format!("{vis}{tail_vis}");
        assert_eq!(total_vis, "hello world");
        assert!(think.is_empty() && tail_think.is_empty());
    }

    /// Complete `<think>foo</think>` in one chunk splits cleanly across feed+flush.
    #[test]
    fn think_splitter_handles_complete_block() {
        let mut ts = ThinkSplitter::default();
        let (vis, think) = ts.feed("before <think>secret</think> after");
        let (tail_vis, _) = ts.flush();
        let total_vis = format!("{vis}{tail_vis}");
        assert_eq!(total_vis, "before  after");
        assert_eq!(think, "secret");
    }

    /// Tag split across chunks — must NOT leak partial markup as content.
    /// Anti-regression: a naive splitter would emit "<thi" then "nk>foo</think>" as content.
    #[test]
    fn think_splitter_tag_split_across_chunks() {
        let mut ts = ThinkSplitter::default();
        let (v1, t1) = ts.feed("hi <thi");
        assert!(t1.is_empty());
        assert!(!v1.contains("<thi"), "must not leak partial tag; got {v1:?}");

        let (v2, t2) = ts.feed("nk>secret</think> done");
        let (tail_v, _) = ts.flush();
        let total_vis = format!("{v1}{v2}{tail_v}");
        // "hi " comes out; "<think>secret</think>" is consumed; " done" comes out.
        assert_eq!(total_vis, "hi  done");
        assert_eq!(t2, "secret");
        assert!(!total_vis.contains("<think>"));
        assert!(!total_vis.contains("</think>"));
    }

    /// Multiple tag blocks in one feed.
    #[test]
    fn think_splitter_multiple_blocks() {
        let mut ts = ThinkSplitter::default();
        let (v, t) = ts.feed("a<think>X</think>b<think>Y</think>c");
        let (tail_v, _) = ts.flush();
        assert_eq!(t, "XY");
        assert_eq!(format!("{v}{tail_v}"), "abc");
    }

    // ── chat_completion_streaming via wiremock ──────────────────────────

    #[tokio::test]
    async fn streaming_emits_content_tokens_in_order() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"hi"})];
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let c2 = captured.clone();
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), move |ev| {
            if let StreamEvent::Content(s) = ev {
                c2.lock().unwrap().push(s);
            }
        }).await.expect("streaming must return Some");

        let tokens = captured.lock().unwrap().clone();
        assert_eq!(tokens, vec!["Hello".to_string(), " world".to_string()]);
        // Final value carries accumulated content.
        assert_eq!(v["choices"][0]["message"]["content"], "Hello world");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    /// `delta.reasoning_content` chunks come out as Thinking events.
    #[tokio::test]
    async fn streaming_splits_reasoning_content_to_thinking() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step 1\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"x"})];
        let thinking = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let content = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let t2 = thinking.clone();
        let c2 = content.clone();
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), move |ev| {
            match ev {
                StreamEvent::Content(s) => c2.lock().unwrap().push_str(&s),
                StreamEvent::Thinking(s) => t2.lock().unwrap().push_str(&s),
            }
        }).await.unwrap();

        assert_eq!(*thinking.lock().unwrap(), "step 1");
        assert_eq!(*content.lock().unwrap(), "answer");
        // Final Value has `_itsy_thinking_blocks`.
        assert!(v["choices"][0]["message"]["_itsy_thinking_blocks"].is_array());
    }

    /// Inline `<think>` block in `delta.content` becomes Thinking, surrounding
    /// text stays Content.
    #[tokio::test]
    async fn streaming_splits_inline_think_tags() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"before <think>reasoning</think> after\"}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"x"})];
        let thinking = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let content = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let t2 = thinking.clone();
        let c2 = content.clone();
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), move |ev| {
            match ev {
                StreamEvent::Content(s) => c2.lock().unwrap().push_str(&s),
                StreamEvent::Thinking(s) => t2.lock().unwrap().push_str(&s),
            }
        }).await.unwrap();

        let think = thinking.lock().unwrap().clone();
        let cont = content.lock().unwrap().clone();
        assert_eq!(think, "reasoning");
        assert!(cont.contains("before"));
        assert!(cont.contains("after"));
        // The visible content in the Value MUST NOT contain raw tags.
        let final_content = v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
        assert!(!final_content.contains("<think>"));
        assert!(!final_content.contains("</think>"));
    }

    /// Streaming tool_calls accumulate by `index` across multiple deltas.
    #[tokio::test]
    async fn streaming_accumulates_tool_call_deltas() {
        let server = MockServer::start().await;
        // First delta: index 0, name "bash", first arg chunk.
        // Second delta: index 0, more args.
        // Third delta: index 1, different tool.
        let sse = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[\
                    {\"index\":0,\"id\":\"call_a\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"l\"}}\
                  ]}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"tool_calls\":[\
                    {\"index\":0,\"function\":{\"arguments\":\"s\\\"}\"}}\
                  ]}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"tool_calls\":[\
                    {\"index\":1,\"id\":\"call_b\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{}\"}}\
                  ]}}]}\n\
                   data: [DONE]\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"do stuff"})];
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), |_| {}).await.unwrap();

        let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "bash");
        assert_eq!(calls[0]["function"]["arguments"], "{\"cmd\":\"ls\"}",
            "argument chunks must be concatenated in order");
        assert_eq!(calls[1]["function"]["name"], "read_file");
        assert_eq!(calls[1]["id"], "call_b");
    }

    /// HTTP error during streaming returns None — no panic on transport failure.
    #[tokio::test]
    async fn streaming_returns_none_on_4xx() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429))
            .mount(&server).await;
        let convo = vec![json!({"role":"user","content":"x"})];
        let r = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), |_| {}).await;
        assert!(r.is_none());
    }

    #[test]
    fn consolidate_system_messages_merges_and_dedups() {
        let msgs = vec![
            json!({"role": "system", "content": "sys A"}),
            json!({"role": "user", "content": "hi"}),
            json!({"role": "system", "content": "sys A"}),
            json!({"role": "system", "content": "sys B"}),
            json!({"role": "assistant", "content": "ok"}),
        ];
        let out = consolidate_system_messages(msgs);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["role"], "system");
        assert_eq!(out[0]["content"], "sys A\n\nsys B");
        assert_eq!(out[1]["role"], "user");
        assert_eq!(out[2]["role"], "assistant");
    }

    #[test]
    fn consolidate_system_messages_noop_for_single_leading_system() {
        let msgs = vec![
            json!({"role": "system", "content": "only"}),
            json!({"role": "user", "content": "hi"}),
        ];
        let out = consolidate_system_messages(msgs.clone());
        assert_eq!(out, msgs);
    }

    #[test]
    fn think_splitter_handles_multibyte_utf8_across_chunks() {
        let mut s = ThinkSplitter::default();
        let mut thinking = String::new();
        let mut content = String::new();
        for chunk in ["日本語", "テスト<thi", "nk>考え中🚀</th", "ink>答え✨"] {
            let (vis, th) = s.feed(chunk);
            content.push_str(&vis);
            thinking.push_str(&th);
        }
        let (vis, th) = s.flush();
        content.push_str(&vis);
        thinking.push_str(&th);
        assert_eq!(thinking, "考え中🚀");
        assert_eq!(content, "日本語テスト答え✨");
    }

    #[test]
    fn extract_xml_tool_calls_handles_string_args_trailing_commas_and_typed_params() {
        // Double-encoded string arguments + trailing comma
        let mut msg = json!({
            "role": "assistant",
            "content": "<tool_call>{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\",}</tool_call>"
        });
        extract_xml_tool_calls(&mut msg);
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "read_file");
        assert_eq!(calls[0]["function"]["arguments"], "{\"path\":\"a.rs\"}");

        // Typed XML <parameter> values
        let mut msg2 = json!({
            "role": "assistant",
            "content": "<tool_call><function=read_file><parameter=path>a.rs</parameter><parameter=start_line>10</parameter><parameter=flag>true</parameter></function></tool_call>"
        });
        extract_xml_tool_calls(&mut msg2);
        let args: Value = serde_json::from_str(
            msg2["tool_calls"][0]["function"]["arguments"].as_str().unwrap()
        ).unwrap();
        assert_eq!(args["path"], "a.rs");
        assert_eq!(args["start_line"], 10);
        assert_eq!(args["flag"], true);
    }

    #[test]
    fn apply_token_and_temp_fields_uses_max_completion_tokens_for_openai_reasoning() {
        let mut body = json!({});
        apply_token_and_temp_fields(&mut body, "https://api.openai.com/v1", "o3-mini", 4096, 0.2);
        assert_eq!(body["max_completion_tokens"], 4096);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("temperature").is_none());

        let mut local_body = json!({});
        apply_token_and_temp_fields(&mut local_body, "http://localhost:8080/v1", "o3-local", 4096, 0.2);
        assert_eq!(local_body["max_tokens"], 4096);
        assert_eq!(local_body["temperature"], 0.2);
    }

    #[test]
    fn recover_reasoning_answer_promotes_only_when_content_empty_and_no_tools() {
        let mut msg = json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "The answer is 42."
        });
        assert!(recover_reasoning_answer(&mut msg));
        assert_eq!(msg["content"], "The answer is 42.");

        // Does NOT overwrite existing content.
        let mut msg2 = json!({
            "role": "assistant",
            "content": "Visible answer",
            "reasoning_content": "scratchpad"
        });
        assert!(!recover_reasoning_answer(&mut msg2));
        assert_eq!(msg2["content"], "Visible answer");

        // Does NOT promote when tool_calls are present.
        let mut msg3 = json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "calling bash",
            "tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": "{}"}}]
        });
        assert!(!recover_reasoning_answer(&mut msg3));
        assert_eq!(msg3["content"], "");
    }

    #[tokio::test]
    async fn streaming_falls_back_to_non_streaming_on_5xx() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("busy"))
            .up_to_n_times(1)
            .mount(&server).await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices":[{"index":0,"message":{"role":"assistant","content":"fallback ok"},"finish_reason":"stop"}]
            })))
            .mount(&server).await;

        let convo = vec![json!({"role":"user","content":"hi"})];
        let mut emitted = String::new();
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), |ev| {
            if let StreamEvent::Content(s) = ev {
                emitted.push_str(&s);
            }
        }).await.expect("must fall back cleanly");
        assert_eq!(v["choices"][0]["message"]["content"], "fallback ok");
        assert_eq!(emitted, "fallback ok");
    }

    #[test]
    fn sanitize_outgoing_message_strips_reasoning_and_internal_fields() {
        let msg = json!({
            "role": "assistant",
            "content": "Checking files",
            "reasoning": "long chain of thought",
            "reasoning_content": "another scratchpad",
            "_itsy_thinking_blocks": ["internal ui block"],
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        });
        let cleaned = sanitize_outgoing_message(&msg);
        assert_eq!(cleaned["role"], "assistant");
        assert_eq!(cleaned["content"], "Checking files");
        assert!(cleaned.get("tool_calls").is_some());
        assert!(cleaned.get("reasoning").is_none());
        assert!(cleaned.get("reasoning_content").is_none());
        assert!(cleaned.get("_itsy_thinking_blocks").is_none());

        // Non-assistant messages pass through untouched.
        let user_msg = json!({"role": "user", "content": "hi", "reasoning": "keep"});
        assert_eq!(sanitize_outgoing_message(&user_msg), user_msg);
    }

    #[tokio::test]
    async fn streaming_requests_and_parses_ollama_final_usage_chunk() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\
                   data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4210,\"completion_tokens\":38,\"total_tokens\":4248}}\n\
                   data: [DONE]\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"hello"})];
        let v = chat_completion_streaming(&chat_ctx(&server.uri(), vec![], &convo), |_| {})
            .await
            .expect("streaming response");
        assert_eq!(v["usage"]["prompt_tokens"], 4210);
        assert_eq!(v["usage"]["completion_tokens"], 38);

        let reqs = server.received_requests().await.unwrap();
        let req_body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(req_body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn chat_completion_aborts_runaway_reasoning_stream_and_retries_disabled() {
        let server = MockServer::start().await;
        // Attempt 1 (streaming): emits > 6000 chars of pure reasoning with no content/tools.
        let big_chunk = "r".repeat(1200);
        let mut sse = String::new();
        for _ in 0..7 {
            sse.push_str(&format!(
                "data: {{\"choices\":[{{\"delta\":{{\"reasoning\":\"{big_chunk}\"}}}}]}}\n"
            ));
        }
        sse.push_str("data: [DONE]\n");

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;

        // Attempt 2 (retry with thinking disabled): returns clean JSON answer.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
            })))
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"fix bug"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        let resp = chat_completion(&ctx).await.expect("must recover on retry");
        assert_eq!(resp["choices"][0]["message"]["content"], "done");

        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 2, "must abort runaway stream and retry once");
        let first_body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        let retry_body: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(first_body["stream"], true);
        assert!(retry_body.get("stream").is_none());
        assert!(retry_body["temperature"].as_f64().unwrap_or(0.0) >= 0.3);
        let retry_last = retry_body["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(retry_last["role"], "user");
        assert!(retry_last["content"].as_str().unwrap().contains("Do NOT repeat your previous tool call"));
    }

    #[test]
    fn compute_reasoning_char_cap_gives_generous_headroom_below_max_tokens() {
        // Soft budgets (auto 512 or configured 1024) allow genuine 1000–1500
        // token reasoning turns while still cutting off true runaways promptly.
        assert_eq!(compute_reasoning_char_cap(512, 4608), 6_400);
        assert_eq!(compute_reasoning_char_cap(1024, 5120), 6_400);
        // Larger soft budgets scale cleanly while staying below max_tokens*3.
        assert_eq!(compute_reasoning_char_cap(2048, 6144), 12_288);
        assert_eq!(compute_reasoning_char_cap(8000, 12_096), 36_288);
    }

    #[test]
    fn reasoning_is_looping_catches_contiguous_repeats_without_false_positives() {
        let varied: String = (0..120)
            .map(|i| format!("Step {i}: inspect record layout at byte offset {}.\n", i * 17))
            .collect();
        assert!(varied.len() > 5000);
        assert!(!reasoning_is_looping(&varied), "varied long reasoning must not trip loop detector");

        let mut looping = varied[..2000].to_string();
        let phrase = "Wait, let me re-check the exact byte offset of the record. ";
        looping.push_str(phrase);
        looping.push_str(phrase);
        looping.push_str(phrase);
        assert!(reasoning_is_looping(&looping), "3x contiguous repeat must trip loop detector");
    }

    #[test]
    fn reasoning_is_looping_catches_paragraph_and_prefix_varied_loops() {
        let prefix: String = (0..40)
            .map(|i| format!("Check {i}: verify field length {} and encoding.\n", i * 11))
            .collect();

        // 2x verbatim 220+ byte paragraph repeat (previously missed by 160-byte cap).
        let para = "Let me check whether the lock is being released and re-acquired with a race condition in the worker loop. Actually the lock is acquired before sleeping inside the body, which should bound concurrency to two active workers reliably.\n\n";
        assert!(para.len() >= 220);
        let two_x = format!("{prefix}{para}{para}");
        assert!(
            reasoning_is_looping(&two_x),
            "2x verbatim 220+ byte paragraph repeat must be caught"
        );

        // 3x prefix-varied paragraph loop ("Wait, ..." / "Hmm, ..." / "Actually, ...").
        let core = "the destructor runs after shutdown and frees memory allocated from the custom arena, causing a segfault in the library teardown path.\n\n";
        let varied_prefix = format!(
            "{prefix}Wait, but {core}Hmm, but {core}Actually, {core}"
        );
        assert!(
            reasoning_is_looping(&varied_prefix),
            "3x prefix-varied paragraph loop must be caught"
        );

        // Legitimate reasoning that quotes a 220-byte traceback or code block TWICE
        // non-contiguously (e.g. comparing before/after) must NOT false-trigger.
        let traceback = "Traceback (most recent call last):\n  File \"/app/server.py\", line 42, in serve\n    servicer.add_generic_rpc_handlers((generic_handler,))\nAttributeError: type object 'KVStoreServicer' has no attribute 'add_generic_rpc_handlers'\n";
        assert!(traceback.len() > 200);
        let legit_compare = format!(
            "{prefix}Looking at the failure:\n{traceback}\nLet me inspect the generated pb2_grpc helper signature and compare how we called it.\nWait, the error specifically says:\n{traceback}\nSo we must pass the grpc.Server instance as the second argument instead of the servicer class.\n"
        );
        assert!(
            !reasoning_is_looping(&legit_compare),
            "quoting a 220-byte traceback twice non-contiguously must NOT false-trigger"
        );

        // Non-ASCII UTF-8 looping text must be handled safely without panicking.
        let utf8_para = "Vérification détaillée du comportement réseau — l'état interne reste cohérent après redémarrage du démon.\n";
        let utf8_loop = format!("{prefix}{}", utf8_para.repeat(4));
        assert!(
            reasoning_is_looping(&utf8_loop),
            "UTF-8 multi-byte 4x repeat must be detected without panicking"
        );

        // Low-entropy repeated hex/zero blocks must NOT false-trigger.
        let zeros = format!("{prefix}{}", "00000000000000000000000000000000\n".repeat(40));
        assert!(
            !reasoning_is_looping(&zeros),
            "low-entropy zero padding must not trigger reasoning_is_looping"
        );
    }

    #[tokio::test]
    async fn chat_completion_allows_genuine_1500_token_reasoning_without_abort() {
        let server = MockServer::start().await;
        // Emit ~5,800 bytes (~1,450 tokens) of varied non-looping reasoning
        // followed by a concrete answer — must NOT abort under the 6,400-byte ceiling.
        let mut sse = String::new();
        for i in 0..90 {
            let chunk = format!("Analyzing field {i} at offset {} bytes and verifying alignment. ", i * 13);
            sse.push_str(&format!(
                "data: {{\"choices\":[{{\"delta\":{{\"reasoning\":{}}}}}]}}\n",
                serde_json::to_string(&chunk).unwrap()
            ));
        }
        sse.push_str("data: {\"choices\":[{\"delta\":{\"content\":\"ready\"},\"finish_reason\":\"stop\"}]}\n");
        sse.push_str("data: [DONE]\n");

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"port program"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        let resp = chat_completion(&ctx).await.expect("must complete on first try");
        assert_eq!(resp["choices"][0]["message"]["content"], "ready");
        assert!(resp.get("_itsy_thinking_aborted").is_none());
        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 1, "legitimate 1500-token reasoning must not trigger destructive retry");
    }

    #[test]
    fn parse_xml_param_value_handles_zero_and_leading_zeros() {
        assert_eq!(parse_xml_param_value("0"), json!(0));
        assert_eq!(parse_xml_param_value("42"), json!(42));
        assert_eq!(parse_xml_param_value("-7"), json!(-7));
        assert_eq!(parse_xml_param_value("007"), json!("007"));
        assert_eq!(parse_xml_param_value("-012"), json!("-012"));
    }

    #[tokio::test]
    async fn sse_handles_split_utf8_chunks_no_space_data_indexless_tools_and_done_keepalive() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;

            // Craft an SSE payload containing a 4-byte emoji ("🚀") split across two TCP writes,
            // a `data:{...}` line with NO space after `data:`, two tool calls with NO `index`
            // field, and a `[DONE]` followed by an intentionally idle keep-open socket.
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            sock.write_all(headers.as_bytes()).await.unwrap();

            let line1 = "data:{\"choices\":[{\"delta\":{\"content\":\"hi 🚀\"}}]}\n";
            let rocket_pos = line1.find('🚀').unwrap();
            // Split right in the middle of the 4-byte UTF-8 sequence!
            let part_a = &line1.as_bytes()[..rocket_pos + 2];
            let part_b = &line1.as_bytes()[rocket_pos + 2..];

            let send_chunk = |data: &[u8]| -> Vec<u8> {
                let mut out = format!("{:x}\r\n", data.len()).into_bytes();
                out.extend_from_slice(data);
                out.extend_from_slice(b"\r\n");
                out
            };

            sock.write_all(&send_chunk(part_a)).await.unwrap();
            sock.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(15)).await;
            sock.write_all(&send_chunk(part_b)).await.unwrap();

            let tools_sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_a\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]}}]}\n",
                "data:{\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_b\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}]}}]}\n",
                "data: [DONE]\n"
            );
            sock.write_all(&send_chunk(tools_sse.as_bytes())).await.unwrap();
            sock.flush().await.unwrap();
            // Keep socket open briefly to verify client breaks immediately on `[DONE]`.
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let client = reqwest::Client::new();
        let res = client
            .post(format!("http://{addr}/chat/completions"))
            .send()
            .await
            .unwrap();

        let started = std::time::Instant::now();
        let req_body = json!({});
        let completion = read_sse_completion(res, &req_body, "test-model", 0, true, &mut |_| {})
            .await
            .expect("must return completion");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "client must break outer SSE loop immediately on [DONE]"
        );
        let SseCompletion::Complete(val) = completion else {
            panic!("expected Complete, got {completion:?}");
        };
        assert_eq!(val["choices"][0]["message"]["content"], "hi 🚀");
        let calls = val["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "index-less distinct tool calls must not collide: {calls:?}");
        assert_eq!(calls[0]["id"], "call_a");
        assert_eq!(calls[1]["id"], "call_b");
        server_task.abort();
    }

    #[tokio::test]
    async fn stream_final_response_strips_orphaned_leading_tool_messages() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Summary ok\"}}]}\n\ndata: [DONE]\n\n",
                    ),
            )
            .mount(&server)
            .await;

        // 7-message history so `.saturating_sub(6)` lands directly on index 1 (`role: "tool"`).
        let conv = vec![
            json!({"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "file data"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "more data"}),
            json!({"role": "assistant", "content": "step 1"}),
            json!({"role": "user", "content": "continue"}),
            json!({"role": "assistant", "content": "step 2"}),
            json!({"role": "user", "content": "wrap up"}),
        ];

        let base = format!("{}/v1", server.uri());
        let out = stream_final_response("test-model", &base, None, 10, &conv, None, |_| {})
            .await
            .expect("must stream summary");
        assert_eq!(out, "Summary ok");

        let reqs = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        let msgs = body["messages"].as_array().unwrap();
        let first_non_sys = msgs
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
            .expect("must include conversation messages");
        assert_ne!(
            first_non_sys["role"], "tool",
            "stream_final_response must strip orphaned leading role:tool messages: {msgs:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_validation_cmd_with_timeout_kills_slow_validator_promptly() {
        let dir = tempfile::tempdir().unwrap();
        let started = Instant::now();
        let err = run_validation_cmd_with_timeout(
            "sh",
            &["-c", "sleep 10 & wait"],
            dir.path(),
            Duration::from_millis(200),
        )
        .unwrap_err();
        assert!(err.contains("timed out"), "expected timeout error, got: {err}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "validation timeout must terminate slow process promptly; took {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn streaming_emits_events_when_server_returns_non_sse_json_payload() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/v1/chat/completions"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "id": "cmpl-json-fallback",
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "<think>plan</think>visible reply"
                    },
                    "finish_reason": "stop"
                }]
            })))
            .mount(&server)
            .await;

        let base = format!("{}/v1", server.uri());
        let conv = vec![json!({"role": "user", "content": "hi"})];
        let ctx = ChatContext {
            model_name: "mock-model",
            base_url: &base,
            api_key: None,
            timeout: Duration::from_secs(5),
            temp_adapt: false,
            conversation: &conv,
            tools: Vec::new(),
            current_task_type: None,
            system_prompt: String::new(),
            force_disable_thinking: true,
            temperature_override: None,
        };
        let mut thinking = String::new();
        let mut content = String::new();
        let val = chat_completion_streaming(&ctx, |ev| match ev {
            StreamEvent::Thinking(t) => thinking.push_str(&t),
            StreamEvent::Content(c) => content.push_str(&c),
        })
        .await
        .expect("non-SSE JSON fallback must return completion value");

        assert_eq!(thinking, "plan");
        assert_eq!(content, "visible reply");
        assert_eq!(
            val.pointer("/choices/0/message/content").and_then(|v| v.as_str()),
            Some("visible reply")
        );
    }

    #[test]
    fn reasoning_is_looping_ignores_low_entropy_padding_runs() {
        let mut with_zeros: String = (0..60)
            .map(|i| format!("Inspecting fixed record field {i} at offset {}.\n", i * 12))
            .collect();
        with_zeros.push_str(&"0".repeat(140));
        assert!(with_zeros.len() > 2000);
        assert!(
            !reasoning_is_looping(&with_zeros),
            "fixed-width zero padding must not false-trigger reasoning loop detector"
        );

        let mut with_dashes = with_zeros[..2100].to_string();
        with_dashes.push_str(&"- ".repeat(80));
        assert!(
            !reasoning_is_looping(&with_dashes),
            "repeated divider punctuation must not false-trigger reasoning loop detector"
        );
    }

    #[test]
    fn reasoning_is_looping_pass_d_catches_non_verbatim_paraphrase_and_self_doubt_spirals() {
        // 1. Paraphrase loop: varies wording slightly every turn so no 120-byte
        // verbatim substring repeats 3x, yet word-trigram overlap exceeds 0.60.
        let mut paraphrase = String::from(
            "Initial setup: inspecting async task runner cancellation semantics across bounded concurrency workers. ",
        );
        for i in 0..16 {
            paraphrase.push_str(&format!(
                "Thought {i}: I need to wrap each worker coroutine inside a cleanup guard so pending tasks do not start when cancelled while active workers run cleanup. "
            ));
        }
        assert!(paraphrase.len() >= 2400);
        assert!(
            reasoning_is_looping(&paraphrase),
            "non-verbatim paraphrase loop must be caught by Pass D"
        );

        // 2. Self-doubt spinning-wheels spiral: moderate overlap + >=6 backtrack cues
        // ("Wait,", "Actually,", "Hmm,", "Let me reconsider") in trailing 1000 bytes.
        let mut self_doubt = String::new();
        for i in 0..18 {
            self_doubt.push_str(&format!(
                "Step {i}: checking cache TTL expiration bucket layout with hash map and doubly linked list indices for eviction order {}. ",
                i * 7
            ));
        }
        self_doubt.push_str(
            "Wait, maybe the cache TTL expiration bucket layout needs a tombstone map instead of linked list indices. \
             Actually, let me reconsider whether the hash map and doubly linked list handle eviction order cleanly. \
             Hmm, hold on — what if TTL expiration happens lazily during get? \
             Wait, let me double check the bucket layout with a single hash map. \
             Actually, on second thought the tombstone approach might complicate eviction order. \
             Wait, let me check again whether doubly linked list indices work better for TTL expiration. \
             Hmm, let me reconsider the whole tombstone map design from scratch again.",
        );
        assert!(self_doubt.len() >= 2400);
        assert!(
            reasoning_is_looping(&self_doubt),
            "spinning-wheels self-doubt spiral must be caught by Pass D"
        );

        // 2b. Structured domain analysis (e.g. translating many fixed-width
        // record fields with repeated terminology, ~0.60-0.65 trigram overlap
        // and 0 backtrack cues) must NOT false-trigger Pass D.
        let mut structured = String::new();
        for i in 0..24 {
            structured.push_str(&format!(
                "Field {i:02} in the fixed width record layout: map offset {} bytes to python field_name_{i} with ascii decoding and range check {}. ",
                i * 10,
                i * 3 + 1
            ));
        }
        assert!(structured.len() >= 2400);
        assert!(
            !reasoning_is_looping(&structured),
            "structured multi-field analysis must not false-trigger Pass D"
        );

        // 3. Productive varied reasoning with UTF-8 punctuation must NOT false-trigger.
        let mut productive = String::new();
        let topics = [
            "lexing string escapes",
            "parsing binary precedence",
            "resolving module imports",
            "checking lifetime bounds",
            "lowering match arms",
            "optimizing tail calls",
            "emitting bytecode tables",
            "verifying stack depth",
            "formatting diagnostic spans",
            "serializing metadata headers",
            "validating config schemas",
            "handling symlink traversal",
            "flushing buffered pipes",
            "reaping child processes",
            "redacting credential tokens",
            "indexing call graph edges",
        ];
        for (i, topic) in topics.iter().enumerate() {
            productive.push_str(&format!(
                "Phase {i} — analyzing {topic} in component_{i}.rs: confirm boundary conditions, verify allocator invariants, and update unit test suite_{i} accordingly. "
            ));
        }
        assert!(productive.len() >= 2400);
        assert!(
            !reasoning_is_looping(&productive),
            "varied productive reasoning must not false-trigger Pass D"
        );
    }

    #[tokio::test]
    async fn chat_completion_carries_over_non_looping_partial_reasoning_on_budget_retry() {
        let server = MockServer::start().await;
        // Emit >6400 bytes of varied, non-looping reasoning with a distinctive conclusion near the end.
        let mut sse = String::new();
        for i in 0..110 {
            let chunk = format!(
                "Step {i}: verified field offset {} and confirmed checksum alignment. ",
                i * 19
            );
            sse.push_str(&format!(
                "data: {{\"choices\":[{{\"delta\":{{\"reasoning\":{}}}}}]}}\n",
                serde_json::to_string(&chunk).unwrap()
            ));
        }
        sse.push_str("data: [DONE]\n");

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"role": "assistant", "content": "applied"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}
            })))
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"port layout"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        let resp = chat_completion(&ctx).await.expect("must recover on retry");
        assert_eq!(resp["choices"][0]["message"]["content"], "applied");

        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 2);
        let retry_body: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        let steer = retry_body["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(
            steer.contains("<partial_reasoning>"),
            "non-looping reasoning overflow should carry over reasoning tail: {steer}"
        );
        assert!(
            steer.contains("confirmed checksum alignment"),
            "carried tail should contain late reasoning content: {steer}"
        );
    }

    #[test]
    fn output_is_degenerating_catches_short_and_long_loops_without_false_positives() {
        // Short repetitive token spiral like `|port|port|port...` in grep args.
        let mut short_loop = "python3 -m tool --help | grep -i \"host".to_string();
        for _ in 0..55 {
            short_loop.push_str("|port");
        }
        assert!(
            output_is_degenerating(&short_loop),
            "repeated |port spiral must be caught as output degeneration"
        );

        // Long phrase loop (5x back-to-back).
        let phrase = "Checking the exact configuration field again before proceeding. ";
        let long_loop = phrase.repeat(5);
        assert!(
            output_is_degenerating(&long_loop),
            "5x contiguous prose repeat must be caught as output degeneration"
        );

        // Legitimate structured code, numeric/hex/null buffers, Markdown tables,
        // boolean/None arrays, and 4 identical table/code lines must NOT trigger.
        let zero_array = format!("buf = [{}0]", "0, ".repeat(64));
        assert!(!output_is_degenerating(&zero_array), "zero array literal must not trigger");

        let hex_array = format!("const uint8_t key[32] = {{{}0x00}};", "0x00, ".repeat(32));
        assert!(!output_is_degenerating(&hex_array), "hex byte array must not trigger");

        let null_escape = format!("payload = b\"{}\"", "\\x00".repeat(80));
        assert!(!output_is_degenerating(&null_escape), "binary null-escape fixture must not trigger");

        let md_table = format!("{}|", "| --- ".repeat(40));
        assert!(!output_is_degenerating(&md_table), "wide markdown table rule must not trigger");

        let bool_array = format!("flags = [{}false]", "false, ".repeat(31));
        assert!(!output_is_degenerating(&bool_array), "32-element boolean array must not trigger");

        let four_rows = "| Column Name | Default Value | Description |\n".repeat(4);
        assert!(!output_is_degenerating(&four_rows), "4 identical table rows must not trigger");

        let normal_code = format!(
            "def f(xs):\n    return [0, 0, 0, 0, 0, 0, 0, 0]\n    # {}\n    x = '0000000000000000000000000000000000000000000000000000000000000000'\n    return x\n",
            "-".repeat(120)
        );
        assert!(
            !output_is_degenerating(&normal_code),
            "normal code with zero-strings and dash dividers must not trigger"
        );
    }

    #[tokio::test]
    async fn chat_completion_aborts_degenerating_tool_arg_stream_and_retries_hotter() {
        let server = MockServer::start().await;
        // Attempt 1: streams a tool call whose arguments degenerate into `|port|port...`.
        let mut sse = String::new();
        sse.push_str(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"tool --help | grep -i \\\\\\\"host\"}}]}}]}\n",
        );
        for _ in 0..55 {
            sse.push_str(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"|port\"}}]}}]}\n",
            );
        }
        sse.push_str("data: [DONE]\n");

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;

        // Attempt 2: clean recovery response.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34}
            })))
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"check flags"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        let resp = chat_completion(&ctx).await.expect("must recover from output degeneration");
        assert_eq!(resp["choices"][0]["message"]["content"], "recovered");

        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 2, "must abort degenerating stream and retry once");
        let retry_body: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(retry_body["stream"], true, "output-loop retry must stay SSE-guarded");
        assert!(retry_body["temperature"].as_f64().unwrap_or(0.0) >= 0.6);
        assert!(retry_body["max_tokens"].as_u64().unwrap_or(99999) <= 4096);
    }

    #[tokio::test]
    async fn chat_completion_never_returns_none_when_attempt_two_is_repetitive() {
        let server = MockServer::start().await;
        // Both attempts stream a repetitive body; attempt 1 retries hotter,
        // and attempt 2 MUST complete cleanly (detect_output_loop=false) rather
        // than aborting into `None`.
        let mut sse = String::new();
        for _ in 0..60 {
            sse.push_str(
                "data: {\"choices\":[{\"delta\":{\"content\":\"|port\"}}]}\n",
            );
        }
        sse.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n");
        sse.push_str("data: [DONE]\n");

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"write repetitive fixture"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        let resp = chat_completion(&ctx)
            .await
            .expect("attempt 2 must finish instead of returning None");
        assert!(
            resp["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .contains("|port")
        );
        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 2);
    }

    #[tokio::test]
    async fn chat_completion_skips_thinking_retry_when_thinking_already_disabled() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"role": "assistant", "content": "partial"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4096, "total_tokens": 4116}
            })))
            .mount(&server)
            .await;

        let convo = vec![json!({"role":"user","content":"write long output"})];
        let uri = server.uri();
        let mut ctx = chat_ctx(&uri, vec![], &convo);
        ctx.model_name = "mimo-v2.6:latest";
        ctx.force_disable_thinking = true;
        let resp = chat_completion(&ctx).await.expect("must return response");
        assert_eq!(resp["choices"][0]["message"]["content"], "partial");
        assert!(resp.get("_itsy_thinking_aborted").is_none());
        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 1, "must not retry thinking-disabled when already disabled");
    }

    #[tokio::test]
    async fn sse_stall_guard_catches_empty_delta_keepalive_streams() {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            let _ = sock.write_all(header.as_bytes()).await;
            // Send continuous empty-delta SSE frames (simulating Ollama silently
            // buffering a degenerate <tool_call> with empty delta chunks).
            for _ in 0..40 {
                let chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"\"},\"index\":0}]}\n\n";
                let frame = format!("{:x}\r\n{chunk}\r\n", chunk.len());
                if sock.write_all(frame.as_bytes()).await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        });

        let client = reqwest::Client::new();
        let res = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .send()
            .await
            .unwrap();
        let out = read_sse_completion_with_stall_limits(
            res,
            &json!({}),
            "mimo-v2.6:latest",
            6400,
            true,
            Duration::from_millis(120),
            Duration::from_millis(120),
            &mut |_| {},
        )
        .await;
        assert!(
            matches!(out, Some(SseCompletion::StalledStream { .. })),
            "empty keepalive SSE frames must not defeat progress stall guard; got {out:?}"
        );
    }
}

