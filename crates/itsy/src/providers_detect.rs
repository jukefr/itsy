//! Local and cloud provider presets, auto-discovery, and context-window probing.
//!
//! Makes setting up local inference servers (Ollama, LM Studio, llama.cpp,
//! vLLM, Jan) effortless and ensures `itsy` accurately detects the *active*
//! runtime context window (e.g., Ollama's `OLLAMA_CONTEXT_LENGTH=32768` via
//! `/api/ps`, rather than the raw GGUF architecture max).

use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use serde::Deserialize;
use serde_json::Value;

/// Static preset describing a popular local or cloud LLM provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub default_url: &'static str,
    pub is_local: bool,
    pub needs_api_key: bool,
    /// Conservative default context window when the server does not advertise
    /// an active runtime window.
    pub default_context_window: Option<u32>,
    pub hint: &'static str,
}

/// Ordered list of supported provider presets (local servers first).
pub const PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "ollama",
        label: "Ollama",
        default_url: "http://localhost:11434/v1",
        is_local: true,
        needs_api_key: false,
        default_context_window: Some(32_768),
        hint: "local · port 11434",
    },
    ProviderPreset {
        id: "lmstudio",
        label: "LM Studio",
        default_url: "http://localhost:1234/v1",
        is_local: true,
        needs_api_key: false,
        default_context_window: Some(32_768),
        hint: "local · port 1234",
    },
    ProviderPreset {
        id: "llamacpp",
        label: "llama.cpp",
        default_url: "http://localhost:8080/v1",
        is_local: true,
        needs_api_key: false,
        default_context_window: None,
        hint: "local · port 8080",
    },
    ProviderPreset {
        id: "vllm",
        label: "vLLM",
        default_url: "http://localhost:8000/v1",
        is_local: true,
        needs_api_key: false,
        default_context_window: None,
        hint: "local · port 8000",
    },
    ProviderPreset {
        id: "jan",
        label: "Jan",
        default_url: "http://localhost:1337/v1",
        is_local: true,
        needs_api_key: false,
        default_context_window: Some(32_768),
        hint: "local · port 1337",
    },
    ProviderPreset {
        id: "openrouter",
        label: "OpenRouter",
        default_url: "https://openrouter.ai/api/v1",
        is_local: false,
        needs_api_key: true,
        default_context_window: None,
        hint: "cloud · API key",
    },
    ProviderPreset {
        id: "openai",
        label: "OpenAI",
        default_url: "https://api.openai.com/v1",
        is_local: false,
        needs_api_key: true,
        default_context_window: None,
        hint: "cloud · API key",
    },
    ProviderPreset {
        id: "anthropic",
        label: "Anthropic",
        default_url: "https://api.anthropic.com/v1",
        is_local: false,
        needs_api_key: true,
        default_context_window: None,
        hint: "cloud · API key",
    },
    ProviderPreset {
        id: "deepseek",
        label: "DeepSeek",
        default_url: "https://api.deepseek.com/v1",
        is_local: false,
        needs_api_key: true,
        default_context_window: None,
        hint: "cloud · API key",
    },
    ProviderPreset {
        id: "custom",
        label: "Custom",
        default_url: "",
        is_local: false,
        needs_api_key: false,
        default_context_window: None,
        hint: "any OpenAI-compatible URL",
    },
];

/// Look up a preset by its short id (case-insensitive).
pub fn preset_by_id(id: &str) -> Option<&'static ProviderPreset> {
    let lower = id.trim().to_ascii_lowercase();
    PRESETS.iter().find(|p| p.id == lower)
}

/// Look up a preset by its display label (case-insensitive, e.g. `"LM Studio"`, `"llama.cpp"`).
fn preset_by_label(label: &str) -> Option<&'static ProviderPreset> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return None;
    }
    PRESETS
        .iter()
        .find(|p| p.label.eq_ignore_ascii_case(trimmed))
}

/// Infer the closest matching preset from a configured base URL.
pub fn preset_for_url(base_url: &str) -> Option<&'static ProviderPreset> {
    let lower = base_url.to_ascii_lowercase();
    if is_ollama_url(&lower) {
        return preset_by_id("ollama");
    }
    if lower.contains(":1234") || lower.contains("lmstudio") {
        return preset_by_id("lmstudio");
    }
    if lower.contains(":8080") || lower.contains("llama") {
        return preset_by_id("llamacpp");
    }
    if lower.contains(":8000") || lower.contains("vllm") {
        return preset_by_id("vllm");
    }
    if lower.contains(":1337") {
        return preset_by_id("jan");
    }
    if lower.contains("openrouter.ai") {
        return preset_by_id("openrouter");
    }
    if lower.contains("api.openai.com") {
        return preset_by_id("openai");
    }
    if lower.contains("anthropic.com") {
        return preset_by_id("anthropic");
    }
    if lower.contains("deepseek.com") {
        return preset_by_id("deepseek");
    }
    None
}

/// True when `base_url` points at an Ollama server.
pub fn is_ollama_url(base_url: &str) -> bool {
    let lower = base_url.to_ascii_lowercase();
    lower.contains(":11434") || lower.contains("ollama")
}

/// Resolve the canonical provider display label used by the TUI header,
/// footer, welcome screen, and `/config` save status. Matches a known preset
/// by configured `provider` id or display label first, falls back to inferring
/// a preset from `base_url`, and otherwise returns the trimmed raw `provider`.
pub fn resolve_provider_label(provider: &str, base_url: &str) -> String {
    preset_by_id(provider)
        .or_else(|| preset_by_label(provider))
        .or_else(|| preset_for_url(base_url))
        .map(|p| p.id.to_string())
        .unwrap_or_else(|| provider.trim().to_string())
}

/// Strip a trailing `/v1` suffix from an OpenAI-compatible base URL to reach
/// server-root endpoints (`/props`, `/api/tags`, `/api/ps`, `/api/show`).
pub fn server_root(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .to_string()
}

/// Default local Ollama base URL, respecting `OLLAMA_HOST` when present.
pub fn default_ollama_base_url() -> String {
    if let Ok(host) = std::env::var("OLLAMA_HOST") {
        let trimmed = host.trim();
        if !trimmed.is_empty() {
            let norm = crate::config::normalize_base_url(trimmed);
            let root = server_root(&norm);
            return format!("{root}/v1");
        }
    }
    "http://localhost:11434/v1".to_string()
}

/// Result of probing a single local server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedServer {
    pub preset_id: &'static str,
    pub label: &'static str,
    pub base_url: String,
    pub models: Vec<String>,
    pub active_context_window: Option<u32>,
}

/// Probe all common local LLM servers concurrently (Ollama, LM Studio,
/// llama.cpp, vLLM, Jan). Unreachable ports fail fast (< 800 ms total).
pub async fn detect_local_servers() -> Vec<DetectedServer> {
    let ollama_url = default_ollama_base_url();
    let (ollama, lmstudio, llamacpp, vllm, jan) = tokio::join!(
        probe_local_ollama(&ollama_url),
        probe_local_openai("lmstudio", "LM Studio", "http://localhost:1234/v1", false),
        probe_local_openai("llamacpp", "llama.cpp", "http://localhost:8080/v1", true),
        probe_local_openai("vllm", "vLLM", "http://localhost:8000/v1", false),
        probe_local_openai("jan", "Jan", "http://localhost:1337/v1", false),
    );
    [ollama, lmstudio, llamacpp, vllm, jan]
        .into_iter()
        .flatten()
        .collect()
}

fn short_client(ms: u64) -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_millis(ms))
        .build()
        .ok()
}

fn auth_headers(api_key: Option<&str>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if let Some(k) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(val) = HeaderValue::from_str(&format!("Bearer {k}")) {
            headers.insert(AUTHORIZATION, val);
        }
    }
    headers
}

#[derive(Debug, Deserialize)]
struct OllamaTagsEnvelope {
    #[serde(default)]
    models: Vec<OllamaTagEntry>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagEntry {
    #[serde(default)]
    name: String,
}

#[derive(Debug, Deserialize)]
struct OllamaPsEnvelope {
    #[serde(default)]
    models: Vec<OllamaPsEntry>,
}

#[derive(Debug, Deserialize)]
struct OllamaPsEntry {
    #[serde(default)]
    name: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    context_length: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsEnvelope {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelEntry {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    top_provider: Option<TopProvider>,
}

#[derive(Debug, Deserialize)]
struct TopProvider {
    #[serde(default)]
    context_length: Option<u32>,
}

async fn probe_local_ollama(base_url: &str) -> Option<DetectedServer> {
    let client = short_client(800)?;
    let root = server_root(base_url);
    let tags_resp = client.get(format!("{root}/api/tags")).send().await.ok()?;
    if !tags_resp.status().is_success() {
        return None;
    }
    let tags: OllamaTagsEnvelope = tags_resp.json().await.ok()?;
    let models: Vec<String> = tags
        .models
        .into_iter()
        .map(|m| m.name)
        .filter(|n| !n.is_empty())
        .collect();

    let empty_headers = HeaderMap::new();
    let active_ctx = probe_ollama_ps(&client, &root, "", &empty_headers).await;

    Some(DetectedServer {
        preset_id: "ollama",
        label: "Ollama",
        base_url: base_url.to_string(),
        models,
        active_context_window: active_ctx,
    })
}

async fn probe_local_openai(
    preset_id: &'static str,
    label: &'static str,
    base_url: &str,
    check_llamacpp_props: bool,
) -> Option<DetectedServer> {
    let client = short_client(800)?;
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let env: OpenAiModelsEnvelope = resp.json().await.ok()?;
    let mut active_ctx = env.data.first().and_then(entry_context_length);
    let models: Vec<String> = env
        .data
        .into_iter()
        .filter_map(|m| m.id)
        .filter(|id| !id.is_empty())
        .collect();

    if check_llamacpp_props && active_ctx.is_none() {
        active_ctx = probe_llamacpp_props(&client, &server_root(base_url), &HeaderMap::new()).await;
    }

    Some(DetectedServer {
        preset_id,
        label,
        base_url: base_url.to_string(),
        models,
        active_context_window: active_ctx,
    })
}

fn entry_context_length(entry: &OpenAiModelEntry) -> Option<u32> {
    entry
        .context_length
        .or(entry.max_context_length)
        .or_else(|| entry.top_provider.as_ref().and_then(|tp| tp.context_length))
        .filter(|&n| n > 0)
}

/// Fetch available model names from an endpoint (supports both OpenAI `/models`
/// and Ollama `/api/tags`).
pub async fn fetch_models_for_endpoint(base_url: &str, api_key: Option<&str>) -> Vec<String> {
    let Some(client) = short_client(3_000) else {
        return Vec::new();
    };
    let headers = auth_headers(api_key);

    // For Ollama, prefer `/api/tags` because it reliably lists every pulled model.
    if is_ollama_url(base_url) {
        let root = server_root(base_url);
        if let Ok(resp) = client
            .get(format!("{root}/api/tags"))
            .headers(headers.clone())
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(tags) = resp.json::<OllamaTagsEnvelope>().await {
                    let models: Vec<String> = tags
                        .models
                        .into_iter()
                        .map(|m| m.name)
                        .filter(|n| !n.is_empty())
                        .collect();
                    if !models.is_empty() {
                        return models;
                    }
                }
            }
        }
    }

    let url = format!("{}/models", base_url.trim_end_matches('/'));
    if let Ok(resp) = client.get(&url).headers(headers).send().await {
        if resp.status().is_success() {
            if let Ok(env) = resp.json::<OpenAiModelsEnvelope>().await {
                return env
                    .data
                    .into_iter()
                    .filter_map(|m| m.id)
                    .filter(|id| !id.is_empty())
                    .collect();
            }
        }
    }
    Vec::new()
}

/// Probe the server for the active runtime context window of `model_name`.
///
/// Order of precedence (most accurate runtime truth first):
/// 1. `llama.cpp` `/props` (`default_generation_settings.n_ctx`)
/// 2. Ollama `/api/ps` (`models[].context_length` — reflects real runtime
///    `OLLAMA_CONTEXT_LENGTH`, not the GGUF's theoretical 256k arch max)
/// 3. Ollama `/api/show` `parameters` (`num_ctx <N>` Modelfile override) or
///    local `OLLAMA_CONTEXT_LENGTH` env var when targeting Ollama
/// 4. OpenAI-compatible `/models` (`context_length` / `max_context_length` /
///    `top_provider.context_length` — used by LM Studio, vLLM, OpenRouter)
pub async fn probe_context_window(
    base_url: &str,
    model_name: &str,
    api_key: Option<&str>,
) -> Option<u32> {
    let client = short_client(2_500)?;
    let headers = auth_headers(api_key);
    let root = server_root(base_url);

    // 1. llama.cpp `/props`
    if let Some(n_ctx) = probe_llamacpp_props(&client, &root, &headers).await {
        return Some(n_ctx);
    }

    // 2. Ollama `/api/ps` (exact runtime context length of the loaded model)
    if let Some(n_ctx) = probe_ollama_ps(&client, &root, model_name, &headers).await {
        return Some(n_ctx);
    }

    // 3. Ollama `/api/show` explicit `num_ctx` parameter + local env override
    if is_ollama_url(base_url) {
        if let Some(n_ctx) = probe_ollama_show_num_ctx(&client, &root, model_name, &headers).await {
            return Some(n_ctx);
        }
        if let Ok(raw) = std::env::var("OLLAMA_CONTEXT_LENGTH") {
            if let Ok(n) = raw.trim().parse::<u32>() {
                if n >= 1024 {
                    return Some(n);
                }
            }
        }
    }

    // 4. OpenAI-compatible `/models`
    probe_openai_models_ctx(&client, base_url, model_name, &headers).await
}

async fn probe_llamacpp_props(
    client: &reqwest::Client,
    root: &str,
    headers: &HeaderMap,
) -> Option<u32> {
    let resp = client
        .get(format!("{root}/props"))
        .headers(headers.clone())
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let data: Value = resp.json().await.ok()?;
    data.pointer("/default_generation_settings/n_ctx")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
        .filter(|&n| n > 0)
}

async fn probe_ollama_ps(
    client: &reqwest::Client,
    root: &str,
    model_name: &str,
    headers: &HeaderMap,
) -> Option<u32> {
    let resp = client
        .get(format!("{root}/api/ps"))
        .headers(headers.clone())
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let ps: OllamaPsEnvelope = resp.json().await.ok()?;
    if ps.models.is_empty() {
        return None;
    }
    let needle = normalize_ollama_name(model_name);
    if !needle.is_empty() {
        // Exact match first, then base-name match (ignoring `:latest`).
        for entry in &ps.models {
            let n1 = normalize_ollama_name(&entry.name);
            let n2 = normalize_ollama_name(&entry.model);
            if n1 == needle || n2 == needle {
                if let Some(ctx) = entry.context_length.filter(|&c| c > 0) {
                    return Some(ctx);
                }
            }
        }
    }
    // If only one model is loaded (or no needle given), return its runtime window.
    if ps.models.len() == 1 || needle.is_empty() {
        return ps.models[0].context_length.filter(|&c| c > 0);
    }
    None
}

async fn probe_ollama_show_num_ctx(
    client: &reqwest::Client,
    root: &str,
    model_name: &str,
    headers: &HeaderMap,
) -> Option<u32> {
    if model_name.trim().is_empty() {
        return None;
    }
    let resp = client
        .post(format!("{root}/api/show"))
        .headers(headers.clone())
        .json(&serde_json::json!({ "name": model_name }))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let data: Value = resp.json().await.ok()?;
    let params = data.get("parameters").and_then(|v| v.as_str())?;
    parse_ollama_num_ctx(params)
}

/// Extract an explicit `num_ctx <N>` setting from Ollama `/api/show`'s
/// `parameters` block. Returns `None` if no explicit `num_ctx` is configured.
pub fn parse_ollama_num_ctx(parameters: &str) -> Option<u32> {
    for line in parameters.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(key), Some(val)) = (parts.next(), parts.next()) {
            if key.eq_ignore_ascii_case("num_ctx") {
                if let Ok(n) = val.parse::<u32>() {
                    if n >= 1024 {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

fn normalize_ollama_name(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    lower.strip_suffix(":latest").unwrap_or(&lower).to_string()
}

async fn probe_openai_models_ctx(
    client: &reqwest::Client,
    base_url: &str,
    model_name: &str,
    headers: &HeaderMap,
) -> Option<u32> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .headers(headers.clone())
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let env: OpenAiModelsEnvelope = resp.json().await.ok()?;
    let needle = model_name.trim().to_ascii_lowercase();
    let mut exact: Option<&OpenAiModelEntry> = None;
    let mut fuzzy: Option<&OpenAiModelEntry> = None;
    for entry in &env.data {
        if let Some(id) = entry.id.as_deref() {
            let id_l = id.to_ascii_lowercase();
            if id_l == needle {
                exact = Some(entry);
                break;
            } else if !needle.is_empty() && (id_l.contains(&needle) || needle.contains(&id_l)) {
                fuzzy.get_or_insert(entry);
            }
        }
    }
    exact.or(fuzzy).and_then(entry_context_length)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn preset_lookup_and_url_inference() {
        assert_eq!(preset_by_id("ollama").unwrap().default_context_window, Some(32_768));
        assert_eq!(preset_by_id("lmstudio").unwrap().default_url, "http://localhost:1234/v1");
        assert_eq!(preset_for_url("http://127.0.0.1:11434/v1").unwrap().id, "ollama");
        assert_eq!(preset_for_url("http://localhost:1234/v1").unwrap().id, "lmstudio");
        assert_eq!(preset_for_url("http://localhost:8080/v1").unwrap().id, "llamacpp");
        assert_eq!(preset_for_url("https://openrouter.ai/api/v1").unwrap().id, "openrouter");
    }

    #[test]
    fn resolve_provider_label_normalizes_presets_infers_url_and_trims_custom() {
        assert_eq!(resolve_provider_label("OLLAMA", "http://10.0.0.5:9000/v1"), "ollama");
        assert_eq!(resolve_provider_label("LM Studio", "http://10.0.0.5:9000/v1"), "lmstudio");
        assert_eq!(resolve_provider_label("llama.cpp", "http://10.0.0.5:9000/v1"), "llamacpp");
        assert_eq!(resolve_provider_label("", "http://localhost:11434/v1"), "ollama");
        assert_eq!(resolve_provider_label("unknown", "http://localhost:1234/v1"), "lmstudio");
        assert_eq!(resolve_provider_label("custom", "https://my-host.internal/v1"), "custom");
        assert_eq!(resolve_provider_label("  my-gw  ", "https://my-host.internal/v1"), "my-gw");
        assert_eq!(resolve_provider_label("   ", "https://my-host.internal/v1"), "");
    }

    #[test]
    fn server_root_strips_v1_cleanly() {
        assert_eq!(server_root("http://localhost:11434/v1"), "http://localhost:11434");
        assert_eq!(server_root("http://localhost:11434/v1/"), "http://localhost:11434");
        assert_eq!(server_root("http://localhost:8080"), "http://localhost:8080");
    }

    #[test]
    fn parse_ollama_num_ctx_extracts_override() {
        let params = "temperature 0.7\nnum_ctx 32768\nstop \"<|im_end|>\"";
        assert_eq!(parse_ollama_num_ctx(params), Some(32_768));
        assert_eq!(parse_ollama_num_ctx("temperature 0.7"), None);
    }

    #[tokio::test]
    async fn probe_context_window_reads_ollama_ps_runtime_32k() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/ps"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{
                    "name": "mimo-v2.6:latest",
                    "model": "mimo-v2.6:latest",
                    "context_length": 32768
                }]
            })))
            .mount(&server)
            .await;

        let base = format!("{}/v1", server.uri());
        let ctx = probe_context_window(&base, "mimo-v2.6", None).await;
        assert_eq!(ctx, Some(32_768));
    }

    #[tokio::test]
    async fn probe_context_window_reads_llamacpp_props() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "default_generation_settings": { "n_ctx": 65536 }
            })))
            .mount(&server)
            .await;

        let base = format!("{}/v1", server.uri());
        let ctx = probe_context_window(&base, "qwen3", None).await;
        assert_eq!(ctx, Some(65_536));
    }

    #[tokio::test]
    async fn probe_context_window_reads_openai_models_context_length() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{
                    "id": "qwen3-coder-30b",
                    "max_context_length": 40960
                }]
            })))
            .mount(&server)
            .await;

        let base = format!("{}/v1", server.uri());
        let ctx = probe_context_window(&base, "qwen3-coder-30b", None).await;
        assert_eq!(ctx, Some(40_960));
    }

    #[tokio::test]
    async fn fetch_models_reads_openai_models() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    { "id": "mimo-v2.6:latest" },
                    { "id": "qwen3:8b" }
                ]
            })))
            .mount(&server)
            .await;

        let base = format!("{}/v1", server.uri());
        let models = fetch_models_for_endpoint(&base, None).await;
        assert_eq!(models, vec!["mimo-v2.6:latest", "qwen3:8b"]);
    }

    #[tokio::test]
    async fn probe_context_window_forwards_auth_header_to_ollama_ps_and_show() {
        use wiremock::matchers::header;

        // 1. Authenticated `/api/ps`
        let server_ps = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/ps"))
            .and(header("authorization", "Bearer ollama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{"name": "qwen3:latest", "model": "qwen3:latest", "context_length": 24576}]
            })))
            .mount(&server_ps)
            .await;

        let base_ps = format!("{}/v1", server_ps.uri());
        assert_eq!(
            probe_context_window(&base_ps, "qwen3", Some("ollama-secret")).await,
            Some(24_576),
            "must forward Bearer auth header to /api/ps"
        );

        // 2. Authenticated `/api/show` helper directly
        let server_show = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(header("authorization", "Bearer show-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "parameters": "temperature 0.7\nnum_ctx 16384\n"
            })))
            .mount(&server_show)
            .await;

        let client = short_client(2_500).unwrap();
        let headers = auth_headers(Some("show-secret"));
        assert_eq!(
            probe_ollama_show_num_ctx(&client, &server_show.uri(), "qwen3", &headers).await,
            Some(16_384),
            "must forward Bearer auth header to /api/show"
        );
    }
}
