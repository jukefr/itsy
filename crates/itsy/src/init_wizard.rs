//! Interactive setup wizard. Runs on first launch (no config file present)
//! and is also exposed via `itsy --init`. Writes a fully-formed
//! `~/.config/itsy/config.toml` so subsequent launches can boot without
//! prompting.

use std::io::{self, BufRead, Write};

use anyhow::Result;
use once_cell::sync::Lazy;
use regex::Regex;

use crate::config::{
    ConfigFile, ContextConfig, GitConfig, ModelConfig, ToolsConfig, TuiConfig,
    CURRENT_CONFIG_VERSION,
};
use crate::paths;
use crate::providers_detect::{self, DetectedServer, ProviderPreset, PRESETS};

fn provider_for(choice: &str) -> (&'static str, &'static ProviderPreset) {
    let trimmed = choice.trim();
    if let Ok(idx) = trimmed.parse::<usize>() {
        if idx >= 1 && idx <= PRESETS.len() {
            let p = &PRESETS[idx - 1];
            return (p.id, p);
        }
    }
    if let Some(p) = providers_detect::preset_by_id(trimmed) {
        return (p.id, p);
    }
    let custom = providers_detect::preset_by_id("custom").expect("custom preset exists");
    (custom.id, custom)
}

fn ask(prompt: &str, default: &str) -> String {
    let label = if default.is_empty() { format!("{prompt}: ") } else { format!("{prompt} [{default}]: ") };
    print!("{label}");
    io::stdout().flush().ok();
    let mut line = String::new();
    let _ = io::stdin().lock().read_line(&mut line);
    let trimmed = line.trim();
    if trimmed.is_empty() { default.to_string() } else { trimmed.to_string() }
}

fn ask_bool(prompt: &str, default: bool) -> bool {
    let d = if default { "Y/n" } else { "y/N" };
    let ans = ask(&format!("  {prompt} ({d})"), if default { "y" } else { "n" });
    matches!(ans.trim().to_lowercase().as_str(), "y" | "yes" | "true" | "1")
}

/// True if no config file is present at the canonical location.
pub fn is_first_launch() -> bool {
    !paths::config_file().exists()
}

// ---------------------------------------------------------------------------
// Model name introspection
// ---------------------------------------------------------------------------

/// Inspected facts about a model name. All best-effort heuristics.
#[derive(Debug, Clone, Default)]
pub struct ModelHints {
    pub family: Option<String>,
    pub quant: Option<String>,
    pub quant_tier: &'static str,
    pub dense_total_b: Option<f64>,
    pub moe_experts: Option<u32>,
    pub moe_per_expert_b: Option<f64>,
    pub active_params_b: Option<f64>,
    pub is_reasoning: bool,
}

// Quantization marker, e.g. Q4_K_M, IQ2_XXS, Q8_0, F16, BF16, FP16.
// Anchored to a word boundary so we don't catch random Q-letter substrings.
static QUANT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b(IQ[1-4](?:_[A-Z0-9]+)*|Q[2-8](?:_[KM0-9]+)*|F16|FP16|BF16|F32)\b")
        .expect("quant regex")
});

// Active params marker for MoE, e.g. A3B, A22B
static ACTIVE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)A(\d+(?:\.\d+)?)B\b").expect("active regex"));

// Mixture-of-experts shorthand, e.g. 8x7B, 8x22B
static MOE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\b(\d+)x(\d+(?:\.\d+)?)B\b").expect("moe regex"));

// Dense total param marker, e.g. 7B, 35B, 1.5B
static DENSE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)(\d+(?:\.\d+)?)B\b").expect("dense regex"));

// Reasoning-model name fragments.
//
// The Claude family names we treat as reasoning-capable are 3.7 and any 4.x,
// regardless of the line (opus/sonnet/haiku). So we match either the literal
// `claude-3-7`/`claude-3.7` token *or* any `claude-…-4(-…)?` shape.
static REASONING_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?ix)
        (?: (?:^|[^a-z]) (?: o1 | o3 | o4 | qwen3 | qwq | mimo | deepseek-r | deepseek-v3-reason ) (?:[^a-z]|$) )
        |
        (?: claude (?: -[a-z]+ )* - (?: 3[._-]7 | 4 ) (?: [^a-z] | $ ) )
        ",
    )
    .expect("reasoning regex")
});

const FAMILIES: &[&str] = &[
    "gemma", "qwen", "mimo", "llama", "mistral", "phi", "deepseek", "codellama", "claude", "gpt",
];

fn quant_tier_for(marker: &str) -> &'static str {
    let m = marker.to_uppercase();
    if m.starts_with("IQ1") || m.starts_with("IQ2") || m.starts_with("Q2") {
        "tiny"
    } else if m.starts_with("IQ3") || m.starts_with("Q3") {
        "low"
    } else if m.starts_with("IQ4") || m.starts_with("Q4") {
        "balanced"
    } else if m.starts_with("Q5") || m.starts_with("Q6") {
        "good"
    } else if m.starts_with("Q8") || m == "F16" || m == "FP16" || m == "BF16" || m == "F32" {
        "high"
    } else {
        "unknown"
    }
}

/// Parse a model name string into best-effort hints.
pub fn detect_model_hints(model_name: &str) -> ModelHints {
    let lower = model_name.to_lowercase();
    let mut hints = ModelHints { quant_tier: "unknown", ..Default::default() };

    // Family
    for fam in FAMILIES {
        if lower.contains(fam) {
            hints.family = Some((*fam).into());
            break;
        }
    }

    // Quantization
    if let Some(cap) = QUANT_RE.captures(model_name) {
        let raw = cap.get(1).unwrap().as_str();
        hints.quant = Some(raw.to_string());
        hints.quant_tier = quant_tier_for(raw);
    }

    // MoE: NxYB
    if let Some(cap) = MOE_RE.captures(model_name) {
        if let (Some(x), Some(y)) = (cap.get(1), cap.get(2)) {
            if let (Ok(experts), Ok(per)) = (x.as_str().parse::<u32>(), y.as_str().parse::<f64>()) {
                hints.moe_experts = Some(experts);
                hints.moe_per_expert_b = Some(per);
            }
        }
    }

    // Active params (e.g. A3B)
    if let Some(cap) = ACTIVE_RE.captures(model_name) {
        if let Ok(v) = cap.get(1).unwrap().as_str().parse::<f64>() {
            hints.active_params_b = Some(v);
        }
    }

    // Dense total — only when neither MoE nor active marker matched, to avoid
    // double-counting the same digits. Pick the largest "NB" token found.
    if hints.moe_experts.is_none() && hints.active_params_b.is_none() {
        let mut best: Option<f64> = None;
        for cap in DENSE_RE.captures_iter(model_name) {
            if let Ok(v) = cap.get(1).unwrap().as_str().parse::<f64>() {
                if best.map(|b| v > b).unwrap_or(true) {
                    best = Some(v);
                }
            }
        }
        hints.dense_total_b = best;
    }

    // Reasoning
    hints.is_reasoning = REASONING_RE.is_match(&lower);

    hints
}

// ---------------------------------------------------------------------------
// Async-to-sync helpers for interactive wizard
// ---------------------------------------------------------------------------

fn run_async<F, T>(fut: F) -> Option<T>
where
    F: std::future::Future<Output = T> + Send,
    T: Send,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            Some(tokio::task::block_in_place(|| handle.block_on(fut)))
        }
        Ok(_) => std::thread::scope(|s| {
            s.spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .ok()?;
                Some(rt.block_on(fut))
            })
            .join()
            .ok()
            .flatten()
        }),
        Err(_) => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .ok()?;
            Some(rt.block_on(fut))
        }
    }
}

/// Probe the server for the actual runtime context length of `model_name`.
pub async fn probe_context_window(base_url: &str, model_name: &str) -> Option<u32> {
    providers_detect::probe_context_window(base_url, model_name, None).await
}

fn family_default_window(family: Option<&str>, model_name_lower: &str) -> u32 {
    match family {
        Some("gemma") if model_name_lower.contains("4") => 32_768,
        Some("qwen") if model_name_lower.contains("qwen3") => 32_768,
        Some("mimo") => 32_768,
        Some("mistral") if model_name_lower.contains("nemo") => 128_000,
        _ => 8_192,
    }
}

fn budget_pct_for(window: u32) -> u32 {
    if window >= 32_000 {
        70
    } else if window >= 16_000 {
        60
    } else {
        50
    }
}

fn routing_for(window: u32) -> &'static str {
    if window <= 16_000 { "two_stage" } else { "direct" }
}

fn synchronous_probe(base_url: &str, model_name: &str, api_key: Option<&str>) -> Option<u32> {
    if model_name.is_empty() {
        return None;
    }
    run_async(providers_detect::probe_context_window(base_url, model_name, api_key)).flatten()
}

fn pick_model_interactive(models: &[String]) -> String {
    if models.is_empty() {
        return ask("  Model name (as shown by the server)", "");
    }
    println!("\n  Available models:");
    for (idx, m) in models.iter().take(15).enumerate() {
        println!("    {:>2}) {m}", idx + 1);
    }
    if models.len() > 15 {
        println!("    ... ({} more — type any model name directly)", models.len() - 15);
    }
    println!();
    let ans = ask("  Choose model (number or name)", "1");
    if let Ok(n) = ans.trim().parse::<usize>() {
        if n >= 1 && n <= models.len() {
            return models[n - 1].clone();
        }
    }
    ans
}

fn print_detected(hints: &ModelHints, window: u32, source: &str) {
    println!("\n  Detected:");
    if let Some(fam) = &hints.family {
        println!("    family       : {fam}");
    } else {
        println!("    family       : (unknown)");
    }
    match (&hints.quant, hints.quant_tier) {
        (Some(q), tier) => println!("    quant        : {q}  (tier: {tier})"),
        (None, _) => println!("    quant        : (none / full precision)"),
    }
    if let (Some(experts), Some(per)) = (hints.moe_experts, hints.moe_per_expert_b) {
        println!("    params       : MoE {experts}x{per}B");
    } else if let Some(active) = hints.active_params_b {
        println!("    params       : active {active}B (MoE-style A*B marker)");
    } else if let Some(total) = hints.dense_total_b {
        println!("    params       : dense {total}B");
    } else {
        println!("    params       : (unknown)");
    }
    println!("    reasoning    : {}", if hints.is_reasoning { "yes" } else { "no" });
    println!("    context window: {window} ({source})");
    if hints.is_reasoning {
        println!("    note: reasoning model — thinking-budget fields will be sent.");
    }
}

fn choose_preset_manually() -> (&'static str, &'static ProviderPreset, String, Vec<String>, Option<u32>) {
    println!("  Providers:");
    for (idx, preset) in PRESETS.iter().enumerate() {
        println!("    {:>2}) {:<14} ({})", idx + 1, preset.label, preset.hint);
    }
    println!();

    let choice = ask(&format!("  Choose provider (1-{})", PRESETS.len()), "1");
    let (provider_id, prov) = provider_for(&choice);
    let default_url = if prov.id == "ollama" {
        providers_detect::default_ollama_base_url()
    } else {
        prov.default_url.to_string()
    };
    let base_url = if default_url.is_empty() {
        ask("  Base URL (e.g. http://host:port/v1)", "http://localhost:11434/v1")
    } else {
        ask("  Base URL", &default_url)
    };
    (provider_id, prov, base_url, Vec::new(), None)
}

/// Run the wizard interactively, write the resulting config to disk, and
/// return the populated [`ConfigFile`].
pub fn run() -> Result<ConfigFile> {
    // While this guard is held, a Ctrl+C cleanly exits the process
    // (the synchronous read_line() calls below block in the kernel and
    // can't observe a cooperative interrupt counter).
    let _interrupt_guard = crate::interrupt::WizardGuard::enter();

    println!("\n  ⚡ itsy Setup");
    println!("  ─────────────────────────────────\n");
    println!("  Config path: {}", paths::config_file().display());
    println!("  Tip: you can change any of these later inside the TUI with Ctrl+, (/config).\n");

    // Auto-detect running local model servers (Ollama, LM Studio, llama.cpp, vLLM, Jan).
    let detected: Vec<DetectedServer> =
        run_async(providers_detect::detect_local_servers()).unwrap_or_default();

    let (provider_id, prov, base_url, discovered_models, detected_server_ctx) =
        if !detected.is_empty() {
            println!("  Running local servers detected:");
            for (idx, srv) in detected.iter().enumerate() {
                let model_summary = if srv.models.is_empty() {
                    "no models loaded".to_string()
                } else {
                    format!(
                        "{} model(s): {}",
                        srv.models.len(),
                        srv.models.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
                    )
                };
                println!("    {}) {:<12} ({}) — {}", idx + 1, srv.label, srv.base_url, model_summary);
            }
            let other_idx = detected.len() + 1;
            println!("    {}) Choose another local or cloud provider\n", other_idx);

            let pick = ask(&format!("  Choose (1-{other_idx})"), "1");
            if let Ok(n) = pick.trim().parse::<usize>() {
                if n >= 1 && n <= detected.len() {
                    let srv = &detected[n - 1];
                    let p = providers_detect::preset_by_id(srv.preset_id)
                        .expect("detected preset id exists");
                    (
                        p.id,
                        p,
                        srv.base_url.clone(),
                        srv.models.clone(),
                        srv.active_context_window,
                    )
                } else {
                    choose_preset_manually()
                }
            } else {
                choose_preset_manually()
            }
        } else {
            choose_preset_manually()
        };

    let normalized_base = crate::config::normalize_base_url(&base_url);

    let api_key = if prov.needs_api_key {
        let k = ask("  API key", "");
        if k.is_empty() {
            println!("  ⚠ No API key entered. You can set it later in /config or via env.");
        }
        if k.is_empty() { None } else { Some(k) }
    } else if !prov.is_local && ask_bool("Does your server require an API key?", false) {
        let k = ask("  API key", "");
        if k.is_empty() { None } else { Some(k) }
    } else {
        None
    };

    let models = if !discovered_models.is_empty() {
        discovered_models
    } else {
        run_async(providers_detect::fetch_models_for_endpoint(
            &normalized_base,
            api_key.as_deref(),
        ))
        .unwrap_or_default()
    };

    let model_name = pick_model_interactive(&models);
    if model_name.is_empty() {
        println!("  ⚠ No model specified. Use /model or Ctrl+, (/config) later.");
    }

    // Detect hints from the model name and probe the server for the active
    // runtime context length (llama.cpp /props, Ollama /api/ps, /models).
    let hints = detect_model_hints(&model_name);
    let lower_name = model_name.to_lowercase();
    let family_default = family_default_window(hints.family.as_deref(), &lower_name);

    let (detected_window, window_source) =
        if let Some(w) = synchronous_probe(&normalized_base, &model_name, api_key.as_deref()) {
            (w, "detected from server")
        } else if let Some(w) = detected_server_ctx {
            (w, "detected from server")
        } else if let Some(w) = prov.default_context_window {
            (w, "provider default")
        } else {
            (family_default, "family default")
        };

    print_detected(&hints, detected_window, window_source);

    // Defaults derived from the detected window + quant tier.
    let default_budget = budget_pct_for(detected_window);
    let default_routing = routing_for(detected_window);
    let is_tiny = hints.quant_tier == "tiny";
    let default_bash_timeout: u32 = if is_tiny && hints.is_reasoning { 60 } else { 30 };

    if is_tiny {
        println!(
            "  ⚠ {} quant detected — output quality may be limited.",
            hints.quant.clone().unwrap_or_else(|| "tiny".into())
        );
    }

    let auto_approve = ask_bool("Auto-approve tool calls? (no = ask each time)", false);
    let auto_commit = ask_bool("Auto-commit changes after each turn?", false);
    let theme = ask("  Theme (tokyo-night / catppuccin-mocha / dracula / gruvbox-dark / rose-pine / adaptive / light / minimal)", "tokyo-night");

    // Override prompts for the smart-detected values so users can tweak.
    let budget_str = ask(
        "  Context budget percent",
        &default_budget.to_string(),
    );
    let max_budget_pct: u32 = budget_str.parse().unwrap_or(default_budget);

    let window_str = ask(
        "  Context window (tokens)",
        &detected_window.to_string(),
    );
    let detected_window_final: u32 = window_str.parse().unwrap_or(detected_window);

    let timeout_str = ask("  Bash tool timeout (seconds)", &default_bash_timeout.to_string());
    let bash_timeout: u32 = timeout_str.parse().unwrap_or(default_bash_timeout);

    let routing_choice = ask(
        "  Tool routing (direct / two_stage)",
        default_routing,
    );
    let tool_routing = match routing_choice.trim().to_lowercase().as_str() {
        "two_stage" | "two-stage" | "twostage" => "two_stage".into(),
        _ => "direct".into(),
    };

    // Small-model safeguards — bulk-on for tiny quants, otherwise ask
    // whether to enable. All are individually overridable via `ITSY_*`
    // env vars or by editing the TOML later.
    let safeguards_default = matches!(hints.quant_tier, "tiny" | "low" | "balanced" | "unknown");
    let safeguards_all = ask_bool(
        "Enable small-model safeguards (snapshot/write-guard/trust-decay/bootstrap)?",
        safeguards_default,
    );

    // Thinking-budget cap for reasoning models. 0 = use per-task heuristic.
    let thinking_budget: u32 = if hints.is_reasoning {
        let default = "8000".to_string();
        ask("  Thinking-token budget per turn (0 = heuristic)", &default)
            .parse()
            .unwrap_or(8000)
    } else {
        0
    };

    // LLM-cost features — each adds a round-trip per turn or per failure.
    // Auto-suggest on for tiny quants (where recovery is most valuable)
    // since they fail more often; off by default otherwise to keep
    // latency tight on bigger models.
    let error_diagnosis = ask_bool(
        "Diagnose bash failures with an extra LLM call? (off by default for local KV cache speed)",
        false,
    );
    let clarifier = ask_bool(
        "Ask the model to clarify when the user message is vague?",
        true,
    );
    let context_retrieval = ask_bool(
        "Inject code-graph hits into the system prompt for long messages?",
        true,
    );
    let validate_edits = ask_bool(
        "LLM self-critique after every successful write/patch? (extra LLM call per edit)",
        false,
    );
    let features = crate::config::FeaturesConfig {
        snapshot: safeguards_all,
        snapshot_auto_rollback: safeguards_all,
        write_guard: safeguards_all,
        bootstrap: safeguards_all,
        bootstrap_max_chars: 4000,
        temp_adapt: safeguards_all,
        thinking_budget,
        clarifier,
        error_diagnosis,
        validate_edits,
        context_retrieval,
    };

    let web_browse = ask_bool("Enable web_search / web_fetch tools?", true);
    let shell_persist = ask_bool("Use a persistent shell (cd src; ls works as expected)?", true);
    let allow_outside_paths = ask_bool(
        "Allow read/write tools to touch absolute paths outside the project root (e.g. /data, /tmp)?",
        true,
    );

    let file = ConfigFile {
        version: CURRENT_CONFIG_VERSION.into(),
        model: Some(ModelConfig {
            provider: provider_id.into(),
            name: model_name,
            base_url: normalized_base,
            timeout: 600,
            api_key,
            temperature: None,
            seed: None,
        }),
        context: Some(ContextConfig {
            max_budget_pct,
            detected_window: detected_window_final,
            working_memory_tokens: 500,
            summary_threshold: 200,
        }),
        tools: Some(ToolsConfig {
            bash_timeout,
            tool_routing,
            web_browse,
            shell_persist,
            shell_contain: false,
            rtk: true,
        }),
        tui: Some(TuiConfig {
            show_token_usage: true,
            auto_approve,
            theme,
            classic: false,
        }),
        git: Some(GitConfig { auto_commit }),
        features: Some(features),
        models: None,
        limits: Some(crate::config::LimitsConfig::default()),
        security: Some(crate::config::SecurityConfig {
            allow_outside_paths,
            ..Default::default()
        }),
        diff: Some(crate::config::DiffConfig::default()),
        filetree: Some(crate::config::FileTreeConfig::default()),
        snapshots: Some(crate::config::SnapshotPathsConfig::default()),
        code_graph: Some(crate::config::CodeGraphConfig::default()),
        tests: Some(crate::config::TestsConfig::default()),
        traces: Some(crate::config::TracesConfig::default()),
        telemetry: None,
        dedup: Some(crate::config::DedupConfig::default()),
        plugins: Some(crate::config::PluginsConfig::default()),
        diag: Some(crate::config::DiagConfig::default()),
        updates: Some(crate::config::UpdatesConfig::default()),
        second_opinion: None,
    };

    paths::ensure_config_dirs()?;
    let path = paths::config_file();
    file.save_to_path(&path)?;
    println!("\n  ✓ Wrote {}", path.display());
    println!("    State for each project lives under {}/projects/<id>/.\n", paths::config_dir().display());
    Ok(file)
}

/// One-shot non-interactive write of a default config. Used by smoke tests
/// and by `--init --non-interactive`.
pub fn write_default() -> Result<ConfigFile> {
    // (write_default no longer reads ITSY_MODEL/ITSY_BASE_URL — pass
    //  values via --init/--model/--endpoint or fill in the TOML.)
    let file = ConfigFile {
        version: CURRENT_CONFIG_VERSION.into(),
        model: Some(ModelConfig {
            provider: "openai".into(),
            name: String::new(),
            base_url: "http://localhost:1234/v1".into(),
            timeout: 300,
            api_key: None,
            temperature: None,
            seed: None,
        }),
        context: Some(ContextConfig {
            max_budget_pct: 70,
            detected_window: 128_000,
            working_memory_tokens: 500,
            summary_threshold: 200,
        }),
        tools: Some(ToolsConfig {
            bash_timeout: 30,
            tool_routing: "direct".into(),
            web_browse: false,
            shell_persist: true,
            shell_contain: false,
            rtk: true,
        }),
        tui: Some(TuiConfig {
            show_token_usage: true,
            auto_approve: false,
            theme: "dark".into(),
            classic: false,
        }),
        git: Some(GitConfig { auto_commit: false }),
        features: Some(crate::config::FeaturesConfig::default()),
        models: None,
        limits: Some(crate::config::LimitsConfig::default()),
        security: Some(crate::config::SecurityConfig::default()),
        diff: Some(crate::config::DiffConfig::default()),
        filetree: Some(crate::config::FileTreeConfig::default()),
        snapshots: Some(crate::config::SnapshotPathsConfig::default()),
        code_graph: Some(crate::config::CodeGraphConfig::default()),
        tests: Some(crate::config::TestsConfig::default()),
        traces: Some(crate::config::TracesConfig::default()),
        telemetry: None,
        dedup: Some(crate::config::DedupConfig::default()),
        plugins: Some(crate::config::PluginsConfig::default()),
        diag: Some(crate::config::DiagConfig::default()),
        updates: Some(crate::config::UpdatesConfig::default()),
        second_opinion: None,
    };
    paths::ensure_config_dirs()?;
    file.save_to_path(&paths::config_file())?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_qwen3_iq2_gguf() {
        let h = detect_model_hints("unsloth/Qwen3.6-35B-A3B-GGUF:IQ2_XXS");
        assert_eq!(h.family.as_deref(), Some("qwen"));
        assert_eq!(h.quant.as_deref(), Some("IQ2_XXS"));
        assert_eq!(h.quant_tier, "tiny");
        assert_eq!(h.active_params_b, Some(3.0));
        // Active-params marker present, so dense_total_b should be untouched
        // to avoid double-counting the "35B" portion.
        assert!(h.dense_total_b.is_none());
        assert!(h.is_reasoning, "qwen3 should be flagged as reasoning");
    }

    #[test]
    fn detects_gpt_4o_mini() {
        let h = detect_model_hints("gpt-4o-mini");
        assert_eq!(h.family.as_deref(), Some("gpt"));
        assert!(h.quant.is_none());
        assert_eq!(h.quant_tier, "unknown");
        assert!(!h.is_reasoning);
        // "4" is not "4B" so no params should be picked up.
        assert!(h.dense_total_b.is_none());
        assert!(h.active_params_b.is_none());
    }

    #[test]
    fn detects_claude_sonnet_45() {
        let h = detect_model_hints("claude-sonnet-4-5");
        assert_eq!(h.family.as_deref(), Some("claude"));
        // claude-4 family bucket
        assert!(h.is_reasoning);
        assert!(h.quant.is_none());
    }

    #[test]
    fn detects_o3_mini_reasoning() {
        let h = detect_model_hints("o3-mini");
        assert!(h.is_reasoning, "o3-mini must be flagged reasoning");
        assert_eq!(h.quant_tier, "unknown");
    }

    #[test]
    fn detects_mixtral_moe() {
        let h = detect_model_hints("Mixtral-8x7B-Instruct-v0.1-Q5_K_M");
        assert_eq!(h.moe_experts, Some(8));
        assert_eq!(h.moe_per_expert_b, Some(7.0));
        assert_eq!(h.quant.as_deref(), Some("Q5_K_M"));
        assert_eq!(h.quant_tier, "good");
    }

    // ── quant_tier_for ─────────────────────────────────────────────────────

    #[test]
    fn quant_tier_classification() {
        assert_eq!(quant_tier_for("IQ1_S"), "tiny");
        assert_eq!(quant_tier_for("IQ2_XXS"), "tiny");
        assert_eq!(quant_tier_for("Q2_K"), "tiny");
        assert_eq!(quant_tier_for("IQ3_XS"), "low");
        assert_eq!(quant_tier_for("Q3_K_M"), "low");
        assert_eq!(quant_tier_for("IQ4_XS"), "balanced");
        assert_eq!(quant_tier_for("Q4_K_M"), "balanced");
        assert_eq!(quant_tier_for("Q5_K_M"), "good");
        assert_eq!(quant_tier_for("Q6_K"), "good");
        assert_eq!(quant_tier_for("Q8_0"), "high");
        assert_eq!(quant_tier_for("F16"), "high");
        assert_eq!(quant_tier_for("BF16"), "high");
        assert_eq!(quant_tier_for("F32"), "high");
        assert_eq!(quant_tier_for("nonsense"), "unknown");
        assert_eq!(quant_tier_for(""), "unknown");
    }

    /// Case-insensitive quant tier classification.
    #[test]
    fn quant_tier_is_case_insensitive() {
        assert_eq!(quant_tier_for("q5_k_m"), "good");
        assert_eq!(quant_tier_for("iq2_xxs"), "tiny");
        assert_eq!(quant_tier_for("f16"), "high");
    }

    // ── budget_pct_for ─────────────────────────────────────────────────────

    /// Budget pct scales with context window size.
    /// Anti-regression: a tiny window with a too-high budget fills context too fast.
    #[test]
    fn budget_pct_scales_with_window() {
        assert_eq!(budget_pct_for(4096), 50);   // tiny: <16k
        assert_eq!(budget_pct_for(8192), 50);
        assert_eq!(budget_pct_for(16_000), 60); // medium: 16k-32k
        assert_eq!(budget_pct_for(32_768), 70); // large: >=32k
        assert_eq!(budget_pct_for(131_072), 70);
    }

    // ── routing_for ────────────────────────────────────────────────────────

    /// Small windows route through two_stage (less prompt overhead).
    #[test]
    fn routing_picks_two_stage_for_small_windows() {
        assert_eq!(routing_for(4096), "two_stage");
        assert_eq!(routing_for(16_000), "two_stage");
        assert_eq!(routing_for(16_001), "direct");
        assert_eq!(routing_for(32_768), "direct");
        assert_eq!(routing_for(131_072), "direct");
    }

    // ── family_default_window ──────────────────────────────────────────────

    /// Gemma-4 gets 32k by default.
    #[test]
    fn family_default_window_gemma4() {
        assert_eq!(family_default_window(Some("gemma"), "gemma-4-26b-a4b"), 32_768);
    }

    /// Qwen3 gets 32k.
    #[test]
    fn family_default_window_qwen3() {
        assert_eq!(family_default_window(Some("qwen"), "qwen3-30b-a3b"), 32_768);
    }

    /// Mistral Nemo gets 128k.
    #[test]
    fn family_default_window_mistral_nemo() {
        assert_eq!(family_default_window(Some("mistral"), "mistral-nemo-12b"), 128_000);
    }

    /// Unknown family falls back to 8k.
    #[test]
    fn family_default_window_unknown_fallback() {
        assert_eq!(family_default_window(None, "unknown-model"), 8_192);
        assert_eq!(family_default_window(Some("phi"), "phi-3-mini"), 8_192);
    }

    // ── provider_for ───────────────────────────────────────────────────────

    /// `provider_for` returns (display_name, Provider) for choice keys.
    /// Just verify it doesn't panic on common inputs.
    #[test]
    fn provider_for_recognises_choices() {
        for choice in ["1", "2", "3", "4", "5", "openai", "anthropic", "deepseek"] {
            let (name, _) = provider_for(choice);
            assert!(!name.is_empty(), "choice {choice} must return a non-empty display name");
        }
    }

    /// Unknown choice falls through to a safe default.
    #[test]
    fn provider_for_unknown_choice_falls_through() {
        let (name, _) = provider_for("nonsense");
        // No panic; some default name returned.
        assert!(!name.is_empty());
    }

    // ── Misc detect_model_hints ────────────────────────────────────────────

    /// Empty model name doesn't panic.
    #[test]
    fn detect_model_hints_empty() {
        let h = detect_model_hints("");
        assert!(h.family.is_none());
        assert!(h.quant.is_none());
        assert_eq!(h.quant_tier, "unknown");
        assert!(!h.is_reasoning);
    }

    /// Dense-total picks the LARGEST B-marker when no MoE / Active markers present.
    #[test]
    fn detect_dense_picks_largest_b() {
        // 35B + 7B → must pick 35B.
        let h = detect_model_hints("foo-35B-with-7B-extras");
        assert_eq!(h.dense_total_b, Some(35.0));
    }

    /// Family detection picks the first match in FAMILIES iteration order.
    /// Note: CodeLlama contains "llama", and "llama" comes before "codellama"
    /// in FAMILIES — so it matches as "llama". This documents the current
    /// behavior; reordering FAMILIES to put more-specific families first
    /// would change this.
    #[test]
    fn detect_family_recognises_known() {
        assert_eq!(detect_model_hints("gemma-7b").family.as_deref(), Some("gemma"));
        assert_eq!(detect_model_hints("llama-3-70b").family.as_deref(), Some("llama"));
        assert_eq!(detect_model_hints("mistral-7b").family.as_deref(), Some("mistral"));
        assert_eq!(detect_model_hints("phi-3-mini").family.as_deref(), Some("phi"));
        assert_eq!(detect_model_hints("deepseek-coder").family.as_deref(), Some("deepseek"));
        // CodeLlama matches "llama" first due to iteration order — pin that.
        assert_eq!(detect_model_hints("CodeLlama-13b").family.as_deref(), Some("llama"));
        assert!(detect_model_hints("brand-new-unknown-model").family.is_none());
    }

    #[tokio::test]
    async fn run_async_does_not_panic_on_current_thread_runtime() {
        let msg = String::from("ok-from-current-thread");
        let borrowed = msg.as_str();
        let val = run_async(async move { borrowed.len() });
        assert_eq!(val, Some(msg.len()));
    }
}
