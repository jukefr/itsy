//! Entry point for the `itsy` binary.
//!
//! Runs the coding agent loop (clarifier, two-stage tool routing, verification
//! governor, decompose strategies, dedup, token monitoring, trace recording)
//! in fullscreen TUI, classic REPL, non-interactive, eval, or MCP server mode.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader as TokioBufReader};

use itsy::runtime::agent_loop::{AgentSession, AgentSessionReadOnly, AgentSessionShared, AgentSessionMutable, GuardAction};
use itsy::commands::{handle_command, CommandCtx, CommandResult};
use itsy::config::{check_endpoint, load_config, load_dotenv, Config, Flags};
use itsy::executor::{execute_tool, ExecCtx};
use itsy::governor::{
    classify_task, pick_decompose_strategy, ToolScorer, VerificationHistory,
    HardFailAction,
};
use itsy::governor::early_stop::EarlyStopDetector;
use itsy::mcp_bridge::McpBridge;
use itsy::memory::MemoryStore;
use itsy::model_client::{
    chat_completion, stream_final_response, ChatContext,
};
use itsy::plugins::loader::PluginLoader;
use itsy::plugins::skills::SkillManager;
use itsy::session::git_context::{get_git_diff_context, should_inject_git_context};
use itsy::session::persistence::SessionStore;
use itsy::session::references::{format_references_for_prompt, resolve_references};
use itsy::session::tokens::TokenTracker;
use itsy::token_monitor::{CallMetadata, TokenMonitor};
use itsy::tools::{get_all_tools, ToolDeps};
use itsy::trace_recorder::TraceRecorder;
use itsy::tui;

// ── Constants ────────────────────────────────────────────────────────────────

fn max_tool_calls_per_turn() -> u32 {
    itsy::settings::get().max_tool_calls_per_turn
}

use itsy::runtime::agent_helpers::recency_tool_hint;
use itsy::runtime::mcp_server::{
    apply_unique_patch, build_error_response, build_initialize_response,
    build_tool_text_result, build_tools_list_response, is_destructive_command,
    METHOD_NOT_FOUND, PARSE_ERROR,
};
/// Maximum auto-improvement iterations per file before we DECOMPOSE.
const MAX_IMPROVE_ITERATIONS: u32 = 4;

// ── CLI parsing ──────────────────────────────────────────────────────────────

#[derive(Debug, Parser)]
#[command(
    name = "itsy record",
    about = "Record a session trace for GitHub bug reports (keys, resizes, frames, LLM turns, and tool calls)"
)]
struct RecordCli {
    /// Output JSON file path (defaults to ~/.config/itsy/recordings/itsy-report-<ts>.json)
    #[arg(short = 'o', long, value_name = "PATH")]
    output: Option<PathBuf>,
    /// Short note describing what you are testing or reproducing
    #[arg(short = 'n', long, value_name = "TEXT")]
    note: Option<String>,
    /// Record metadata, keys, sizes, and timings only (omit frame text and tool summaries)
    #[arg(long)]
    no_content: bool,
    #[command(subcommand)]
    cmd: Option<RecordSubCmd>,
}

#[derive(Debug, Subcommand)]
enum RecordSubCmd {
    /// List saved session recordings under ~/.config/itsy/recordings/
    List,
    /// Print a readable diagnostic summary and event timeline from a saved recording
    Inspect {
        /// Path to an itsy-report-*.json file
        file: PathBuf,
    },
}

struct PendingRecordStart {
    output: Option<PathBuf>,
    note: Option<String>,
    include_content: bool,
}

#[derive(Debug, Parser)]
#[command(
    name = "itsy",
    version,
    about = "Rust terminal coding agent with a fullscreen TUI for local LLMs",
    after_help = "Subcommands:\n  itsy record [list | inspect <file>]  Record a redacted session trace for GitHub bug reports\n\nConfigure providers, models, context window, and themes inside the TUI with Ctrl+, (or `itsy --init`)."
)]
struct Cli {
    /// Model name (overrides config)
    #[arg(long)]
    model: Option<String>,
    /// Provider preset (ollama, lmstudio, llamacpp, vllm, jan, openrouter, openai, anthropic, deepseek)
    #[arg(long)]
    provider: Option<String>,
    /// API endpoint URL or provider preset (overrides config)
    #[arg(long)]
    endpoint: Option<String>,
    /// Run a single prompt non-interactively and exit
    #[arg(short = 'p', long)]
    prompt: Option<String>,
    /// Resume the most recent session for this directory
    #[arg(long)]
    resume: bool,
    /// Auto-approve tool calls without prompting
    #[arg(long)]
    auto_approve: bool,
    /// Use the line-based REPL instead of the fullscreen TUI
    #[arg(long)]
    classic: bool,
    /// Open the first-run Quick Setup wizard
    #[arg(long)]
    init: bool,
    /// Check GitHub Releases and install the latest version
    #[arg(long)]
    update: bool,
    /// Run as an MCP JSON-RPC 2.0 server over stdio
    #[arg(long)]
    mcp: bool,
    /// Override any setting for this run in `key=value` form (repeatable)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set_overrides: Vec<String>,
    /// Positional prompt (runs non-interactively)
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    positional: Vec<String>,
}

// ── Agent session: shared per-process state ──────────────────────────────────

// ── Helpers: estimation & history compaction ─────────────────────────────────

fn parse_shell_exit_code(err: &str) -> Option<i32> {
    err.strip_prefix("Exit code ")
        .or_else(|| err.strip_prefix("Exit "))
        .and_then(|n| n.trim().parse::<i32>().ok())
}

fn is_informational_shell_exit_one(tool_name: &str, err: &str) -> bool {
    (tool_name == "bash" || tool_name == "run") && parse_shell_exit_code(err) == Some(1)
}

/// True when a shell test intentionally exercises signal/interrupt handling
/// (`SIGINT` = 130, `SIGTERM` = 143) so `DECOMPOSE bash` doesn't treat expected
/// signal-exit test runs as broken shell commands.
fn is_expected_signal_test_exit(command: &str, err: &str) -> bool {
    if !matches!(parse_shell_exit_code(err), Some(130 | 143)) {
        return false;
    }
    let low = command.to_ascii_lowercase();
    low.contains("keyboardinterrupt")
        || low.contains("sigint")
        || low.contains("sigterm")
        || low.contains("send_signal")
        || low.contains("signal.")
        || low.contains("kill -")
        || low.contains("timeout -s")
}

/// Return true when a file edit represents code or executable config that
/// warrants pre-completion test/build verification (as opposed to pure prose
/// documentation or static media assets).
fn is_code_or_config_edit(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    !matches!(
        ext.as_deref(),
        Some("md" | "txt" | "rst" | "adoc" | "svg" | "png" | "jpg" | "jpeg" | "gif" | "ico" | "webp" | "csv" | "log")
    )
}

/// Return true when `base_url` points to a local single-slot LLM server
/// (Ollama, llama.cpp, LM Studio, vLLM on loopback/container host) where
/// side-channel background requests (e.g. session auto-titling) would evict
/// the active chat's KV prefix cache.
fn is_local_llm_endpoint(base_url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(base_url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let h = host.trim_matches(['[', ']']).to_ascii_lowercase();
    matches!(
        h.as_str(),
        "localhost" | "127.0.0.1" | "::1" | "0.0.0.0" | "host.containers.internal" | "host.docker.internal"
    )
}

/// Emit an informational line: routes cleanly into the fullscreen TUI chat
/// log when active (stripping raw ANSI escape codes so the alternate screen is
/// never corrupted), logs silently in `--mcp` server mode so JSON-RPC stdout is
/// never corrupted, or prints to stdout in classic / non-interactive mode.
fn emit_line(session: &AgentSession, msg: &str) {
    let fs = session.mutable.lock().fullscreen.clone();
    if let Some(fs) = fs {
        let clean = itsy::security::strip_ansi(msg);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            fs.add_chat(itsy::fullscreen::ChatRole::System, trimmed.to_string());
        }
    } else if itsy::tools_impl::mcp_client::is_mcp_server_mode() {
        let clean = itsy::security::strip_ansi(msg);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            itsy::session_log::log(trimmed);
        }
    } else {
        println!("{msg}");
    }
}

/// Emit a warning / error line without corrupting the fullscreen alternate screen.
fn emit_err(session: &AgentSession, msg: &str) {
    let fs = session.mutable.lock().fullscreen.clone();
    if let Some(fs) = fs {
        let clean = itsy::security::strip_ansi(msg);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            fs.add_chat(itsy::fullscreen::ChatRole::System, trimmed.to_string());
        }
    } else {
        eprintln!("{msg}");
    }
}

const EMPTY_RETRY_MARKER: &str =
    "[SYSTEM] Your previous turn produced no visible answer or tool call.";

/// Pop the trailing `[assistant, user(EMPTY_RETRY_MARKER...)]` transient retry
/// pair only when those exact messages sit at the end of `history`.
fn pop_empty_retry_pair(history: &mut Vec<Value>) -> bool {
    if history.len() < 2 {
        return false;
    }
    let last_is_retry = history[history.len() - 1]
        .get("role")
        .and_then(|v| v.as_str())
        == Some("user")
        && history[history.len() - 1]
            .get("content")
            .and_then(|v| v.as_str())
            .is_some_and(|c| c.starts_with(EMPTY_RETRY_MARKER));
    let prev_is_assistant = history[history.len() - 2]
        .get("role")
        .and_then(|v| v.as_str())
        == Some("assistant");
    if last_is_retry && prev_is_assistant {
        history.pop();
        history.pop();
        true
    } else {
        false
    }
}

/// Execute one user turn: build prompt, loop chatCompletion + tool calls,
/// run guards / validation / contract hooks, and surface output to stdout or TUI.
async fn handle_turn(prompt_in: &str, session: &AgentSession) -> Option<String> {
    // Reset early-stop bookkeeping for a fresh turn.
    session.mutable.lock().early_stop.new_turn();

    // Bump the turn counter in the fullscreen status line.
    let fs_handle = session.mutable.lock().fullscreen.clone();
    if let Some(fs) = fs_handle {
        fs.record_turn();
    }


    // Trace recording: start a fresh trace for this turn.
    {
        let model_name = itsy::settings::get().model_name.clone();
        session.mutable.lock().trace.start(prompt_in, &model_name);
    }
    session.shared.write().token_monitor.mark_next_call_new_turn();

    let user_msg = prompt_in.to_string();

    // 1) Clarifier check — only fires on short messages (< 80 chars) that
    // are *not* obviously actionable (paths, option-refs, affirmations).
    // Ports the a85c90c fix: instruction is spliced out after the model
    // responds so it doesn't linger across turns.
    // Ports the assistantAskedQuestion bypass: if the model's last turn ended
    // with a question mark, the user's reply is an answer, not a new vague task.
    let clarifier_enabled = itsy::settings::get().clarifier;
    let assistant_asked_question = {
        let locked = session.mutable.lock();
        let hist = &locked.history;
        hist.iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .map(|c| c.trim_end().ends_with('?'))
            .unwrap_or(false)
    };
    if clarifier_enabled
        && user_msg.len() < 80
        && !assistant_asked_question
        && !itsy::runtime::tool_router::looks_like_path(&user_msg)
        && !itsy::runtime::tool_router::looks_like_option_ref(&user_msg)
        && !itsy::runtime::tool_router::is_affirmation(&user_msg)
    {
        let needs = itsy::runtime::features::clarify::check_needs_clarification(&user_msg).await;
        if needs {
            let clarifier_idx = {
                let mut locked = session.mutable.lock();
                locked.history.push(json!({"role": "user", "content": user_msg.clone()}));
                let idx = locked.history.len();
                locked.history.push(json!({
                    "role": "system",
                    "content": itsy::session::clarify::get_clarification_instruction(),
                }));
                idx
            };
            // Snapshot for async use — must clone since lock can't be held across .await.
            let snapshot = (session.mutable.lock().history.clone(), session.shared.read().config.clone());
            let system_prompt = {
                let shared = session.shared.read();
                let mem = shared.memory.lock();
                itsy::model::prompts::build_full_system_prompt(
                    &snapshot.1, "explanation", &snapshot.0,
                    &mem, &shared.skills, &shared.plugins, &session.ro.cwd,
                )
            };
            let chat_ctx = ChatContext {
                model_name: &snapshot.1.model.name,
                base_url: &snapshot.1.model.base_url,
                api_key: snapshot.1.model.api_key.clone(),
                timeout: Duration::from_millis(itsy::settings::get().request_timeout_ms),
                temp_adapt: snapshot.1.features.temp_adapt,
                conversation: &snapshot.0,
                tools: Vec::new(),
                current_task_type: None,
                system_prompt,
                force_disable_thinking: false,
                temperature_override: None,
            };
            let response = chat_completion(&chat_ctx).await;
            // Splice the one-shot clarifier instruction out of history,
            // whether or not the model responded — otherwise it sticks
            // around and re-fires on every subsequent turn.
            {
                let mut locked = session.mutable.lock();
                if clarifier_idx < locked.history.len() {
                    let is_clarifier = locked.history[clarifier_idx]
                        .get("role")
                        .and_then(|r| r.as_str())
                        == Some("system")
                        && locked.history[clarifier_idx]
                            .get("content")
                            .and_then(|c| c.as_str())
                            .map(|s| s.contains("vague"))
                            .unwrap_or(false);
                    if is_clarifier {
                        locked.history.remove(clarifier_idx);
                    }
                }
            }
            let mut clarifier_reply: Option<String> = None;
            if let Some(data) = response {
                record_usage(&data, session, false);
                if let Some(msg) = data.pointer("/choices/0/message") {
                    if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                        clarifier_reply = Some(content.to_string());
                        session.mutable.lock().history
                            .push(json!({"role": "assistant", "content": content}));
                        let fs_handle = session.mutable.lock().fullscreen.clone();
                        if let Some(fs) = fs_handle {
                            fs.add_chat(itsy::fullscreen::ChatRole::Assistant, content.to_string());
                        } else if !itsy::tools_impl::mcp_client::is_mcp_server_mode() {
                            println!("{}", tui::render_markdown(content));
                        }
                    }
                }
            }
            let _ = session.mutable.lock().trace.stop();
            // Wait for the user to clarify on the next REPL iteration.
            return clarifier_reply;
        }
    }

    // 2) Resolve `@file` references + auto-inject git diff when applicable.
    let refs = resolve_references(&user_msg, &session.ro.cwd);
    let mut augmented = if refs.is_empty() {
        user_msg.clone()
    } else {
        format!("{}{}", user_msg, format_references_for_prompt(&refs))
    };
    if should_inject_git_context(&user_msg) {
        let cwd_for_git = session.ro.cwd.clone();
        if let Ok(Some(ctx)) = tokio::task::spawn_blocking(move || get_git_diff_context(&cwd_for_git)).await {
            augmented.push_str(&ctx);
        }
    }

    session.mutable.lock().history
        .push(json!({"role": "user", "content": augmented.clone()}));

    // 3) Task classification (instant regex classifier).
    //    `classify_task` defaults to "coding" for anything it doesn't match,
    //    which is wrong for conversational messages. We override below if
    //    the tool router also routes the message to `respond`.
    let task_type_initial = classify_task(&user_msg);

    // 5) Tool routing: classify intent → filter (or strip) tools. The
    //    `respond` category strips tools entirely so the model can't be
    //    tempted to write a file on a conversational message like
    //    "say hello". This applies to BOTH direct and two-stage routing.
    let route = itsy::runtime::tool_router::classify_and_filter(
        &user_msg,
        session.mutable.lock().current_tool_category.as_deref(),
    );
    // Persist the routing decision so the next turn's affirmation guard can
    // reuse it (e.g., "yes" after a "coding" turn stays in coding tools).
    session.mutable.lock().current_tool_category = Some(route.category.clone());
    // In Direct mode (>16k context), start immediately on the compact `plan`
    // toolset (or `respond`/`web`) so Call #1 and Call #2+ share the exact
    // same byte-identical tool schemas (100% KV-cache hit without bloating
    // every turn with 21 tools). In TwoStage mode, keep `None` on Call #1 so
    // `select_category` still runs.
    let direct_mode = {
        let cfg_mode = session.shared.read().config.clone();
        let routing_setting = itsy::settings::get().tool_routing.clone();
        let routing_override = if !routing_setting.is_empty() {
            Some(routing_setting)
        } else {
            std::env::var("ITSY_TOOL_ROUTING").ok()
        };
        itsy::runtime::two_stage_router::get_routing_mode(
            cfg_mode.context.detected_window,
            routing_override.as_deref(),
        ) == itsy::runtime::two_stage_router::RoutingMode::Direct
    };
    let stage2_category: Option<String> = if route.category == "respond" {
        Some("respond".into())
    } else if route.category == "web" {
        Some("web".into())
    } else if direct_mode {
        Some("plan".into())
    } else {
        None
    };


    // Align `task_type` with the routing decision. If the router says
    // `respond`, treat the task as an explanation so downstream guards
    // (system prompt, badger loops, plan tracker) don't try to coerce
    // the model into action mode for a chat message.
    let task_type: &'static str = if stage2_category.as_deref() == Some("respond") {
        "explanation"
    } else {
        task_type_initial
    };

    session.mutable.lock().trace.record_classification(
        task_type,
        stage2_category.as_deref(),
        route.confidence,
    );

    // 6) Maybe pre-compact the history before the first call.
    {
        let compacted_dropped = {
            let mut locked = session.mutable.lock();
            let before_len = locked.history.len();
            if itsy::session::compaction::maybe_compact(&mut locked.history) {
                locked.turn_contexts.clear();
                if let Some(fs) = locked.fullscreen.clone() {
                    let comp = itsy::session::compaction::estimate_compressed_tokens(&locked.history);
                    fs.set_compressed_tokens(comp);
                }
                let dropped = before_len.saturating_add(1).saturating_sub(locked.history.len());
                Some(dropped.max(1) as u32)
            } else {
                None
            }
        };
        if let Some(n) = compacted_dropped {
            session.shared.read().file_state.clear_read_cache();
            itsy::session::file_state::get_file_state_tracker().clear_read_cache();
            emit_line(session, &tui::compacted(n));
        }
    }

    // Discover project-native verification targets once per turn so the
    // pre-completion gate can verify workspace edits deterministically.
    let verification_targets = if itsy::settings::get().test_disable {
        None
    } else {
        Some(itsy::verification::discover(&session.ro.cwd))
    };
    let initial_git_head: Option<String> = {
        let cwd_git = session.ro.cwd.clone();
        tokio::task::spawn_blocking(move || itsy::verification::current_git_head(&cwd_git))
            .await
            .ok()
            .flatten()
    };

    // Cache the static `messages[0]` system prompt once per session and pin
    // query-dependent `<itsy:context>` onto this turn's user message index so
    // neither `messages[0]` nor earlier user messages ever drift mid-turn or
    // across turns (preserving local KV prefix caches even when the agent
    // creates `setup.py`, `Cargo.toml`, or `tests/` mid-turn).
    let session_system_prompt: String = {
        let (cfg_init, hist_init) = {
            let cfg = session.shared.read().config.clone();
            let hist = session.mutable.lock().history.clone();
            (cfg, hist)
        };
        let init_split = {
            let shared = session.shared.read();
            let mem = shared.memory.lock();
            itsy::model::prompts::build_split_system_prompt(
                &cfg_init,
                task_type,
                &hist_init,
                &mem,
                &shared.skills,
                &shared.plugins,
                &session.ro.cwd,
            )
        };
        let mut locked = session.mutable.lock();
        if !init_split.dynamic_context.trim().is_empty() {
            if let Some(idx) = locked.history.iter().rposition(|m| {
                m.get("role").and_then(|r| r.as_str()) == Some("user")
            }) {
                locked.turn_contexts.insert(idx, init_split.dynamic_context);
            }
        }
        locked
            .cached_system_prompt
            .get_or_insert(init_split.system)
            .clone()
    };

    let mut state = itsy::runtime::agent_loop::TurnState::new(
        user_msg.clone(), task_type, stage2_category, max_tool_calls_per_turn(),
    );
    const MAX_CONSECUTIVE_BLOCKS: u32 = 2;

    // Reset any pending Ctrl+C presses from earlier turns; the user starts
    // each turn with a clean slate.
    itsy::interrupt::reset();

    let mut final_reply: Option<String> = None;

    // 7) Main while-loop.
    loop {
        if state.tool_calls_this_turn >= state.max_tool_calls {
            emit_line(session, "\n  \x1b[33m⚠ Reached tool call limit\x1b[0m");
            break;
        }

        // Cooperative SIGINT check. Once the user has pressed Ctrl+C, we
        // bail out as soon as we're between tool calls instead of letting
        // the model fire off another one.
        if itsy::interrupt::pending() > 0 {
            itsy::interrupt::take();
            emit_line(session, "\n  \x1b[33m⚠ Interrupted\x1b[0m");
            break;
        }

        // Mid-turn eviction and context-ceiling compaction so long multi-step
        // turns never hit the server's hard context window limit (which causes
        // silent finish_reason=length empty responses).
        {
            let window = itsy::settings::get().detected_window as u64;
            let prompt_near_limit = window > 0 && state.last_prompt_tokens >= (window * 78) / 100;
            let prompt_critical = window > 0 && state.last_prompt_tokens >= (window * 85) / 100;
            let periodic_evict = state.tool_calls_this_turn > 0 && state.tool_calls_this_turn % 3 == 0;
            if periodic_evict || prompt_near_limit {
                let observed_pt = (state.last_prompt_tokens > 0).then_some(state.last_prompt_tokens);
                let (evicted, compacted_dropped, projected_pt) = {
                    let mut locked = session.mutable.lock();
                    let est_before = itsy::session::tokens::estimate_history_tokens(&locked.history);
                    let evicted = itsy::session::compaction::mid_turn_evict_with_tokens(
                        &mut locked.history,
                        observed_pt,
                    );
                    let est_after = itsy::session::tokens::estimate_history_tokens(&locked.history);
                    let projected = if let Some(obs) = observed_pt {
                        let ratio = (obs as f64 / est_before.max(1) as f64).clamp(1.0, 3.5);
                        let saved = (est_before.saturating_sub(est_after) as f64 * ratio) as u64;
                        obs.saturating_sub(saved).max(est_after)
                    } else {
                        est_after
                    };
                    let need_compact = window > 0
                        && (projected >= (window * 80) / 100
                            || (prompt_near_limit && evicted == 0)
                            || est_after >= (window * 72) / 100);
                    let compacted = if need_compact {
                        itsy::session::compaction::compact_mid_turn(&mut locked.history, 16)
                            .or_else(|| {
                                if prompt_critical || projected >= (window * 85) / 100 {
                                    itsy::session::compaction::compact_mid_turn(&mut locked.history, 8)
                                        .or_else(|| itsy::session::compaction::compact_mid_turn(&mut locked.history, 4))
                                } else {
                                    None
                                }
                            })
                            .map(|dropped| dropped as u32)
                    } else {
                        None
                    };
                    if evicted > 0 || compacted.is_some() {
                        if let Some(fs) = locked.fullscreen.clone() {
                            let comp = itsy::session::compaction::estimate_compressed_tokens(&locked.history);
                            fs.set_compressed_tokens(comp);
                        }
                    }
                    (evicted, compacted, projected)
                };
                if evicted > 0 {
                    session.shared.write().token_monitor.record_eviction();
                    state.last_prompt_tokens = projected_pt;
                }
                if evicted > 0 || compacted_dropped.is_some() {
                    session.shared.read().file_state.clear_read_cache();
                    itsy::session::file_state::get_file_state_tracker().clear_read_cache();
                }
                if let Some(n) = compacted_dropped {
                    session.mutable.lock().turn_contexts.clear();
                    state.last_prompt_tokens = 0;
                    emit_line(session, &tui::compacted(n));
                }
            }
        }

        // Build the request snapshot.
        let (cfg, hist, tools, full_known_tools) = {
            let cfg = session.shared.read().config.clone();
            let hist = session.mutable.lock().history.clone();
            let deps = {
                let plugins = &session.shared.read().plugins;
                ToolDeps {
                    plugin_tools: plugins.get_tools(),
                    mcp_tools: Vec::new(),
                }
            };
            // Full tool registry for quality-monitor hallucination checks
            // (upstream 767d178): never reject real tools just because the
            // two-stage router narrowed the active category.
            let mut full_known: Vec<String> = get_all_tools(&cfg, None, &deps)
                .iter()
                .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()).map(String::from))
                .collect();
            for alias in ["patch", "select_category"] {
                if !full_known.iter().any(|n| n == alias) {
                    full_known.push(alias.to_string());
                }
            }
            let tools = get_all_tools(&cfg, state.current_category.as_deref(), &deps);
            (cfg, hist, tools, full_known)
        };

        // KV-cache split: reuse the session-cached static `messages[0]` system
        // prompt and attach pinned per-turn `<itsy:context>` blocks at their
        // original user-message indices without mutating stored history.
        let pinned_contexts = session.mutable.lock().turn_contexts.clone();
        let req_hist =
            itsy::model::prompts::apply_pinned_dynamic_contexts(&hist, &pinned_contexts);
        let thinking_disabled_this_turn =
            state.force_disable_thinking || state.thinking_cooldown_turns > 0;
        let temp_override_this_turn = state
            .take_turn_recovery_temp()
            .or((state.thinking_cooldown_turns > 0).then_some(0.25));
        if state.thinking_cooldown_turns > 0 {
            state.thinking_cooldown_turns -= 1;
        }
        let chat_ctx = ChatContext {
            model_name: &cfg.model.name,
            base_url: &cfg.model.base_url,
            api_key: cfg.model.api_key.clone(),
            timeout: Duration::from_millis(itsy::settings::get().request_timeout_ms),
            temp_adapt: cfg.features.temp_adapt,
            conversation: &req_hist,
            tools,
            current_task_type: Some(task_type),
            system_prompt: session_system_prompt.clone(),
            force_disable_thinking: thinking_disabled_this_turn,
            temperature_override: temp_override_this_turn,
        };

        // Forensic snapshot of the request body about to be sent. Lets a
        // smarter model later replay the call from the trace JSON.
        session.mutable.lock().trace.record_chat_request(
            &cfg.model.name,
            &chat_ctx.system_prompt,
            &json!(chat_ctx.conversation),
            &json!(chat_ctx.tools),
        );

        // If a fullscreen TUI is attached, stream tokens to it in real time
        // (content lands in the visible chat, thinking lands in dim/italic
        // lines hidden behind Ctrl+T). Otherwise fall back to the
        // non-streaming path which prints once at the end.
        let fs_for_stream = session.mutable.lock().fullscreen.clone();
        let llm_started = Instant::now();
        let used_streaming = fs_for_stream.is_some();
        let data = if let Some(fs) = fs_for_stream {
            fs.set_streaming(true);
            let fs_clone = fs.clone();
            let result = itsy::model_client::chat_completion_streaming(
                &chat_ctx,
                move |ev| match ev {
                    itsy::model_client::StreamEvent::Content(s) => fs_clone.stream_token(&s),
                    itsy::model_client::StreamEvent::Thinking(s) => fs_clone.stream_thinking_token(&s),
                },
            ).await;
            fs.end_stream();
            result
        } else {
            chat_completion(&chat_ctx).await
        };
        let llm_elapsed_ms = llm_started.elapsed().as_millis() as u64;
        let Some(data) = data else {
            itsy::recorder::record_llm_turn(
                &cfg.model.name,
                0,
                0,
                llm_elapsed_ms,
                used_streaming,
                0,
                Some("no response from model".into()),
            );
            session.mutable.lock().trace
                .record_error("chat_completion", "no response from model");
            emit_line(session, "  \x1b[31m✗ No response from model\x1b[0m");
            break;
        };
        record_usage(&data, session, false);
        let thinking_aborted = data
            .get("_itsy_thinking_aborted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if state.record_thinking_outcome(thinking_aborted, !thinking_disabled_this_turn) {
            emit_line(
                session,
                "  \x1b[33m⚠ 2 consecutive thinking overflows — pausing thinking for 3 turns\x1b[0m",
            );
        }
        let turn_pt = data.pointer("/usage/prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let turn_ct = data.pointer("/usage/completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        state.last_prompt_tokens = if turn_pt > 0 { turn_pt } else { state.last_prompt_tokens };

        let Some(msg) = data.pointer("/choices/0/message").cloned() else {
            break;
        };
        let tool_calls = msg
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        itsy::recorder::record_llm_turn(
            &cfg.model.name,
            turn_pt,
            turn_ct,
            llm_elapsed_ms,
            used_streaming,
            tool_calls.len(),
            None,
        );
        let response_content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
        let response_has_content = !response_content.trim().is_empty();
        let response_is_nonempty = !tool_calls.is_empty() || response_has_content;

        // Clean up any transient empty-response retry pair as soon as the model
        // produces a non-empty reply or tool call (before stuck-cycle checks so
        // a recovery `continue` never strands the transient pair in history).
        if response_is_nonempty {
            if state.empty_retry_injected {
                let mut locked = session.mutable.lock();
                pop_empty_retry_pair(&mut locked.history);
                state.empty_retry_injected = false;
            }
            state.per_turn_repeats.remove("__empty_response");
        }

        // Stuck-repetition recovery. First strike: inject a strong
        // directive, disable thinking, clear the repeat window, continue
        // — this gives the model one chance to escape the loop with
        // pressure applied. Second strike: end the turn.
        //
        // Hard-stop alone was wrong because it threw away in-progress
        // work when the model was just slow to act. The forced-recovery
        // path preserves that work while still bounding wallclock.
        // Skip empty responses here — they have their own dedicated retry path
        // below and must not consume stuck-recovery budget or pollute cycles.
        if response_is_nonempty {
            if let Some(cycle_len) = state.note_response_and_detect_cycle(response_content, &tool_calls) {
                if let Some((used, max_used)) = state.try_consume_stuck_recovery() {
                    let (warn_label, directive) = if cycle_len == 1 {
                        (
                            "same response 3× in a row".to_string(),
                            "[SYSTEM] You repeated the exact same response/tool call 3 times in a row. \
                             Do NOT emit that same call again. Inspect the actual error or source file \
                             with a different tool/command, make one concrete code change, or stop \
                             calling tools and summarize if your work is already verified."
                                .to_string(),
                        )
                    } else {
                        (
                            format!("repeating {cycle_len}-step tool cycle"),
                            format!(
                                "[SYSTEM] You are repeating the same {cycle_len}-step tool cycle without \
                                 modifying any files. STOP repeating those commands. Read the error output \
                                 or relevant source file to diagnose the root cause, fix the code, or stop \
                                 and summarize if complete."
                            ),
                        )
                    };
                    emit_line(
                        session,
                        &format!("\n  \x1b[33m⚠ stuck — {warn_label}, injecting recovery directive ({used}/{max_used})\x1b[0m"),
                    );
                    {
                        let mut locked = session.mutable.lock();
                        itsy::runtime::agent_loop::prune_trailing_loop_blocks(&mut locked.history);
                        itsy::runtime::agent_loop::prune_duplicate_trailing_calls(&mut locked.history);
                        locked.history.push(json!({
                            "role": "user",
                            "content": directive,
                        }));
                    }
                    // Elevate sampling temperature across the next 2 recovery turns
                    // to break greedy in-context repetition attractors while keeping
                    // thinking active so the model can diagnose and pivot.
                    let next_temp = match used {
                        1 => 0.6,
                        2 => 0.75,
                        _ => 0.85,
                    };
                    state.set_recovery_temp(next_temp, 2);
                    state.force_disable_thinking = false;
                    state.thinking_cooldown_turns = 0;
                    state.recent_response_sigs.clear();
                    state.recent_response_keys.clear();
                    continue;
                }
                emit_line(
                    session,
                    "\n  \x1b[31m⚠ stuck — repeating response/tool cycle after recovery, ending turn\x1b[0m",
                );
                break;
            }
        }

        // Record trace step.
        {
            session.mutable.lock().trace
                .record_model_response(Some(response_content), Some(&tool_calls));
        }

        // 7a) Model emitted tool calls → execute them.
        if !tool_calls.is_empty() {
            state.force_disable_thinking = false;
            let mut batch_had_mutating = false;
            let mut batch_wrote_workspace = false;
            // Non-read-only bash (compile, test, run) counts as active work —
            // the model is executing, not just passively reading files.
            let mut batch_had_active_bash = false;
            // A read_file that returns new/changed content is a fresh read —
            // the model is legitimately reacting to a state change, not looping.
            // Keyed off the FileStateTracker's "unchanged" signal in the result text.
            let mut batch_had_fresh_read = false;
            let mut batch_had_error = false;
            // Widen the tool set on subsequent calls ONLY when a narrowed
            // non-`plan` category was active (e.g. two-stage routing). When
            // already on `plan` (or `None`), keep `current_category` unchanged
            // so the outgoing `tools` JSON array stays byte-identical across
            // every call and preserves local KV prefix caches.
            let first_tool_name = tool_calls
                .first()
                .and_then(|tc| tc.pointer("/function/name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if first_tool_name != "select_category"
                && state.current_category.is_some()
                && state.current_category.as_deref() != Some("plan")
                && state.current_category.as_deref() != Some("web")
            {
                state.current_category = Some("plan".into());
                session.mutable.lock().current_tool_category = Some("plan".into());
            }

            // Push the assistant message verbatim, pruning any prior trailing
            // `[LOOP DETECTED]` block if this batch immediately re-hits a
            // banned cycle key so blocked copies never stack into an attractor.
            {
                let mut locked = session.mutable.lock();
                let will_rehit_banned = !tool_calls.is_empty()
                    && tool_calls.iter().all(|tc| {
                        let n = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
                        let a = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                        serde_json::from_str::<Value>(a)
                            .map(|mut parsed| {
                                itsy::executor::normalize_tool_args(n, &mut parsed);
                                let k = itsy::runtime::agent_loop::tool_repeat_key(n, &parsed);
                                let fresh_mutated_read = n == "read_file"
                                    && parsed
                                        .get("path")
                                        .and_then(|v| v.as_str())
                                        .is_some_and(|p| locked.mutated_paths.contains(p));
                                let recreating_deleted_file = n == "write_file"
                                    && parsed
                                        .get("path")
                                        .and_then(|v| v.as_str())
                                        .is_some_and(|p| {
                                            let raw = Path::new(p);
                                            let res = if raw.is_absolute() {
                                                raw.to_path_buf()
                                            } else {
                                                session.ro.cwd.join(raw)
                                            };
                                            !res.exists()
                                        });
                                !recreating_deleted_file
                                    && (state.blocked_cycle_keys.contains(&k)
                                        || state.is_bash_stagnation_blocked(n, &parsed)
                                        || (!fresh_mutated_read
                                            && locked.tool_repeat_counts.get(&k).copied().unwrap_or(0) >= 2))
                            })
                            .unwrap_or(false)
                    });
                if will_rehit_banned {
                    itsy::runtime::agent_loop::prune_trailing_loop_blocks(&mut locked.history);
                }
                locked.history.push(msg.clone());
            }

            // Quality monitor: validate tool names against the FULL registry
            // (upstream 767d178) so real tools from other categories are never
            // falsely rejected as hallucinated.
            let known: Vec<&str> = full_known_tools.iter().map(|s| s.as_str()).collect();
            let quality_action = {
                let mut locked = session.mutable.lock();
                state.check_quality_monitor(&tool_calls, &known, &mut locked.history)
            };
            if let Some(GuardAction::Inject { ref message }) = quality_action {
                emit_err(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
                continue;
            }

            // Buffer any mid-batch `role: "user"` steering messages so they are
            // always appended AFTER every `role: "tool"` reply in this batch.
            // Track replies by batch index (not just `tool_call_id`) so missing
            // or duplicate IDs still receive 1-to-1 `[SKIPPED]` replies on early break.
            let mut deferred_user_msgs: Vec<Value> = Vec::new();
            let mut replied: Vec<bool> = vec![false; tool_calls.len()];

            for (tc_idx, tc) in tool_calls.iter().enumerate() {
                state.tool_calls_this_turn += 1;
                let name = tc
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args_str = tc
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let mut args: Value = match serde_json::from_str(args_str) {
                    Ok(v) => v,
                    Err(_) => {
                        if let Some(repaired) =
                            itsy::runtime::features::repair::try_repair_json_locally(args_str)
                        {
                            repaired
                        } else if !is_local_llm_endpoint(&cfg.model.base_url) {
                            // Remote endpoints can afford an out-of-band LLM repair call
                            // without evicting a local single-slot KV prefix cache.
                            let repair = itsy::runtime::features::repair::repair_tool_call(
                                args_str,
                                "Invalid JSON",
                                "",
                            )
                            .await;
                            if repair.ok {
                                if let Some(rep) = repair.repaired_call {
                                    serde_json::from_str(&rep).unwrap_or_else(|_| json!({}))
                                } else {
                                    json!({})
                                }
                            } else {
                                emit_err(session, &format!("  \x1b[31m✗ Failed to parse args for {name}\x1b[0m"));
                                json!({})
                            }
                        } else {
                            emit_err(session, &format!("  \x1b[31m✗ Failed to parse args for {name}\x1b[0m"));
                            json!({})
                        }
                    }
                };
                itsy::executor::normalize_tool_args(&name, &mut args);

                let is_mutating = match name.as_str() {
                    "write_file" | "append_file" | "patch" | "read_and_patch"
                    | "create_and_run" | "run" | "memory_remember" | "memory_forget" => true,
                    "bash" => !itsy::tools_impl::dedup::bash_is_read_only(&args),
                    _ => false,
                };
                if name == "bash" && is_mutating { batch_had_active_bash = true; }

                // Loop detection: block identical tool calls after 2 repeats.
                let loop_action = {
                    let mut locked = session.mutable.lock();
                    state.check_loop_detection_in(&name, &args, &id, &mut locked, &session.ro.cwd)
                };
                if let Some(action) = loop_action {
                    if let GuardAction::Inject { ref message } = action {
                        emit_line(session, &format!("  \x1b[33m⚠ {message}\x1b[0m"));
                    }
                    let bumped = if state.consecutive_blocks >= 1 { 0.75 } else { 0.6 };
                    state.set_recovery_temp(bumped, 2);
                    replied[tc_idx] = true;
                    state.consecutive_blocks += 1;
                    if state.consecutive_blocks >= MAX_CONSECUTIVE_BLOCKS {
                        break;
                    }
                    continue;
                }

                // Patch blocked-file check: if this file was stuck-blocked
                // during a patch spiral, hard-reject any further patch calls
                // on it before execution.
                if name == "patch" || name == "read_and_patch" {
                    if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                        let blocked_signal = {
                            session.mutable.lock().early_stop.check_patch_blocked(path)
                        };
                        if let Some(signal) = blocked_signal {
                            emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", signal.message));
                            session.mutable.lock().history.push(json!({
                                "role": "tool",
                                "tool_call_id": id,
                                "content": serde_json::to_string(&json!({
                                    "result": signal.injection
                                })).unwrap_or_default()
                            }));
                            replied[tc_idx] = true;
                            state.consecutive_blocks += 1;
                            if state.consecutive_blocks >= MAX_CONSECUTIVE_BLOCKS {
                                break;
                            }
                            continue;
                        }
                    }
                }

                // Idempotent-write dedup: skip duplicate memory_remember / mark_assertion.
                if state.check_idempotent_write(
                    &name, &args, &id, &mut session.mutable.lock().history,
                ).is_some() {
                    replied[tc_idx] = true;
                    continue;
                }

                let started = Instant::now();
                let fs_handle = session.mutable.lock().fullscreen.clone();
                if let Some(fs) = &fs_handle {
                    fs.add_tool(&name, "running", "");
                } else if !itsy::tools_impl::mcp_client::is_mcp_server_mode() {
                    println!("{}", tui::tool_start(&name));
                }

                // Extract needed data under brief locks, then release before .await.
                let config = session.shared.read().config.clone();
                let read_tracker_arc = session.shared.read().read_tracker.clone();
                let file_state_arc = session.shared.read().file_state.clone();
                let snapshot_manager_arc = session.mutable.lock().snapshot_manager.clone();
                let result = {
                    let ctx = ExecCtx {
                        config: &config,
                        flags: &session.ro.flags,
                        memory: session.shared.read().memory.clone(),
                        mcp_bridge: Some(session.ro.mcp_bridge.clone()),
                        mcp_client: None,
                        fullscreen: fs_handle.clone(),
                        read_tracker: &read_tracker_arc,
                        file_state: &file_state_arc,
                        snapshot_manager: &snapshot_manager_arc,
                    };
                    execute_tool(&name, args.clone(), &ctx).await
                };

                let elapsed_ms = started.elapsed().as_millis() as u64;

                // select_category: update the active stage-2 category.
                if name == "select_category" {
                    if let Some(cat) = result.get("category").and_then(|v| v.as_str()) {
                        state.current_category = Some(cat.to_string());
                        session.mutable.lock().current_tool_category = Some(cat.to_string());
                    }
                }

                // Trace + session bug-report recorder step.
                session.mutable.lock().trace.record_tool_call(
                    &name,
                    &args,
                    &result,
                    elapsed_ms,
                );
                let (rec_status, rec_summary) = tool_result_summary(&name, &result, elapsed_ms);
                itsy::recorder::record_tool_call(&name, rec_status, &rec_summary, elapsed_ms);

                // Fullscreen tool-call counter.
                let fs_handle = session.mutable.lock().fullscreen.clone();
                if let Some(fs) = &fs_handle {
                    fs.record_tool_call();
                }

                // Track edited files and reset readonly-turn counter on any mutating call.
                const MUTATING_TOOLS: &[&str] = &[
                    "write_file", "patch", "read_and_patch", "create_file",
                    "move_file", "delete_file", "append_file", "create_and_run",
                ];
                if MUTATING_TOOLS.contains(&name.as_str()) {
                    // Even a failed edit attempt (e.g. patch mismatch) is an
                    // action, not a read-only round — don't fire "STOP reading".
                    batch_had_active_bash = true;
                }
                if MUTATING_TOOLS.contains(&name.as_str()) && result.get("error").is_none() {
                    state.had_mutating_call = true;
                    if args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .is_none_or(is_code_or_config_edit)
                    {
                        state.edited_since_last_verify = true;
                        state.ran_check_since_last_edit = false;
                    }
                    batch_had_mutating = true;
                    batch_wrote_workspace = true;
                    session.mutable.lock().total_mutating_calls += 1;
                    if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                        state.edited_files.push(p.to_string());
                        // Signal that a subsequent read_file on this path is
                        // legitimate — reset its loop counter so the agent can
                        // re-read after patching.
                        let edit_doom_sig = {
                            let mut locked = session.mutable.lock();
                            locked.mutated_paths.insert(p.to_string());
                            locked.early_stop.record_file_edit(p)
                        };
                        if let Some(sig) = edit_doom_sig {
                            emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", sig.message));
                            deferred_user_msgs.push(json!({"role": "user", "content": sig.injection}));
                        }
                    }
                    // Reset all bash loop counters and cycle history after any
                    // successful file edit: legitimate edit -> verify -> edit ->
                    // verify workflows must never be tripped by pre-edit checks.
                    session.mutable.lock().reset_bash_loop_after_mutation();
                    state.clear_cycle_state_after_file_edit();
                } else if name == "bash" && is_mutating && result.get("error").is_none() {
                    state.had_mutating_call = true;
                    let mut locked = session.mutable.lock();
                    locked.total_mutating_calls += 1;
                    // Clear repeat counters for *other* bash commands ONLY when
                    // this command genuinely wrote/created workspace files or
                    // dependencies (e.g. `cat > setup.py`, `mv`, `sed -i`) AND
                    // did not mask an upstream failure through a filter pipe
                    // (e.g. `pip install broken 2>&1 | tail -3` exiting 0 with
                    // `ERROR: subprocess-exited-with-error`).
                    let cmd_str = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                    let out_str = result.get("result").and_then(|v| v.as_str()).unwrap_or("");
                    let masked_pipe_fail = itsy::runtime::agent_loop::TurnState::output_has_masked_pipe_failure(
                        cmd_str,
                        out_str,
                    );
                    if itsy::tools_impl::dedup::bash_writes_workspace_file(&args)
                        && !masked_pipe_fail
                    {
                        state.edited_since_last_verify = true;
                        state.ran_check_since_last_edit = false;
                        batch_wrote_workspace = true;
                        let current_key = itsy::runtime::agent_loop::tool_repeat_key(&name, &args);
                        locked.reset_other_bash_loop_keys(&current_key);
                        state.recent_bash_steps.clear();
                        state.recent_filter_pipe_bases.clear();
                        state.stuck_recoveries_since_edit = 0;
                        state.consecutive_script_failures_no_edit = 0;
                    }
                }

                // Pretty-print outcome — into the fullscreen TUI's running
                // tool line if it's attached, otherwise to stdout.
                let fs_handle = session.mutable.lock().fullscreen.clone();
                if let Some(fs) = &fs_handle {
                    let (status, msg) = tool_result_summary(&name, &result, elapsed_ms);
                    fs.finish_tool(&name, status, &msg);
                } else {
                    print_tool_result(&name, &result, elapsed_ms, session.ro.flags.verbose);
                }

                // Record success/failure for tool scoring.
                {
                    let s = &mut session.mutable.lock().scorer;
                    if result.get("error").is_none() {
                        s.record_success(&name, task_type, elapsed_ms);
                    } else {
                        batch_had_error = true;
                        let err = result
                            .get("error")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown");
                        s.record_failure(&name, task_type, err);
                    }
                }

                // A successful (non-blocked) tool execution resets the
                // consecutive-block counter; `recovery_temp` decays via
                // `take_turn_recovery_temp` (or clears immediately on a real
                // file edit) so one unblocked probe doesn't snap right back to
                // greedy decoding mid-recovery.
                state.consecutive_blocks = 0;

                // Successful read_file unblocks the file for patching.
                // Also track whether the content was fresh or stale: the
                // FileStateTracker stamps "unchanged since last read" into the
                // result when the file hasn't changed. Only stale reads count
                // toward the no-progress nudge; a fresh read means the model
                // is reacting to real state changes.
                if name == "read_file" && result.get("error").is_none() {
                    let is_stale = result
                        .get("result")
                        .and_then(|v| v.as_str())
                        .map(|s| s.contains("unchanged since last read"))
                        .unwrap_or(false);
                    if !is_stale {
                        batch_had_fresh_read = true;
                    }
                    if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                        session.mutable.lock().early_stop.record_read(path);
                    }
                }

                // Early-stop on patch spirals.
                if name == "patch" || name == "read_and_patch" {
                    let patch_file = args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let old_str = args.get("old_str").and_then(|v| v.as_str()).unwrap_or("");
                    let new_str = args.get("new_str").and_then(|v| v.as_str()).unwrap_or("");
                    // Read-tracker rejections ("call read_file first") are not
                    // patch-content failures — don't count them toward the spiral limit.
                    let err_str = result
                        .get("error")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let is_read_guard = err_str.contains("call read_file");
                    let is_noop_patch = err_str.contains("new_str is identical to old_str");
                    if is_noop_patch {
                        state.consecutive_noop_patches += 1;
                        // Escalate temperature to break greedy copy-attractor
                        // loops where small models echo old_str verbatim into
                        // new_str; on a 2nd consecutive no-op, also inject a
                        // crisp steering nudge.
                        if state.consecutive_noop_patches >= 2 {
                            state.set_recovery_temp(0.75, 2);
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": format!(
                                    "[SYSTEM] Your last {} read_and_patch calls on {patch_file} passed identical old_str and new_str. \
                                     Stop copying old_str verbatim — put ONLY the 2-4 lines around the change in old_str and write the ACTUAL modified code in new_str.",
                                    state.consecutive_noop_patches
                                )
                            }));
                        } else {
                            state.set_recovery_temp(0.60, 1);
                        }
                    } else if result.get("error").is_none() {
                        state.consecutive_noop_patches = 0;
                    }
                    let is_not_found = err_str.contains("not found") && name == "patch";
                    let patch_success = result.get("error").is_none() || is_read_guard;
                    // When old_str isn't found, defer steering until all tool
                    // replies for this batch are recorded.
                    if is_not_found {
                        deferred_user_msgs.push(json!({
                            "role": "user",
                            "content": format!(
                                "[SYSTEM] patch failed: old_str not found in {patch_file}. \
                                 The file content has changed since you last read it. \
                                 Use read_and_patch instead — it reads the current content \
                                 first, then applies the patch atomically."
                            )
                        }));
                    }
                    let patch_signal = {
                        session.mutable.lock().early_stop.record_patch_result(
                            &patch_file,
                            patch_success,
                            old_str,
                            new_str,
                        )
                    };
                    if let Some(signal) = patch_signal {
                        emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", signal.message));
                        // Still emit this call's tool reply before breaking, and defer
                        // the user injection until all tool_call_ids are answered.
                        let err_text = result.get("error").and_then(|v| v.as_str())
                            .or_else(|| result.get("result").and_then(|v| v.as_str()))
                            .unwrap_or("patch stopped by early-stop guard");
                        session.mutable.lock().history.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": err_text,
                        }));
                        replied[tc_idx] = true;
                        deferred_user_msgs.push(json!({"role": "user", "content": signal.injection}));
                        break;
                    }
                }

                // Add the tool result to history (capped), always surfacing
                // non-zero shell exit codes / tool errors even when stdout is
                // non-empty or `"(no output)"` so the model never mistakes a
                // failing/timed-out command for success.
                let tool_err_str = result.get("error").and_then(|v| v.as_str());
                let tool_content = result
                    .get("result")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| tool_err_str.map(String::from))
                    .unwrap_or_default();
                let context_ratio = {
                    let window = itsy::settings::get().detected_window as f32;
                    if window > 0.0 { state.last_prompt_tokens as f32 / window } else { 0.0 }
                };
                let capped_body = itsy::executor::cap_tool_result(&tool_content, context_ratio);
                let capped = itsy::executor::format_tool_reply_with_error(&capped_body, tool_err_str);
                session.mutable.lock().history.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": capped,
                }));
                replied[tc_idx] = true;

                // Recency-weighted tool guidance: when the same tool fails
                // ≥2 times consecutively, inject a brief actionable hint.
                // Reset the counter on success so hints don't accumulate.
                {
                    // For bash/run, "Exit code 1" is informational for many tools
                    // (pdflatex with warnings, diff, test, grep). Only count it as a
                    // failure if the exit code is > 1 or it's a non-exit-code error.
                    let had_error = result.get("error").map(|e| {
                        let msg = e.as_str().unwrap_or("");
                        !is_informational_shell_exit_one(&name, msg)
                    }).unwrap_or(false);
                    if had_error {
                        let n = state.recent_tool_failures
                            .entry(name.clone())
                            .and_modify(|c| *c += 1)
                            .or_insert(1);
                        if *n == 2 {
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": format!(
                                    "[SYSTEM] `{name}` has failed {n} times in a row. {}",
                                    recency_tool_hint(&name)
                                )
                            }));
                        }
                    } else {
                        state.recent_tool_failures.remove(&name);
                    }
                }

                // ── Improvement loop for file writes/patches ──────────────
                if (name == "write_file" || name == "patch" || name == "read_and_patch")
                    && result.get("error").is_none()
                {
                    let Some(file_path) = args.get("path").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let file_path = file_path.to_string();

                    // Verification governor: run unified workspace-aware syntax/
                    // compiler check off the async runtime without holding
                    // `session.mutable.lock()`, record validation in the trace,
                    // and route to Accept / Retry / Decompose.
                    let fp_verify = file_path.clone();
                    let cwd_verify = session.ro.cwd.clone();
                    let verify_res = tokio::task::spawn_blocking(move || {
                        itsy::governor::verify_code_in(&fp_verify, &cwd_verify)
                    })
                    .await
                    .unwrap_or(itsy::governor::VerifyResult {
                        passed: true,
                        confidence: 0.0,
                        compiled: false,
                        executed: false,
                        errors: Vec::new(),
                    });
                    let action = {
                        let mut locked = session.mutable.lock();
                        locked.trace.record_validation(
                            &file_path,
                            verify_res.passed,
                            &verify_res.errors,
                        );
                        locked
                            .verification
                            .record_and_enforce(&file_path, &session.ro.cwd, verify_res)
                    };
                    match action {
                        HardFailAction::Accept { .. } => {
                            if state.improvement_attempts
                                .get(&file_path)
                                .copied()
                                .unwrap_or(0)
                                > 0
                            {
                                emit_line(
                                    session,
                                    &tui::improvement_fixed(
                                        &file_path,
                                        state.improvement_attempts[&file_path]
                                    ),
                                );
                                state.improvement_attempts.insert(file_path.clone(), 0);
                            }
                            // LLM self-critique: ask "does this still do
                            // what the user wanted?" Cheap to wire, costs
                            // one LLM call per accepted edit when enabled.
                            if itsy::settings::get().validate_edits {
                                let target_path = session.ro.cwd.join(&file_path);
                                if let Ok(content) = tokio::fs::read_to_string(&target_path).await {
                                    let cfg_snapshot = session.shared.read().config.clone();
                                    let result = itsy::runtime::features::verify_and_fix::validate_edit_with_config(
                                        &file_path,
                                        &content,
                                        &user_msg,
                                        &cfg_snapshot,
                                    )
                                    .await;
                                    if !result.ok && !result.issues.is_empty() {
                                        let issues = result.issues.join("\n  - ");
                                        let msg = format!(
                                            "[SEMANTIC-REVIEW] The edit to {file_path} may need follow-up:\n  - {issues}"
                                        );
                                        deferred_user_msgs.push(json!({
                                            "role": "user",
                                            "content": msg,
                                        }));
                                    }
                                }
                            }
                        }
                        HardFailAction::Retry {
                            errors,
                            attempt,
                            escalate,
                        } => {
                            state.improvement_attempts
                                .entry(file_path.clone())
                                .and_modify(|n| *n += 1)
                                .or_insert(1);
                            let attempt_n = state.improvement_attempts[&file_path];
                            emit_line(
                                session,
                                &tui::improvement_loop(
                                    &errors,
                                    attempt_n,
                                    MAX_IMPROVE_ITERATIONS
                                ),
                            );
                            session.shared.write().token_monitor.record_compaction();
                            let test_hint = if !itsy::model::prompts::get_test_runner_context(&session.ro.cwd).is_empty()
                            {
                                "\n\nAfter fixing, run the project test command to verify."
                                    .to_string()
                            } else {
                                String::new()
                            };
                            let err_ctx = {
                                let target_path = session.ro.cwd.join(&file_path);
                                tokio::fs::read_to_string(&target_path)
                                    .await
                                    .ok()
                                    .map(|src| itsy::governor::format_error_line_context(&src, &errors))
                                    .filter(|s| !s.is_empty())
                                    .map(|s| format!("\n\n{s}"))
                                    .unwrap_or_default()
                            };
                            let fix_prompt = format!(
                                "[AUTO-VALIDATE] The edit to {file_path} was saved, but syntax/compiler verification reported errors (attempt {attempt_n}/{MAX_IMPROVE_ITERATIONS}):\n{}{err_ctx}{test_hint}\n\nFix these errors directly using read_and_patch. Do NOT rewrite the whole file or repeat the same approach that failed before.",
                                errors.join("\n"),
                            );
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": fix_prompt,
                            }));
                            // Optional escalation hint surfaces in the governor
                            // status; we let the loop continue and try fixing.
                            let _ = (attempt, escalate);
                        }
                        HardFailAction::Decompose {
                            errors,
                            file_content,
                            lines,
                            strategy: governor_strategy,
                        } => {
                            // Use LLM-based decompose only when explicitly opted in
                            // (error_diagnosis or second_opinion); otherwise use the
                            // deterministic governor strategy with zero KV-cache eviction.
                            let cfg_snap = session.shared.read().config.clone();
                            let strat = if cfg_snap.features.error_diagnosis
                                || cfg_snap.second_opinion.model.is_some()
                            {
                                itsy::runtime::features::decompose::decompose_task(
                                    &user_msg,
                                    &errors.join("\n"),
                                    &file_content.chars().take(1000).collect::<String>(),
                                    &cfg_snap,
                                )
                                .await
                            } else {
                                None
                            };
                            let (kind, reason, instruction) = if let Some(s) = strat {
                                (s.strategy, s.reason, s.instruction)
                            } else {
                                (
                                    governor_strategy.kind.clone(),
                                    governor_strategy.reason.clone(),
                                    governor_strategy.instruction.clone(),
                                )
                            };
                            emit_line(session, &format!("  \x1b[33m◇ DECOMPOSE: {reason}\x1b[0m"));
                            emit_line(session, &format!("  \x1b[90m  Strategy: {kind}\x1b[0m"));
                            state.improvement_attempts.insert(file_path.clone(), 0);
                            let err_ctx = {
                                let s = itsy::governor::format_error_line_context(&file_content, &errors);
                                if s.is_empty() { String::new() } else { format!("\n\n{s}") }
                            };
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": format!("[DECOMPOSE] After {MAX_IMPROVE_ITERATIONS} failed fix attempts, changing strategy.\n\n{instruction}{err_ctx}\n\nFile length: {lines} lines."),
                            }));
                            // Avoid using the unused field by recording the
                            // governor's chosen strategy in the trace.
                            let _ = pick_decompose_strategy(
                                &file_content,
                                &errors,
                                &file_path,
                            );
                        }
                    }
                }

                // ── Improvement loop for failing bash/run commands ────────
                // Skip informational Exit code 1 (grep no-match, diff, test,
                // git merge conflict) so routine non-zero probes don't trigger
                // false AUTO-FIX/DECOMPOSE loops. A single non-zero probe (e.g.
                // `which`, `--help`, missing CLI tool) already has its stderr
                // right above in the `role: "tool"` reply, so only steer after
                // repeated hard failures and never inject file-rewrite advice
                // for shell commands.
                let bash_cmd_for_err = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                let expected_signal_exit = result
                    .get("error")
                    .and_then(|e| e.as_str())
                    .is_some_and(|msg| is_expected_signal_test_exit(bash_cmd_for_err, msg));
                let is_hard_bash_error = result.get("error").map(|e| {
                    let msg = e.as_str().unwrap_or("");
                    !is_informational_shell_exit_one(&name, msg) && !expected_signal_exit
                }).unwrap_or(false);
                let mut decomposed_bash = false;
                if (name == "bash" || name == "run" || name == "create_and_run")
                    && is_hard_bash_error
                {
                    let counter = state.improvement_attempts
                        .entry("__bash".into())
                        .and_modify(|n| *n += 1)
                        .or_insert(1);
                    let attempt_n = *counter;
                    if attempt_n >= 3 {
                        let cfg_snap = session.shared.read().config.clone();
                        let llm_strategy = if cfg_snap.features.error_diagnosis
                            || cfg_snap.second_opinion.model.is_some()
                        {
                            itsy::runtime::features::decompose::decompose_task(
                                &user_msg,
                                result
                                    .get("result")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or(""),
                                args.get("command")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or(""),
                                &cfg_snap,
                            )
                            .await
                        } else {
                            None
                        };
                        let (reason, instruction) = llm_strategy
                            .map(|s| (s.reason, s.instruction))
                            .unwrap_or_else(|| {
                                (
                                    "3 consecutive shell failures — changing command approach".to_string(),
                                    "Stop retrying the failing command pattern. Check the exact stderr above, \
                                     verify working directory, file paths, CLI flags (`--help`), or installed \
                                     tools, and run a simpler diagnostic command or use file tools directly."
                                        .to_string(),
                                )
                            });
                        emit_line(
                            session,
                            &format!("  \x1b[33m◇ DECOMPOSE bash: {reason}\x1b[0m"),
                        );
                        deferred_user_msgs.push(json!({
                            "role": "user",
                            "content": format!("[DECOMPOSE] The shell command has failed 3 times in a row. {instruction}"),
                        }));
                        state.improvement_attempts.insert("__bash".into(), 0);
                        decomposed_bash = true;
                    }
                } else if (name == "bash" || name == "run")
                    && result.get("error").is_none()
                {
                    state.improvement_attempts.insert("__bash".into(), 0);
                    let cmd_str = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                    if !itsy::tools_impl::dedup::bash_writes_workspace_file(&args) {
                        state.ran_check_since_last_edit = true;
                    }
                    if verification_targets
                        .as_ref()
                        .is_some_and(|vt| vt.matches_command(cmd_str))
                    {
                        state.edited_since_last_verify = false;
                        session.mutable.lock().early_stop.record_verify_pass();
                    }
                }

                // Early-stop on bash failure loops (8 consecutive non-zero exits).
                // Exit code 1 is informational for many programs (pdflatex, diff,
                // test, grep) — only count exit codes > 1 as hard failures.
                if name == "bash" || name == "run" {
                    let raw_exit_code = match result.get("error").and_then(|e| e.as_str()) {
                        None => 0,
                        Some(msg) => parse_shell_exit_code(msg).unwrap_or(2),
                    };
                    let exit_code = if raw_exit_code == 1 || expected_signal_exit {
                        0
                    } else {
                        raw_exit_code
                    };
                    let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                    let bash_signal = {
                        session.mutable.lock().early_stop.record_bash_result(exit_code, command)
                    };
                    if let Some(signal) = bash_signal {
                        emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", signal.message));
                        deferred_user_msgs.push(json!({"role": "user", "content": signal.injection}));
                        break;
                    }
                    let writes_ws = itsy::tools_impl::dedup::bash_writes_workspace_file(&args);
                    let masked_pipe_fail = itsy::runtime::agent_loop::TurnState::output_has_masked_pipe_failure(
                        command,
                        &tool_content,
                    );
                    // Only skip loop tracking on SUCCEEDING workspace-writing
                    // commands (e.g. `sed -i`, `cat > file`) whose output did
                    // not reveal a pipe-masked upstream failure.
                    let succeeded_ws_write = writes_ws && raw_exit_code == 0 && !masked_pipe_fail;
                    if !succeeded_ws_write {
                        let is_hard_script_fail = !expected_signal_exit
                            && (raw_exit_code > 1
                                || masked_pipe_fail
                                || (raw_exit_code == 1
                                    && itsy::runtime::agent_loop::TurnState::is_hard_script_exit_one(
                                        command,
                                        &tool_content,
                                    )));
                        if state.record_script_failure_no_edit(is_hard_script_fail)
                            && !decomposed_bash
                        {
                            emit_line(
                                session,
                                "  \x1b[33m⚠ script-failure loop: 4 consecutive failing shell runs without workspace edits — injecting recovery directive\x1b[0m",
                            );
                            state.set_recovery_temp(0.6, 2);
                            state.thinking_cooldown_turns = 0;
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": "[SYSTEM] Your last 4 shell runs all failed with errors without modifying any workspace files. Stop tweaking the same failing probe — read the exact traceback/error above carefully, inspect or fix the underlying workspace source file, or change your verification command.",
                            }));
                        }
                    }
                    if name == "bash" && !succeeded_ws_write {
                        if state.record_bash_outcome(command, &tool_content) {
                            emit_line(
                                session,
                                "  \x1b[33m⚠ bash stagnation: 4 near-identical commands with identical output — injecting recovery directive\x1b[0m",
                            );
                            state.set_recovery_temp(0.65, 2);
                            state.thinking_cooldown_turns = 0;
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": "[SYSTEM] Your last 4 bash commands were near-identical variations that all produced the exact same output without changing any workspace files. STOP tweaking the same command — step back, re-read the source code, command --help, or error output carefully to check your assumptions (working directory, file paths, flags, or input format), and take a genuinely different step.",
                            }));
                        } else if let Some(base_cmd) = state.record_filter_pipe_base(command) {
                            emit_line(
                                session,
                                "  \x1b[33m⚠ filter-pipe loop: re-ran same command 4× with different output filters — injecting recovery directive\x1b[0m",
                            );
                            state.set_recovery_temp(0.65, 2);
                            state.thinking_cooldown_turns = 0;
                            let short_base: String = base_cmd.chars().take(100).collect();
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": format!(
                                    "[SYSTEM] You re-ran the same underlying command (`{short_base}`) 4 times in a row while only changing the trailing output filter (`| grep`/`| head`/`| tail`) without editing any workspace files. STOP re-running and re-grepping the same command — inspect its full error once without narrow grep filters, try a genuinely different tool/package/approach, or edit the relevant source file directly."
                                ),
                            }));
                        }
                    }
                }
            }
            // Guarantee every `tool_call_id` emitted by the assistant has a
            // matching `role: "tool"` reply before any `role: "user"` steering
            // messages are appended (prevents HTTP 400 orphaned-tool-call errors).
            {
                let mut locked = session.mutable.lock();
                for (tc_idx, tc) in tool_calls.iter().enumerate() {
                    if !replied[tc_idx] {
                        let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        locked.history.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": "[SKIPPED] Tool call skipped because an earlier call in this batch stopped execution.",
                        }));
                    }
                }
                locked.history.extend(deferred_user_msgs);
            }
            // One-shot step-budget notice at 80% of `max_tool_calls` (zero
            // overhead on turns under 80%, prevents abrupt limit hits mid-debug).
            if !state.budget_warning_sent
                && state.max_tool_calls >= 10
                && state.tool_calls_this_turn.saturating_mul(5) >= state.max_tool_calls.saturating_mul(4)
                && state.tool_calls_this_turn < state.max_tool_calls
            {
                state.budget_warning_sent = true;
                let used = state.tool_calls_this_turn;
                let max = state.max_tool_calls;
                let rem = max.saturating_sub(used);
                emit_line(
                    session,
                    &format!("  \x1b[33m⚠ budget notice: {used}/{max} tool calls used ({rem} remaining)\x1b[0m"),
                );
                session.mutable.lock().history.push(json!({
                    "role": "user",
                    "content": format!(
                        "[SYSTEM] Tool-call budget notice: you have used {used}/{max} tool calls this turn ({rem} remaining). Prioritize applying your concrete workspace fix and running a final verification check before the limit is reached."
                    ),
                }));
            }
            // Reset the text-only streak counter whenever a tool-call batch fires.
            state.per_turn_repeats.insert("__text_only_streak".into(), 0);

            // No-progress nudge: if N consecutive read-only batches, push model to act.
            if let Some(GuardAction::Inject { ref message }) = state.check_no_progress(
                batch_had_mutating,
                batch_had_active_bash, batch_had_fresh_read,
                batch_had_error,
                session,
            ) {
                emit_line(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
            } else {
                let ws_action = {
                    let mut locked = session.mutable.lock();
                    let total_edits = locked.total_mutating_calls;
                    state.check_workspace_progress(
                        batch_wrote_workspace,
                        total_edits,
                        batch_had_error,
                        &mut locked.history,
                    )
                };
                if let Some(GuardAction::Inject { ref message }) = ws_action {
                    emit_line(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
                }
            }

            // Loop back to chat_completion — model may want to call more tools.
            continue;
        }

        // 7b) No tool calls → model is responding with text.
        let content_opt = msg.get("content").and_then(|c| c.as_str()).map(String::from);
        let content_trimmed_len = content_opt.as_deref().map(|c| c.trim().len()).unwrap_or(0);
        let finish_reason = data
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        // Thinking is already pushed into the fullscreen TUI via
        // `stream_thinking_token` during the SSE callback — re-adding from
        // `_itsy_thinking_blocks` / `reasoning_content` here would duplicate
        // every thinking block. Streaming only runs when fullscreen is
        // attached, so there's no non-streaming branch that needs to surface
        // reasoning to the TUI.

        // Empty-response retry: model returned no visible content AND no tool
        // calls (either at turn start or mid-turn when a reasoning model stalls
        // inside its thinking scratchpad and forgets to emit a tool call).
        if state.current_category.as_deref() != Some("respond")
            && content_trimmed_len == 0
        {
            const MAX_EMPTY_RETRIES: u32 = 3;
            const MAX_EMPTY_TOTAL: u32 = 6;
            let n = *state
                .per_turn_repeats
                .entry("__empty_response".into())
                .and_modify(|n| *n += 1)
                .or_insert(1);
            let total_empty = *state
                .per_turn_repeats
                .entry("__empty_response_total".into())
                .and_modify(|n| *n += 1)
                .or_insert(1);
            // Replace any prior transient empty-retry pair rather than stacking
            // duplicate `[assistant: "", user: "[SYSTEM]..."]` pairs into history.
            if state.empty_retry_injected {
                let mut locked = session.mutable.lock();
                pop_empty_retry_pair(&mut locked.history);
                state.empty_retry_injected = false;
            }
            if n <= MAX_EMPTY_RETRIES && total_empty <= MAX_EMPTY_TOTAL {
                state.force_disable_thinking = true;
                state.set_recovery_temp(0.55, 1);
                state.empty_retry_injected = true;
                emit_line(session, &format!("  \x1b[33m⚠ Model returned empty response — retrying ({n}/{MAX_EMPTY_RETRIES}) with thinking disabled\x1b[0m"));
                let mut locked = session.mutable.lock();
                locked.history.push(json!({
                    "role": "assistant",
                    "content": content_opt.clone().unwrap_or_default(),
                }));
                locked.history.push(json!({
                    "role": "user",
                    "content": format!("{EMPTY_RETRY_MARKER} Thinking is disabled for this retry. Do NOT repeat your previous tool call. Immediately call the next concrete tool you intended, or give a concise final summary if all work is complete."),
                }));
                continue;
            }
            // Exhausted retries: surface to user, stop spinning.
            let reason = if total_empty > MAX_EMPTY_TOTAL {
                format!("{total_empty} total empty responses ({n} consecutive)")
            } else {
                format!("{n} consecutive empty responses")
            };
            emit_line(session, &format!("  \x1b[31m✗ Model returned {reason} — giving up on this turn.\x1b[0m"));
            session.mutable.lock().trace.record_error("empty_response", &reason);
            session.mutable.lock().history.push(json!({
                "role": "assistant",
                "content": "(no response from model after multiple retries)",
            }));
            final_reply = Some("(no response from model after multiple retries)".into());
            break;
        }
        state.force_disable_thinking = false;

        // Truncated monologue guard: if the model hit `finish_reason == "length"`
        // on an action task without emitting any tool call (e.g. a reasoning
        // model dumping scratchpad prose into visible content after thinking was
        // disabled), do not mistake the mid-sentence cutoff for a final answer.
        if finish_reason == "length"
            && state.current_category.as_deref() != Some("respond")
            && matches!(task_type, "coding" | "editing" | "backend" | "debugging" | "multi_step")
            && content_trimmed_len > 0
        {
            const MAX_TRUNCATED_RETRIES: u32 = 2;
            let n = *state
                .per_turn_repeats
                .entry("__truncated_no_tool".into())
                .and_modify(|n| *n += 1)
                .or_insert(1);
            if n <= MAX_TRUNCATED_RETRIES {
                emit_line(
                    session,
                    &format!(
                        "  \x1b[33m⚠ Response truncated mid-thought (finish_reason=length) without tool calls — steering to act ({n}/{MAX_TRUNCATED_RETRIES})\x1b[0m"
                    ),
                );
                state.set_recovery_temp(0.45, 1);
                let brief = content_opt
                    .as_deref()
                    .map(|c| itsy::security::truncate_utf8(c.trim(), 300).to_string())
                    .unwrap_or_default();
                let mut locked = session.mutable.lock();
                locked.history.push(json!({"role": "assistant", "content": brief}));
                locked.history.push(json!({
                    "role": "user",
                    "content": "[SYSTEM] Your previous response hit the token limit mid-thought (finish_reason=length) without calling any tool. Stop thinking out loud in prose — emit a concrete tool call (read_file, write_file, read_and_patch, bash, etc.) immediately to inspect or edit files.",
                }));
                continue;
            }
        }

        // Badger: action-task gave no-tool short response. Skip when the
        // router pinned us to `respond` (no tools available — badgering
        // would spin the loop), cap retries to prevent infinite loops, and
        // only fire when there's actual content.
        if state.tool_calls_this_turn == 0
            && state.current_category.as_deref() != Some("respond")
            && matches!(task_type, "coding" | "editing" | "backend")
            && content_opt
                .as_deref()
                .map(|c| !c.contains('?') && c.len() < 200 && !c.is_empty())
                .unwrap_or(false)
        {
            const MAX_BADGER_RETRIES: u32 = 2;
            let n = *state
                .per_turn_repeats
                .entry("__badger".into())
                .and_modify(|n| *n += 1)
                .or_insert(1);
            if n <= MAX_BADGER_RETRIES {
                if let Some(content) = &content_opt {
                    let mut locked = session.mutable.lock();
                    locked.history.push(json!({"role": "assistant", "content": content}));
                    locked.history.push(json!({
                        "role": "user",
                        "content": "[SYSTEM] You responded without using any tools. This task requires file operations. Use the appropriate tools (read_file, write_file, read_and_patch, etc.) — actually do it.",
                    }));
                    continue;
                }
            }
        }

        // Mid-task unfinished-intent guard: if the model emits a short text-only
        // announcement of what it plans to do next ("Now I'll configure ...",
        // "Let me update ...") on an action task instead of calling a tool
        // (common right after a thinking-disabled retry), steer it to act rather
        // than mistaking the plan sentence for a final answer.
        if state.current_category.as_deref() != Some("respond")
            && matches!(task_type, "coding" | "editing" | "backend" | "debugging" | "multi_step")
            && content_opt
                .as_deref()
                .is_some_and(itsy::runtime::agent_loop::looks_like_unfinished_intent)
        {
            const MAX_INTENT_RETRIES: u32 = 2;
            let n = *state
                .per_turn_repeats
                .entry("__unfinished_intent".into())
                .and_modify(|n| *n += 1)
                .or_insert(1);
            if n <= MAX_INTENT_RETRIES {
                if let Some(content) = &content_opt {
                    emit_line(
                        session,
                        &format!("  \x1b[33m⚠ Model announced an action without calling a tool — steering to act ({n}/{MAX_INTENT_RETRIES})\x1b[0m"),
                    );
                    let mut locked = session.mutable.lock();
                    locked.history.push(json!({"role": "assistant", "content": content}));
                    locked.history.push(json!({
                        "role": "user",
                        "content": "[SYSTEM] You announced what you plan to do next without calling any tool. Do not stop after stating a plan — immediately call the concrete tool (write_file, read_and_patch, bash, etc.) to execute it.",
                    }));
                    continue;
                }
            }
        }

        // Text-only streak guard: force tool use after N consecutive text responses.
        let text_streak_action = {
            let mut locked = session.mutable.lock();
            state.check_text_only_streak(content_opt.as_deref(), &mut locked.history)
        };
        if let Some(GuardAction::Inject { ref message }) = text_streak_action {
            emit_line(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
            continue;
        }

        // Deterministic pre-completion workspace hygiene gate: before accepting
        // a final reply after mutating work, catch leftover git conflict
        // markers, unfinished merges/rebases, or syntax errors in touched
        // scripts/configs (including files written via bash).
        if state.current_category.as_deref() != Some("respond")
            && content_opt.is_some()
            && state.had_mutating_call
            && state.pre_completion_hygiene_nudges == 0
            && state.tool_calls_this_turn < state.max_tool_calls
        {
            let edited_paths = session.shared.read().file_state.edited_paths();
            let cwd_h = session.ro.cwd.clone();
            let init_head = initial_git_head.clone();
            let hygiene_issues = tokio::task::spawn_blocking(move || {
                itsy::verification::check_workspace_hygiene(&cwd_h, init_head.as_deref(), &edited_paths)
            })
            .await
            .unwrap_or_default();
            if !hygiene_issues.is_empty() {
                state.pre_completion_hygiene_nudges += 1;
                emit_line(
                    session,
                    &format!(
                        "  \x1b[33m⚠ pre-completion hygiene: {} issue(s) found — requesting fix before exit\x1b[0m",
                        hygiene_issues.len()
                    ),
                );
                let list = hygiene_issues
                    .iter()
                    .map(|s| format!("- {s}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                let mut locked = session.mutable.lock();
                if let Some(ref content) = content_opt {
                    locked
                        .history
                        .push(json!({"role": "assistant", "content": content}));
                }
                locked.history.push(json!({
                    "role": "user",
                    "content": format!(
                        "[SYSTEM] Pre-completion check found workspace issue(s) that must be fixed before finishing:\n{list}\nFix these issue(s) and verify cleanly before replying."
                    ),
                }));
                continue;
            }
        }

        // Deterministic pre-completion verification gate: when workspace code
        // files were modified after the last passing verification:
        // 1. If a detected project verification runner is available on `$PATH`,
        //    request it explicitly (`pytest`, `cargo test`, etc.).
        // 2. Otherwise (standalone scripts, configs, repos without formal test
        //    suites), if no successful shell check ran after the latest edit on
        //    an action task, nudge once to verify changes against requirements
        //    (`PreCompletionChecklistMiddleware` pattern).
        let available_verify_cmds: Vec<String> = verification_targets
            .as_ref()
            .map(|vt| vt.available_commands())
            .unwrap_or_default();
        if state.current_category.as_deref() != Some("respond")
            && content_opt.is_some()
            && state.edited_since_last_verify
            && state.pre_completion_verify_nudges == 0
            && state.tool_calls_this_turn < state.max_tool_calls
        {
            let nudge_prompt = if !available_verify_cmds.is_empty() {
                let cmds = available_verify_cmds.join(" or ");
                emit_line(
                    session,
                    &format!(
                        "  \x1b[33m⚠ pre-completion verification: edits unverified — requesting `{cmds}`\x1b[0m"
                    ),
                );
                Some(format!(
                    "[SYSTEM] You modified workspace files without running the project verification command ({cmds}) after your latest edit. Run it now to verify everything passes before declaring the task complete."
                ))
            } else if !state.ran_check_since_last_edit
                && matches!(task_type, "coding" | "editing" | "backend" | "debugging" | "multi_step")
            {
                emit_line(
                    session,
                    "  \x1b[33m⚠ pre-completion checklist: workspace edits unverified — requesting verification check\x1b[0m",
                );
                Some(
                    "[SYSTEM] You modified workspace files without running any verification check after your latest edit. Before concluding, run a quick verification command (execute the modified script/binary, inspect the generated output, or check edge cases against the user's requirements) to confirm everything works."
                        .to_string(),
                )
            } else {
                None
            };
            if let Some(prompt) = nudge_prompt {
                state.pre_completion_verify_nudges += 1;
                let mut locked = session.mutable.lock();
                if let Some(ref content) = content_opt {
                    locked
                        .history
                        .push(json!({"role": "assistant", "content": content}));
                }
                locked.history.push(json!({
                    "role": "user",
                    "content": prompt,
                }));
                continue;
            }
        }

        // Stream/print the final response.
        if let Some(content) = &content_opt {
            final_reply = Some(content.clone());
            session.mutable.lock().history
                .push(json!({"role": "assistant", "content": content}));

            // When fullscreen is attached we already streamed the tokens via
            // chat_completion_streaming; the lines exist in chat_lines and a
            // second add_chat would duplicate them. Just push the trailing
            // Spacer so the next prompt is visually separated.
            let fs_assist = session.mutable.lock().fullscreen.clone();
            if let Some(fs) = &fs_assist {
                fs.end_stream();
            } else if !itsy::tools_impl::mcp_client::is_mcp_server_mode() {
                println!("{}", tui::render_markdown(content));
            }
        } else if state.tool_calls_this_turn == 0 {
            // No content + no tool calls + nothing tried — try streaming.
            let cfg = session.shared.read().config.clone();
            let hist = session.mutable.lock().history.clone();
            let fs_handle = session.mutable.lock().fullscreen.clone();
            // Swap early_stop out of the lock so the guard is dropped before .await.
            let mut early = std::mem::take(&mut session.mutable.lock().early_stop);
            if let Some(ref fs) = fs_handle {
                fs.set_streaming(true);
            }
            let timeout_secs = itsy::settings::get().request_timeout_ms.div_ceil(1000).max(1);
            let mcp_quiet = itsy::tools_impl::mcp_client::is_mcp_server_mode();
            let streamed = stream_final_response(
                &cfg.model.name,
                &cfg.model.base_url,
                cfg.model.api_key.as_deref(),
                timeout_secs,
                &hist,
                Some(&mut early),
                |tok| {
                    if let Some(ref fs) = fs_handle {
                        fs.stream_token(tok);
                    } else if !mcp_quiet {
                        print!("{tok}");
                        io::stdout().lock().flush().ok();
                    }
                },
            )
            .await;
            {
                let mut locked = session.mutable.lock();
                locked.early_stop = early;
                if let Some(out) = streamed {
                    final_reply = Some(out.clone());
                    locked.history.push(json!({"role": "assistant", "content": out}));
                }
            }
            if let Some(ref fs) = fs_handle {
                fs.end_stream();
            } else if !mcp_quiet {
                println!();
            }
        }
        break;
    }

    // Update readonly-turn counter. Resets when any mutating call succeeded;
    // increments otherwise so the next turn's nudge threshold check is current.
    {
        let count = &mut session.mutable.lock().readonly_turn_count;
        if state.had_mutating_call {
            *count = 0;
        } else {
            *count += 1;
        }
    }

    if state.tool_calls_this_turn > 0 {
        emit_line(session, &tui::turn_summary(state.tool_calls_this_turn));

        // Auto-commit (Feature: git.auto_commit).
        let auto_commit = itsy::settings::get().auto_commit;
        if auto_commit {
            try_auto_commit(session, &session.ro.cwd, &user_msg, &state.edited_files).await;
        }
    }

    // Stop the trace recorder for this turn.
    let _ = session.mutable.lock().trace.stop();
    final_reply
}

fn record_usage(data: &Value, session: &AgentSession, is_tool_call: bool) {
    if let Some(usage) = data.get("usage") {
        let pt = usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let ct = usage.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let model = itsy::settings::get().model_name.clone();
        session.shared.write().tokens
            .record(&json!({"usage": usage}), &model);
        session.shared.write().token_monitor.record_call(
            pt,
            ct,
            CallMetadata {
                new_turn: false,
                is_tool_call,
            },
        );
        session.mutable.lock().trace.record_tokens(pt, ct);

        // Mirror live context occupancy (latest turn's prompt + completion)
        // and cumulative session cost into the fullscreen TUI footer.
        let cost = session.shared.read().tokens.cost_usd;
        let fs_handle = session.mutable.lock().fullscreen.clone();
        if let Some(fs) = fs_handle {
            fs.set_token_count(pt as u32, ct as u32);
            fs.set_cost_usd(cost);
        }
    }
}

/// Build a short one-line summary of a tool result, plus its status
/// ("ok" / "err"). Used by both the classic stdout path and the fullscreen
/// TUI's `finish_tool` so both surfaces present the same outcome string.
fn tool_result_summary(name: &str, result: &Value, elapsed_ms: u64) -> (&'static str, String) {
    if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
        ("err", format!("{err} ({elapsed_ms}ms)"))
    } else if let Some(action) = result.get("action").and_then(|v| v.as_str()) {
        let path = result.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let lines = result.get("lines").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let line_num = result.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let body = match action {
            "Created" => format!("created {path} ({lines} lines, {elapsed_ms}ms)"),
            "Updated" => format!("updated {path} ({lines} lines, {elapsed_ms}ms)"),
            "Edited" => format!("edited {path}:{line_num} ({elapsed_ms}ms)"),
            _ => format!("{name} ({elapsed_ms}ms)"),
        };
        ("ok", body)
    } else if let Some(cmd) = result.get("command").and_then(|v| v.as_str()) {
        ("ok", format!("$ {cmd} ({elapsed_ms}ms)"))
    } else if let Some(out) = result.get("result").and_then(|v| v.as_str()) {
        let summary = out.lines().next().unwrap_or(out).trim_end_matches(':');
        ("ok", format!("{} ({elapsed_ms}ms)",
            itsy::executor::truncate_short(summary, 80)))
    } else {
        ("ok", format!("done ({elapsed_ms}ms)"))
    }
}

fn print_tool_result(name: &str, result: &Value, elapsed_ms: u64, verbose: bool) {
    if itsy::tools_impl::mcp_client::is_mcp_server_mode() {
        return;
    }
    if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
        if let Some(cmd) = result.get("command").and_then(|v| v.as_str()) {
            println!("  {}", tui::tool_bash(cmd, elapsed_ms));
        }
        println!("  {}", tui::tool_error(err));
    } else if let Some(action) = result.get("action").and_then(|v| v.as_str()) {
        let path = result.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let lines = result.get("lines").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        match action {
            "Created" => println!("  {}", tui::tool_created(path, lines, elapsed_ms)),
            "Updated" => println!("  {}", tui::tool_updated(path, lines, elapsed_ms)),
            "Edited" => {
                let line_num = result.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                println!("  {}", tui::tool_edited(path, line_num, elapsed_ms));
            }
            _ => println!("  {}", tui::tool_success(name, elapsed_ms)),
        }
    } else if let Some(cmd) = result.get("command").and_then(|v| v.as_str()) {
        println!("  {}", tui::tool_bash(cmd, elapsed_ms));
    } else if let Some(out) = result.get("result").and_then(|v| v.as_str()) {
        if verbose {
            println!("{out}");
        } else {
            let summary = out.lines().next().unwrap_or(out).trim_end_matches(':');
            println!("  {}", tui::tool_success(&itsy::executor::truncate_short(summary, 80), elapsed_ms));
        }
    } else {
        println!("  {}", tui::tool_success("", elapsed_ms));
    }
}

async fn try_auto_commit(session: &AgentSession, cwd: &Path, task: &str, edited: &[String]) {
    let mut status_cmd = tokio::process::Command::new("git");
    status_cmd
        .args(["status", "--porcelain"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(10), status_cmd.output()).await else {
        return;
    };
    if !out.status.success() || out.stdout.is_empty() {
        return;
    }
    let edited_vec: Vec<String> = edited.to_vec();
    let msg = itsy::runtime::features::commit_message::generate_commit_message(task, &edited_vec).await;
    let mut add_cmd = tokio::process::Command::new("git");
    add_cmd
        .args(["add", "-A"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let add_ok = tokio::time::timeout(Duration::from_secs(15), add_cmd.output())
        .await
        .ok()
        .and_then(|r| r.ok())
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !add_ok {
        return;
    }
    let mut commit_cmd = tokio::process::Command::new("git");
    commit_cmd
        .args(["commit", "-m", &msg])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    if tokio::time::timeout(Duration::from_secs(15), commit_cmd.output())
        .await
        .ok()
        .and_then(|r| r.ok())
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        emit_line(
            session,
            &format!("  \x1b[32m✓ git commit: {}\x1b[0m", itsy::executor::truncate_short(&msg, 60)),
        );
    }
}

// ── Non-interactive entrypoint ───────────────────────────────────────────────

async fn run_non_interactive(session: &Arc<AgentSession>, prompt: Option<String>) -> bool {
    let prompt = match prompt {
        Some(p) if !p.is_empty() => p,
        _ => {
            let mut buf = String::new();
            let _ = io::stdin().lock().read_to_string(&mut buf);
            buf.trim().to_string()
        }
    };
    if prompt.is_empty() {
        eprintln!("No prompt provided.");
        return false;
    }
    let _ = handle_turn(&prompt, session).await;
    persist_session_after_turn(session, false);
    true
}

// std::io::Read import for read_to_string above.
use std::io::Read;

// ── MCP server mode ──────────────────────────────────────────────────────────

/// Minimal MCP server speaking JSON-RPC 2.0 over stdio.
async fn run_mcp(session: Arc<AgentSession>) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut reader = TokioBufReader::new(stdin).lines();
    while let Ok(Some(line)) = reader.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&line) {
            Ok(req) => handle_mcp_request(req, &session).await,
            Err(_) => Some(build_error_response(Value::Null, PARSE_ERROR, "Parse error")),
        };
        if let Some(resp) = response {
            println!("{resp}");
        }
    }
    Ok(())
}

async fn handle_mcp_request(request: Value, session: &AgentSession) -> Option<Value> {
    // Per JSON-RPC 2.0, notifications omit `id` and must not receive a response.
    let id = request.get("id").cloned();
    let method = request
        .get("method")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);
    let resp = match method.as_str() {
        "initialize" => build_initialize_response(id, env!("CARGO_PKG_VERSION")),
        "tools/list" => build_tools_list_response(id),
        "tools/call" => handle_mcp_tool_call(id, request.get("params").cloned(), session).await,
        _ => build_error_response(id, METHOD_NOT_FOUND, &format!("Unknown method: {method}")),
    };
    Some(resp)
}

async fn handle_mcp_tool_call(id: Value, params: Option<Value>, session: &AgentSession) -> Value {
    use itsy::security::{safe_resolve_path, sanitize_tool_output, PathOptions};

    let params = params.unwrap_or(Value::Null);
    let name = params
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let cwd = session.ro.cwd.clone();

    let result_text = match name.as_str() {
        "itsy_read_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            match safe_resolve_path(path, &cwd, PathOptions::default()) {
                Ok(safe) => match std::fs::read_to_string(&safe.full_path) {
                    Ok(s) => sanitize_tool_output(&s),
                    Err(e) => format!("Error: {e}"),
                },
                Err(e) => format!("Error: {e}"),
            }
        }
        "itsy_bash" => {
            let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
            if is_destructive_command(command) {
                "Error: destructive command blocked".into()
            } else {
                let secs = itsy::settings::get().bash_timeout.max(1) as u64;
                let mut cmd = tokio::process::Command::new("sh");
                cmd.args(["-c", command])
                    .current_dir(&cwd)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .kill_on_drop(true);
                #[cfg(unix)]
                cmd.process_group(0);
                match cmd.spawn() {
                    Ok(mut child) => {
                        let mut stdout_pipe = child.stdout.take();
                        let mut stderr_pipe = child.stderr.take();
                        // Keep `child` owned outside the timeout future and reap only
                        // after both pipes drain so on timeout `child` is still unreaped
                        // (zero PID-reuse window when signalling the process group).
                        // Cap buffered bytes per stream to avoid OOM on runaway output.
                        const MAX_MCP_BASH_STREAM_BYTES: usize = 256 * 1024;
                        async fn read_async_capped<R: tokio::io::AsyncRead + Unpin>(
                            pipe: Option<R>,
                            cap: usize,
                        ) -> Vec<u8> {
                            let Some(mut s) = pipe else { return Vec::new() };
                            let mut out = Vec::new();
                            let mut chunk = [0u8; 8192];
                            loop {
                                match s.read(&mut chunk).await {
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
                        let run_res = tokio::time::timeout(Duration::from_secs(secs), async {
                            let out_fut = read_async_capped(stdout_pipe.take(), MAX_MCP_BASH_STREAM_BYTES);
                            let err_fut = read_async_capped(stderr_pipe.take(), MAX_MCP_BASH_STREAM_BYTES);
                            let (out_bytes, err_bytes) = tokio::join!(out_fut, err_fut);
                            let _ = child.wait().await?;
                            Ok::<(Vec<u8>, Vec<u8>), std::io::Error>((out_bytes, err_bytes))
                        })
                        .await;
                        match run_res {
                            Ok(Ok((out_bytes, err_bytes))) => {
                                let combined = format!(
                                    "{}{}",
                                    String::from_utf8_lossy(&out_bytes),
                                    String::from_utf8_lossy(&err_bytes)
                                );
                                sanitize_tool_output(&combined).chars().take(4000).collect()
                            }
                            Ok(Err(e)) => format!("Error: {e}"),
                            Err(_) => {
                                #[cfg(unix)]
                                if let Some(pid) = child.id() {
                                    let _ = nix::sys::signal::killpg(
                                        nix::unistd::Pid::from_raw(pid as i32),
                                        nix::sys::signal::Signal::SIGKILL,
                                    );
                                }
                                let _ = child.start_kill();
                                let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                                format!("Error: timed out after {secs}s")
                            }
                        }
                    }
                    Err(e) => format!("Error: {e}"),
                }
            }
        }
        "itsy_search" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            match safe_resolve_path(path, &cwd, PathOptions::default()) {
                Ok(safe) => {
                    let mut cmd = tokio::process::Command::new("rg");
                    cmd.args(["--line-number", "--max-count", "10", "-e", pattern, "--"])
                        .arg(&safe.full_path)
                        .current_dir(&cwd)
                        .kill_on_drop(true);
                    match tokio::time::timeout(Duration::from_secs(15), cmd.output()).await {
                        Ok(Ok(o)) if !o.stdout.is_empty() => sanitize_tool_output(
                            &String::from_utf8_lossy(&o.stdout),
                        )
                        .chars()
                        .take(3000)
                        .collect(),
                        _ => "No matches".into(),
                    }
                }
                Err(e) => format!("Error: {e}"),
            }
        }
        "itsy_patch" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let old_str = args.get("old_str").and_then(|v| v.as_str()).unwrap_or("");
            let new_str = args.get("new_str").and_then(|v| v.as_str()).unwrap_or("");
            match safe_resolve_path(path, &cwd, PathOptions::default()) {
                Ok(safe) => match std::fs::read_to_string(&safe.full_path) {
                    Ok(content) => match apply_unique_patch(&content, old_str, new_str) {
                        Ok(updated) => std::fs::write(&safe.full_path, updated)
                            .map(|_| format!("Patched {path}"))
                            .unwrap_or_else(|e| format!("Error: {e}")),
                        Err(msg) => format!("Error: {msg}"),
                    },
                    Err(e) => format!("Error: {e}"),
                },
                Err(e) => format!("Error: {e}"),
            }
        }
        "itsy_memory_load" => {
            let task = args.get("task").and_then(|v| v.as_str()).unwrap_or("");
            let items = session.shared.read().memory.lock().load_for_task(task);
            if items.is_empty() {
                "No relevant memory found.".into()
            } else {
                items
                    .iter()
                    .map(|o| format!("[{}] {}: {}", o.kind, o.title, o.content))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            }
        }
        "itsy_memory_remember" => {
            let kind = args.get("type").and_then(|v| v.as_str()).unwrap_or("context");
            let title = args.get("title").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let obj = session.shared.read().memory.lock()
                .remember(kind, title, content, Vec::new());
            format!("Remembered: [{}] {} ({})", obj.kind, obj.title, obj.id)
        }
        "itsy_agent" => {
            let message = args
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            handle_turn(&message, session)
                .await
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Agent finished.".into())
        }
        other => format!("Unknown tool: {other}"),
    };

    build_tool_text_result(id, &result_text)
}

// ── Boot helpers ─────────────────────────────────────────────────────────────

/// Probe the server for the active runtime context window using
/// [`itsy::providers_detect::probe_context_window`] (llama.cpp `/props`,
/// Ollama `/api/ps` and `/api/show`, and OpenAI-compatible `/models`).
async fn probe_context_window(config: &Config) -> Option<u32> {
    itsy::providers_detect::probe_context_window(
        &config.model.base_url,
        &config.model.name,
        config.model.api_key.as_deref(),
    )
    .await
}

fn build_session(
    config: Config,
    flags: Flags,
    cwd: PathBuf,
    mcp_bridge: Arc<McpBridge>,
    create_session_file: bool,
) -> AgentSession {
    let mut session_store = SessionStore::new(cwd.clone());
    if create_session_file {
        session_store.create();
    }

    let mut skills = SkillManager::with_project_dir(&cwd);
    skills.load_from(&cwd);

    let mut plugins = PluginLoader::new();
    plugins.load_all(&cwd);

    AgentSession {
        ro: AgentSessionReadOnly {
            flags,
            cwd: cwd.clone(),
            mcp_bridge,
        },
        shared: parking_lot::RwLock::new(AgentSessionShared {
            config,
            memory: Arc::new(parking_lot::Mutex::new(MemoryStore::new(&cwd))),
            skills,
            plugins,
            tokens: TokenTracker::new(),
            token_monitor: TokenMonitor::new(),
            sessions: session_store,
            read_tracker: Arc::new(itsy::tools_impl::read_tracker::ReadTracker::new()),
            file_state: Arc::new(itsy::session::file_state::FileStateTracker::new()),
        }),
        mutable: parking_lot::Mutex::new(AgentSessionMutable {
            history: Vec::new(),
            scorer: ToolScorer::new(),
            verification: VerificationHistory::default(),
            early_stop: EarlyStopDetector::new(),
            trace: TraceRecorder::new(cwd.clone()),
            current_tool_category: None,
            fullscreen: None,
            tool_repeat_counts: std::collections::HashMap::new(),
            mutated_paths: std::collections::HashSet::new(),
            bash_loop_keys: std::collections::HashSet::new(),
            readonly_turn_count: 0,
            total_mutating_calls: 0,
            snapshot_manager: Arc::new(itsy::session::snapshot::SnapshotManager::new(cwd.clone())),
            turn_contexts: std::collections::HashMap::new(),
            cached_system_prompt: None,
        }),
    }
}

/// Reset per-conversation file/loop tracking state (preserving `history`).
fn reset_session_trackers(session: &AgentSession) {
    {
        let shared = session.shared.read();
        shared.read_tracker.reset();
        shared.file_state.reset();
    }
    let mut locked = session.mutable.lock();
    locked.current_tool_category = None;
    locked.tool_repeat_counts.clear();
    locked.mutated_paths.clear();
    locked.bash_loop_keys.clear();
    locked.readonly_turn_count = 0;
    locked.total_mutating_calls = 0;
    locked.turn_contexts.clear();
    locked.cached_system_prompt = None;
    locked.early_stop.new_turn();
}

/// Reset per-conversation history and loop/file tracking state when clearing
/// or switching to a brand-new chat.
fn reset_session_conversation_state(session: &AgentSession) {
    reset_session_trackers(session);
    session.mutable.lock().history.clear();
}

/// Dispatch a slash command against live `AgentSession` state and sync any
/// mutations (`config`, `history`, `settings`, `sessions`, `skills`)
/// back without holding session locks across `.await`.
async fn run_slash_command(cmd: &str, session: &AgentSession) -> Result<CommandResult> {
    let mut parts = cmd.split_whitespace();
    let head = parts.next().unwrap_or("");
    let sub = parts.next();
    let is_clear = head == "/clear";
    let is_session_switch =
        matches!(head, "/resume" | "/sessions") && !matches!(sub, None | Some("list"));
    let cwd = session.ro.cwd.clone();
    let (cfg_arc, mem_arc, tokens_arc, tm_arc, sessions_arc, skills_arc) = {
        let mut shared = session.shared.write();
        (
            Arc::new(parking_lot::Mutex::new(shared.config.clone())),
            shared.memory.clone(),
            Arc::new(parking_lot::Mutex::new(shared.tokens.clone())),
            Arc::new(parking_lot::Mutex::new(std::mem::take(&mut shared.token_monitor))),
            Arc::new(parking_lot::Mutex::new(std::mem::replace(
                &mut shared.sessions,
                SessionStore::new(cwd.clone()),
            ))),
            Arc::new(parking_lot::Mutex::new(std::mem::take(&mut shared.skills))),
        )
    };
    let (hist_arc, snaps_arc) = {
        let mut locked = session.mutable.lock();
        (
            Arc::new(parking_lot::Mutex::new(std::mem::take(&mut locked.history))),
            Some(locked.snapshot_manager.clone()),
        )
    };

    let ctx = CommandCtx {
        config: cfg_arc.clone(),
        history: hist_arc.clone(),
        memory: mem_arc,
        tokens: tokens_arc,
        cwd: Some(cwd),
        token_monitor: Some(tm_arc.clone()),
        sessions: Some(sessions_arc.clone()),
        snapshots: snaps_arc,
        skills: Some(skills_arc.clone()),
    };

    let res = handle_command(cmd, &ctx).await;
    drop(ctx);

    // Move live state back into `session` and keep global `settings` + TUI footer in sync.
    let updated_cfg = cfg_arc.lock().clone();
    let model_changed = {
        let mut shared = session.shared.write();
        let changed = updated_cfg.model.name != shared.config.model.name
            || updated_cfg.model.base_url != shared.config.model.base_url
            || updated_cfg.model.provider != shared.config.model.provider
            || updated_cfg.context.detected_window != shared.config.context.detected_window;
        if changed {
            itsy::settings::update(|s| {
                s.model_name = updated_cfg.model.name.clone();
                s.provider = updated_cfg.model.provider.clone();
                s.base_url = updated_cfg.model.base_url.clone();
                s.detected_window = updated_cfg.context.detected_window;
            });
        }
        shared.config = updated_cfg.clone();
        if let Ok(m) = Arc::try_unwrap(tm_arc) {
            shared.token_monitor = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(sessions_arc) {
            shared.sessions = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(skills_arc) {
            shared.skills = m.into_inner();
        }
        changed
    };
    {
        let mut locked = session.mutable.lock();
        if let Ok(m) = Arc::try_unwrap(hist_arc) {
            locked.history = m.into_inner();
        }
        let fs_opt = locked.fullscreen.clone();
        let history_empty = locked.history.is_empty();
        let comp = itsy::session::compaction::estimate_compressed_tokens(&locked.history);
        let est = itsy::session::tokens::estimate_history_tokens(&locked.history) as u32;
        drop(locked);

        if is_clear || is_session_switch {
            reset_session_trackers(session);
        } else if model_changed {
            session.mutable.lock().cached_system_prompt = None;
        }
        if let Some(fs) = fs_opt {
            if model_changed {
                fs.set_provider(itsy::providers_detect::resolve_provider_label(
                    &updated_cfg.model.provider,
                    &updated_cfg.model.base_url,
                ));
                fs.set_model(updated_cfg.model.name.clone());
                fs.set_context_window(updated_cfg.context.detected_window);
            }
            if is_clear {
                fs.clear_chat();
            } else {
                fs.set_compressed_tokens(comp);
                if history_empty {
                    fs.set_token_count(0, 0);
                } else if comp > 0 {
                    fs.set_token_count(est, 0);
                }
            }
        }
    }

    res
}

fn format_relative_age(updated_at: &str) -> String {
    let now_ms = chrono::Utc::now().timestamp_millis();
    let updated = chrono::DateTime::parse_from_rfc3339(updated_at)
        .map(|d| d.timestamp_millis())
        .unwrap_or(now_ms);
    let age_mins = ((now_ms - updated) / 60_000).max(0);
    if age_mins < 1 {
        "just now".into()
    } else if age_mins < 60 {
        format!("{age_mins}m ago")
    } else if age_mins < 1440 {
        format!("{}h ago", age_mins / 60)
    } else {
        format!("{}d ago", age_mins / 1440)
    }
}

fn extract_msg_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn build_resume_items(session: &AgentSession) -> Vec<itsy::fullscreen::ResumeItem> {
    let shared = session.shared.read();
    let active_id = shared.sessions.current_id();
    let recs = shared.sessions.list();
    recs.into_iter()
        .map(|r| {
            let fallback_title = r
                .messages
                .iter()
                .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
                .map(extract_msg_text)
                .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Untitled chat".into());
            let title = r
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or(fallback_title);
            itsy::fullscreen::ResumeItem {
                active: active_id.as_deref() == Some(r.id.as_str()),
                id: r.id,
                title,
                msg_count: r.messages.len(),
                model: r.meta.model,
                age: format_relative_age(&r.updated_at),
            }
        })
        .collect()
}

fn replay_history_to_fullscreen(
    fs: &Arc<itsy::fullscreen::Fullscreen>,
    title: Option<&str>,
    history: &[Value],
) {
    fs.clear_chat();
    if let Some(t) = title {
        if !t.is_empty() {
            fs.set_session_title(t);
        }
    }
    for msg in history {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let text = extract_msg_text(msg);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        match role {
            "user" => {
                if trimmed.starts_with("[AUTO-VALIDATE]") || trimmed.starts_with("[SEMANTIC-REVIEW]") {
                    continue;
                }
                fs.add_chat(itsy::fullscreen::ChatRole::User, trimmed.to_string());
            }
            "assistant" => {
                fs.add_chat(itsy::fullscreen::ChatRole::Assistant, trimmed.to_string());
            }
            "system"
                if trimmed.starts_with("[Compressed context")
                    || trimmed.starts_with("[Context compacted") =>
            {
                let first = trimmed.lines().next().unwrap_or(trimmed);
                fs.add_chat(itsy::fullscreen::ChatRole::System, first.to_string());
            }
            _ => {}
        }
    }
    let est = itsy::session::tokens::estimate_history_tokens(history) as u32;
    let comp = itsy::session::compaction::estimate_compressed_tokens(history);
    fs.set_token_count(est, 0);
    fs.set_compressed_tokens(comp);
}

fn persist_session_after_turn(session: &Arc<AgentSession>, auto_title: bool) {
    let (history, fs_opt) = {
        let locked = session.mutable.lock();
        (locked.history.clone(), locked.fullscreen.clone())
    };
    if history.is_empty() {
        return;
    }
    if let Some(ref fs) = fs_opt {
        let comp = itsy::session::compaction::estimate_compressed_tokens(&history);
        fs.set_compressed_tokens(comp);
    }

    let (maybe_title_job, fallback_title) = {
        let mut shared = session.shared.write();
        let model = shared.config.model.name.clone();
        let stats = shared.tokens.stats();
        let tokens = itsy::session::persistence::TokenUsage {
            input: stats.prompt,
            output: stats.completion,
            total: stats.total,
        };
        let meta = itsy::session::persistence::SessionMeta {
            model: Some(model),
            cost: stats.cost,
            ..Default::default()
        };
        shared.sessions.save(&history, Some(tokens), Some(meta));
        shared.sessions.auto_title(&history);
        shared.sessions.prune();

        let fb = shared
            .sessions
            .current
            .as_ref()
            .and_then(|r| r.title.clone());

        let allow_llm_title =
            auto_title && !is_local_llm_endpoint(&shared.config.model.base_url);
        let job = if allow_llm_title && shared.sessions.needs_llm_title() {
            let first_user = history
                .iter()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                .map(extract_msg_text)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let first_assistant = history
                .iter()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
                .map(extract_msg_text)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            match (shared.sessions.current_id(), first_user, first_assistant) {
                (Some(sid), Some(u), Some(a)) => {
                    shared.sessions.mark_title_generated();
                    Some((sid, shared.config.clone(), u, a))
                }
                _ => None,
            }
        } else {
            None
        };
        (job, fb)
    };

    if let (Some(fs), Some(t)) = (fs_opt.as_ref(), fallback_title.as_deref()) {
        fs.set_session_title(t);
    }

    if let Some((session_id, cfg, user_excerpt, assistant_excerpt)) = maybe_title_job {
        let session_bg = session.clone();
        let fs_bg = fs_opt;
        tokio::spawn(async move {
            let u_short = itsy::security::truncate_utf8(&user_excerpt, 400);
            let a_short = itsy::security::truncate_utf8(&assistant_excerpt, 300);
            let conv = vec![json!({
                "role": "user",
                "content": format!(
                    "User: {u_short}\n\nAssistant: {a_short}\n\nWrite a short 3 to 6 word title for this chat."
                ),
            })];
            let chat_ctx = ChatContext {
                model_name: &cfg.model.name,
                base_url: &cfg.model.base_url,
                api_key: cfg.model.api_key.clone(),
                timeout: Duration::from_secs(15),
                temp_adapt: false,
                conversation: &conv,
                tools: Vec::new(),
                current_task_type: None,
                system_prompt: "You name coding conversations. Reply with a concise 3 to 6 word title only. No quotes, no markdown, no prefixes, no trailing period.".into(),
                force_disable_thinking: true,
                temperature_override: None,
            };
            let Some(data) = chat_completion(&chat_ctx).await else {
                return;
            };
            let Some(raw) = data
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
            else {
                return;
            };
            let Some(clean) = itsy::session::persistence::sanitize_generated_title(raw) else {
                return;
            };
            let still_active = {
                let mut shared = session_bg.shared.write();
                shared.sessions.set_title_for_id(&session_id, clean.clone());
                shared.sessions.current_id().as_deref() == Some(session_id.as_str())
            };
            if still_active {
                if let Some(fs) = fs_bg {
                    fs.set_session_title(clean);
                }
            }
        });
    }
}

// ── REPL ─────────────────────────────────────────────────────────────────────

async fn run_repl(session: &Arc<AgentSession>) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = String::new();
    loop {
        {
            let locked = session.mutable.lock();
            print!("{}\n> ", tui::render_status(locked.history.len()));
            stdout.lock().flush().ok();
        }
        input.clear();
        if stdin.lock().read_line(&mut input)? == 0 {
            // EOF — Ctrl+D in classic mode → exit.
            break;
        }
        // A Ctrl+C while we were waiting for input. read_line() returned an
        // empty line (or partial) after the SIGINT was delivered; treat it as
        // a "quit" if the user already hit it once with no input pending.
        if itsy::interrupt::take() > 0 && input.trim().is_empty() {
            println!("\n  bye");
            break;
        }
        let line = input.trim_end_matches(['\r', '\n']).to_string();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('/') {
            match run_slash_command(&line, session).await? {
                CommandResult::Quit => break,
                CommandResult::Print(s) => {
                    print!("{s}");
                    io::stdout().lock().flush().ok();
                }
                CommandResult::Continue => {}
            }
            continue;
        }
        handle_turn(&line, session).await;
        persist_session_after_turn(session, true);
    }
    Ok(())
}

/// Fullscreen ratatui REPL — the default interactive mode.
///
/// Spawns the blocking `fullscreen::run_loop_with_events` on a dedicated thread
/// and handles prompts, slash commands, interactive Config Panel saves, live
/// model discovery, and background GitHub Release update checks asynchronously.
async fn run_fullscreen_repl(
    session: Arc<AgentSession>,
    open_setup: bool,
    probe_ctx_in_bg: bool,
) -> Result<Option<PathBuf>> {
    use itsy::fullscreen::{Fullscreen, UiEvent};
    use itsy::fullscreen_widgets::config_panel::ConfigValues;
    use tokio::sync::mpsc;

    let theme_name = session.shared.read().config.tui.theme.clone();
    let fs = Arc::new(Fullscreen::with_theme_name(&theme_name));
    {
        let cfg = session.shared.read().config.clone();
        let provider_label = itsy::providers_detect::resolve_provider_label(
            &cfg.model.provider,
            &cfg.model.base_url,
        );
        fs.set_provider(provider_label);
        fs.set_model(cfg.model.name.clone());
        let ctx_window = if cfg.context.detected_window > 0 {
            cfg.context.detected_window
        } else {
            itsy::model::profiles::get_profile(&cfg.model.name, cfg.context.detected_window)
                .context_length
        };
        if ctx_window > 0 {
            fs.set_context_window(ctx_window);
        }
    }

    // Best-effort git branch detection for the header bar in the background so
    // slow/network git repos never delay initial TUI rendering.
    {
        let fs_branch = fs.clone();
        let cwd_branch = session.ro.cwd.clone();
        tokio::spawn(async move {
            let mut branch_cmd = tokio::process::Command::new("git");
            branch_cmd
                .args(["rev-parse", "--abbrev-ref", "HEAD"])
                .current_dir(&cwd_branch)
                .stdin(std::process::Stdio::null())
                .kill_on_drop(true);
            let branch = tokio::time::timeout(Duration::from_secs(3), branch_cmd.output())
                .await
                .ok()
                .and_then(|r| r.ok())
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty() && s != "HEAD");
            fs_branch.set_git_branch(branch);
        });
    }

    // Probe the server's active context window in the background so slow or
    // offline LLM endpoints never stall fullscreen startup.
    if probe_ctx_in_bg {
        let sess_ctx = session.clone();
        let fs_ctx = fs.clone();
        tokio::spawn(async move {
            let cfg = sess_ctx.shared.read().config.clone();
            if let Some(n_ctx) = probe_context_window(&cfg).await {
                if !fs_ctx.state.lock().quit {
                    sess_ctx.shared.write().config.context.detected_window = n_ctx;
                    itsy::settings::update(|s| s.detected_window = n_ctx);
                    fs_ctx.set_context_window(n_ctx);
                }
            }
        });
    }

    session.mutable.lock().fullscreen = Some(fs.clone());

    // If launched with `--resume` (or hot-reloaded with active history), replay
    // the loaded messages and context counters into the fullscreen viewport.
    {
        let initial_hist = session.mutable.lock().history.clone();
        if !initial_hist.is_empty() {
            let initial_title = session
                .shared
                .read()
                .sessions
                .current
                .as_ref()
                .and_then(|r| r.title.clone());
            replay_history_to_fullscreen(&fs, initial_title.as_deref(), &initial_hist);
        }
    }

    // First-launch / `--init` setup runs directly as a TUI popup overlay with
    // automatic background discovery of local Ollama/LM Studio/llama.cpp/vLLM servers.
    if open_setup {
        let cfg = session.shared.read().config.clone();
        let vals = ConfigValues::from_config(&cfg);
        fs.open_setup_panel(vals, Vec::new());
        let fs_detect = fs.clone();
        tokio::spawn(async move {
            let servers = itsy::providers_detect::detect_local_servers().await;
            fs_detect.apply_detected_servers_to_panel(&servers);
        });
    }

    // Non-blocking background update check on startup + periodic re-check every
    // 6 hours (matching `paneo`): pops open the confirmation modal automatically
    // when idle, or surfaces a subtle footer indicator if busy/in setup.
    if itsy::settings::get().check_updates {
        let fs_upd = fs.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(6 * 3600));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                if fs_upd.state.lock().quit {
                    break;
                }
                if let Ok(Some(info)) =
                    itsy::updater::check_github_releases(env!("CARGO_PKG_VERSION")).await
                {
                    let already_notified = fs_upd
                        .state
                        .lock()
                        .available_update
                        .as_ref()
                        .is_some_and(|u| u.tag == info.tag);
                    if !already_notified {
                        fs_upd.notify_available_update(info);
                    }
                }
            }
        });
    }

    // Watch our own binary on disk (inode + mtime): if the user upgrades `itsy`
    // externally via `install.sh` or `itsy --update` in another terminal while
    // this TUI is idle, hot-reload seamlessly into the new binary (just like `paneo`).
    #[cfg(unix)]
    if let Ok(exe_path) = std::env::current_exe() {
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(meta0) = std::fs::metadata(&exe_path) {
                let orig_ino = meta0.ino();
                let orig_mtime = meta0.modified().ok();
                let fs_watch = fs.clone();
                let sess_watch = session.clone();
                tokio::spawn(async move {
                    let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
                    interval.tick().await; // skip initial tick
                    loop {
                        interval.tick().await;
                        if fs_watch.state.lock().quit {
                            break;
                        }
                        if let Ok(meta) = std::fs::metadata(&exe_path) {
                            let changed = meta.ino() != orig_ino || meta.modified().ok() != orig_mtime;
                            if changed {
                                let can_reload = {
                                    let st = fs_watch.state.lock();
                                    !st.busy
                                        && !st.active_streaming()
                                        && st.input.is_empty()
                                        && st.config_panel.is_none()
                                        && st.resume_modal.is_none()
                                        && st.modal.is_none()
                                        && !st.update_modal_open
                                };
                                if can_reload {
                                    persist_session_after_turn(&sess_watch, false);
                                    fs_watch.request_relaunch(exe_path.clone());
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        }
    }

    let (tx, mut rx) = mpsc::unbounded_channel::<UiEvent>();

    // UI thread: blocking crossterm event loop.
    let ui_state = fs.state.clone();
    let tx_events = tx.clone();
    let ui_handle = std::thread::spawn(move || {
        let _ = itsy::fullscreen::run_loop_with_events(ui_state, move |ev| {
            let _ = tx_events.send(ev);
        });
    });

    // Async dispatch loop — exits when the UI quits or the user runs `/quit`.
    loop {
        let recv = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await;
        if fs.state.lock().quit {
            break;
        }
        {
            fs.set_model(itsy::settings::get().model_name.clone());
            let win = itsy::settings::get().detected_window;
            if win > 0 {
                fs.set_context_window(win);
            }
        }
        let event = match recv {
            Ok(Some(ev)) => ev,
            Ok(None) => break,
            Err(_) => continue,
        };
        match event {
            UiEvent::OpenConfig => {
                let cfg = session.shared.read().config.clone();
                let vals = ConfigValues::from_config(&cfg);
                let base_url = cfg.model.base_url.clone();
                let api_key = cfg.model.api_key.clone();
                fs.open_config_panel(vals, Vec::new());
                let fs_models = fs.clone();
                tokio::spawn(async move {
                    let models = itsy::providers_detect::fetch_models_for_endpoint(
                        &base_url,
                        api_key.as_deref(),
                    )
                    .await;
                    fs_models.set_config_models(models);
                });
            }
            UiEvent::RefreshConfigModels { base_url, api_key } => {
                let fs_models = fs.clone();
                tokio::spawn(async move {
                    let models = itsy::providers_detect::fetch_models_for_endpoint(
                        &base_url,
                        api_key.as_deref(),
                    )
                    .await;
                    fs_models.set_config_models(models);
                });
            }
            UiEvent::SaveConfig(save) => {
                apply_and_save_config(&session, &fs, &save, &itsy::paths::config_file());
            }
            UiEvent::InstallUpdate(info) => {
                fs.set_update_installing();
                let fs_upd = fs.clone();
                let session_upd = session.clone();
                tokio::spawn(async move {
                    match std::env::current_exe() {
                        Ok(exe) => {
                            match itsy::updater::download_and_install_update(&info, &exe).await {
                                Ok(dest) => {
                                    // Persist any active conversation so the relaunched
                                    // binary resumes seamlessly right where the user left off.
                                    persist_session_after_turn(&session_upd, false);
                                    fs_upd.request_relaunch(dest);
                                }
                                Err(e) => {
                                    fs_upd.set_update_error(format!("{e}"));
                                }
                            }
                        }
                        Err(e) => {
                            fs_upd.set_update_error(format!("{e}"));
                        }
                    }
                });
            }
            UiEvent::OpenResume => {
                let items = build_resume_items(&session);
                fs.open_resume_modal(items);
            }
            UiEvent::ResumeSession(id) => {
                let loaded = {
                    let mut shared = session.shared.write();
                    shared.sessions.load(&id).cloned()
                };
                if let Some(rec) = loaded {
                    let title = rec.title.clone().unwrap_or_else(|| "Untitled chat".into());
                    let msgs = rec.messages.clone();
                    reset_session_conversation_state(&session);
                    session.mutable.lock().history = msgs.clone();
                    replay_history_to_fullscreen(&fs, Some(&title), &msgs);
                    fs.set_status(format!("Resumed · {title}"));
                } else {
                    fs.set_status(format!("Chat {id} not found"));
                }
            }
            UiEvent::NewSession => {
                session.shared.write().sessions.create();
                reset_session_conversation_state(&session);
                fs.clear_chat();
                fs.set_session_title("main");
                fs.set_status("Started new chat");
            }
            UiEvent::DeleteSession(id) => {
                let was_active = {
                    let mut shared = session.shared.write();
                    let active_now = shared.sessions.current_id().as_deref() == Some(id.as_str());
                    shared.sessions.remove(&id);
                    active_now
                };
                if was_active {
                    reset_session_conversation_state(&session);
                    fs.clear_chat();
                    fs.set_session_title("main");
                }
                let items = build_resume_items(&session);
                fs.refresh_resume_modal(items);
            }
            UiEvent::Command(payload) => {
                let trimmed = payload.trim();
                let head = trimmed.split_whitespace().next().unwrap_or("");
                if head == "/clear" {
                    session.shared.write().sessions.current = None;
                    reset_session_conversation_state(&session);
                    fs.clear_chat();
                    fs.set_session_title("main");
                    fs.set_status("Session cleared");
                    continue;
                }
                if trimmed == "/resume"
                    || trimmed == "/sessions"
                    || trimmed.starts_with("/resume ")
                    || trimmed.starts_with("/sessions ")
                {
                    let arg = trimmed
                        .strip_prefix("/resume")
                        .or_else(|| trimmed.strip_prefix("/sessions"))
                        .unwrap_or("")
                        .trim();
                    let sub_parts: Vec<&str> = arg.split_whitespace().collect();
                    match sub_parts.first().copied() {
                        None | Some("list") => {
                            fs.open_resume_modal(build_resume_items(&session));
                        }
                        Some("new") => {
                            session.shared.write().sessions.create();
                            reset_session_conversation_state(&session);
                            fs.clear_chat();
                            fs.set_session_title("main");
                            fs.set_status("Started new chat");
                        }
                        Some("resume") | Some("load") => {
                            if let Some(id) = sub_parts.get(1) {
                                let loaded = session.shared.write().sessions.load(id).cloned();
                                if let Some(rec) = loaded {
                                    let title = rec.title.clone().unwrap_or_else(|| "Untitled chat".into());
                                    let msgs = rec.messages.clone();
                                    reset_session_conversation_state(&session);
                                    session.mutable.lock().history = msgs.clone();
                                    replay_history_to_fullscreen(&fs, Some(&title), &msgs);
                                    fs.set_status(format!("Resumed · {title}"));
                                } else {
                                    fs.add_chat(itsy::fullscreen::ChatRole::System, format!("Chat {id} not found."));
                                }
                            } else {
                                fs.open_resume_modal(build_resume_items(&session));
                            }
                        }
                        Some(id) => {
                            let loaded = session.shared.write().sessions.load(id).cloned();
                            if let Some(rec) = loaded {
                                let title = rec.title.clone().unwrap_or_else(|| "Untitled chat".into());
                                let msgs = rec.messages.clone();
                                reset_session_conversation_state(&session);
                                session.mutable.lock().history = msgs.clone();
                                replay_history_to_fullscreen(&fs, Some(&title), &msgs);
                                fs.set_status(format!("Resumed · {title}"));
                            } else {
                                fs.add_chat(itsy::fullscreen::ChatRole::System, format!("Chat {id} not found."));
                            }
                        }
                    }
                    continue;
                }
                if trimmed == "/record" || trimmed.starts_with("/record ") {
                    let arg = trimmed.strip_prefix("/record").unwrap_or("").trim();
                    let msg = handle_record_slash_command(arg, &session);
                    fs.add_chat(itsy::fullscreen::ChatRole::System, msg);
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("/update") {
                    fs.set_status("Checking GitHub releases…");
                    let fs_upd = fs.clone();
                    tokio::spawn(async move {
                        match itsy::updater::check_github_releases(env!("CARGO_PKG_VERSION")).await {
                            Ok(Some(info)) => {
                                fs_upd.set_status("");
                                fs_upd.set_available_update(Some(info));
                                fs_upd.open_update_modal();
                            }
                            Ok(None) => {
                                fs_upd.set_status("");
                                fs_upd.add_chat(
                                    itsy::fullscreen::ChatRole::System,
                                    format!(
                                        "itsy v{} is already up to date.",
                                        env!("CARGO_PKG_VERSION")
                                    ),
                                );
                            }
                            Err(e) => {
                                fs_upd.set_status("");
                                fs_upd.add_chat(
                                    itsy::fullscreen::ChatRole::System,
                                    format!("Update check failed: {e}"),
                                );
                            }
                        }
                    });
                    continue;
                }
                match run_slash_command(&payload, &session).await {
                    Ok(CommandResult::Quit) => {
                        fs.request_quit();
                        break;
                    }
                    Ok(CommandResult::Print(s)) => {
                        fs.add_chat(itsy::fullscreen::ChatRole::System, s);
                    }
                    Ok(CommandResult::Continue) => {}
                    Err(e) => {
                        fs.add_chat(itsy::fullscreen::ChatRole::System, format!("error: {e}"));
                    }
                }
            }
            UiEvent::Submit(payload) => {
                fs.set_busy(true);
                let quit_watch = async {
                    loop {
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        if fs.state.lock().quit {
                            break;
                        }
                    }
                };
                tokio::select! {
                    _ = handle_turn(&payload, &session) => {
                        persist_session_after_turn(&session, true);
                    }
                    _ = quit_watch => {
                        break;
                    }
                }
                fs.set_busy(false);
            }
        }
    }

    let relaunch_exe = fs.take_relaunch_exe();
    fs.request_quit();
    let _ = ui_handle.join();
    session.mutable.lock().fullscreen = None;
    Ok(relaunch_exe)
}

/// Apply `/config` edits to the live session, global [`itsy::settings`], and
/// fullscreen chrome, then persist ONLY the edited `/config` fields onto the
/// clean on-disk config at `config_path` so transient CLI flags and `--set`
/// overrides (including panel-visible ones like `--auto-approve`, `--model`,
/// `--set tools.web_browse=true`, or `--set model.api_key=...`) are never
/// leaked into `config.toml`.
fn apply_and_save_config(
    session: &AgentSession,
    fs: &itsy::fullscreen::Fullscreen,
    save: &itsy::fullscreen_widgets::config_panel::ConfigSave,
    config_path: &Path,
) {
    let updated_cfg = {
        let mut shared = session.shared.write();
        save.apply_to_live_config(&mut shared.config);
        shared.config.clone()
    };
    // Sync only `/config`-managed fields into global `itsy::settings` so
    // non-panel live overrides (such as `--set limits.request_timeout_ms=120000`,
    // `git.auto_commit`, `tools.bash_timeout`, etc.) remain untouched.
    itsy::settings::update(|s| {
        s.provider = updated_cfg.model.provider.clone();
        s.base_url = updated_cfg.model.base_url.clone();
        s.model_name = updated_cfg.model.name.clone();
        s.api_key = updated_cfg.model.api_key.clone();
        s.detected_window = updated_cfg.context.detected_window;
        s.auto_approve = updated_cfg.tui.auto_approve;
        s.thinking_budget = updated_cfg.features.thinking_budget;
        s.web_browse = updated_cfg.tools.web_browse;
        s.shell_persist = updated_cfg.tools.shell_persist;
        s.allow_outside_paths = updated_cfg.security.allow_outside_paths;
        s.check_updates = updated_cfg.updates.check;
    });
    let live_provider_label = itsy::providers_detect::resolve_provider_label(
        &updated_cfg.model.provider,
        &updated_cfg.model.base_url,
    );
    fs.set_provider(live_provider_label);
    fs.set_model(updated_cfg.model.name.clone());
    fs.set_context_window(updated_cfg.context.detected_window);
    fs.set_theme_name(&updated_cfg.tui.theme);
    // Persist to `config_path` from the persisted on-disk base (never
    // `session.shared.config`), overlaying only edited fields so transient
    // CLI flags and `--set` overrides stay session-only.
    let persist_res = itsy::config::load_persisted_config_state(config_path).and_then(
        |(mut persisted, existed)| {
            save.apply_to_persisted_config(&mut persisted, existed);
            let file = itsy::config::ConfigFile::from(&persisted);
            file.save_to_path(config_path)?;
            Ok(persisted)
        },
    );
    match persist_res {
        Err(e) => {
            fs.set_status(format!("Save failed: {e}"));
        }
        Ok(saved_cfg) => {
            let saved_provider = itsy::providers_detect::resolve_provider_label(
                &saved_cfg.model.provider,
                &saved_cfg.model.base_url,
            );
            let display_provider = if saved_provider.is_empty() {
                "custom"
            } else {
                saved_provider.as_str()
            };
            let display_model = if saved_cfg.model.name.is_empty() {
                "(no model)"
            } else {
                saved_cfg.model.name.as_str()
            };
            fs.set_status(format!(
                "Saved · {} · {} ({}k)",
                display_provider,
                display_model,
                saved_cfg.context.detected_window / 1024
            ));
        }
    }
}

/// Load [`Config`] + [`Flags`] and merge CLI `--set` overrides into [`Settings`],
/// reflecting every override back onto `config`. Does not exit or mutate global
/// settings so callers can inspect `settings.tui_classic` before first-run setup
/// and validate `config.model.name` after `--set` overrides are applied.
fn resolve_config_and_settings(
    cli: &Cli,
) -> std::result::Result<(Config, Flags, itsy::settings::Settings, bool), String> {
    let mut endpoint_override = cli.endpoint.clone();
    // Allow `--provider ollama|lmstudio|llamacpp|vllm|...` (or `--endpoint ollama`)
    // to resolve to the preset's default endpoint automatically.
    if let Some(ref ep) = endpoint_override {
        if let Some(preset) = itsy::providers_detect::preset_by_id(ep) {
            if !preset.default_url.is_empty() {
                endpoint_override = Some(if preset.id == "ollama" {
                    itsy::providers_detect::default_ollama_base_url()
                } else {
                    preset.default_url.to_string()
                });
            }
        }
    } else if let Some(ref prov) = cli.provider {
        if let Some(preset) = itsy::providers_detect::preset_by_id(prov) {
            if !preset.default_url.is_empty() {
                endpoint_override = Some(if preset.id == "ollama" {
                    itsy::providers_detect::default_ollama_base_url()
                } else {
                    preset.default_url.to_string()
                });
            }
        }
    }
    let flags = Flags {
        model: cli.model.clone(),
        provider: cli.provider.clone(),
        endpoint: endpoint_override.clone(),
        base_url: endpoint_override,
        classic: cli.classic,
        verbose: false,
    };
    let mut config = load_config(&flags);
    if let Some(ref e) = config.second_opinion.endpoint {
        config.second_opinion.endpoint = Some(itsy::config::normalize_base_url(e));
    }

    // Build merged Settings (config + CLI + `--set`) before checking model emptiness
    // so `itsy --set model=... -p ...` works cleanly even without a config file.
    let mut s = itsy::settings::from_full_config(&config);
    if cli.auto_approve {
        s.auto_approve = true;
    }
    let mut context_window_pinned = false;
    for entry in &cli.set_overrides {
        let Some((k, v)) = entry.split_once('=') else {
            return Err(format!("--set expects `key=value`, got `{entry}`"));
        };
        let key = k.trim();
        if matches!(key, "context.detected_window" | "detected_window") {
            context_window_pinned = true;
        }
        if let Err(e) = s.apply_set_override(key, v.trim()) {
            return Err(format!("--set {entry}: {e}"));
        }
    }
    // Reflect all `--set` and CLI overrides back onto `config`.
    s.apply_to_config(&mut config);
    Ok((config, flags, s, context_window_pinned))
}

// ── Main dispatcher ──────────────────────────────────────────────────────────

/// Redirect this process's stdout and stderr through a background thread
/// that prepends an ISO-8601 wall-clock timestamp to every line. The reader
/// thread holds the *original* stdout/stderr file descriptors and writes
/// `[YYYY-MM-DD HH:MM:SS.mmm] <line>` for each line read from the pipe.
///
/// All `println!` / `eprintln!` calls (and any C code that writes to fd 1/2)
/// automatically get timestamps from this point on. Multi-line strings get
/// one timestamp per line, which is exactly what you want when reading back
/// a bench log to figure out *when* the model started stalling.
///
/// Failures during setup degrade gracefully — we keep the original stdout
/// and warn to stderr rather than crashing the process.
#[cfg(unix)]
struct TimestampedStdioGuard {
    streams: Vec<(libc::c_int, libc::c_int, std::sync::mpsc::Receiver<()>)>,
}

#[cfg(unix)]
impl Drop for TimestampedStdioGuard {
    fn drop(&mut self) {
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        for (fd, saved_orig, done_rx) in self.streams.drain(..) {
            // SAFETY: `saved_orig` is an owned CLOEXEC duplicate of the original
            // stdio fd created in `install_timestamped_stdout`. Restoring it via
            // `dup2` closes the pipe write-end so the reader thread hits EOF.
            unsafe {
                libc::dup2(saved_orig, fd);
                libc::close(saved_orig);
            }
            let _ = done_rx.recv_timeout(Duration::from_millis(500));
        }
    }
}

#[cfg(not(unix))]
struct TimestampedStdioGuard;

#[cfg(not(unix))]
fn install_timestamped_stdout() -> TimestampedStdioGuard {
    TimestampedStdioGuard
}

#[cfg(unix)]
fn install_timestamped_stdout() -> TimestampedStdioGuard {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::io::FromRawFd;

    fn redirect(fd: libc::c_int, label: &str) -> Option<(libc::c_int, libc::c_int, libc::c_int)> {
        // Duplicate the original target fd with CLOEXEC so child processes
        // (including background servers spawned via bash) never inherit the
        // parent's stdout/stderr pipe and hang callers waiting for EOF.
        // SAFETY: `fd` is 1 or 2; F_DUPFD_CLOEXEC creates a new CLOEXEC fd.
        let original = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if original < 0 {
            eprintln!("[timestamp] dup({label}) failed: {}", std::io::Error::last_os_error());
            return None;
        }
        // Keep a second CLOEXEC duplicate so `TimestampedStdioGuard::drop` can
        // restore `fd` and close the pipe write-end to drain deterministically.
        // SAFETY: `original` is a valid open fd returned by `fcntl` above.
        let saved_orig = unsafe { libc::fcntl(original, libc::F_DUPFD_CLOEXEC, 3) };
        if saved_orig < 0 {
            eprintln!("[timestamp] dup2-save({label}) failed: {}", std::io::Error::last_os_error());
            // SAFETY: `original` is owned here and unused on error path.
            unsafe { libc::close(original) };
            return None;
        }
        // Create a pipe with CLOEXEC on both ends; dup2 below clears CLOEXEC
        // on the target fd (1/2) only, keeping read_fd and original closed on exec.
        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid 2-element buffer for `libc::pipe`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } < 0 {
            eprintln!("[timestamp] pipe failed: {}", std::io::Error::last_os_error());
            // SAFETY: both fds are owned here.
            unsafe {
                libc::close(original);
                libc::close(saved_orig);
            }
            return None;
        }
        let (read_fd, write_fd) = (fds[0], fds[1]);
        // SAFETY: `read_fd` and `write_fd` are valid pipe descriptors.
        unsafe {
            libc::fcntl(read_fd, libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(write_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        // SAFETY: redirect `fd` (1/2) to `write_fd`.
        if unsafe { libc::dup2(write_fd, fd) } < 0 {
            eprintln!("[timestamp] dup2 failed: {}", std::io::Error::last_os_error());
            // SAFETY: all fds are owned here on failure.
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
                libc::close(original);
                libc::close(saved_orig);
            }
            return None;
        }
        // SAFETY: `write_fd` has been duplicated onto `fd`; close extra copy.
        unsafe { libc::close(write_fd) };
        Some((read_fd, original, saved_orig))
    }

    fn spawn_reader(read_fd: libc::c_int, original_fd: libc::c_int) -> std::sync::mpsc::Receiver<()> {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            // SAFETY: `read_fd` and `original_fd` are uniquely owned CLOEXEC fds.
            let read_file = unsafe { std::fs::File::from_raw_fd(read_fd) };
            let mut writer = unsafe { std::fs::File::from_raw_fd(original_fd) };
            let mut reader = BufReader::new(read_file);
            let mut raw_line = Vec::new();
            loop {
                raw_line.clear();
                match reader.read_until(b'\n', &mut raw_line) {
                    Ok(0) => break,
                    Ok(_) => {
                        // User-facing terminal: raw bytes, no UTF-8 abort on binary output.
                        let _ = writer.write_all(&raw_line);
                        let _ = writer.flush();
                        // Session log on disk: timestamped via session_log::log.
                        let text = String::from_utf8_lossy(&raw_line);
                        itsy::session_log::log(text.trim_end_matches('\n'));
                    }
                    Err(_) => break,
                }
            }
            let _ = writer.flush();
            let _ = done_tx.send(());
        });
        done_rx
    }

    let mut streams = Vec::new();
    if let Some((rfd, ofd, saved)) = redirect(1, "stdout") {
        let rx = spawn_reader(rfd, ofd);
        streams.push((1, saved, rx));
    }
    if let Some((rfd, ofd, saved)) = redirect(2, "stderr") {
        let rx = spawn_reader(rfd, ofd);
        streams.push((2, saved, rx));
    }
    TimestampedStdioGuard { streams }
}

fn handle_record_slash_command(arg: &str, session: &AgentSession) -> String {
    let parts: Vec<&str> = arg.split_whitespace().collect();
    let sub = parts.first().copied().unwrap_or("");
    match sub {
        "" => {
            if itsy::recorder::is_recording() {
                stop_and_format_recording(None)
            } else {
                let cfg = session.shared.read().config.clone();
                let path = itsy::recorder::start(&cfg, None, None, true);
                format!(
                    "● Recording started -> {}\nReproduce the issue, then run `/record stop` (or `/record note <text>`).",
                    path.display()
                )
            }
        }
        "start" => {
            if itsy::recorder::is_recording() {
                let p = itsy::recorder::active_path()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                return format!("Already recording -> {p}");
            }
            let mut include_content = true;
            let mut note_parts = Vec::new();
            for tok in parts.iter().skip(1) {
                if *tok == "--no-content" {
                    include_content = false;
                } else {
                    note_parts.push(*tok);
                }
            }
            let note = if note_parts.is_empty() {
                None
            } else {
                Some(note_parts.join(" "))
            };
            let cfg = session.shared.read().config.clone();
            let path = itsy::recorder::start(&cfg, None, note, include_content);
            format!(
                "● Recording started -> {}\nReproduce the issue, then run `/record stop`.",
                path.display()
            )
        }
        "stop" => {
            let note = if parts.len() > 1 {
                Some(parts[1..].join(" "))
            } else {
                None
            };
            stop_and_format_recording(note)
        }
        "note" => {
            let text = parts.get(1..).map(|s| s.join(" ")).unwrap_or_default();
            if text.is_empty() {
                "Usage: /record note <description>".into()
            } else if itsy::recorder::add_note(&text) {
                format!("Added recording note: {text}")
            } else {
                "Not currently recording. Start one with `/record start`.".into()
            }
        }
        "status" => {
            if let Some(p) = itsy::recorder::active_path() {
                format!("● Recording active -> {}", p.display())
            } else {
                "No active recording. Run `/record` to start one.".into()
            }
        }
        "list" => {
            let files = itsy::recorder::list_saved_recordings();
            if files.is_empty() {
                format!(
                    "No saved recordings in {}.",
                    itsy::recorder::default_recordings_dir().display()
                )
            } else {
                let mut out = String::from("Saved session recordings:\n");
                for p in files.iter().take(10) {
                    out.push_str(&format!("  {}\n", p.display()));
                }
                out.push_str("Inspect with: itsy record inspect <file>");
                out
            }
        }
        _ => "Usage: /record [start [--no-content] [note] | stop [note] | note <text> | status | list]".into(),
    }
}

fn stop_and_format_recording(note: Option<String>) -> String {
    match itsy::recorder::stop(note) {
        Ok(Some(saved)) => format!(
            "Saved session recording ({} events, {:.1}s) -> {}\nInspect with: itsy record inspect {}",
            saved.event_count,
            saved.duration_ms as f64 / 1000.0,
            saved.path.display(),
            saved.path.display()
        ),
        Ok(None) => "No active recording.".into(),
        Err(e) => format!("Failed to save recording: {e}"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    load_dotenv();
    itsy::interrupt::install();

    // Handle `itsy record [list | inspect <file> | --output ... --note ... --no-content]`
    // cleanly without conflicting with positional prompt arguments.
    let mut pending_record: Option<PendingRecordStart> = None;
    let raw_args: Vec<String> = std::env::args().collect();
    let cli = if raw_args.get(1).map(|s| s.as_str()) == Some("record") {
        let mut rec_args = vec!["itsy record".to_string()];
        rec_args.extend(raw_args.iter().skip(2).cloned());
        let rec = RecordCli::parse_from(rec_args);
        match rec.cmd {
            Some(RecordSubCmd::List) => {
                let files = itsy::recorder::list_saved_recordings();
                if files.is_empty() {
                    println!(
                        "No saved recordings found in {}",
                        itsy::recorder::default_recordings_dir().display()
                    );
                } else {
                    for p in files {
                        println!("{}", p.display());
                    }
                }
                return Ok(());
            }
            Some(RecordSubCmd::Inspect { file }) => {
                let report = itsy::recorder::load_report(&file)?;
                print!("{}", itsy::recorder::format_report_summary(&report));
                return Ok(());
            }
            None => {
                pending_record = Some(PendingRecordStart {
                    output: rec.output,
                    note: rec.note,
                    include_content: !rec.no_content,
                });
                Cli::parse_from(["itsy"])
            }
        }
    } else {
        Cli::parse()
    };

    // Self-update short-circuits before config, session logs, or TUI boot.
    if cli.update {
        let current = env!("CARGO_PKG_VERSION");
        match itsy::updater::check_github_releases(current).await {
            Ok(Some(info)) => {
                println!(
                    "itsy v{} -> v{} available ({})",
                    info.current_version, info.latest_version, info.tag
                );
                for note in info.notes.iter().take(6) {
                    println!("  - {note}");
                }
                let exe = std::env::current_exe()?;
                let dest = itsy::updater::download_and_install_update(&info, &exe).await?;
                println!("Updated itsy to v{} at {}", info.latest_version, dest.display());
                return Ok(());
            }
            Ok(None) => {
                println!("itsy v{current} is already up to date.");
                return Ok(());
            }
            Err(e) => {
                eprintln!("Update check failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let has_positional_prompt = cli.positional.iter().any(|s| !s.trim().is_empty());
    // Non-interactive modes never run the wizard: `-p "..."`, positional
    // prompts, piped stdin, and `--mcp` all stay scriptable.
    let non_interactive = cli.prompt.is_some()
        || has_positional_prompt
        || cli.mcp
        || !std::io::IsTerminal::is_terminal(&std::io::stdin());

    // Load config + `--set` overrides BEFORE evaluating `wants_fullscreen` so
    // `[tui].classic = true` and `--set tui.classic=true` govern both classic
    // first-launch setup and `check_endpoint`.
    let (mut config, mut flags, mut merged_settings, mut context_window_pinned) =
        match resolve_config_and_settings(&cli) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("  ✗ {msg}");
                std::process::exit(1);
            }
        };

    let wants_fullscreen = !cli.classic
        && !merged_settings.tui_classic
        && !non_interactive
        && io::stdin().is_terminal()
        && io::stdout().is_terminal();

    let first_launch = itsy::init_wizard::is_first_launch();
    let needs_tui_setup = (cli.init || first_launch) && wants_fullscreen;

    // Classic text wizard is used when classic mode is requested (via `--classic`,
    // `[tui].classic = true`, or `--set tui.classic=true`). By default, first-launch
    // and `--init` open straight inside the fullscreen TUI Quick Setup popup.
    if (cli.init || first_launch) && !non_interactive && !wants_fullscreen {
        match itsy::init_wizard::run() {
            Ok(_) => {
                if cli.init {
                    return Ok(());
                }
                println!();
                match resolve_config_and_settings(&cli) {
                    Ok(v) => {
                        config = v.0;
                        flags = v.1;
                        merged_settings = v.2;
                        context_window_pinned = v.3;
                    }
                    Err(msg) => {
                        eprintln!("  ✗ {msg}");
                        std::process::exit(1);
                    }
                }
            }
            Err(e) => {
                eprintln!("  ✗ Setup failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if config.model.name.is_empty() && !wants_fullscreen {
        eprintln!("\n  ✗ No model configured.");
        eprintln!("  Edit {}", itsy::paths::config_file().display());
        eprintln!("  Run `itsy --init` to configure a provider and model.\n");
        std::process::exit(1);
    }

    itsy::settings::init(merged_settings);

    // Open the session log AFTER settings are loaded so `[traces].disable = true`
    // and `--set traces.disable=true` suppress log file creation cleanly.
    itsy::session_log::init();
    itsy::interrupt::install_sigtstp_debug();

    // Mirror stdout/stderr lines into the timestamped session log in
    // non-interactive modes (bench, scripts, piped runs) when tracing is
    // enabled. Installed AFTER `resolve_config_and_settings` so fatal
    // CLI/config errors write directly to stderr before `exit(1)`, and held
    // in an RAII guard so every line is deterministically flushed before exit.
    let _stdio_guard = if non_interactive && !cli.mcp && !itsy::settings::get().traces_disable {
        Some(install_timestamped_stdout())
    } else {
        None
    };

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    // MCP server mode short-circuits before endpoint stdout banners, McpBridge
    // spawning, or eager session file creation so stdout stays clean JSON-RPC 2.0
    // and recursive `itsy --mcp` fork-bombs are prevented (upstream #82).
    if cli.mcp {
        itsy::tools_impl::mcp_client::set_mcp_server_mode(true);
        let mcp_bridge = Arc::new(McpBridge::new());
        let session = Arc::new(build_session(config, flags, cwd, mcp_bridge, false));
        return run_mcp(session).await;
    }

    // In fullscreen mode, avoid printing raw stdout connection banners before
    // entering the alternate screen (and skip probing unconfigured endpoints on
    // first launch / `--init`, since the in-TUI Quick Setup popup runs live
    // local-server auto-detection immediately).
    let pinned_window = config.context.detected_window;
    if !wants_fullscreen {
        let _reachable = check_endpoint(&mut config).await;
    }
    if context_window_pinned {
        config.context.detected_window = pinned_window;
    }

    // Auto-detect active runtime context window from the server unless
    // explicitly pinned via `--set detected_window=...` or opening first-run setup.
    // In fullscreen mode, apply the synchronous Ollama default immediately and
    // run the HTTP probe in the background so slow/offline servers never stall
    // initial TUI rendering.
    let should_probe_ctx = !context_window_pinned && !needs_tui_setup;
    if should_probe_ctx {
        if wants_fullscreen {
            if (itsy::providers_detect::is_ollama_url(&config.model.base_url)
                || config.model.provider.eq_ignore_ascii_case("ollama"))
                && config.context.detected_window == 128_000
            {
                config.context.detected_window = 32_768;
            }
        } else if let Some(n_ctx) = probe_context_window(&config).await {
            config.context.detected_window = n_ctx;
        } else if (itsy::providers_detect::is_ollama_url(&config.model.base_url)
            || config.model.provider.eq_ignore_ascii_case("ollama"))
            && config.context.detected_window == 128_000
        {
            config.context.detected_window = 32_768;
        }
    }
    // Keep global settings in sync with the probed context window and provider.
    itsy::settings::update(|s| {
        s.detected_window = config.context.detected_window;
        s.provider = config.model.provider.clone();
    });

    // Native code graph indexes regardless of whether the npm MCP bridge is
    // installed. The MCP bridge is attempted as a bonus; its failure is
    // expected and not treated as an error.
    // In fullscreen mode, run MCP + code-graph startup in the background so
    // the TUI opens immediately even in large workspaces.
    let mcp_bridge = Arc::new(McpBridge::new());
    let graph_ok = if wants_fullscreen {
        let bridge_bg = mcp_bridge.clone();
        tokio::spawn(async move {
            let _ = bridge_bg.start().await;
            let _ = bridge_bg.init_code_graph(env!("CARGO_PKG_VERSION")).await;
        });
        false
    } else {
        let _ = mcp_bridge.start().await;
        let ok = mcp_bridge.init_code_graph(env!("CARGO_PKG_VERSION")).await;
        if itsy::interrupt::pending() > 0 {
            mcp_bridge.kill();
            std::process::exit(130);
        }
        ok
    };

    let use_fullscreen = !cli.classic
        && !itsy::settings::get().tui_classic
        && !non_interactive
        && io::stdin().is_terminal()
        && io::stdout().is_terminal();

    // Welcome banner reflects the actual state of the native code graph.
    // Skipped when launching fullscreen TUI (which renders its own welcome screen).
    if !use_fullscreen {
        println!("{}", tui::render_welcome(graph_ok));
    }

    let session = Arc::new(build_session(config, flags, cwd, mcp_bridge.clone(), !cli.resume));

    if let Some(rec) = pending_record.take() {
        let cfg = session.shared.read().config.clone();
        let _ = itsy::recorder::start(&cfg, rec.output, rec.note, rec.include_content);
    }

    if cli.resume {
        let resumed = session.shared.write().sessions.resume().cloned();
        if let Some(record) = resumed {
            session.mutable.lock().history.extend(record.messages.iter().cloned());
        } else {
            session.shared.write().sessions.create();
        }
    }

    // Non-interactive: single prompt (or piped stdin) + exit.
    let positional = cli.positional.join(" ");
    let positional = if positional.trim().is_empty() { None } else { Some(positional) };
    let prompt = cli.prompt.or(positional);
    if non_interactive {
        let ok = run_non_interactive(&session, prompt).await;
        itsy::interrupt::trigger();
        mcp_bridge.kill();
        drop(_stdio_guard);
        if !ok {
            std::process::exit(1);
        }
        return Ok(());
    }

    let open_setup = needs_tui_setup || session.shared.read().config.model.name.is_empty();
    let mut relaunch_exe: Option<PathBuf> = None;
    let res = if use_fullscreen {
        match run_fullscreen_repl(session.clone(), open_setup, should_probe_ctx).await {
            Ok(relaunch) => {
                relaunch_exe = relaunch;
                Ok(())
            }
            Err(e) => Err(e),
        }
    } else {
        run_repl(&session).await
    };
    // Signal any background `spawn_blocking` tasks (such as startup code-graph
    // indexing) to exit cleanly so Tokio runtime teardown is immediate.
    itsy::interrupt::trigger();
    mcp_bridge.kill();

    // If a session recording was active (from `itsy record` or `/record`),
    // flush and save it cleanly on exit so nothing is lost.
    if itsy::recorder::is_recording() {
        if let Ok(Some(saved)) = itsy::recorder::stop(None) {
            println!(
                "Saved session recording ({} events, {:.1}s) -> {}",
                saved.event_count,
                saved.duration_ms as f64 / 1000.0,
                saved.path.display()
            );
            println!(
                "Review summary with: itsy record inspect {}",
                saved.path.display()
            );
        }
    }

    if let Some(new_bin) = relaunch_exe {
        let has_history = !session.mutable.lock().history.is_empty();
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            let mut args: Vec<String> = std::env::args().skip(1).collect();
            if has_history && !args.iter().any(|a| a == "--resume") {
                args.push("--resume".into());
            }
            let err = std::process::Command::new(&new_bin).args(&args).exec();
            eprintln!("  ✗ Updated binary installed at {}, failed to relaunch: {err}", new_bin.display());
        }
        #[cfg(not(unix))]
        {
            let _ = has_history;
            println!("  ✓ Updated binary installed at {}. Please restart itsy.", new_bin.display());
        }
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_local_llm_endpoint_distinguishes_local_and_cloud_urls() {
        assert!(is_local_llm_endpoint("http://localhost:11434/v1"));
        assert!(is_local_llm_endpoint("http://127.0.0.1:8080/v1"));
        assert!(is_local_llm_endpoint("http://[::1]:11434/v1"));
        assert!(is_local_llm_endpoint("http://host.containers.internal:34567/v1"));
        assert!(!is_local_llm_endpoint("https://api.openai.com/v1"));
        assert!(!is_local_llm_endpoint("https://openrouter.ai/api/v1"));
    }

    #[test]
    fn parse_shell_exit_code_handles_bash_and_run_formats() {
        assert_eq!(parse_shell_exit_code("Exit code 1"), Some(1));
        assert_eq!(parse_shell_exit_code("Exit 1"), Some(1));
        assert_eq!(parse_shell_exit_code("Exit code 127"), Some(127));
        assert_eq!(parse_shell_exit_code("Exit 2"), Some(2));
        assert_eq!(parse_shell_exit_code("Timed out (killed after 30s)"), None);

        assert!(is_informational_shell_exit_one("bash", "Exit code 1"));
        assert!(is_informational_shell_exit_one("run", "Exit 1"));
        assert!(!is_informational_shell_exit_one("bash", "Exit code 2"));
        assert!(!is_informational_shell_exit_one("patch", "Exit code 1"));
    }

    struct ScopedItsyHome {
        prev_home: Option<std::ffi::OsString>,
        dir: tempfile::TempDir,
        // Dropped last so the lock outlives both `ITSY_HOME` restoration and tempdir cleanup.
        _env_guard: std::sync::MutexGuard<'static, ()>,
    }

    impl ScopedItsyHome {
        fn new() -> Self {
            let env_guard = itsy::paths::env_lock();
            let dir = tempfile::tempdir().unwrap();
            let prev_home = std::env::var_os("ITSY_HOME");
            // SAFETY: serialized across tests via `itsy::paths::env_lock()`.
            unsafe {
                std::env::set_var("ITSY_HOME", dir.path());
            }
            Self {
                prev_home,
                dir,
                _env_guard: env_guard,
            }
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }
    }

    impl Drop for ScopedItsyHome {
        fn drop(&mut self) {
            // SAFETY: `_env_guard` is still held until after `Drop::drop` returns.
            unsafe {
                match &self.prev_home {
                    Some(v) => std::env::set_var("ITSY_HOME", v),
                    None => std::env::remove_var("ITSY_HOME"),
                }
            }
        }
    }

    struct ScopedSettingsRestore {
        prev: itsy::settings::Settings,
    }

    impl ScopedSettingsRestore {
        fn capture() -> Self {
            Self {
                prev: itsy::settings::snapshot(),
            }
        }
    }

    impl Drop for ScopedSettingsRestore {
        fn drop(&mut self) {
            itsy::settings::init(self.prev.clone());
        }
    }

    #[test]
    fn resolve_config_and_settings_applies_all_set_overrides_including_model() {
        let _home = ScopedItsyHome::new();

        let cli = Cli::parse_from([
            "itsy",
            "--set",
            "model=from-set-model",
            "--set",
            "git.auto_commit=true",
            "--set",
            "features.validate_edits=true",
            "--set",
            "tui.classic=true",
            "--set",
            "traces.disable=true",
            "--set",
            "tools.bash_timeout=42",
        ]);
        let (cfg, _flags, settings, pinned) = resolve_config_and_settings(&cli).unwrap();
        assert!(!pinned);
        assert_eq!(cfg.model.name, "from-set-model");
        assert!(cfg.git.auto_commit);
        assert!(cfg.features.validate_edits);
        assert!(cfg.tui.classic);
        assert!(cfg.traces.disable);
        assert_eq!(cfg.tools.bash_timeout, 42);
        assert!(settings.tui_classic);
        assert!(settings.traces_disable);
    }

    #[test]
    fn save_config_does_not_persist_transient_set_overrides_and_sets_provider_label() {
        use itsy::fullscreen_widgets::config_panel::{ConfigField, ConfigSave, ConfigValues};

        let home = ScopedItsyHome::new();
        let _settings_restore = ScopedSettingsRestore::capture();
        let config_path = home.path().join("config.toml");

        std::fs::write(
            &config_path,
            r#"
version = "2"

[model]
provider = ""
name = "persisted-model"
baseUrl = "http://localhost:11434/v1"
timeout = 450

[context]
detected_window = 32768

[tools]
bash_timeout = 60
shell_contain = true
web_browse = false

[git]
auto_commit = false

[features]
validate_edits = false
thinking_budget = 0

[tui]
theme = "adaptive"
auto_approve = false
classic = false

[traces]
disable = false

[second_opinion]
model = "judge-model"
endpoint = "http://localhost:8080/v1"
"#,
        )
        .unwrap();

        // Launch with BOTH non-panel AND panel-visible transient CLI / `--set` overrides,
        // plus `--set limits.request_timeout_ms=120000` (which must not be clobbered by
        // `model.timeout = 450` when `/config` saves).
        let cli = Cli::parse_from([
            "itsy",
            "--auto-approve",
            "--model",
            "transient-cli-model",
            "--set",
            "git.auto_commit=true",
            "--set",
            "tools.bash_timeout=15",
            "--set",
            "tools.web_browse=true",
            "--set",
            "features.validate_edits=true",
            "--set",
            "features.thinking_budget=4096",
            "--set",
            "model.api_key=sk-ephemeral-secret",
            "--set",
            "limits.request_timeout_ms=120000",
            "--set",
            "traces.disable=true",
            "--set",
            "tui.classic=true",
        ]);
        let (cfg, flags, merged_settings, _) = resolve_config_and_settings(&cli).unwrap();
        itsy::settings::init(merged_settings);

        let cwd = tempfile::tempdir().unwrap();
        let session = build_session(
            cfg,
            flags,
            cwd.path().to_path_buf(),
            Arc::new(McpBridge::new()),
            false,
        );
        let fs = itsy::fullscreen::Fullscreen::with_theme_name("adaptive");

        // User opens `/config` and edits ONLY Theme (untouched CLI/set overrides must not persist).
        let mut vals = ConfigValues::from_config(&session.shared.read().config);
        vals.theme = "tokyo-night".into();
        let save = ConfigSave {
            values: vals,
            edited_fields: vec![ConfigField::Theme],
            first_run: false,
        };

        apply_and_save_config(&session, &fs, &save, &config_path);

        // 1. On-disk `config.toml` has ONLY the Theme edit + preserved disk values (plus canonical
        //    provider resolved from URL), and ZERO transient CLI/`--set` overrides (including
        //    panel-visible ones like auto_approve, web_browse, api_key, model, thinking_budget).
        let on_disk = itsy::config::load_persisted_config(&config_path).unwrap();
        assert_eq!(on_disk.model.provider, "ollama");
        assert_eq!(on_disk.model.name, "persisted-model", "transient --model must not persist");
        assert_eq!(on_disk.model.api_key, None, "transient --set model.api_key must not leak to disk");
        assert_eq!(on_disk.model.timeout, 450);
        assert_eq!(on_disk.context.detected_window, 32_768);
        assert_eq!(on_disk.tui.theme, "tokyo-night");
        assert!(!on_disk.tui.auto_approve, "transient --auto-approve must not persist");
        assert!(!on_disk.git.auto_commit, "transient --set git.auto_commit must not persist");
        assert_eq!(on_disk.tools.bash_timeout, 60, "transient --set tools.bash_timeout must not persist");
        assert!(!on_disk.tools.web_browse, "transient --set tools.web_browse must not persist");
        assert!(on_disk.tools.shell_contain, "existing disk setting must be preserved");
        assert!(!on_disk.features.validate_edits, "transient --set validate_edits must not persist");
        assert_eq!(on_disk.features.thinking_budget, 0, "transient --set thinking_budget must not persist");
        assert!(!on_disk.traces.disable, "transient --set traces.disable must not persist");
        assert!(!on_disk.tui.classic, "transient --set tui.classic must not persist");
        assert_eq!(on_disk.second_opinion.model.as_deref(), Some("judge-model"));

        // 2. Live session + global settings keep ALL active overrides including `request_timeout_ms`.
        let live_cfg = session.shared.read().config.clone();
        assert_eq!(live_cfg.model.provider, "ollama");
        assert_eq!(live_cfg.model.name, "transient-cli-model");
        assert_eq!(live_cfg.model.api_key.as_deref(), Some("sk-ephemeral-secret"));
        assert_eq!(live_cfg.tui.theme, "tokyo-night");
        assert!(live_cfg.tui.auto_approve);
        assert!(live_cfg.tools.web_browse);
        assert_eq!(live_cfg.features.thinking_budget, 4096);
        assert!(live_cfg.git.auto_commit);
        assert_eq!(live_cfg.tools.bash_timeout, 15);
        assert!(live_cfg.features.validate_edits);
        assert!(live_cfg.traces.disable);
        let s = itsy::settings::snapshot();
        assert_eq!(s.provider, "ollama");
        assert_eq!(s.model_name, "transient-cli-model");
        assert_eq!(s.api_key.as_deref(), Some("sk-ephemeral-secret"));
        assert!(s.auto_approve);
        assert!(s.web_browse);
        assert_eq!(s.thinking_budget, 4096);
        assert_eq!(
            s.request_timeout_ms, 120_000,
            "explicit --set limits.request_timeout_ms=120000 must not be clobbered by model.timeout"
        );
        assert!(s.auto_commit);
        assert_eq!(s.bash_timeout, 15);
        assert!(s.validate_edits);
        assert!(s.traces_disable);

        // 3. Fullscreen provider chrome uses resolved display label matching startup.
        let st = fs.state.lock();
        assert_eq!(st.provider, "ollama");
        assert_eq!(st.model, "transient-cli-model");
        assert_eq!(st.context_window, 32_768);
        assert_eq!(st.status, "Saved · ollama · persisted-model (32k)");
    }

    #[test]
    fn save_config_creates_new_file_without_transient_overrides_and_normalizes_provider() {
        use itsy::fullscreen_widgets::config_panel::{ConfigField, ConfigSave, ConfigValues};

        let home = ScopedItsyHome::new();
        let _settings_restore = ScopedSettingsRestore::capture();
        let config_path = home.path().join("config.toml");
        assert!(!config_path.exists());

        let cli = Cli::parse_from([
            "itsy",
            "--auto-approve",
            "--set",
            "git.auto_commit=true",
            "--set",
            "tools.bash_timeout=11",
            "--set",
            "tools.web_browse=true",
        ]);
        let (cfg, flags, merged_settings, _) = resolve_config_and_settings(&cli).unwrap();
        itsy::settings::init(merged_settings);

        let cwd = tempfile::tempdir().unwrap();
        let session = build_session(
            cfg,
            flags,
            cwd.path().to_path_buf(),
            Arc::new(McpBridge::new()),
            false,
        );
        let fs = itsy::fullscreen::Fullscreen::with_theme_name("adaptive");

        let mut vals = ConfigValues::from_config(&session.shared.read().config);
        vals.provider = "OLLAMA".into();
        vals.base_url = "http://localhost:11434/v1".into();
        vals.model = "qwen3:8b".into();
        vals.context_window = 32_768;
        let save = ConfigSave {
            values: vals,
            edited_fields: vec![
                ConfigField::ProviderPreset,
                ConfigField::EndpointUrl,
                ConfigField::Model,
                ConfigField::ContextWindow,
            ],
            first_run: true,
        };

        apply_and_save_config(&session, &fs, &save, &config_path);

        assert!(config_path.exists());
        let on_disk = itsy::config::load_persisted_config(&config_path).unwrap();
        assert_eq!(on_disk.model.provider, "ollama");
        assert_eq!(on_disk.model.name, "qwen3:8b");
        assert_eq!(on_disk.context.detected_window, 32_768);
        assert!(!on_disk.git.auto_commit);
        assert_eq!(on_disk.tools.bash_timeout, 30);
        assert!(!on_disk.tui.auto_approve, "untouched --auto-approve must not persist on first-run setup");
        assert!(!on_disk.tools.web_browse, "untouched --set tools.web_browse must not persist on first-run setup");

        let st = fs.state.lock();
        assert_eq!(st.provider, "ollama");
        assert_eq!(st.status, "Saved · ollama · qwen3:8b (32k)");
    }

    #[test]
    fn save_config_uses_custom_fallback_label_in_status_when_provider_is_blank() {
        use itsy::fullscreen_widgets::config_panel::{ConfigField, ConfigSave, ConfigValues};

        let home = ScopedItsyHome::new();
        let _settings_restore = ScopedSettingsRestore::capture();
        let config_path = home.path().join("config.toml");

        let cli = Cli::parse_from(["itsy"]);
        let (cfg, flags, merged_settings, _) = resolve_config_and_settings(&cli).unwrap();
        itsy::settings::init(merged_settings);

        let cwd = tempfile::tempdir().unwrap();
        let session = build_session(
            cfg,
            flags,
            cwd.path().to_path_buf(),
            Arc::new(McpBridge::new()),
            false,
        );
        let fs = itsy::fullscreen::Fullscreen::with_theme_name("adaptive");

        let mut vals = ConfigValues::from_config(&session.shared.read().config);
        vals.provider = "   ".into();
        vals.base_url = "https://my-private-gateway.internal/v1".into();
        vals.model = "my-model".into();
        vals.context_window = 32_768;
        let save = ConfigSave {
            values: vals,
            edited_fields: vec![
                ConfigField::EndpointUrl,
                ConfigField::Model,
                ConfigField::ContextWindow,
            ],
            first_run: true,
        };

        apply_and_save_config(&session, &fs, &save, &config_path);
        assert_eq!(fs.state.lock().status, "Saved · custom · my-model (32k)");
    }

    #[test]
    fn save_config_reports_error_on_corrupt_disk_config_without_clobbering() {
        use itsy::fullscreen_widgets::config_panel::{ConfigSave, ConfigValues};

        let home = ScopedItsyHome::new();
        let _settings_restore = ScopedSettingsRestore::capture();
        let config_path = home.path().join("config.toml");
        let corrupt = "[[[broken toml";
        std::fs::write(&config_path, corrupt).unwrap();

        let cli = Cli::parse_from(["itsy"]);
        let (cfg, flags, merged_settings, _) = resolve_config_and_settings(&cli).unwrap();
        itsy::settings::init(merged_settings);

        let cwd = tempfile::tempdir().unwrap();
        let session = build_session(
            cfg,
            flags,
            cwd.path().to_path_buf(),
            Arc::new(McpBridge::new()),
            false,
        );
        let fs = itsy::fullscreen::Fullscreen::with_theme_name("adaptive");
        let vals = ConfigValues::from_config(&session.shared.read().config);
        let save = ConfigSave::all(vals);

        apply_and_save_config(&session, &fs, &save, &config_path);

        assert!(
            fs.state.lock().status.starts_with("Save failed:"),
            "unexpected status: {}",
            fs.state.lock().status
        );
        assert_eq!(std::fs::read_to_string(&config_path).unwrap(), corrupt);
    }

    #[test]
    fn pop_empty_retry_pair_only_removes_transient_empty_retry_messages() {
        let mut hist = vec![
            json!({"role": "user", "content": "fix bug"}),
            json!({"role": "assistant", "content": ""}),
            json!({"role": "user", "content": format!("{EMPTY_RETRY_MARKER} retry")}),
        ];
        assert!(pop_empty_retry_pair(&mut hist));
        assert_eq!(hist.len(), 1);
        assert_eq!(hist[0]["content"], "fix bug");

        // Must never pop real conversation turns if the marker does not match.
        let mut real_hist = vec![
            json!({"role": "user", "content": "hello"}),
            json!({"role": "assistant", "content": "hi"}),
            json!({"role": "user", "content": "next question"}),
        ];
        assert!(!pop_empty_retry_pair(&mut real_hist));
        assert_eq!(real_hist.len(), 3);
    }

    #[test]
    fn expected_signal_test_exit_distinguishes_signal_tests_from_hard_errors() {
        assert!(is_expected_signal_test_exit("python3 -c 'raise KeyboardInterrupt'", "Exit code 130"));
        assert!(is_expected_signal_test_exit("kill -TERM $PID", "Exit code 143"));
        assert!(!is_expected_signal_test_exit("pytest -q", "Exit code 130"));
        assert!(!is_expected_signal_test_exit("python3 -c 'raise KeyboardInterrupt'", "Exit code 127"));
    }
}
