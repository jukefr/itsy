//! Entry point for the `itsy` binary.
//!
//! Runs the coding agent loop (clarifier, two-stage tool routing, verification
//! governor, decompose strategies, dedup, token monitoring, trace recording)
//! in fullscreen TUI, classic REPL, non-interactive, eval, or MCP server mode.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader as TokioBufReader};

use itsy::runtime::agent_loop::{AgentSession, AgentSessionReadOnly, AgentSessionShared, AgentSessionMutable, GuardAction};
use itsy::commands::{handle_command, CommandCtx, CommandResult};
use itsy::config::{check_endpoint, load_config, load_dotenv, Config, Flags};
use itsy::eval_runner::{format_results, known_suite, EvalRunner};
use itsy::executor::{execute_tool, ExecCtx};
use itsy::governor::{
    classify_task, pick_decompose_strategy, ToolScorer, VerificationHistory,
    HardFailAction,
};
use itsy::governor::early_stop::EarlyStopDetector;
use itsy::mcp_bridge::McpBridge;
use itsy::memory::MemoryStore;
use itsy::model_client::{
    build_system_prompt, chat_completion, run_validation, stream_final_response,
    ChatContext,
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
    about = "Rust terminal coding agent with a fullscreen TUI for local LLMs"
)]
struct Cli {
    /// Model name
    #[arg(long)]
    model: Option<String>,
    /// Provider (openai-compatible by default)
    #[arg(long)]
    provider: Option<String>,
    /// Endpoint base URL (or preset: ollama, lmstudio, llamacpp, vllm, openrouter, openai, anthropic, deepseek)
    #[arg(long)]
    endpoint: Option<String>,
    /// Override detected context window in tokens (e.g. 32768 for Ollama 32k)
    #[arg(long, value_name = "TOKENS")]
    context_window: Option<u32>,
    /// Single prompt for non-interactive mode
    #[arg(short = 'p', long)]
    prompt: Option<String>,
    /// Use the classic line-based TUI
    #[arg(long)]
    classic: bool,
    /// Verbose tool output
    #[arg(short = 'v', long)]
    verbose: bool,
    /// Print system prompt and exit
    #[arg(long)]
    print_system_prompt: bool,
    /// Run interactive setup wizard
    #[arg(long)]
    init: bool,
    /// Check GitHub Releases for a newer version of itsy and exit
    #[arg(long)]
    check_update: bool,
    /// Download and install the latest release of itsy and exit
    #[arg(long)]
    update: bool,
    /// Run an eval suite (classify_accuracy, tool_selection, response_quality)
    #[arg(long, value_name = "SUITE")]
    eval: Option<String>,
    /// Start in MCP server mode (JSON-RPC over stdio)
    #[arg(long)]
    mcp: bool,
    /// Treat as non-interactive: read prompt from stdin if not given via -p
    #[arg(long = "non-interactive", short = 'n')]
    non_interactive: bool,
    /// Resume the most recent session, if any
    #[arg(long)]
    resume: bool,

    // ── runtime knobs (override the persisted config) ────────────────
    /// Auto-approve every tool call (skip the y/n prompt).
    #[arg(long)]
    auto_approve: bool,
    /// Hard cap on tool calls in a single turn. Default 250.
    #[arg(long, value_name = "N")]
    max_tool_calls_per_turn: Option<u32>,
    /// Max output tokens passed to the chat-completion request.
    /// 0 = auto (thinking_budget + 4k). Default 0.
    #[arg(long, value_name = "N")]
    max_output_tokens: Option<u32>,
    /// Reasoning-token budget per turn. 0 = per-task heuristic.
    #[arg(long, value_name = "N")]
    thinking_budget: Option<u32>,
    /// Per-request chat-completion timeout in ms. Default 120000.
    #[arg(long, value_name = "MS")]
    request_timeout_ms: Option<u64>,
    /// Bash command timeout in seconds. Default 30.
    #[arg(long, value_name = "SECS")]
    bash_timeout: Option<u32>,
    /// Tool routing mode (direct, two_stage, auto). Default direct.
    #[arg(long, value_name = "MODE")]
    tool_routing: Option<String>,
    /// Allow read/write tools to touch absolute paths outside the
    /// project root. Sensitive paths are still blocked.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    allow_outside_paths: Option<bool>,
    /// Enable web_search / web_fetch tools.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    web_browse: Option<bool>,
    /// Use a persistent shell so `cd` etc. stick across calls.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    shell_persist: Option<bool>,
    /// Pick a built-in model profile by name.
    #[arg(long, value_name = "NAME")]
    profile: Option<String>,
    /// Override an arbitrary setting in `key=value` form. Repeatable.
    /// Keys are dotted paths into the [`crate::settings`] struct
    /// (e.g. `--set dedup.enabled=false`, `--set features.reviewer=true`).
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set_overrides: Vec<String>,

    /// Model name for second-opinion calls (evaluator, future analysis). Defaults to main model.
    #[arg(long, value_name = "MODEL")]
    second_opinion_model: Option<String>,
    /// Endpoint URL for second-opinion calls. Defaults to main endpoint.
    #[arg(long, value_name = "URL")]
    second_opinion_endpoint: Option<String>,

    /// Positional prompt (anything not consumed by --prompt/-p)
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    positional: Vec<String>,
}

// ── Agent session: shared per-process state ──────────────────────────────────

// ── Helpers: estimation & history compaction ─────────────────────────────────

/// Emit an informational line: routes cleanly into the fullscreen TUI chat
/// log when active (stripping raw ANSI escape codes so the alternate screen is
/// never corrupted), or prints to stdout in classic / non-interactive mode.
fn emit_line(session: &AgentSession, msg: &str) {
    let fs = session.mutable.lock().fullscreen.clone();
    if let Some(fs) = fs {
        let clean = itsy::security::strip_ansi(msg);
        let trimmed = clean.trim();
        if !trimmed.is_empty() {
            fs.add_chat(itsy::fullscreen::ChatRole::System, trimmed.to_string());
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

/// Execute one user turn: build prompt, loop chatCompletion + tool calls,
/// run guards / validation / contract hooks, and surface output to stdout or TUI.
async fn handle_turn(prompt_in: &str, session: &AgentSession) {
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
            if let Some(data) = response {
                record_usage(&data, session, false);
                if let Some(msg) = data.pointer("/choices/0/message") {
                    if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                        session.mutable.lock().history
                            .push(json!({"role": "assistant", "content": content}));
                        let fs_handle = session.mutable.lock().fullscreen.clone();
                        if let Some(fs) = fs_handle {
                            fs.add_chat(itsy::fullscreen::ChatRole::Assistant, content.to_string());
                        } else {
                            println!("{}", tui::render_markdown(content));
                        }
                    }
                }
            }
            // Wait for the user to clarify on the next REPL iteration.
            return;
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
        if let Some(ctx) = get_git_diff_context(&session.ro.cwd) {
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
    let stage2_category: Option<String> = if route.category == "respond" {
        Some("respond".into())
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
        let compacted_len = {
            let mut locked = session.mutable.lock();
            if itsy::session::compaction::maybe_compact(&mut locked.history) {
                Some(locked.history.len() as u32)
            } else {
                None
            }
        };
        if let Some(n) = compacted_len {
            emit_line(session, &tui::compacted(n));
        }
    }

    let mut state = itsy::runtime::agent_loop::TurnState::new(
        user_msg.clone(), task_type, stage2_category, max_tool_calls_per_turn(),
    );
    const MAX_CONSECUTIVE_BLOCKS: u32 = 2;
    // Stuck-detector retry budget: first stuck → inject recovery directive
    // and continue; second stuck → break out for real.
    let mut stuck_recoveries_used: u32 = 0;
    const MAX_STUCK_RECOVERIES: u32 = 1;

    // Reset any pending Ctrl+C presses from earlier turns; the user starts
    // each turn with a clean slate.
    itsy::interrupt::reset();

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

        // Mid-turn eviction every 3 tool calls.
        if state.tool_calls_this_turn > 0 && state.tool_calls_this_turn % 3 == 0 {
            let mut locked = session.mutable.lock();
            let evicted = itsy::session::compaction::mid_turn_evict(&mut locked.history);
            if evicted > 0 {
                session.shared.write().token_monitor.record_eviction();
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

        // KV-cache split (upstream 0becea2): keep `system_prompt` invariant
        // across turns and attach query-dependent memory/skills/knowledge to
        // the outgoing user message without mutating stored history.
        let split_prompt = {
            let shared = session.shared.read();
            let mem = shared.memory.lock();
            itsy::model::prompts::build_split_system_prompt(
                &cfg, task_type, &hist,
                &mem, &shared.skills, &shared.plugins, &session.ro.cwd,
            )
        };
        let req_hist = itsy::model::prompts::apply_dynamic_context(
            &hist,
            &split_prompt.dynamic_context,
        );
        let chat_ctx = ChatContext {
            model_name: &cfg.model.name,
            base_url: &cfg.model.base_url,
            api_key: cfg.model.api_key.clone(),
            timeout: Duration::from_millis(itsy::settings::get().request_timeout_ms),
            temp_adapt: cfg.features.temp_adapt,
            conversation: &req_hist,
            tools,
            current_task_type: Some(task_type),
            system_prompt: split_prompt.system,
            force_disable_thinking: state.force_disable_thinking,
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

        // Stuck-repetition recovery. First strike: inject a strong
        // directive, disable thinking, clear the repeat window, continue
        // — this gives the model one chance to escape the loop with
        // pressure applied. Second strike: end the turn.
        //
        // Hard-stop alone was wrong because it threw away in-progress
        // work when the model was just slow to act. The forced-recovery
        // path preserves that work while still bounding wallclock.
        if state.note_response_and_check_stuck(response_content, &tool_calls) {
            if stuck_recoveries_used < MAX_STUCK_RECOVERIES {
                stuck_recoveries_used += 1;
                emit_line(
                    session,
                    &format!("\n  \x1b[33m⚠ stuck — same response 3× in a row, injecting recovery directive ({stuck_recoveries_used}/{MAX_STUCK_RECOVERIES})\x1b[0m"),
                );
                session.mutable.lock().history.push(json!({
                    "role": "user",
                    "content":
                        "[SYSTEM] You are repeating the same analysis. Re-reading the same \
                         files will not produce new information. Make ONE small, concrete \
                         change based on what you have already observed, then run a \
                         verification command and look at the result before deciding the \
                         next step. Do not broaden scope or make speculative edits across \
                         multiple locations.",
                }));
                state.force_disable_thinking = true;
                state.recent_response_sigs.clear();
                continue;
            }
            emit_line(
                session,
                "\n  \x1b[31m⚠ stuck — same response 3× in a row after recovery, ending turn\x1b[0m",
            );
            break;
        }

        if state.empty_retry_injected && (!tool_calls.is_empty() || response_has_content) {
            let mut locked = session.mutable.lock();
            if locked.history.len() >= 2 {
                locked.history.pop();
                locked.history.pop();
            }
            state.empty_retry_injected = false;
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
            // Non-read-only bash (compile, test, run) counts as active work —
            // the model is executing, not just passively reading files.
            let mut batch_had_active_bash = false;
            // A read_file that returns new/changed content is a fresh read —
            // the model is legitimately reacting to a state change, not looping.
            // Keyed off the FileStateTracker's "unchanged" signal in the result text.
            let mut batch_had_fresh_read = false;
            // Widen the tool set on subsequent calls unless the model picked a
            // category via select_category (in which case it'll set it below).
            let first_tool_name = tool_calls
                .first()
                .and_then(|tc| tc.pointer("/function/name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if first_tool_name != "select_category" {
                state.current_category = Some("plan".into());
                session.mutable.lock().current_tool_category = Some("plan".into());
            }

            // Push the assistant message verbatim.
            session.mutable.lock().history.push(msg.clone());

            // Quality monitor: validate tool names against the FULL registry
            // (upstream 767d178) so real tools from other categories are never
            // falsely rejected as hallucinated.
            let known: Vec<&str> = full_known_tools.iter().map(|s| s.as_str()).collect();
            if let Some(GuardAction::Inject { ref message }) = state.check_quality_monitor(
                &tool_calls, &known, &mut session.mutable.lock().history,
            ) {
                emit_err(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
                continue;
            }

            // Buffer any mid-batch `role: "user"` steering messages so they are
            // always appended AFTER every `role: "tool"` reply in this batch.
            // Also track which `tool_call_id`s received a reply so an early
            // `break` never leaves orphaned tool calls in history.
            let mut deferred_user_msgs: Vec<Value> = Vec::new();
            let mut replied_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

            for tc in &tool_calls {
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
                let args: Value = match serde_json::from_str(args_str) {
                    Ok(v) => v,
                    Err(_) => {
                        // Repair attempt via features adapter.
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
                    }
                };

                let is_mutating = match name.as_str() {
                    "write_file" | "append_file" | "patch" | "read_and_patch"
                    | "create_and_run" | "run" | "memory_remember" | "memory_forget" => true,
                    "bash" => !itsy::tools_impl::dedup::bash_is_read_only(&args),
                    _ => false,
                };
                if name == "bash" && is_mutating { batch_had_active_bash = true; }

                // Loop detection: block identical tool calls after 3 repeats.
                if let Some(_action) = state.check_loop_detection(
                    &name, &args, &id, &mut session.mutable.lock(),
                ) {
                    replied_ids.insert(id.clone());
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
                        if let Some(signal) = session.mutable.lock().early_stop.check_patch_blocked(path) {
                            emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", signal.message));
                            session.mutable.lock().history.push(json!({
                                "role": "tool",
                                "tool_call_id": id,
                                "content": serde_json::to_string(&json!({
                                    "result": signal.injection
                                })).unwrap_or_default()
                            }));
                            replied_ids.insert(id.clone());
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
                    replied_ids.insert(id.clone());
                    continue;
                }

                let started = Instant::now();
                let fs_handle = session.mutable.lock().fullscreen.clone();
                if let Some(fs) = &fs_handle {
                    fs.add_tool(&name, "running", "");
                } else {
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
                    "move_file", "delete_file", "append_file",
                ];
                if MUTATING_TOOLS.contains(&name.as_str()) && result.get("error").is_none() {
                    state.had_mutating_call = true;
                    batch_had_mutating = true;
                    session.mutable.lock().total_mutating_calls += 1;
                    if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                        state.edited_files.push(p.to_string());
                        // Signal that a subsequent read_file on this path is
                        // legitimate — reset its loop counter so the agent can
                        // re-read after patching.
                        session.mutable.lock().mutated_paths.insert(p.to_string());
                    }
                    // Reset all bash loop counters after any successful mutation.
                    // The model legitimately runs the same verify command after each
                    // edit cycle (patch → coqc → patch → coqc …); only consecutive
                    // bash calls with no mutation in between indicate a stuck loop.
                    session.mutable.lock().reset_bash_loop_after_mutation();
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
                        let err = result
                            .get("error")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown");
                        s.record_failure(&name, task_type, err);
                    }
                }

                // A successful (non-blocked) tool execution resets the
                // consecutive-block counter — the model has done something real.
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
                    let is_not_found = err_str.contains("not found") && name == "patch";
                    let patch_success = result.get("error").is_none() || is_read_guard;
                    // When old_str isn't found, immediately tell the model to use
                    // read_and_patch which atomically reads then patches.
                    if is_not_found {
                        session.mutable.lock().history.push(json!({
                            "role": "user",
                            "content": format!(
                                "[SYSTEM] patch failed: old_str not found in {patch_file}. \
                                 The file content has changed since you last read it. \
                                 Use read_and_patch instead — it reads the current content \
                                 first, then applies the patch atomically."
                            )
                        }));
                    }
                    if let Some(signal) = session.mutable.lock().early_stop.record_patch_result(
                        &patch_file,
                        patch_success,
                        old_str,
                        new_str,
                    ) {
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
                        replied_ids.insert(id.clone());
                        deferred_user_msgs.push(json!({"role": "user", "content": signal.injection}));
                        break;
                    }
                }

                // Add the tool result to history (capped).
                let tool_content = result
                    .get("result")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .or_else(|| {
                        result
                            .get("error")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                    })
                    .unwrap_or_default();
                let context_ratio = {
                    let window = itsy::settings::get().detected_window as f32;
                    if window > 0.0 { state.last_prompt_tokens as f32 / window } else { 0.0 }
                };
                let capped = itsy::executor::cap_tool_result(&tool_content, context_ratio);
                session.mutable.lock().history.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": capped,
                }));
                replied_ids.insert(id.clone());

                // Recency-weighted tool guidance: when the same tool fails
                // ≥2 times consecutively, inject a brief actionable hint.
                // Reset the counter on success so hints don't accumulate.
                {
                    // For bash/run, "Exit code 1" is informational for many tools
                    // (pdflatex with warnings, diff, test, grep). Only count it as a
                    // failure if the exit code is > 1 or it's a non-exit-code error.
                    let had_error = result.get("error").map(|e| {
                        let msg = e.as_str().unwrap_or("");
                        !((name == "bash" || name == "run") && msg == "Exit code 1")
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
                if (name == "write_file" || name == "patch")
                    && result.get("error").is_none()
                {
                    let Some(file_path) = args.get("path").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let file_path = file_path.to_string();

                    // Verification governor: routes to Accept / Retry / Decompose.
                    let action = session.mutable.lock().verification
                        .check_and_enforce(&file_path);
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
                                if let Ok(content) = std::fs::read_to_string(&file_path) {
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
                            let fix_prompt = format!(
                                "[AUTO-VALIDATE] Errors in {file_path} (attempt {attempt_n}/{MAX_IMPROVE_ITERATIONS}):\n{}{test_hint}\n\nFix these errors. Do NOT repeat the same approach that failed before.",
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
                            // Try LLM-based decompose first; fall back to the
                            // governor's regex strategy.
                            let cfg_snap = session.shared.read().config.clone();
                            let strat = itsy::runtime::features::decompose::decompose_task(
                                &user_msg,
                                &errors.join("\n"),
                                &file_content.chars().take(1000).collect::<String>(),
                                &cfg_snap,
                            )
                            .await;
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
                            deferred_user_msgs.push(json!({
                                "role": "user",
                                "content": format!("[DECOMPOSE] After {MAX_IMPROVE_ITERATIONS} failed fix attempts, changing strategy.\n\n{instruction}\n\nFile length: {lines} lines."),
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

                    // Also run the inline runValidation (lint/compile/etc.)
                    // as a quick sanity check — surfaces in trace recorder.
                    if let Some(v) = run_validation(&file_path) {
                        session.mutable.lock().trace.record_validation(
                            &file_path,
                            v.passed,
                            &v.errors,
                        );
                    }
                }

                // ── Improvement loop for failing bash/run commands ────────
                if (name == "bash" || name == "run" || name == "create_and_run")
                    && result.get("error").is_some()
                {
                    let counter = state.improvement_attempts
                        .entry("__bash".into())
                        .and_modify(|n| *n += 1)
                        .or_insert(1);
                    let attempt_n = *counter;
                    if attempt_n <= 2 {
                        let err = result
                            .get("result")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .chars()
                            .take(800)
                            .collect::<String>();
                        deferred_user_msgs.push(json!({
                            "role": "user",
                            "content": format!("[AUTO-FIX] The command FAILED (attempt {attempt_n}/2). Do NOT claim success. The error was:\n{err}\n\nRead the error, identify the bug, and fix it."),
                        }));
                    } else {
                        let cfg_snap = session.shared.read().config.clone();
                        let strategy = itsy::runtime::features::decompose::decompose_task(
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
                        .map(|s| (s.strategy, s.reason, s.instruction))
                        .unwrap_or_else(|| {
                            let g = pick_decompose_strategy(
                                "",
                                &[result
                                    .get("result")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .chars()
                                    .take(300)
                                    .collect::<String>()],
                                args.get("command").and_then(|v| v.as_str()).unwrap_or(""),
                            );
                            (g.kind, g.reason, g.instruction)
                        });
                        emit_line(
                            session,
                            &format!("  \x1b[33m◇ DECOMPOSE bash: {}\x1b[0m", strategy.1),
                        );
                        deferred_user_msgs.push(json!({
                            "role": "user",
                            "content": format!("[DECOMPOSE] The command has failed 3 times. STOP retrying the same approach.\n\n{}", strategy.2),
                        }));
                        state.improvement_attempts.insert("__bash".into(), 0);
                    }
                } else if (name == "bash" || name == "run")
                    && result.get("error").is_none()
                {
                    state.improvement_attempts.insert("__bash".into(), 0);
                }

                // Early-stop on bash failure loops (8 consecutive non-zero exits).
                // Exit code 1 is informational for many programs (pdflatex, diff,
                // test, grep) — only count exit codes > 1 as hard failures.
                if name == "bash" || name == "run" {
                    let exit_code = result.get("error")
                        .and_then(|e| e.as_str())
                        .and_then(|msg| msg.strip_prefix("Exit code "))
                        .and_then(|n| n.parse::<i32>().ok())
                        .filter(|&c| c != 1)   // exit 1 = informational, not a hard failure
                        .unwrap_or_else(|| if result.get("error").is_none() { 0 } else { 2 });
                    let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(signal) = session.mutable.lock().early_stop.record_bash_result(exit_code, command) {
                        emit_line(session, &format!("  \x1b[33m⚡ {}\x1b[0m", signal.message));
                        deferred_user_msgs.push(json!({"role": "user", "content": signal.injection}));
                        break;
                    }
                }
            }
            // Guarantee every `tool_call_id` emitted by the assistant has a
            // matching `role: "tool"` reply before any `role: "user"` steering
            // messages are appended (prevents HTTP 400 orphaned-tool-call errors).
            {
                let mut locked = session.mutable.lock();
                for tc in &tool_calls {
                    let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    if !replied_ids.contains(id) {
                        locked.history.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": "[SKIPPED] Tool call skipped because an earlier call in this batch stopped execution.",
                        }));
                    }
                }
                locked.history.extend(deferred_user_msgs);
            }
            // Reset the text-only streak counter whenever a tool-call batch fires.
            state.per_turn_repeats.insert("__text_only_streak".into(), 0);

            // No-progress nudge: if N consecutive read-only batches, push model to act.
            if let Some(GuardAction::Inject { ref message }) = state.check_no_progress(
                batch_had_mutating,
                batch_had_active_bash, batch_had_fresh_read,
                session,
            ) {
                emit_line(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
            }

            // Loop back to chat_completion — model may want to call more tools.
            continue;
        }

        // 7b) No tool calls → model is responding with text.
        let content_opt = msg.get("content").and_then(|c| c.as_str()).map(String::from);
        let content_trimmed_len = content_opt.as_deref().map(|c| c.trim().len()).unwrap_or(0);

        // Thinking is already pushed into the fullscreen TUI via
        // `stream_thinking_token` during the SSE callback — re-adding from
        // `_itsy_thinking_blocks` / `reasoning_content` here would duplicate
        // every thinking block. Streaming only runs when fullscreen is
        // attached, so there's no non-streaming branch that needs to surface
        // reasoning to the TUI.

        // Empty-response retry: model returned no content AND no tool
        // calls. This is the IQ2_XXS "I give up" failure mode. Push the
        // empty assistant turn (so the model sees its own no-op) and ask
        // it to try again. Bounded by `MAX_EMPTY_RETRIES` to prevent
        // spinning on a model that keeps refusing.
        if state.tool_calls_this_turn == 0
            && state.current_category.as_deref() != Some("respond")
            && content_trimmed_len == 0
        {
            const MAX_EMPTY_RETRIES: u32 = 2;
            let n = *state.per_turn_repeats.entry("__empty_response".into()).and_modify(|n| *n += 1).or_insert(1);
            if n <= MAX_EMPTY_RETRIES {
                state.force_disable_thinking = true;
                state.empty_retry_injected = true;
                emit_line(session, &format!("  \x1b[33m⚠ Model returned empty response — retrying ({n}/{MAX_EMPTY_RETRIES}) with thinking disabled\x1b[0m"));
                session.mutable.lock().history.push(json!({
                    "role": "assistant",
                    "content": content_opt.clone().unwrap_or_default(),
                }));
                session.mutable.lock().history.push(json!({
                    "role": "user",
                    "content": "[SYSTEM] Your previous turn was empty. Thinking is disabled for the retry. Respond with exactly one concrete next step: either call a tool, or give a direct text answer. Do not return an empty turn.",
                }));
                continue;
            }
            // Exhausted retries: surface to user, stop spinning.
            emit_line(session, &format!("  \x1b[31m✗ Model returned empty responses {n} times — giving up on this turn.\x1b[0m"));
            session.mutable.lock().trace.record_error("empty_response", &format!("{n} consecutive empty responses"));
            session.mutable.lock().history.push(json!({
                "role": "assistant",
                "content": "(no response from model after multiple retries)",
            }));
            break;
        }
        state.force_disable_thinking = false;

        // Badger: action-task gave no-tool short response. Skip when the
        // router pinned us to `respond` (no tools available — badgering
        // would spin the loop), and only fire when there's actual content.
        if state.tool_calls_this_turn == 0
            && state.current_category.as_deref() != Some("respond")
            && matches!(task_type, "coding" | "editing" | "backend")
            && content_opt
                .as_deref()
                .map(|c| !c.contains('?') && c.len() < 200 && !c.is_empty())
                .unwrap_or(false)
        {
            if let Some(content) = &content_opt {
                let mut locked = session.mutable.lock();
                locked.history.push(json!({"role": "assistant", "content": content}));
                locked.history.push(json!({
                    "role": "user",
                    "content": "[SYSTEM] You responded without using any tools. This task requires file operations. Use the appropriate tools (read_file, write_file, patch, etc.) — actually do it.",
                }));
                continue;
            }
        }

        // Text-only streak guard: force tool use after N consecutive text responses.
        if let Some(GuardAction::Inject { ref message }) = state.check_text_only_streak(
            content_opt.as_deref(), &mut session.mutable.lock().history,
        ) {
            emit_line(session, &format!("  \x1b[33m\u{26a0} {message}\x1b[0m"));
            continue;
        }

        // Stream/print the final response.
        if let Some(content) = &content_opt {
            session.mutable.lock().history
                .push(json!({"role": "assistant", "content": content}));

            // When fullscreen is attached we already streamed the tokens via
            // chat_completion_streaming; the lines exist in chat_lines and a
            // second add_chat would duplicate them. Just push the trailing
            // Spacer so the next prompt is visually separated.
            let fs_assist = session.mutable.lock().fullscreen.clone();
            if let Some(fs) = &fs_assist {
                fs.end_stream();
            } else {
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
            if let Some(out) = stream_final_response(
                &cfg.model.name,
                &cfg.model.base_url,
                cfg.model.api_key.as_deref(),
                timeout_secs,
                &hist,
                Some(&mut early),
                |tok| {
                    if let Some(ref fs) = fs_handle {
                        fs.stream_token(tok);
                    } else {
                        print!("{tok}");
                        io::stdout().lock().flush().ok();
                    }
                },
            )
            .await
            {
                let _ = early;
                session.mutable.lock().history
                    .push(json!({"role": "assistant", "content": out}));
            }
            if let Some(ref fs) = fs_handle {
                fs.end_stream();
            } else {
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
    if let Some(err) = result.get("error").and_then(|v| v.as_str()) {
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
    let status = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(cwd)
        .output();
    let Ok(out) = status else { return };
    if out.stdout.is_empty() {
        return;
    }
    let edited_vec: Vec<String> = edited.to_vec();
    let msg = itsy::runtime::features::commit_message::generate_commit_message(task, &edited_vec).await;
    let _ = Command::new("git")
        .args(["add", "-A"])
        .current_dir(cwd)
        .status();
    if Command::new("git")
        .args(["commit", "-m", &msg])
        .current_dir(cwd)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    {
        emit_line(
            session,
            &format!("  \x1b[32m✓ git commit: {}\x1b[0m", itsy::executor::truncate_short(&msg, 60)),
        );
    }
}

// ── Non-interactive entrypoint ───────────────────────────────────────────────

async fn run_non_interactive(session: &AgentSession, prompt: Option<String>) {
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
        std::process::exit(1);
    }
    handle_turn(&prompt, session).await;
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
                    .kill_on_drop(true);
                match tokio::time::timeout(Duration::from_secs(secs), cmd.output()).await {
                    Ok(Ok(o)) => {
                        let combined = format!(
                            "{}{}",
                            String::from_utf8_lossy(&o.stdout),
                            String::from_utf8_lossy(&o.stderr)
                        );
                        sanitize_tool_output(&combined).chars().take(4000).collect()
                    }
                    Ok(Err(e)) => format!("Error: {e}"),
                    Err(_) => format!("Error: timed out after {secs}s"),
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
            handle_turn(&message, session).await;
            "Agent finished.".into()
        }
        other => format!("Unknown tool: {other}"),
    };

    build_tool_text_result(id, &result_text)
}

// ── Eval mode ────────────────────────────────────────────────────────────────

async fn run_eval(config: &Config, suite_name: &str) -> i32 {
    let name = match known_suite(suite_name) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("  \x1b[31m✗ {e}\x1b[0m");
            return 2;
        }
    };
    println!("\n  Running evaluation: {name}\n");
    let mut runner = EvalRunner::new(config);
    let result = match name {
        "classify_accuracy" => runner.run_classify(),
        "tool_selection" => {
            runner
                .run_tool_selection(|cfg, input| {
                    let cfg = cfg.clone();
                    let input = input.to_string();
                    async move {
                        let conv = vec![json!({"role": "user", "content": input})];
                        let chat_ctx = ChatContext {
                            model_name: &cfg.model.name,
                            base_url: &cfg.model.base_url,
                            api_key: cfg.model.api_key.clone(),
                            timeout: Duration::from_millis(itsy::settings::get().request_timeout_ms),
                            temp_adapt: cfg.features.temp_adapt,
                            conversation: &conv,
                            tools: get_all_tools(&cfg, None, &ToolDeps::default()),
                            current_task_type: None,
                            system_prompt: build_system_prompt(&cfg, "", "", "", None),
                            force_disable_thinking: false,
                        };
                        let data = chat_completion(&chat_ctx).await?;
                        let calls = data.pointer("/choices/0/message/tool_calls")?.as_array()?;
                        let first = calls.first()?;
                        first
                            .pointer("/function/name")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                    }
                })
                .await
        }
        "response_quality" => {
            runner
                .run_response_quality(|cfg, input| {
                    let cfg = cfg.clone();
                    let input = input.to_string();
                    async move {
                        let conv = vec![json!({"role": "user", "content": input})];
                        let chat_ctx = ChatContext {
                            model_name: &cfg.model.name,
                            base_url: &cfg.model.base_url,
                            api_key: cfg.model.api_key.clone(),
                            timeout: Duration::from_millis(itsy::settings::get().request_timeout_ms),
                            temp_adapt: cfg.features.temp_adapt,
                            conversation: &conv,
                            tools: Vec::new(),
                            current_task_type: None,
                            system_prompt: build_system_prompt(&cfg, "", "", "", None),
                            force_disable_thinking: false,
                        };
                        let data = chat_completion(&chat_ctx).await?;
                        data.pointer("/choices/0/message/content")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                    }
                })
                .await
        }
        _ => unreachable!(),
    };
    println!("{}", format_results(&result));
    println!();
    if result.failed > 0 { 1 } else { 0 }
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
        }),
    }
}

/// Dispatch a slash command against live `AgentSession` state and sync any
/// mutations (`config`, `history`, `settings`, `sessions`, `skills`, `trace`)
/// back without holding session locks across `.await`.
async fn run_slash_command(cmd: &str, session: &AgentSession) -> Result<CommandResult> {
    let cwd = session.ro.cwd.clone();
    let (cfg_arc, mem_arc, tokens_arc, tm_arc, sessions_arc, skills_arc, plugins_arc) = {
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
            Arc::new(parking_lot::Mutex::new(std::mem::take(&mut shared.plugins))),
        )
    };
    let (hist_arc, snaps_arc, trace_arc) = {
        let mut locked = session.mutable.lock();
        (
            Arc::new(parking_lot::Mutex::new(std::mem::take(&mut locked.history))),
            Some(locked.snapshot_manager.clone()),
            Arc::new(parking_lot::Mutex::new(std::mem::replace(
                &mut locked.trace,
                TraceRecorder::new(cwd.clone()),
            ))),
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
        trace: Some(trace_arc.clone()),
        skills: Some(skills_arc.clone()),
        plugins: Some(plugins_arc.clone()),
    };

    let res = handle_command(cmd, &ctx).await;
    drop(ctx);

    // Move live state back into `session` and keep global `settings` in sync.
    {
        let updated_cfg = cfg_arc.lock().clone();
        let mut shared = session.shared.write();
        if updated_cfg.model.name != shared.config.model.name
            || updated_cfg.model.base_url != shared.config.model.base_url
            || updated_cfg.model.provider != shared.config.model.provider
        {
            itsy::settings::update(|s| {
                s.model_name = updated_cfg.model.name.clone();
                s.provider = updated_cfg.model.provider.clone();
                s.base_url = updated_cfg.model.base_url.clone();
            });
        }
        shared.config = updated_cfg;
        if let Ok(m) = Arc::try_unwrap(tm_arc) {
            shared.token_monitor = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(sessions_arc) {
            shared.sessions = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(skills_arc) {
            shared.skills = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(plugins_arc) {
            shared.plugins = m.into_inner();
        }
    }
    {
        let mut locked = session.mutable.lock();
        if let Ok(m) = Arc::try_unwrap(hist_arc) {
            locked.history = m.into_inner();
        }
        if let Ok(m) = Arc::try_unwrap(trace_arc) {
            locked.trace = m.into_inner();
        }
        if locked.history.is_empty() {
            if let Some(fs) = locked.fullscreen.clone() {
                fs.set_token_count(0, 0);
            }
        }
    }

    res
}

fn persist_session_after_turn(session: &AgentSession) {
    let history = session.mutable.lock().history.clone();
    if history.is_empty() {
        return;
    }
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
    shared.sessions.prune();
}

// ── REPL ─────────────────────────────────────────────────────────────────────

async fn run_repl(session: &AgentSession) -> Result<()> {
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
        let line = input.trim_end_matches('\n').to_string();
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
        persist_session_after_turn(session);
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
) -> Result<Option<PathBuf>> {
    use itsy::fullscreen::{Fullscreen, UiEvent};
    use itsy::fullscreen_widgets::config_panel::ConfigValues;
    use tokio::sync::mpsc;

    let theme_name = session.shared.read().config.tui.theme.clone();
    let fs = Arc::new(Fullscreen::with_theme_name(&theme_name));
    {
        let cfg = session.shared.read().config.clone();
        let provider_label = itsy::providers_detect::preset_by_id(&cfg.model.provider)
            .or_else(|| itsy::providers_detect::preset_for_url(&cfg.model.base_url))
            .map(|p| p.id.to_string())
            .unwrap_or_else(|| cfg.model.provider.clone());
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
        // Best-effort git branch detection for the header bar.
        let branch = Command::new("git")
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .current_dir(&session.ro.cwd)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty() && s != "HEAD");
        fs.set_git_branch(branch);
    }

    session.mutable.lock().fullscreen = Some(fs.clone());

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
    if let Ok(exe_path) = std::env::current_exe() {
        #[cfg(unix)]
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
                                        && st.modal.is_none()
                                        && !st.update_modal_open
                                };
                                if can_reload {
                                    persist_session_after_turn(&sess_watch);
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
            UiEvent::SaveConfig(vals) => {
                let updated_cfg = {
                    let mut shared = session.shared.write();
                    vals.apply_to_config(&mut shared.config);
                    shared.config.clone()
                };
                // Sync global settings immediately.
                let new_settings = itsy::settings::from_full_config(&updated_cfg);
                itsy::settings::init(new_settings);
                fs.set_provider(updated_cfg.model.provider.clone());
                fs.set_model(updated_cfg.model.name.clone());
                fs.set_context_window(updated_cfg.context.detected_window);
                fs.set_theme_name(&updated_cfg.tui.theme);
                // Persist to ~/.config/itsy/config.toml.
                let file = itsy::config::ConfigFile::from(&updated_cfg);
                if let Err(e) = file.save_to_path(&itsy::paths::config_file()) {
                    fs.set_status(format!("Save failed: {e}"));
                } else {
                    fs.set_status(format!(
                        "Saved · {} · {} ({}k)",
                        updated_cfg.model.provider,
                        updated_cfg.model.name,
                        updated_cfg.context.detected_window / 1024
                    ));
                }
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
                                    persist_session_after_turn(&session_upd);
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
            UiEvent::Command(payload) => {
                let trimmed = payload.trim();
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
                        persist_session_after_turn(&session);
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

/// Build [`Config`] and [`Flags`] from CLI args, then merge everything into
/// global [`Settings`]. Exits the process on errors (missing model, bad --set).
fn build_config_and_settings(cli: &Cli, allow_empty_model: bool) -> (Config, Flags) {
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
        verbose: cli.verbose,
    };
    let mut config = load_config(&flags);
    if let Some(win) = cli.context_window {
        config.context.detected_window = win;
    }

    if let Some(m) = cli.second_opinion_model.clone() {
        config.second_opinion.model = Some(m);
    }
    if let Some(e) = cli.second_opinion_endpoint.clone() {
        config.second_opinion.endpoint = Some(itsy::config::normalize_base_url(&e));
    } else if let Some(ref e) = config.second_opinion.endpoint {
        config.second_opinion.endpoint = Some(itsy::config::normalize_base_url(e));
    }

    if config.model.name.is_empty() && !allow_empty_model {
        eprintln!("\n  ✗ No model configured.");
        eprintln!("  Edit {}", itsy::paths::config_file().display());
        eprintln!("  Run `itsy --init` to configure a provider and model.\n");
        std::process::exit(1);
    }

    // Build the merged Settings (config + CLI) and install globally.
    let mut s = itsy::settings::from_full_config(&config);
    if cli.auto_approve {
        s.auto_approve = true;
    }
    if let Some(v) = cli.max_tool_calls_per_turn {
        s.max_tool_calls_per_turn = v;
    }
    if let Some(v) = cli.max_output_tokens {
        s.max_output_tokens = v;
    }
    if let Some(v) = cli.thinking_budget {
        s.thinking_budget = v;
    }
    if let Some(v) = cli.request_timeout_ms {
        s.request_timeout_ms = v;
    }
    if let Some(v) = cli.bash_timeout {
        s.bash_timeout = v;
    }
    if let Some(v) = cli.tool_routing.clone() {
        s.tool_routing = v;
    }
    if let Some(v) = cli.allow_outside_paths {
        s.allow_outside_paths = v;
    }
    if let Some(v) = cli.web_browse {
        s.web_browse = v;
    }
    if let Some(v) = cli.shell_persist {
        s.shell_persist = v;
    }
    if let Some(v) = cli.profile.clone() {
        s.profile = Some(v);
    }
    if cli.verbose {
        s.verbose = true;
    }
    // Generic `--set key=value` overrides.
    for entry in &cli.set_overrides {
        let Some((k, v)) = entry.split_once('=') else {
            eprintln!("  ✗ --set expects `key=value`, got `{entry}`");
            std::process::exit(1);
        };
        if let Err(e) = s.apply_set_override(k.trim(), v.trim()) {
            eprintln!("  ✗ --set {entry}: {e}");
            std::process::exit(1);
        }
    }
    itsy::settings::init(s);
    (config, flags)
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
fn install_timestamped_stdout() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::io::FromRawFd;

    fn redirect(fd: libc::c_int, label: &str) -> Option<(libc::c_int, libc::c_int)> {
        // Duplicate the original target fd with CLOEXEC so child processes
        // (including background servers spawned via bash) never inherit the
        // parent's stdout/stderr pipe and hang callers waiting for EOF.
        let original = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if original < 0 {
            eprintln!("[timestamp] dup({label}) failed: {}", std::io::Error::last_os_error());
            return None;
        }
        // Create a pipe with CLOEXEC on both ends; dup2 below clears CLOEXEC
        // on the target fd (1/2) only, keeping read_fd and original closed on exec.
        let mut fds = [0i32; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } < 0 {
            eprintln!("[timestamp] pipe failed: {}", std::io::Error::last_os_error());
            unsafe { libc::close(original) };
            return None;
        }
        let (read_fd, write_fd) = (fds[0], fds[1]);
        unsafe {
            libc::fcntl(read_fd, libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(write_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        if unsafe { libc::dup2(write_fd, fd) } < 0 {
            eprintln!("[timestamp] dup2 failed: {}", std::io::Error::last_os_error());
            unsafe { libc::close(read_fd) };
            unsafe { libc::close(write_fd) };
            unsafe { libc::close(original) };
            return None;
        }
        unsafe { libc::close(write_fd) };
        Some((read_fd, original))
    }

    fn spawn_reader(read_fd: libc::c_int, original_fd: libc::c_int) {
        std::thread::spawn(move || {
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
        });
    }

    if let Some((rfd, ofd)) = redirect(1, "stdout") {
        spawn_reader(rfd, ofd);
    }
    if let Some((rfd, ofd)) = redirect(2, "stderr") {
        spawn_reader(rfd, ofd);
    }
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

    // Open the always-on session log file before anything else runs. Every
    // mode (bench, classic, fullscreen TUI) appends to this. Lands at
    // `/logs/agent/itsy.log` under harbor, or `<traces_dir>/itsy-<ts>.log`
    // for local runs.
    itsy::session_log::init();

    // Self-update / update check short-circuits before config or TUI boot.
    if cli.check_update || cli.update {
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
                if cli.update {
                    let exe = std::env::current_exe()?;
                    let dest = itsy::updater::download_and_install_update(&info, &exe).await?;
                    println!("Updated itsy to v{} at {}", info.latest_version, dest.display());
                } else {
                    println!("Run `itsy --update` to install.");
                }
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

    // Non-interactive modes never run the wizard: CI, `-p "..."`, `--eval`,
    // `--mcp`, and `--print-system-prompt` all need to be scriptable.
    let non_interactive = cli.prompt.is_some()
        || cli.eval.is_some()
        || cli.mcp
        || cli.print_system_prompt
        || cli.non_interactive
        || !std::io::IsTerminal::is_terminal(&std::io::stdin());

    // Mirror stdout/stderr lines into the timestamped session log in
    // non-interactive modes (bench, scripts, piped runs). Skipped in MCP mode
    // (speaks JSON-RPC over stdio), fullscreen TUI (owns raw terminal), and
    // interactive `--classic` mode (line-buffered redirection hides partial
    // interactive prompts like `> ` until newline).
    if non_interactive && !cli.mcp {
        install_timestamped_stdout();
    }

    let wants_fullscreen = !cli.classic
        && !non_interactive
        && cli.positional.iter().all(|s| s.trim().is_empty())
        && io::stdin().is_terminal()
        && io::stdout().is_terminal();

    let first_launch = itsy::init_wizard::is_first_launch();
    let needs_tui_setup = (cli.init || first_launch) && wants_fullscreen;

    // Classic text wizard is only used when `--classic` is explicitly requested.
    // By default, first-launch and `--init` open straight inside the fullscreen
    // TUI as an interactive Quick Setup popup with live local-server detection.
    if (cli.init || first_launch) && !non_interactive && !wants_fullscreen {
        match itsy::init_wizard::run() {
            Ok(_) => {
                if cli.init {
                    return Ok(());
                }
                println!();
            }
            Err(e) => {
                eprintln!("  ✗ Setup failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let (mut config, flags) = build_config_and_settings(&cli, wants_fullscreen);

    if cli.print_system_prompt {
        println!("{}", build_system_prompt(&config, "", "", "", None));
        return Ok(());
    }

    if let Some(suite) = cli.eval.as_deref() {
        let code = run_eval(&config, suite).await;
        std::process::exit(code);
    }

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
    if !wants_fullscreen {
        let _reachable = check_endpoint(&mut config).await;
    }

    // Auto-detect active runtime context window from the server unless
    // explicitly pinned via `--context-window` or opening first-run setup.
    if cli.context_window.is_none() && !needs_tui_setup {
        if let Some(n_ctx) = probe_context_window(&config).await {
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
    let mcp_bridge = Arc::new(McpBridge::new());
    let _ = mcp_bridge.start().await;
    let graph_ok = mcp_bridge.init_code_graph(env!("CARGO_PKG_VERSION")).await;

    let use_fullscreen = !cli.classic
        && !itsy::settings::get().tui_classic
        && !cli.non_interactive
        && cli.prompt.is_none()
        && cli.positional.iter().all(|s| s.trim().is_empty())
        && io::stdin().is_terminal()
        && io::stdout().is_terminal();

    // Welcome banner reflects the actual state of the native code graph.
    // Skipped when launching fullscreen TUI (which renders its own welcome screen).
    if !use_fullscreen {
        println!("{}", tui::render_welcome(graph_ok));
    }

    let session = Arc::new(build_session(config, flags, cwd, mcp_bridge.clone(), true));

    if let Some(rec) = pending_record.take() {
        let cfg = session.shared.read().config.clone();
        let _ = itsy::recorder::start(&cfg, rec.output, rec.note, rec.include_content);
    }

    if cli.resume {
        if let Some(record) = session.shared.write().sessions.resume() {
            session.mutable.lock().history.extend(record.messages.iter().cloned());
        }
    }

    // Non-interactive: single prompt + exit.
    let positional = cli.positional.join(" ");
    let positional = if positional.trim().is_empty() { None } else { Some(positional) };
    let prompt = cli.prompt.or(positional);
    if cli.non_interactive || prompt.is_some() {
        run_non_interactive(&session, prompt).await;
        mcp_bridge.kill();
        return Ok(());
    }

    let open_setup = needs_tui_setup || session.shared.read().config.model.name.is_empty();
    let mut relaunch_exe: Option<PathBuf> = None;
    let res = if use_fullscreen {
        match run_fullscreen_repl(session.clone(), open_setup).await {
            Ok(relaunch) => {
                relaunch_exe = relaunch;
                Ok(())
            }
            Err(e) => Err(e),
        }
    } else {
        run_repl(&session).await
    };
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
