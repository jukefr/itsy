//! Slash-command dispatcher used by both the classic REPL and the fullscreen TUI.
//!
//! Configuration toggles (endpoint/provider, theme, context window, web browse,
//! auto-approve, thinking budget, updates) live in the interactive Settings
//! panel (`Ctrl+,` / `/config`) rather than duplicating into slash commands.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::config::Config;
use crate::memory::MemoryStore;
use crate::plugins::skills::{SkillManager, Trigger};
use crate::session::persistence::SessionStore;
use crate::session::snapshot::SnapshotManager;
use crate::session::tokens::TokenTracker;
use crate::token_monitor::TokenMonitor;

/// Bundle of shared handles passed to every slash command.
pub struct CommandCtx {
    pub config: Arc<Mutex<Config>>,
    pub history: Arc<Mutex<Vec<Value>>>,
    pub memory: Arc<Mutex<MemoryStore>>,
    pub tokens: Arc<Mutex<TokenTracker>>,

    pub cwd: Option<PathBuf>,
    pub token_monitor: Option<Arc<Mutex<TokenMonitor>>>,
    pub sessions: Option<Arc<Mutex<SessionStore>>>,
    pub snapshots: Option<Arc<SnapshotManager>>,
    pub skills: Option<Arc<Mutex<SkillManager>>>,
}

impl CommandCtx {
    fn cwd(&self) -> PathBuf {
        self.cwd
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }
}

#[derive(Debug, Clone)]
pub enum CommandResult {
    Continue,
    Quit,
    Print(String),
}

/// Handle a slash command. Returns `Quit` to terminate the REPL loop.
pub async fn handle_command(cmd: &str, ctx: &CommandCtx) -> Result<CommandResult> {
    let parts: Vec<&str> = cmd.split_whitespace().collect();
    let head = parts.first().copied().unwrap_or("");
    let rest: Vec<&str> = parts.iter().skip(1).copied().collect();

    match head {
        "/quit" | "/q" | "/exit" => Ok(CommandResult::Quit),

        "/clear" => {
            ctx.history.lock().clear();
            if let Some(sessions) = &ctx.sessions {
                sessions.lock().current = None;
            }
            Ok(CommandResult::Print("  ✓ Session cleared.\n\n".into()))
        }

        "/config" | "/settings" => Ok(CommandResult::Print(format!(
            "  Config file: {}\n  Press Ctrl+, (or Alt+, / F2) in fullscreen TUI, or run `itsy --init`.\n\n",
            crate::paths::config_file().display()
        ))),
        "/model" => Ok(CommandResult::Print(cmd_model(ctx, &rest).await)),
        "/status" => Ok(CommandResult::Print(cmd_status(ctx))),
        "/compact" => Ok(CommandResult::Print(cmd_compact(ctx))),
        "/resume" | "/sessions" => Ok(CommandResult::Print(cmd_resume(ctx, &rest))),
        "/undo" => Ok(CommandResult::Print(cmd_undo(ctx, &rest).await)),
        "/memory" => Ok(CommandResult::Print(cmd_memory(ctx, &rest))),
        "/skill" | "/skills" => Ok(CommandResult::Print(cmd_skill(ctx, &rest))),
        "/update" => Ok(CommandResult::Print(cmd_update(&rest).await)),
        "/help" | "/?" => Ok(CommandResult::Print(help_text())),

        _ => Ok(CommandResult::Print(format!("  Unknown command: {head}. Try /help\n\n"))),
    }
}

// ────────────────────────── individual handlers ──────────────────────────

async fn cmd_model(ctx: &CommandCtx, rest: &[&str]) -> String {
    if rest.is_empty() {
        let (model_name, base_url, api_key) = {
            let cfg = ctx.config.lock();
            (
                cfg.model.name.clone(),
                cfg.model.base_url.clone(),
                cfg.model.api_key.clone(),
            )
        };
        let display_url = crate::config::redact_url_credentials(&base_url);
        let mut out = format!("  Current: {}\n  Endpoint: {}\n\n", model_name, display_url);
        let models =
            crate::providers_detect::fetch_models_for_endpoint(&base_url, api_key.as_deref()).await;
        if models.is_empty() {
            out.push_str("  No models returned by endpoint.\n\n");
        } else {
            out.push_str(&format!("  Available models ({}):\n", models.len()));
            for id in &models {
                let marker = if id == &model_name { " ← active" } else { "" };
                out.push_str(&format!("    {id}{marker}\n"));
            }
            out.push_str("\n  Switch: /model <name>\n\n");
        }
        out
    } else {
        let new_model = rest.join(" ");
        let (base_url, api_key) = {
            let mut cfg = ctx.config.lock();
            cfg.model.name = new_model.clone();
            (cfg.model.base_url.clone(), cfg.model.api_key.clone())
        };
        crate::settings::update(|s| s.model_name = new_model.clone());
        if let Some(n_ctx) =
            crate::providers_detect::probe_context_window(&base_url, &new_model, api_key.as_deref())
                .await
        {
            ctx.config.lock().context.detected_window = n_ctx;
            crate::settings::update(|s| s.detected_window = n_ctx);
            return format!("  ✓ Switched to {new_model} (context: {n_ctx})\n\n");
        }
        format!("  ✓ Switched to {new_model}\n\n")
    }
}

fn cmd_status(ctx: &CommandCtx) -> String {
    let (model_name, provider, base_url, max_ctx, budget_pct) = {
        let cfg = ctx.config.lock();
        let resolved_provider = crate::providers_detect::resolve_provider_label(
            &cfg.model.provider,
            &cfg.model.base_url,
        );
        let provider_display = if resolved_provider.is_empty() {
            "custom".to_string()
        } else {
            resolved_provider
        };
        (
            cfg.model.name.clone(),
            provider_display,
            crate::config::redact_url_credentials(&cfg.model.base_url),
            cfg.context.detected_window.max(1) as usize,
            if cfg.context.max_budget_pct == 0 {
                70
            } else {
                cfg.context.max_budget_pct as usize
            },
        )
    };
    let hist = ctx.history.lock();
    let msg_count = hist.len();
    let current_est: usize = hist
        .iter()
        .map(|m| {
            let c = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            c.len().div_ceil(4)
        })
        .sum();
    drop(hist);

    let stats = ctx.tokens.lock().stats();
    let max_budget = (max_ctx * budget_pct / 100).max(1);
    let usage = current_est.saturating_mul(100) / max_budget;
    let filled = (usage / 5).min(20);
    let bar: String = "█".repeat(filled) + &"░".repeat(20 - filled);

    let mut out = format!(
        "  itsy v{}\n  Model:    {} ({})\n  Endpoint: {}\n  Context:  ~{} / {} tokens ({}% of {}% budget) [{}]\n  History:  {} messages ({} prompt + {} completion = {} total)\n  Dir:      {}\n",
        env!("CARGO_PKG_VERSION"),
        model_name,
        provider,
        base_url,
        current_est,
        max_ctx,
        usage,
        budget_pct,
        bar,
        msg_count,
        stats.prompt,
        stats.completion,
        stats.total,
        ctx.cwd().display(),
    );
    if let Some(tm) = &ctx.token_monitor {
        out.push_str(&format!("  Monitor:  {}\n", tm.lock().format_short()));
    }
    out.push('\n');
    out
}

fn cmd_memory(ctx: &CommandCtx, rest: &[&str]) -> String {
    let sub = rest.first().copied().unwrap_or("list");
    match sub {
        "list" | "" => {
            let mem = ctx.memory.lock();
            let objects = mem.all();
            if objects.is_empty() {
                "  No memory stored. The model will save decisions/workflows/gotchas as it works.\n\n".into()
            } else {
                let mut out = format!("  Project memory ({} objects):\n", objects.len());
                for o in &objects {
                    out.push_str(&format!("    [{}] {} ({})\n", o.kind, o.title, o.id));
                }
                out.push('\n');
                out
            }
        }
        "clear" => {
            let mut mem = ctx.memory.lock();
            let ids: Vec<String> = mem.all().iter().map(|o| o.id.clone()).collect();
            for id in &ids {
                mem.forget(id);
            }
            "  ✓ Memory cleared.\n\n".into()
        }
        "remember" => {
            if rest.len() < 4 {
                "  Usage: /memory remember <type> <title> <content>\n\n".into()
            } else {
                let kind = rest[1];
                let title = rest[2];
                let content = rest[3..].join(" ");
                let obj = ctx.memory.lock().remember(kind, title, &content, Vec::new());
                format!("  ✓ Remembered [{}] {} ({})\n\n", obj.kind, obj.title, obj.id)
            }
        }
        "forget" => {
            if rest.len() < 2 {
                "  Usage: /memory forget <id>\n\n".into()
            } else {
                let id = rest[1];
                if ctx.memory.lock().forget(id) {
                    format!("  ✓ Forgot {id}\n\n")
                } else {
                    format!("  Memory {id} not found.\n\n")
                }
            }
        }
        "stats" => {
            let mem = ctx.memory.lock();
            let stats = mem.stats();
            let mut out = format!("  Memory: {} objects\n", stats.total);
            for (k, v) in &stats.by_type {
                out.push_str(&format!("    {k}: {v}\n"));
            }
            out.push('\n');
            out
        }
        other => format!(
            "  Unknown subcommand: {other}\n  /memory [list|clear|stats]\n  /memory remember <type> <title> <content>\n  /memory forget <id>\n\n"
        ),
    }
}

fn cmd_compact(ctx: &CommandCtx) -> String {
    let mut hist = ctx.history.lock();
    match crate::session::compaction::compact_keeping_recent(&mut hist, 6) {
        Some(dropped) => {
            let kept = hist
                .iter()
                .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
                .count();
            format!(
                "  ✓ Compressed {dropped} older messages into a summary, kept last {kept}.\n\n"
            )
        }
        None => format!(
            "  Short history ({} msgs), nothing to compact.\n\n",
            hist.len()
        ),
    }
}

async fn cmd_undo(ctx: &CommandCtx, rest: &[&str]) -> String {
    let sub = rest.first().copied().unwrap_or("");
    match sub {
        "all" => {
            let cwd = ctx.cwd();
            let mut cmd = tokio::process::Command::new("git");
            cmd.args(["checkout", "--", "."])
                .current_dir(&cwd)
                .stdin(Stdio::null())
                .kill_on_drop(true);
            match tokio::time::timeout(Duration::from_secs(15), cmd.output()).await {
                Ok(Ok(o)) if o.status.success() => "  ✓ Reverted all uncommitted changes.\n\n".into(),
                Ok(Ok(_)) => "  Not a git repo (or git checkout failed).\n\n".into(),
                Ok(Err(e)) => format!("  ✗ {e}\n\n"),
                Err(_) => "  ✗ git checkout timed out.\n\n".into(),
            }
        }
        "save" | "checkpoint" => {
            let snap = ctx
                .snapshots
                .clone()
                .unwrap_or_else(|| Arc::new(SnapshotManager::new(ctx.cwd())));
            let label = if rest.len() > 1 {
                rest[1..].join(" ")
            } else {
                "manual".to_string()
            };
            match snap.begin_with(&label) {
                Some(id) => format!("  ✓ Saved snapshot {id} ({label})\n\n"),
                None => "  Snapshots disabled (ITSY_SNAPSHOT=false).\n\n".into(),
            }
        }
        _ => {
            let snap = match &ctx.snapshots {
                Some(s) => s.clone(),
                None => return "  Snapshot manager not wired up.\n\n".into(),
            };
            let reason = if rest.is_empty() {
                "manual undo".to_string()
            } else {
                rest.join(" ")
            };
            let summary = snap.rollback_with(&reason);
            if summary.checkpoint_id.is_empty() {
                return "  No active snapshot to restore.\n\n".into();
            }
            let mut out = format!(
                "  ✓ Restored snapshot {} ({}): restored {}, deleted {}\n",
                summary.checkpoint_id, summary.label, summary.restored, summary.deleted
            );
            if !summary.errors.is_empty() {
                out.push_str(&format!("  Errors: {}\n", summary.errors.len()));
            }
            if !summary.skipped.is_empty() {
                out.push_str(&format!("  Skipped: {}\n", summary.skipped.len()));
            }
            out.push('\n');
            out
        }
    }
}

fn cmd_resume(ctx: &CommandCtx, rest: &[&str]) -> String {
    let store = match &ctx.sessions {
        Some(s) => s.clone(),
        None => return "  Session store not wired up.\n\n".into(),
    };
    let sub = rest.first().copied().unwrap_or("");
    match sub {
        "" | "list" => {
            let recs = store.lock().list();
            if recs.is_empty() {
                "  No saved chats.\n\n".into()
            } else {
                let mut out = format!("  Saved chats ({}):\n", recs.len());
                let now_ms = chrono::Utc::now().timestamp_millis();
                for r in recs.iter().take(15) {
                    let updated = chrono::DateTime::parse_from_rfc3339(&r.updated_at)
                        .map(|d| d.timestamp_millis())
                        .unwrap_or(now_ms);
                    let age = ((now_ms - updated) / 60_000).max(0);
                    let age_str = if age < 1 {
                        "just now".into()
                    } else if age < 60 {
                        format!("{age}m ago")
                    } else if age < 1440 {
                        format!("{}h ago", age / 60)
                    } else {
                        format!("{}d ago", age / 1440)
                    };
                    let title = r.title.clone().unwrap_or_else(|| "Untitled chat".into());
                    out.push_str(&format!(
                        "    {}  {} ({} msgs · {age_str})\n",
                        r.id,
                        title,
                        r.messages.len()
                    ));
                }
                out.push_str("\n  Resume: /resume <id>\n  New:    /resume new\n\n");
                out
            }
        }
        "new" => {
            store.lock().create();
            ctx.history.lock().clear();
            "  ✓ New chat started.\n\n".into()
        }
        "resume" | "load" => {
            let id = match rest.get(1) {
                Some(i) => *i,
                None => return "  Usage: /resume <id>\n\n".into(),
            };
            resume_by_id(&store, ctx, id)
        }
        id => resume_by_id(&store, ctx, id),
    }
}

fn resume_by_id(store: &Arc<Mutex<SessionStore>>, ctx: &CommandCtx, id: &str) -> String {
    let mut s = store.lock();
    match s.load(id) {
        Some(rec) => {
            let title = rec.title.clone().unwrap_or_else(|| "Untitled chat".into());
            let msgs = rec.messages.clone();
            let count = msgs.len();
            drop(s);
            let mut hist = ctx.history.lock();
            hist.clear();
            hist.extend(msgs);
            format!("  ✓ Resumed \"{title}\" ({count} msgs)\n\n")
        }
        None => format!("  Chat {id} not found.\n\n"),
    }
}

fn cmd_skill(ctx: &CommandCtx, rest: &[&str]) -> String {
    let sm = match &ctx.skills {
        Some(s) => s.clone(),
        None => Arc::new(Mutex::new(SkillManager::with_project_dir(ctx.cwd()))),
    };
    let sub = rest.first().copied().unwrap_or("list");
    match sub {
        "list" | "" => {
            let skills = sm.lock().list();
            if skills.is_empty() {
                "  No skills defined.\n  Create one: /skill add <name>\n  Skills teach the model reusable behaviors.\n\n".into()
            } else {
                let mut out = format!("  Skills ({}):\n", skills.len());
                for s in &skills {
                    out.push_str(&format!(
                        "    {} [{}] {}\n",
                        s.name,
                        s.trigger.as_str(),
                        s.preview
                    ));
                }
                out.push('\n');
                out
            }
        }
        "enable" | "use" => {
            let name = match rest.get(1) {
                Some(n) => *n,
                None => return "  Usage: /skill enable <name>\n\n".into(),
            };
            let injected = {
                let mgr = sm.lock();
                mgr.get(name).map(|s| (s.name.clone(), s.content.clone()))
            };
            match injected {
                Some((nm, content)) => {
                    ctx.history.lock().push(json!({
                        "role": "system",
                        "content": format!("[Skill: {nm}]\n{content}"),
                    }));
                    format!("  ✓ Skill \"{nm}\" activated for this conversation.\n\n")
                }
                None => format!("  Skill \"{name}\" not found.\n\n"),
            }
        }
        "disable" => {
            let name = match rest.get(1) {
                Some(n) => *n,
                None => return "  Usage: /skill disable <name>\n\n".into(),
            };
            let tag = format!("[Skill: {name}]");
            let mut hist = ctx.history.lock();
            let before = hist.len();
            hist.retain(|m| {
                !(m.get("role").and_then(|r| r.as_str()) == Some("system")
                    && m.get("content")
                        .and_then(|c| c.as_str())
                        .map(|c| c.starts_with(&tag))
                        .unwrap_or(false))
            });
            if hist.len() < before {
                format!("  ✓ Skill \"{name}\" disabled in this session.\n\n")
            } else {
                format!("  Skill \"{name}\" was not active.\n\n")
            }
        }
        "add" => {
            let name = match rest.get(1) {
                Some(n) => *n,
                None => return "  Usage: /skill add <name> [content...]\n\n".into(),
            };
            let content = if rest.len() > 2 {
                rest[2..].join(" ")
            } else {
                "Describe the skill behavior here.".to_string()
            };
            match sm.lock().add(name, &content, Trigger::Manual, &[]) {
                Ok(skill) => format!(
                    "  ✓ Created skill \"{name}\" at {}\n  Edit the .md file to customize the skill content.\n\n",
                    skill.path.display()
                ),
                Err(e) => format!("  ✗ Failed: {e}\n\n"),
            }
        }
        "remove" => {
            let name = match rest.get(1) {
                Some(n) => *n,
                None => return "  Usage: /skill remove <name>\n\n".into(),
            };
            if sm.lock().remove(name) {
                format!("  ✓ Removed \"{name}\"\n\n")
            } else {
                format!("  Skill \"{name}\" not found.\n\n")
            }
        }
        _ => "  /skill list             Show all skills\n  /skill enable <name>    Activate a skill\n  /skill disable <name>   Deactivate a skill\n  /skill add <name>       Create a new skill\n  /skill remove <name>    Delete a skill\n\n".into(),
    }
}

async fn cmd_update(rest: &[&str]) -> String {
    let current = env!("CARGO_PKG_VERSION");
    let install = rest.first().copied() == Some("install");
    match crate::updater::check_github_releases(current).await {
        Ok(Some(info)) => {
            if install {
                match std::env::current_exe() {
                    Ok(exe) => match crate::updater::download_and_install_update(&info, &exe).await {
                        Ok(dest) => format!(
                            "  ✓ Updated itsy v{} -> v{} at {}\n  Restart itsy to run the new version.\n\n",
                            info.current_version,
                            info.latest_version,
                            dest.display()
                        ),
                        Err(e) => format!("  ✗ Update install failed: {e}\n\n"),
                    },
                    Err(e) => format!("  ✗ Cannot determine executable path: {e}\n\n"),
                }
            } else {
                let mut out = format!(
                    "  Update available: v{} -> v{}\n",
                    info.current_version, info.latest_version
                );
                for note in info.notes.iter().take(4) {
                    out.push_str(&format!("    • {note}\n"));
                }
                out.push_str("  Run `/update install` (or `itsy --update`) to install.\n\n");
                out
            }
        }
        Ok(None) => format!("  ✓ itsy v{current} is already up to date.\n\n"),
        Err(e) => format!("  ✗ Update check failed: {e}\n\n"),
    }
}

fn help_text() -> String {
    format!(
        "
  itsy v{} · Commands
  ─────────────────────────────────────
  /config              Open settings & provider panel (Ctrl+, / Alt+, / F2)
  /model [name]        List available models or switch active model
  /status              Version, model, context usage, and session stats
  /clear               Reset conversation history
  /compact             Compress older history into a summary
  /resume [<id>|new]   Browse and resume saved chats
  /undo [save [label]|all]  Restore or save a file snapshot
  /memory [list|remember|forget|clear|stats]
  /skill [list|enable|disable|add|remove]
  /record [start|stop|note|status|list]  Record session for bug reports
  /update [install]    Check for or install updates (Ctrl+U)
  /help                Show this help
  /quit                Exit itsy
",
        env!("CARGO_PKG_VERSION")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn min_config() -> Config {
        use crate::config::{
            ContextConfig, GitConfig, ModelConfig, ToolsConfig, TuiConfig,
        };
        Config {
            model: ModelConfig {
                provider: "ollama".into(),
                name: "test-model".into(),
                base_url: "http://localhost:1234/v1".into(),
                timeout: 60,
                api_key: None,
                temperature: None,
                seed: None,
            },
            context: ContextConfig {
                max_budget_pct: 70,
                detected_window: 32_768,
                working_memory_tokens: 8192,
                summary_threshold: 8000,
            },
            tools: ToolsConfig {
                bash_timeout: 30,
                tool_routing: "direct".into(),
                web_browse: false,
                shell_persist: true,
                shell_contain: false,
                rtk: true,
            },
            tui: TuiConfig {
                show_token_usage: false,
                auto_approve: false,
                theme: "adaptive".into(),
                classic: false,
            },
            git: GitConfig { auto_commit: false },
            features: Default::default(),
            models: None,
            limits: Default::default(),
            security: Default::default(),
            diff: Default::default(),
            filetree: Default::default(),
            snapshots: Default::default(),
            code_graph: Default::default(),
            tests: Default::default(),
            traces: Default::default(),
            telemetry: Default::default(),
            dedup: Default::default(),
            plugins: Default::default(),
            diag: Default::default(),
            updates: Default::default(),
            second_opinion: Default::default(),
        }
    }

    fn min_ctx() -> (CommandCtx, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let ctx = CommandCtx {
            config: Arc::new(Mutex::new(min_config())),
            history: Arc::new(Mutex::new(Vec::new())),
            memory: Arc::new(Mutex::new(MemoryStore::new_json_only(dir.path()))),
            tokens: Arc::new(Mutex::new(TokenTracker::new())),
            cwd: Some(dir.path().to_path_buf()),
            token_monitor: None,
            sessions: None,
            snapshots: None,
            skills: None,
        };
        (ctx, dir)
    }

    #[tokio::test]
    async fn quit_aliases_terminate() {
        let (ctx, _d) = min_ctx();
        for cmd in ["/quit", "/q", "/exit"] {
            let r = handle_command(cmd, &ctx).await.unwrap();
            assert!(matches!(r, CommandResult::Quit), "{cmd} must Quit; got {r:?}");
        }
    }

    #[tokio::test]
    async fn clear_empties_history() {
        let (ctx, _d) = min_ctx();
        ctx.history.lock().push(serde_json::json!({"role":"user","content":"hi"}));
        ctx.history.lock().push(serde_json::json!({"role":"assistant","content":"ok"}));
        let r = handle_command("/clear", &ctx).await.unwrap();
        assert!(matches!(r, CommandResult::Print(_)));
        assert!(ctx.history.lock().is_empty());
    }

    #[tokio::test]
    async fn help_lists_core_commands() {
        let (ctx, _d) = min_ctx();
        let r = handle_command("/help", &ctx).await.unwrap();
        let CommandResult::Print(text) = r else { panic!("/help should print"); };
        for cmd in [
            "/config", "/model", "/status", "/clear", "/compact",
            "/resume", "/undo", "/memory", "/skill",
            "/record", "/update", "/help", "/quit",
        ] {
            assert!(text.contains(cmd), "/help must mention {cmd}");
        }
    }

    #[tokio::test]
    async fn unknown_command_steers_to_help() {
        let (ctx, _d) = min_ctx();
        let r = handle_command("/banana", &ctx).await.unwrap();
        let CommandResult::Print(text) = r else { panic!(); };
        assert!(text.to_lowercase().contains("unknown"));
        assert!(text.contains("/help"));
    }

    #[tokio::test]
    async fn empty_input_does_not_panic() {
        let (ctx, _d) = min_ctx();
        let r = handle_command("", &ctx).await.unwrap();
        assert!(matches!(r, CommandResult::Print(_)));
    }

    #[tokio::test]
    async fn status_reports_version_model_context_and_history() {
        let (ctx, _d) = min_ctx();
        ctx.history.lock().push(serde_json::json!({"role":"user","content":"hi"}));
        let r = handle_command("/status", &ctx).await.unwrap();
        let CommandResult::Print(text) = r else { panic!(); };
        assert!(text.contains(env!("CARGO_PKG_VERSION")));
        assert!(text.contains("test-model"));
        assert!(text.contains("localhost:1234"));
        assert!(text.contains("1 messages"));
        assert!(text.contains("█") || text.contains("░"));
    }

    #[tokio::test]
    async fn memory_list_stats_and_remember() {
        let (ctx, _d) = min_ctx();
        let r = handle_command("/memory list", &ctx).await.unwrap();
        assert!(matches!(r, CommandResult::Print(s) if !s.is_empty()));

        let r = handle_command("/memory remember decision rust_port we_chose_rust", &ctx)
            .await
            .unwrap();
        let CommandResult::Print(text) = r else { panic!(); };
        assert!(text.contains("Remembered"));

        let r = handle_command("/memory stats", &ctx).await.unwrap();
        assert!(matches!(r, CommandResult::Print(s) if s.contains("1 objects")));
    }

    #[tokio::test]
    async fn compact_noop_on_short_and_trims_long_history() {
        let (ctx, _d) = min_ctx();
        for i in 0..5 {
            ctx.history.lock().push(serde_json::json!({"role":"user","content":format!("msg{i}")}));
        }
        let r = handle_command("/compact", &ctx).await.unwrap();
        let CommandResult::Print(text) = r else { panic!(); };
        assert!(text.contains("nothing to compact"));
        assert_eq!(ctx.history.lock().len(), 5);

        for i in 5..20 {
            ctx.history.lock().push(serde_json::json!({"role":"user","content":format!("msg{i}")}));
        }
        let r = handle_command("/compact", &ctx).await.unwrap();
        let CommandResult::Print(text) = r else { panic!(); };
        assert!(text.contains("Compressed"));
        assert_eq!(ctx.history.lock().len(), 7); // 1 compressed summary + last 6
        assert_eq!(ctx.history.lock().last().unwrap()["content"], "msg19");
    }

    #[tokio::test]
    async fn skill_list_and_alias_work() {
        let (ctx, _d) = min_ctx();
        assert!(matches!(handle_command("/skill list", &ctx).await.unwrap(), CommandResult::Print(_)));
        assert!(matches!(handle_command("/skills", &ctx).await.unwrap(), CommandResult::Print(_)));
    }

    #[tokio::test]
    async fn resume_handles_empty_state() {
        let (ctx, _d) = min_ctx();
        assert!(matches!(handle_command("/resume", &ctx).await.unwrap(), CommandResult::Print(_)));
        assert!(matches!(handle_command("/sessions", &ctx).await.unwrap(), CommandResult::Print(_)));
    }

    #[tokio::test]
    async fn resume_lists_full_ids_and_loads_unambiguously_within_same_second() {
        let (mut ctx, dir) = min_ctx();
        let mut store = SessionStore::new(dir.path().to_path_buf());
        let id1 = store.create().id.clone();
        store.save(
            &[serde_json::json!({"role": "user", "content": "first session msg"})],
            None,
            None,
        );
        let id2 = store.create().id.clone();
        store.save(
            &[serde_json::json!({"role": "user", "content": "second session msg"})],
            None,
            None,
        );
        assert_ne!(id1, id2);
        ctx.sessions = Some(Arc::new(Mutex::new(store)));

        let CommandResult::Print(list_out) = handle_command("/resume", &ctx).await.unwrap() else {
            panic!("expected Print");
        };
        assert!(list_out.contains(&id1), "listing must include full id1: {list_out}");
        assert!(list_out.contains(&id2), "listing must include full id2: {list_out}");

        let CommandResult::Print(resumed) =
            handle_command(&format!("/resume {id1}"), &ctx).await.unwrap()
        else {
            panic!("expected Print");
        };
        assert!(resumed.contains("Resumed"), "must resume unambiguously by full id: {resumed}");
        assert_eq!(ctx.history.lock()[0]["content"], "first session msg");
    }

    #[tokio::test]
    async fn clear_detaches_active_session_so_next_turn_does_not_overwrite_prior_chat() {
        let (mut ctx, dir) = min_ctx();
        let mut store = SessionStore::new(dir.path().to_path_buf());
        let old_id = store.create().id.clone();
        store.save(
            &[serde_json::json!({"role": "user", "content": "old topic"})],
            None,
            None,
        );
        store.auto_title(&[serde_json::json!({"role": "user", "content": "old topic"})]);
        ctx.history.lock().push(serde_json::json!({"role": "user", "content": "old topic"}));
        ctx.sessions = Some(Arc::new(Mutex::new(store)));

        handle_command("/clear", &ctx).await.unwrap();
        assert!(ctx.history.lock().is_empty());

        let mut s = ctx.sessions.as_ref().unwrap().lock();
        assert!(
            s.current_id().is_none(),
            "/clear must detach active session so next turn starts fresh"
        );
        // Saving a new message must allocate a brand-new session id rather than
        // overwriting the old session or reusing its title.
        s.save(
            &[serde_json::json!({"role": "user", "content": "fresh topic"})],
            None,
            None,
        );
        s.auto_title(&[serde_json::json!({"role": "user", "content": "fresh topic"})]);
        assert_ne!(s.current_id().as_deref(), Some(old_id.as_str()));
        assert_eq!(
            s.current.as_ref().and_then(|r| r.title.as_deref()),
            Some("fresh topic")
        );
    }
}
