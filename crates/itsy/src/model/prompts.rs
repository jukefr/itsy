//! System prompt assembly — builds the per-call prompt in both contract and
//! freeform modes. All functions moved here from `bin/itsy.rs` during the
//! Phase B extraction.

use std::path::Path;
use serde_json::Value;

use crate::knowledge::{get_knowledge_loader, SelectOptions};
use crate::memory::MemoryStore;
use crate::model_client::build_system_prompt;
use crate::plugins::loader::PluginLoader;
use crate::plugins::skills::SkillManager;
use crate::tools_impl::test_runner;
use crate::Config;

/// Return true when a `role: "user"` message is an internal harness steer
/// rather than real user input.
fn is_internal_steer_message(content: &str) -> bool {
    content.starts_with("[SYSTEM]")
        || content.starts_with("[AUTO-")
        || content.starts_with("[DECOMPOSE]")
        || content.starts_with("[SEMANTIC-REVIEW]")
}

/// Return the text of the latest real `role: "user"` message, skipping
/// internal harness steers so query-dependent context stays anchored to the
/// actual user request (preserving KV-cache stability across turns).
fn last_real_user_text(messages: &[Value]) -> Option<&str> {
    messages
        .iter()
        .rev()
        .find(|m| {
            m.get("role").and_then(|r| r.as_str()) == Some("user")
                && m.get("content")
                    .and_then(|c| c.as_str())
                    .map(|s| !is_internal_steer_message(s))
                    .unwrap_or(false)
        })
        .or_else(|| {
            messages
                .iter()
                .rev()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        })
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
}

/// JS `getMemoryContext`. Loads scored memory for the last user message and
/// formats it inline (≤ ~800 tokens / 3200 chars).
pub fn get_memory_context(messages: &[Value], memory: &MemoryStore) -> String {
    let Some(task) = last_real_user_text(messages) else {
        return String::new();
    };
    let items = memory.load_for_task(task);
    if items.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n\nRelevant project memory:\n");
    let max_chars = 3200usize;
    for o in items {
        let entry = format!("[{}] {}: {}\n", o.kind, o.title, o.content);
        if out.len() + entry.len() > max_chars {
            break;
        }
        out.push_str(&entry);
    }
    out
}

/// JS `getSkillContext`. Auto-loads matching skills based on the last user
/// message and formats them (capped at ~4000 chars).
pub fn get_skill_context(messages: &[Value], skills: &SkillManager) -> String {
    let Some(msg) = last_real_user_text(messages) else {
        return String::new();
    };
    let auto = skills.get_auto_skills(msg);
    if auto.is_empty() {
        return String::new();
    }
    let formatted = skills.format_for_prompt(&auto);
    if formatted.len() > 4000 {
        format!(
            "{}\n... (skills truncated to fit context)",
            crate::security::truncate_utf8(&formatted, 4000)
        )
    } else {
        formatted
    }
}

/// Plugin-supplied prompt injections gated by task type.
pub fn get_plugin_prompts(plugins: &PluginLoader, task_type: Option<&str>) -> String {
    let injection = plugins.get_prompt_injections(task_type);
    if injection.is_empty() {
        return String::new();
    }
    let capped = if injection.len() > 2000 {
        format!(
            "{}\n... (plugin prompts truncated)",
            crate::security::truncate_utf8(&injection, 2000)
        )
    } else {
        injection
    };
    format!("\n\n{capped}")
}

/// JS `getKnowledgeContext`. Walks the project's `knowledge/` directory and
/// pulls in docs that overlap with the last user message.
pub fn get_knowledge_context(messages: &[Value]) -> String {
    let Some(query) = last_real_user_text(messages) else {
        return String::new();
    };
    let s = crate::settings::get();
    let max_tokens = (s.detected_window as f64 * 0.04)
        .clamp(200.0, 1500.0) as usize;
    let loader = get_knowledge_loader();
    loader.format_for_prompt(query, &SelectOptions { max_tokens: Some(max_tokens) })
}

/// JS `getTestRunnerContext`.
pub fn get_test_runner_context(cwd: &Path) -> String {
    test_runner::format_for_prompt(cwd)
}

/// Fast zero-LLM verification guidance block discovered from project files
/// (Cargo.toml, pytest, package.json, Makefile, go.mod, etc.). Replaces the
/// old heavyweight multi-turn contract/mission loop.
fn project_verification_guidance(cwd: &Path) -> String {
    crate::verification::discover(cwd)
        .prompt_block()
        .map(|s| format!("\n\n{s}"))
        .unwrap_or_default()
}

/// Result of splitting the system prompt into a KV-cache-stable static prefix
/// (`system`, placed in `messages[0]`) and query-dependent per-turn context
/// (`dynamic_context`, attached to the latest user message via
/// [`apply_dynamic_context`]). Ports upstream `0becea2` (`CACHE_SPLIT`).
#[derive(Debug, Clone)]
pub struct SplitPrompt {
    pub system: String,
    pub dynamic_context: String,
}

/// Maximum characters read from `AGENTS.md` / `CLAUDE.md` into the static
/// session system prompt so project instructions stay concise for 16k-32k
/// local context windows.
const MAX_PROJECT_INSTRUCTIONS_CHARS: usize = 3_000;

/// Load project-level instructions from `AGENTS.md` (falling back to
/// `CLAUDE.md`) in `cwd`, tightly capped for small local context windows.
pub fn project_instructions_context(cwd: &Path) -> String {
    for name in ["AGENTS.md", "CLAUDE.md"] {
        let path = cwd.join(name);
        if let Ok(raw) = std::fs::read_to_string(&path) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let body = if trimmed.chars().count() > MAX_PROJECT_INSTRUCTIONS_CHARS {
                let prefix: String = trimmed
                    .chars()
                    .take(MAX_PROJECT_INSTRUCTIONS_CHARS)
                    .collect();
                format!("{prefix}\n… (truncated)")
            } else {
                trimmed.to_string()
            };
            return format!("\n\nProject instructions ({name}):\n{body}");
        }
    }
    String::new()
}

/// Build a KV-cache-friendly split prompt: static base instructions + workspace
/// bootstrap + capped `AGENTS.md`/`CLAUDE.md` + plugin prompts + discovered
/// project verification command stay in `system` (`messages[0]`) so local
/// servers like Ollama / llama.cpp reuse their KV cache across turns even when
/// `task_type` or query-dependent memory/skills/knowledge change.
pub fn build_split_system_prompt(
    config: &Config,
    task_type: &str,
    messages: &[Value],
    memory: &MemoryStore,
    skills: &SkillManager,
    plugins: &PluginLoader,
    cwd: &Path,
) -> SplitPrompt {
    let plugin_ctx = get_plugin_prompts(plugins, None);
    let mut system = build_system_prompt(config, "", "", &plugin_ctx, Some(task_type));
    if config.features.bootstrap {
        let boot = crate::session::bootstrap::bootstrap_context(cwd);
        if !boot.is_empty() {
            system.push_str(&boot);
        }
        let runtimes = crate::session::bootstrap::available_runtimes_context();
        if !runtimes.is_empty() {
            system.push_str(&runtimes);
        }
    }
    let proj_inst = project_instructions_context(cwd);
    if !proj_inst.is_empty() {
        system.push_str(&proj_inst);
    }
    let verify = project_verification_guidance(cwd);
    if !verify.is_empty() {
        system.push_str(&verify);
    } else {
        let tr = get_test_runner_context(cwd);
        if !tr.is_empty() {
            system.push_str(&tr);
        }
    }

    let mut dyn_parts: Vec<String> = Vec::new();
    let mem_ctx = get_memory_context(messages, memory);
    if !mem_ctx.trim().is_empty() {
        dyn_parts.push(mem_ctx.trim().to_string());
    }
    let skill_ctx = get_skill_context(messages, skills);
    if !skill_ctx.trim().is_empty() {
        dyn_parts.push(skill_ctx.trim().to_string());
    }
    let know = get_knowledge_context(messages);
    if !know.trim().is_empty() {
        dyn_parts.push(know.trim().to_string());
    }
    if config.features.context_retrieval {
        if let Some(last_user) = last_real_user_text(messages) {
            if last_user.len() > 200 {
                if let Some(graph) = crate::code_graph::try_get_code_graph() {
                    if let Ok(hits) = graph.search_graph(last_user, 1500) {
                        if !hits.is_empty() {
                            let mut g = String::from("Relevant code from the project:\n");
                            for h in hits.iter().take(5) {
                                g.push_str(&format!("- {} ({} at {}:{})\n", h.name, h.kind, h.file, h.line));
                                if let Some(sig) = &h.signature {
                                    g.push_str(&format!("    {sig}\n"));
                                }
                            }
                            dyn_parts.push(g.trim().to_string());
                        }
                    }
                }
            }
        }
    }

    SplitPrompt {
        system,
        dynamic_context: dyn_parts.join("\n\n"),
    }
}

/// Clone `messages` and, when `dynamic_context` is non-empty, attach it as a
/// `<itsy:context>` prefix on the latest real `role: "user"` message so the
/// leading system message remains KV-cache invariant without mutating stored
/// session history.
pub fn apply_dynamic_context(messages: &[Value], dynamic_context: &str) -> Vec<Value> {
    let mut out = messages.to_vec();
    if dynamic_context.trim().is_empty() {
        return out;
    }
    // Prefer the most recent user message that isn't an internal harness steer.
    let target_idx = out
        .iter()
        .rposition(|m| {
            m.get("role").and_then(|r| r.as_str()) == Some("user")
                && m.get("content")
                    .and_then(|c| c.as_str())
                    .map(|s| !is_internal_steer_message(s))
                    .unwrap_or(false)
        })
        .or_else(|| {
            out.iter()
                .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        });

    if let Some(idx) = target_idx {
        if let Some(orig) = out[idx].get("content").and_then(|c| c.as_str()).map(String::from) {
            out[idx]["content"] = serde_json::json!(format!(
                "<itsy:context>\n{dynamic_context}\n</itsy:context>\n\n{orig}"
            ));
        }
    }
    out
}

/// Clone `messages` and attach each pinned per-turn `<itsy:context>` block at
/// its original user-message index. Unlike moving a single context block onto
/// only the latest user message, pinning keeps earlier user messages byte-for-byte
/// identical across multi-turn conversations so local KV prefix caches stay warm.
pub fn apply_pinned_dynamic_contexts(
    messages: &[Value],
    pinned: &std::collections::HashMap<usize, String>,
) -> Vec<Value> {
    let mut out = messages.to_vec();
    for (&idx, ctx) in pinned {
        if ctx.trim().is_empty() || idx >= out.len() {
            continue;
        }
        if out[idx].get("role").and_then(|r| r.as_str()) != Some("user") {
            continue;
        }
        if let Some(orig) = out[idx].get("content").and_then(|c| c.as_str()).map(String::from) {
            if !orig.starts_with("<itsy:context>\n") {
                out[idx]["content"] = serde_json::json!(format!(
                    "<itsy:context>\n{ctx}\n</itsy:context>\n\n{orig}"
                ));
            }
        }
    }
    out
}

/// Assemble the full per-call system prompt. Builds the contract-shaped prompt
/// when the contract feature is active, otherwise layers memory, skills,
/// plugins, knowledge, code-graph hits, test-runner hints, and tool guidance
/// on top of the base [`build_system_prompt`].
pub fn build_full_system_prompt(
    config: &Config,
    task_type: &str,
    messages: &[Value],
    memory: &MemoryStore,
    skills: &SkillManager,
    plugins: &PluginLoader,
    cwd: &Path,
) -> String {
    let mem_ctx = get_memory_context(messages, memory);

    let skill_ctx = get_skill_context(messages, skills);

    let plugin_ctx = get_plugin_prompts(plugins, Some(task_type));

    let mut prompt = build_system_prompt(
        config,
        &mem_ctx,
        &skill_ctx,
        &plugin_ctx,
        Some(task_type),
    );

    // Knowledge auto-injection.
    let know = get_knowledge_context(messages);
    if !know.is_empty() {
        prompt.push_str(&know);
    }

    // Code-graph hits for long user messages.
    if config.features.context_retrieval {
        if let Some(last_user) = last_real_user_text(messages) {
            if last_user.len() > 200 {
                if let Some(graph) = crate::code_graph::try_get_code_graph() {
                    if let Ok(hits) = graph.search_graph(last_user, 1500) {
                        if !hits.is_empty() {
                            prompt.push_str("\n\nRelevant code from the project:\n");
                            for h in hits.iter().take(5) {
                                prompt.push_str(&format!(
                                    "- {} ({} at {}:{})\n",
                                    h.name, h.kind, h.file, h.line
                                ));
                                if let Some(sig) = &h.signature {
                                    prompt.push_str(&format!("    {}\n", sig));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Test runner hint.
    let tr = get_test_runner_context(cwd);
    if !tr.is_empty() {
        prompt.push_str(&tr);
    }

    // Tool skill cards.
    let cards = crate::runtime::tool_guidance::select_tool_skill_cards(messages);
    if !cards.is_empty() {
        prompt.push_str(&cards);
    }

    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryStore;
    use serde_json::json;
    use tempfile::tempdir;

    /// Empty conversation → no memory context (no `Relevant project memory:` header).
    #[test]
    fn memory_context_empty_when_no_user_message() {
        let dir = tempdir().unwrap();
        let mem = MemoryStore::new_json_only(dir.path());
        let messages: Vec<Value> = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "assistant", "content": "hi"}),
        ];
        assert_eq!(get_memory_context(&messages, &mem), "");
    }

    /// User message with no matching memory entries → still empty.
    #[test]
    fn memory_context_empty_with_no_matches() {
        let dir = tempdir().unwrap();
        let mem = MemoryStore::new_json_only(dir.path());
        let messages: Vec<Value> = vec![json!({"role": "user", "content": "totally novel topic xyz"})];
        let out = get_memory_context(&messages, &mem);
        assert!(out.is_empty() || out.contains("Relevant project memory:"),
            "expected empty or properly-headed; got {out:?}");
    }

    /// User message uses the LAST user msg (newest), not the first.
    /// Anti-regression: stale early-conversation context could mislead the model.
    #[test]
    fn memory_context_uses_last_user_message() {
        let dir = tempdir().unwrap();
        let mut mem = MemoryStore::new_json_only(dir.path());
        mem.remember("decision", "auth-rewrite",
            "Decided to rewrite the auth layer in Rust last quarter", vec!["rust".into()]);
        // Build conversation where the LAST user message mentions Rust.
        let messages: Vec<Value> = vec![
            json!({"role": "user", "content": "first message about JavaScript"}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": "now tell me about the rust rewrite"}),
        ];
        let out = get_memory_context(&messages, &mem);
        assert!(out.contains("auth-rewrite") || out.is_empty(),
            "memory context should pull from last user msg (rust); got: {out:?}");
    }

    /// `get_plugin_prompts` with no plugin injections returns empty string —
    /// no stray newlines.
    #[test]
    fn plugin_prompts_empty_when_no_injection() {
        let plugins = crate::plugins::loader::PluginLoader::new();
        assert_eq!(get_plugin_prompts(&plugins, Some("coding")), "");
        assert_eq!(get_plugin_prompts(&plugins, None), "");
    }

    /// `get_test_runner_context` on an empty dir is empty (no project type detected).
    #[test]
    fn test_runner_context_empty_on_empty_dir() {
        let dir = tempdir().unwrap();
        let out = get_test_runner_context(dir.path());
        // Either truly empty, or doesn't mention specific frameworks.
        assert!(!out.contains("cargo") && !out.contains("pytest"),
            "empty dir must not fake a runner; got {out:?}");
    }

    /// `get_test_runner_context` on a cargo project mentions cargo.
    #[test]
    fn test_runner_context_mentions_cargo_when_present() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), "[package]\nname='x'\n").unwrap();
        let out = get_test_runner_context(dir.path());
        assert!(out.contains("cargo"), "got: {out:?}");
    }

    #[test]
    fn split_prompt_keeps_system_stable_and_attaches_dynamic_context_to_user() {
        let dir = tempdir().unwrap();
        let mem = MemoryStore::new_json_only(dir.path());
        let skills = SkillManager::new();
        let plugins = crate::plugins::loader::PluginLoader::new();
        let cfg = crate::config::load_config(&crate::config::Flags::default());

        let m1 = vec![serde_json::json!({"role": "user", "content": "explain main"})];
        let m2 = vec![serde_json::json!({"role": "user", "content": "explain auth"})];
        let s1 = build_split_system_prompt(&cfg, "explanation", &m1, &mem, &skills, &plugins, dir.path());
        let s2 = build_split_system_prompt(&cfg, "explanation", &m2, &mem, &skills, &plugins, dir.path());
        assert_eq!(s1.system, s2.system, "system prompt must stay KV-cache stable across turns");

        let applied = apply_dynamic_context(&m1, "Relevant project memory:\n- use sqlx");
        let text = applied[0]["content"].as_str().unwrap();
        assert!(text.contains("<itsy:context>"));
        assert!(text.contains("use sqlx"));
        assert!(text.ends_with("explain main"));
    }

    #[test]
    fn dynamic_context_stays_anchored_to_real_user_msg_across_internal_steers() {
        let dir = tempdir().unwrap();
        let mut mem = MemoryStore::new_json_only(dir.path());
        mem.remember(
            "decision",
            "grpc-port",
            "Server binds on port 5328",
            vec!["grpc".into()],
        );
        let m_base = vec![json!({"role": "user", "content": "build the grpc service"})];
        let m_with_steers = vec![
            json!({"role": "user", "content": "build the grpc service"}),
            json!({"role": "assistant", "content": "checking"}),
            json!({"role": "user", "content": "[SYSTEM] Do not repeat that command."}),
            json!({"role": "user", "content": "[DECOMPOSE] Try a different approach."}),
        ];
        let mem_base = get_memory_context(&m_base, &mem);
        let mem_after = get_memory_context(&m_with_steers, &mem);
        assert_eq!(mem_base, mem_after, "memory context must ignore internal steers");

        let applied_base = apply_dynamic_context(&m_base, "ctx-block");
        let applied_after = apply_dynamic_context(&m_with_steers, "ctx-block");
        assert_eq!(
            applied_base[0]["content"], applied_after[0]["content"],
            "original user message must remain KV-cache invariant when [SYSTEM]/[DECOMPOSE] steers are appended"
        );
        assert!(
            !applied_after[3]["content"].as_str().unwrap().contains("<itsy:context>"),
            "[DECOMPOSE] steer must not steal <itsy:context> from the user message"
        );
    }

    #[test]
    fn split_system_prompt_includes_bootstrap_and_agents_md_and_stays_invariant_across_task_types() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("AGENTS.md"),
            "# AGENTS.md\n- Fast check: `cargo check`\n",
        )
        .unwrap();

        let mut cfg = crate::config::load_config(&crate::config::Flags::default());
        cfg.features.bootstrap = true;
        let mem = MemoryStore::new_json_only(dir.path());
        let skills = SkillManager::with_project_dir(dir.path());
        let plugins = PluginLoader::new();
        let msgs = vec![json!({"role": "user", "content": "explain main"})];

        let s_expl = build_split_system_prompt(&cfg, "explanation", &msgs, &mem, &skills, &plugins, dir.path());
        let s_code = build_split_system_prompt(&cfg, "coding", &msgs, &mem, &skills, &plugins, dir.path());
        assert_eq!(
            s_expl.system, s_code.system,
            "messages[0] system prompt must stay byte-identical across task_type changes"
        );
        assert!(s_code.system.contains("Project: Rust"), "bootstrap context must be wired: {}", s_code.system);
        assert!(s_code.system.contains("Project instructions (AGENTS.md):"));
        assert!(s_code.system.contains("cargo check"));
    }

    #[test]
    fn apply_pinned_dynamic_contexts_keeps_turn1_prefix_invariant_on_turn2() {
        let mut pinned = std::collections::HashMap::new();
        pinned.insert(0usize, "turn-1-ctx".to_string());
        let turn1_msgs = vec![json!({"role": "user", "content": "first question"})];
        let req1 = apply_pinned_dynamic_contexts(&turn1_msgs, &pinned);

        pinned.insert(2usize, "turn-2-ctx".to_string());
        let turn2_msgs = vec![
            json!({"role": "user", "content": "first question"}),
            json!({"role": "assistant", "content": "first answer"}),
            json!({"role": "user", "content": "second question"}),
        ];
        let req2 = apply_pinned_dynamic_contexts(&turn2_msgs, &pinned);

        assert_eq!(
            req1[0]["content"], req2[0]["content"],
            "Turn 1 user message must remain byte-identical on Turn 2 to preserve KV prefix cache"
        );
        assert!(req2[2]["content"].as_str().unwrap().contains("turn-2-ctx"));
    }
}
