//! Agent loop state machine — `TurnState` + guard methods.
//!
//! Contains [`handle_turn`] (the main agent loop), [`TurnState`] (per-turn
//! counters), and [`AgentSession`] (the session compartment structs).
//! Everything here is bin-independent and lives in the library crate.

use std::path::PathBuf;
use std::sync::Arc;
use std::collections::{HashMap, HashSet};

use serde_json::Value;
use serde_json::json;
use crate::config::{Config, Flags};
use crate::fullscreen::Fullscreen;
use crate::governor::{ToolScorer, VerificationHistory};
use crate::governor::early_stop::EarlyStopDetector;
use crate::memory::MemoryStore;
use crate::plugins::loader::PluginLoader;
use crate::plugins::skills::SkillManager;
use crate::session::persistence::SessionStore;
use crate::session::snapshot::SnapshotManager;
use crate::session::file_state::FileStateTracker;
use crate::session::tokens::TokenTracker;
use crate::token_monitor::TokenMonitor;
use crate::tools_impl::read_tracker::ReadTracker;
use crate::trace_recorder::TraceRecorder;
use crate::mcp_bridge::McpBridge;


// ── Agent session: shared per-process state ──────────────────────────────────

/// Immutable after startup — no lock required.
pub struct AgentSessionReadOnly {
    pub flags: Flags,
    pub cwd: PathBuf,
    pub mcp_bridge: Arc<McpBridge>,
}

/// Read-mostly state behind an `RwLock`.
pub struct AgentSessionShared {
    pub config: Config,
    pub memory: Arc<parking_lot::Mutex<MemoryStore>>,
    pub skills: SkillManager,
    pub plugins: PluginLoader,
    pub tokens: TokenTracker,
    pub token_monitor: TokenMonitor,
    pub sessions: SessionStore,
    pub read_tracker: Arc<ReadTracker>,
    pub file_state: Arc<FileStateTracker>,
}

/// Frequently-written state behind a single `Mutex`.
pub struct AgentSessionMutable {
    pub history: Vec<Value>,
    pub scorer: ToolScorer,
    pub verification: VerificationHistory,
    pub early_stop: EarlyStopDetector,
    pub trace: TraceRecorder,
    pub current_tool_category: Option<String>,
    pub fullscreen: Option<Arc<Fullscreen>>,
    pub tool_repeat_counts: HashMap<String, u32>,
    pub mutated_paths: HashSet<String>,
    pub bash_loop_keys: HashSet<String>,
    pub readonly_turn_count: u32,
    pub total_mutating_calls: u32,
    pub snapshot_manager: Arc<SnapshotManager>,
}

impl AgentSessionMutable {
    /// After a successful mutating tool call, retire the bash-loop tracking
    /// keys: drain `bash_loop_keys` and remove each of those keys from
    /// `tool_repeat_counts` so the next identical bash invocation isn't
    /// instantly flagged as a stuck loop. Both maps are mutated in place;
    /// this used to be implemented against a discarded clone (bug #3).
    pub fn reset_bash_loop_after_mutation(&mut self) {
        let keys: Vec<String> = self.bash_loop_keys.drain().collect();
        for k in keys {
            self.tool_repeat_counts.remove(&k);
        }
    }

    /// After a successful mutating `bash` command (e.g. `cat > file`, `mv`,
    /// `sed -i`), clear repeat counts for *other* bash commands so subsequent
    /// rebuild/test commands aren't falsely flagged as loops after the workspace
    /// changed — while preserving `except_key`'s own repeat count so a repeating
    /// mutating bash command can never clear its own loop counter.
    pub fn reset_other_bash_loop_keys(&mut self, except_key: &str) {
        let to_clear: Vec<String> = self
            .bash_loop_keys
            .iter()
            .filter(|k| k.as_str() != except_key)
            .cloned()
            .collect();
        for k in to_clear {
            self.bash_loop_keys.remove(&k);
            self.tool_repeat_counts.remove(&k);
        }
    }
}

/// Remove consecutive trailing `[LOOP DETECTED]` assistant+tool exchanges from
/// `history` so the model isn't staring at 3–6 copies of its own rejected call
/// (which creates a strong in-context repetition attractor on small models).
pub fn prune_trailing_loop_blocks(history: &mut Vec<Value>) -> usize {
    let mut removed = 0usize;
    loop {
        // Walk past trailing `[LOOP DETECTED]` tool replies back to their
        // preceding assistant message.
        let mut idx = history.len();
        let mut saw_loop_tool = false;
        while idx > 0 {
            let m = &history[idx - 1];
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            if role == "tool" && content.contains("[LOOP DETECTED]") {
                saw_loop_tool = true;
                idx -= 1;
            } else {
                break;
            }
        }
        if !saw_loop_tool || idx == 0 {
            break;
        }
        let is_assistant = history[idx - 1]
            .get("role")
            .and_then(|v| v.as_str())
            == Some("assistant");
        if !is_assistant {
            break;
        }
        history.truncate(idx - 1);
        removed += 1;
    }
    removed
}

/// Stable repeat-detection key for a `(tool_name, args)` pair.
pub fn tool_repeat_key(name: &str, args: &Value) -> String {
    use sha2::{Digest, Sha256};
    let args_str = serde_json::to_string(args).unwrap_or_default();
    let key = format!("{}{}", name, args_str);
    let mut h = Sha256::new();
    h.update(key.as_bytes());
    let hash = format!("{:x}", h.finalize());
    format!("__tool_repeat_{}", &hash[..16])
}

/// Bundle of state that lives across user turns within a single agent run.
pub struct AgentSession {
    pub ro: AgentSessionReadOnly,
    pub shared: parking_lot::RwLock<AgentSessionShared>,
    pub mutable: parking_lot::Mutex<AgentSessionMutable>,
}

/// Action a guard can take when it fires.
#[derive(Debug)]
pub enum GuardAction {
    /// Inject a system message and continue the inner loop.
    Inject { message: String },
    /// Skip the current tool call without breaking the loop.
    Skip,
    /// Break out of the inner tool-batch loop.
    Break,
    /// Break out of the outer turn loop.
    Stop,
}

/// Per-turn mutable state.
///
/// Created at the start of every [`handle_turn`] call and dropped at the end.
/// Session-scoped counters (e.g. `tool_repeat_counts`, `readonly_turn_count`)
/// stay on [`AgentSession`].
pub struct TurnState {
    // ── config ──────────────────────────────────────────────────
    pub user_msg: String,
    pub augmented: String,
    pub task_type: &'static str,
    pub current_category: Option<String>,

    // ── counters ────────────────────────────────────────────────
    pub tool_calls_this_turn: u32,
    pub max_tool_calls: u32,
    pub consecutive_blocks: u32,
    pub last_prompt_tokens: u64,
    pub force_disable_thinking: bool,
    /// Consecutive turns whose thinking stream hit the budget cap and had to
    /// be aborted + retried with thinking disabled.
    pub consecutive_thinking_aborts: u32,
    /// Remaining turns during which thinking stays paused after repeated
    /// back-to-back thinking-budget overflows (avoids burning 18–25s per turn
    /// aborting thinking 5+ times in a row).
    pub thinking_cooldown_turns: u32,
    /// One-shot elevated temperature on stuck/loop recovery turns to shatter
    /// greedy repetition attractors on small local models.
    pub recovery_temp: Option<f64>,
    pub had_mutating_call: bool,
    pub empty_retry_injected: bool,

    // ── tracking ────────────────────────────────────────────────
    pub edited_files: Vec<String>,
    pub improvement_attempts: HashMap<String, u32>,
    pub per_turn_repeats: HashMap<String, u32>,
    pub per_turn_write_seen: HashSet<String>,
    pub recent_tool_failures: HashMap<String, u32>,

    /// Last few model-response signatures (content + tool-call sequence)
    /// to detect period 1..=4 repeating cycles.
    pub recent_response_sigs: std::collections::VecDeque<u64>,
    /// Parallel ring buffer storing the `tool_repeat_key`s emitted on each
    /// recent turn so detected cycles can ban their exact constituent commands
    /// until a real file edit succeeds.
    pub recent_response_keys: std::collections::VecDeque<Vec<String>>,
    /// Tool-call keys banned after being caught in a repeating cycle; cleared
    /// only when a real file-editing tool succeeds.
    pub blocked_cycle_keys: HashSet<String>,
}

impl TurnState {
    /// Create initial state for a new turn.
    pub fn new(user_msg: String, task_type: &'static str, stage2_category: Option<String>, max_tool_calls: u32) -> Self {
        Self {
            augmented: user_msg.clone(),
            user_msg,
            task_type,
            current_category: stage2_category,
            tool_calls_this_turn: 0,
            max_tool_calls,
            consecutive_blocks: 0,
            last_prompt_tokens: 0,
            force_disable_thinking: false,
            consecutive_thinking_aborts: 0,
            thinking_cooldown_turns: 0,
            recovery_temp: None,
            had_mutating_call: false,
            empty_retry_injected: false,
            edited_files: Vec::new(),
            improvement_attempts: HashMap::new(),
            per_turn_repeats: HashMap::new(),
            per_turn_write_seen: HashSet::new(),
            recent_tool_failures: HashMap::new(),
            recent_response_sigs: std::collections::VecDeque::with_capacity(12),
            recent_response_keys: std::collections::VecDeque::with_capacity(12),
            blocked_cycle_keys: HashSet::new(),
        }
    }

    /// Track whether a thinking-enabled request overflowed its budget and had
    /// to abort+retry. After 2 consecutive thinking overflows, pause thinking
    /// for 3 turns (returning `true` when the cooldown engages) so the model
    /// doesn't burn 20s per turn aborting thinking repeatedly.
    pub fn record_thinking_outcome(&mut self, aborted: bool, thinking_was_enabled: bool) -> bool {
        if aborted {
            self.consecutive_thinking_aborts += 1;
            if self.consecutive_thinking_aborts >= 2 {
                self.consecutive_thinking_aborts = 0;
                self.thinking_cooldown_turns = 3;
                return true;
            }
        } else if thinking_was_enabled {
            self.consecutive_thinking_aborts = 0;
        }
        false
    }

    /// Clear cycle tracking and banned cycle keys after a real file edit succeeds.
    pub fn clear_cycle_state_after_file_edit(&mut self) {
        self.recent_response_sigs.clear();
        self.recent_response_keys.clear();
        self.blocked_cycle_keys.clear();
        self.thinking_cooldown_turns = 0;
        self.consecutive_thinking_aborts = 0;
    }

    /// Record a model response signature and detect either a period-1 repeat
    /// (3 identical responses in a row: `A, A, A`) or a multi-step periodic
    /// cycle of length 2..=4 repeated twice back-to-back (`A, B, A, B`,
    /// `A, B, C, A, B, C`, or `A, B, C, D, A, B, C, D`).
    ///
    /// When tool calls are present, only the tool names + arguments are hashed
    /// so cosmetic prose chatter ("Let me try again") does not mask identical
    /// tool-call cycles. Returns `Some(period)` when a cycle is detected.
    pub fn note_response_and_detect_cycle(
        &mut self,
        content: &str,
        tool_calls: &[Value],
    ) -> Option<usize> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut turn_keys: Vec<String> = Vec::new();
        if tool_calls.is_empty() {
            0u8.hash(&mut h);
            content.trim().hash(&mut h);
        } else {
            1u8.hash(&mut h);
            for tc in tool_calls {
                let n = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
                let a = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("");
                n.hash(&mut h);
                a.hash(&mut h);
                if let Ok(parsed) = serde_json::from_str::<Value>(a) {
                    turn_keys.push(tool_repeat_key(n, &parsed));
                }
            }
        }
        let sig = h.finish();
        const MAX_WINDOW: usize = 12;
        self.recent_response_sigs.push_back(sig);
        self.recent_response_keys.push_back(turn_keys);
        while self.recent_response_sigs.len() > MAX_WINDOW {
            self.recent_response_sigs.pop_front();
        }
        while self.recent_response_keys.len() > MAX_WINDOW {
            self.recent_response_keys.pop_front();
        }
        let len = self.recent_response_sigs.len();
        let mut detected: Option<usize> = None;
        // Period 1: 3 identical responses in a row (A, A, A).
        if len >= 3
            && self.recent_response_sigs[len - 1] == sig
            && self.recent_response_sigs[len - 2] == sig
            && self.recent_response_sigs[len - 3] == sig
        {
            detected = Some(1);
        } else {
            // Periods 2..=4: 2 identical consecutive cycles (e.g. A, B, C, A, B, C).
            for p in 2..=4usize {
                if len >= p * 2 {
                    let first_start = len - p * 2;
                    let second_start = len - p;
                    if (0..p).all(|i| {
                        self.recent_response_sigs[first_start + i]
                            == self.recent_response_sigs[second_start + i]
                    }) {
                        detected = Some(p);
                        break;
                    }
                }
            }
        }
        if let Some(p) = detected {
            let start = self.recent_response_keys.len().saturating_sub(p);
            for keys in self.recent_response_keys.iter().skip(start) {
                for k in keys {
                    self.blocked_cycle_keys.insert(k.clone());
                }
            }
        }
        detected
    }

    /// Record a model response signature and report whether the agent is stuck
    /// in a repeating response/tool cycle.
    pub fn note_response_and_check_stuck(
        &mut self,
        content: &str,
        tool_calls: &[Value],
    ) -> bool {
        self.note_response_and_detect_cycle(content, tool_calls).is_some()
    }

    /// Check tool call names for validity. Returns `GuardAction::Inject` when
    /// one or more tool calls have empty or unknown names, with retry budget.
    pub fn check_quality_monitor(
        &mut self,
        tool_calls: &[Value],
        known: &[&str],
        history: &mut Vec<Value>,
    ) -> Option<GuardAction> {
        let bad: Vec<(String, String)> = tool_calls
            .iter()
            .filter_map(|tc| {
                let name = tc
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if name.is_empty() || !known.contains(&name) {
                    Some((id.to_string(), name.to_string()))
                } else {
                    None
                }
            })
            .collect();

        if bad.is_empty() {
            return None;
        }

        let n = *self.per_turn_repeats
            .entry("__quality_correction".into())
            .and_modify(|n| *n += 1)
            .or_insert(1);
        if n > 2 {
            return None;
        }

        let tool_list = known.join(", ");
        // Emit a `role: "tool"` reply for EVERY call in the assistant batch so
        // valid sibling tool_call_ids are never orphaned before the user steer
        // (which causes HTTP 400 on strict OpenAI / Anthropic / Jinja servers).
        for tc in tool_calls {
            let name = tc
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let reply = if name.is_empty() {
                format!("Error: tool name is empty. Available tools: {tool_list}.")
            } else if !known.contains(&name) {
                format!(
                    "Error: `{name}` is not a valid tool. Available tools: {tool_list}."
                )
            } else {
                "Skipped: another tool call in this batch had an invalid tool name; re-issue valid calls together.".to_string()
            };
            history.push(json!({"role": "tool", "tool_call_id": id, "content": reply}));
        }
        history.push(json!({
            "role": "user",
            "content": format!(
                "[SYSTEM] One or more tool calls used an invalid tool name. \
                 Call tools by their exact name. Available: {tool_list}."
            ),
        }));

        Some(GuardAction::Inject {
            message: format!("{} invalid tool name(s) — steering ({n}/2)", bad.len()),
        })
    }

    /// Skip duplicate idempotent-write tool calls (`memory_remember`,
    /// `memory_forget`) when called with identical arguments within the same turn.
    pub fn check_idempotent_write(
        &mut self,
        name: &str,
        args: &Value,
        id: &str,
        history: &mut Vec<Value>,
    ) -> Option<GuardAction> {
        const TOOLS: &[&str] = &["memory_remember", "memory_forget"];
        if !TOOLS.contains(&name) {
            return None;
        }
        let write_key = crate::tools_impl::dedup::idempotent_write_key(name, args);
        if self.per_turn_write_seen.insert(write_key) {
            return None; // First time — allow.
        }
        // Duplicate — skip.
        let skip_msg = "[already stored this turn — identical call skipped]".to_string();
        history.push(json!({
            "role": "tool",
            "tool_call_id": id,
            "content": serde_json::to_string(&json!({"result": skip_msg})).unwrap_or_default(),
        }));
        Some(GuardAction::Skip)
    }

    /// Check if the model has spent too many consecutive tool-call batches without
    /// making any file mutations. Injects a nudge to stop reading and start editing.
    pub fn check_no_progress(
        &mut self,
        batch_had_mutating: bool,
        batch_had_active_bash: bool,
        batch_had_fresh_read: bool,
        session: &crate::runtime::agent_loop::AgentSession,
    ) -> Option<GuardAction> {
        if !batch_had_mutating && !batch_had_active_bash && !batch_had_fresh_read {
            let mut guard = session.mutable.lock();
            guard.readonly_turn_count += 1;
            let count = guard.readonly_turn_count;
            let total_mutations = guard.total_mutating_calls;
            // Allow normal multi-step exploration (10 consecutive read-only
            // batches) before nudging, now that stderr-redirected inspection
            // commands (`2>&1`, `2>/dev/null`) are accurately classified as read-only.
            let threshold = 10;
            if count >= threshold {
                guard.readonly_turn_count = 0;
                drop(guard);
                let content = if total_mutations == 0 {
                    format!(
                        "[SYSTEM] You have spent {} consecutive rounds on read-only inspection \
                         without making any changes. You likely have enough context to act now — \
                         make your next concrete edit or command directly.",
                        count
                    )
                } else {
                    format!(
                        "[SYSTEM] You have spent {} consecutive rounds on read-only checks \
                         without making further changes. If you have identified the remaining \
                         issue, apply the concrete fix now; if all work is already verified, \
                         stop calling tools and give your concise final summary.",
                        count
                    )
                };
                session.mutable.lock().history.push(json!({
                    "role": "user",
                    "content": content,
                }));
                let msg = if total_mutations == 0 {
                    format!("no-progress nudge: {count} read-only batches — pushing model to act")
                } else {
                    format!("no-progress nudge: {count} read-only checks after edits — prompting wrap-up")
                };
                return Some(GuardAction::Inject { message: msg });
            }
        } else {
            session.mutable.lock().readonly_turn_count = 0;
        }
        None
    }

    /// Check if the model has responded with text-only multiple consecutive times
    /// without calling any tool. Injects a nudge to force tool use.
    pub fn check_text_only_streak(
        &mut self,
        content_opt: Option<&str>,
        history: &mut Vec<Value>,
    ) -> Option<GuardAction> {
        let n = *self.per_turn_repeats
            .entry("__text_only_streak".into())
            .and_modify(|n| *n += 1)
            .or_insert(1);
        const MAX_STREAK: u32 = 3;
        const MAX_NUDGES: u32 = 2;
        if !(MAX_STREAK..MAX_STREAK + MAX_NUDGES).contains(&n)
            || self.current_category.as_deref() == Some("respond")
        {
            return None;
        }
        if let Some(content) = content_opt {
            history.push(json!({"role": "assistant", "content": content}));
        }
        let msg = "[SYSTEM] You have responded with text only multiple times without using tools. \
             Use a tool to make progress instead of describing what you plan to do.";
        history.push(json!({"role": "user", "content": msg}));
        Some(GuardAction::Inject {
            message: format!("text-only streak: {n} consecutive responses without tools — forcing tool use ({n})"),
        })
    }

    /// Check for identical-tool call loops. Returns `GuardAction::Inject` when
    /// the same tool with the same arguments has been called more than 2 times
    /// with no file edits in between.
    pub fn check_loop_detection(
        &mut self,
        name: &str,
        args: &Value,
        id: &str,
        session: &mut AgentSessionMutable,
    ) -> Option<GuardAction> {
        let history = &mut session.history;
        let tool_repeat_counts = &mut session.tool_repeat_counts;
        let mutated_paths = &mut session.mutated_paths;
        let bash_loop_keys = &mut session.bash_loop_keys;
        let repeat_key = tool_repeat_key(name, args);
        let max_repeats: u32 = 2;

        // If this exact call was already part of a detected dead cycle (and no
        // real file edit has occurred since), block it immediately so the model
        // cannot resume the same A -> B -> C cycle after recovery.
        if self.blocked_cycle_keys.contains(&repeat_key) {
            let msg = format!(
                "[LOOP DETECTED] `{name}` with these exact arguments was already part of \
                 a repeating cycle that made no progress. Do NOT re-run it — try a \
                 different command or edit files directly with read_and_patch/write_file."
            );
            history.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": serde_json::to_string(&json!({"result": msg})).unwrap_or_default(),
            }));
            return Some(GuardAction::Inject {
                message: format!("cycle-blocked: {name} re-entered a banned repeating cycle"),
            });
        }

        // If this is a read_file call to a path that was mutated since last read,
        // the file content has genuinely changed — reset the loop counter.
        if name == "read_file" {
            if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                if mutated_paths.remove(path) {
                    tool_repeat_counts.remove(&repeat_key);
                }
            }
        }

        // Track bash loop keys so they can be cleared after file-edit mutations.
        if name == "bash" {
            bash_loop_keys.insert(repeat_key.clone());
        }

        let n = tool_repeat_counts
            .entry(repeat_key)
            .and_modify(|n| *n += 1)
            .or_insert(1);
        if *n <= max_repeats {
            return None;
        }

        let msg = format!(
            "[LOOP DETECTED] You have called `{}` with these exact \
             arguments {} time(s) without editing any files in between. \
             The result will not change. Do NOT repeat this call — inspect \
             the actual error or source file, or make a concrete code change.",
            name, *n
        );
        history.push(json!({
            "role": "tool",
            "tool_call_id": id,
            "content": serde_json::to_string(&json!({"result": msg})).unwrap_or_default(),
        }));

        Some(GuardAction::Inject {
            message: format!("loop: {name} called {n} times with same arguments"),
        })
    }

    /// Check whether the outer turn loop should stop.
    pub fn should_stop(&self) -> bool {
        self.tool_calls_this_turn >= self.max_tool_calls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_mutable(cwd: &std::path::Path) -> AgentSessionMutable {
        AgentSessionMutable {
            history: Vec::new(),
            scorer: ToolScorer::new(),
            verification: VerificationHistory::default(),
            early_stop: EarlyStopDetector::new(),
            trace: TraceRecorder::new(cwd.to_path_buf()),
            current_tool_category: None,
            fullscreen: None,
            tool_repeat_counts: HashMap::new(),
            mutated_paths: HashSet::new(),
            bash_loop_keys: HashSet::new(),
            readonly_turn_count: 0,
            total_mutating_calls: 0,
            snapshot_manager: Arc::new(SnapshotManager::new(cwd.to_path_buf())),
        }
    }

    /// Bug #3 regression: the previous implementation cloned
    /// `tool_repeat_counts`, removed keys from the clone, and discarded it
    /// — so the next bash call would still see the old counter and trigger
    /// a false stuck-loop detection. The fix mutates the real maps; this
    /// test pins that behaviour.
    #[test]
    fn reset_bash_loop_actually_clears_counts() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());

        m.tool_repeat_counts.insert("bash:cargo test".into(), 4);
        m.tool_repeat_counts.insert("bash:ls".into(), 1);
        m.tool_repeat_counts.insert("read:foo.rs".into(), 2);
        m.bash_loop_keys.insert("bash:cargo test".into());
        m.bash_loop_keys.insert("bash:ls".into());

        m.reset_bash_loop_after_mutation();

        assert!(m.bash_loop_keys.is_empty(), "bash_loop_keys must be drained");
        assert!(!m.tool_repeat_counts.contains_key("bash:cargo test"),
            "bash counter must be removed (not just zeroed in a clone)");
        assert!(!m.tool_repeat_counts.contains_key("bash:ls"),
            "second bash counter must be removed");
        // Non-bash counters are untouched — only the tracked bash keys reset.
        assert_eq!(m.tool_repeat_counts.get("read:foo.rs").copied(), Some(2),
            "non-tracked counters must survive the reset");
    }

    /// Calling `reset_bash_loop_after_mutation` on empty state is a no-op
    /// and does not panic.
    #[test]
    fn reset_bash_loop_on_empty_is_noop() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());
        m.reset_bash_loop_after_mutation();
        assert!(m.bash_loop_keys.is_empty());
        assert!(m.tool_repeat_counts.is_empty());
    }

    #[test]
    fn reset_other_bash_loop_keys_preserves_self_and_clears_others() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());
        let build_key = tool_repeat_key("bash", &json!({"command": "python3 -m build"}));
        let write_key = tool_repeat_key("bash", &json!({"command": "cat > setup.py"}));

        m.tool_repeat_counts.insert(build_key.clone(), 2);
        m.tool_repeat_counts.insert(write_key.clone(), 2);
        m.bash_loop_keys.insert(build_key.clone());
        m.bash_loop_keys.insert(write_key.clone());

        m.reset_other_bash_loop_keys(&write_key);

        assert!(!m.tool_repeat_counts.contains_key(&build_key), "prior build counter must reset");
        assert!(!m.bash_loop_keys.contains(&build_key));
        assert_eq!(
            m.tool_repeat_counts.get(&write_key).copied(),
            Some(2),
            "mutating command must never clear its own repeat counter"
        );
        assert!(m.bash_loop_keys.contains(&write_key));
    }

    // ── TurnState::check_quality_monitor ───────────────────────────────────

    fn fresh_state() -> TurnState {
        TurnState::new("test".into(), "coding", None, 100)
    }

    /// Valid tool names produce no GuardAction.
    #[test]
    fn quality_monitor_accepts_known_tools() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let known = ["bash", "read_file", "write_file"];
        let calls = vec![json!({"id":"1","function":{"name":"bash","arguments":"{}"}})];
        assert!(s.check_quality_monitor(&calls, &known, &mut history).is_none());
        assert!(history.is_empty(), "no history mutation on valid calls");
    }

    /// An unknown tool name produces an Inject GuardAction and pushes a
    /// corrective tool message into history.
    #[test]
    fn quality_monitor_rejects_unknown_tool_with_inject() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let known = ["bash"];
        let calls = vec![json!({"id":"x","function":{"name":"frobnicate","arguments":"{}"}})];
        let action = s.check_quality_monitor(&calls, &known, &mut history);
        assert!(matches!(action, Some(GuardAction::Inject { .. })));
        assert_eq!(history.len(), 2, "must push 1 tool reply + 1 user nudge");
        // Tool reply mentions the bad tool name.
        let tool_msg = history[0]["content"].as_str().unwrap();
        assert!(tool_msg.contains("frobnicate"));
        assert!(tool_msg.contains("bash"), "must list valid tools");
    }

    /// Empty tool name is also flagged.
    #[test]
    fn quality_monitor_rejects_empty_tool_name() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let known = ["bash"];
        let calls = vec![json!({"id":"x","function":{"name":"","arguments":"{}"}})];
        let action = s.check_quality_monitor(&calls, &known, &mut history);
        assert!(matches!(action, Some(GuardAction::Inject { .. })));
        assert!(history[0]["content"].as_str().unwrap().contains("empty"));
    }

    /// After 2 corrections, the third invocation does NOT inject again
    /// (give up — the model is stuck).
    #[test]
    fn quality_monitor_gives_up_after_two_corrections() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let known = ["bash"];
        let bad = vec![json!({"id":"x","function":{"name":"xxx","arguments":"{}"}})];

        assert!(matches!(s.check_quality_monitor(&bad, &known, &mut history),
            Some(GuardAction::Inject { .. })));
        assert!(matches!(s.check_quality_monitor(&bad, &known, &mut history),
            Some(GuardAction::Inject { .. })));
        // Third time: no GuardAction.
        assert!(s.check_quality_monitor(&bad, &known, &mut history).is_none(),
            "third call must NOT keep nudging — model is hopelessly stuck");
    }

    /// Mixed batch (1 valid + 1 invalid tool call) must emit `role: "tool"`
    /// replies for BOTH tool_call_ids before pushing the user steer.
    #[test]
    fn quality_monitor_replies_to_all_tool_call_ids_in_mixed_batch() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let known = ["bash", "read_file"];
        let mixed = vec![
            json!({"id":"call_ok","function":{"name":"read_file","arguments":"{}"}}),
            json!({"id":"call_bad","function":{"name":"nonexistent","arguments":"{}"}}),
        ];
        let action = s.check_quality_monitor(&mixed, &known, &mut history);
        assert!(matches!(action, Some(GuardAction::Inject { .. })));
        assert_eq!(history.len(), 3, "expected 2 tool replies + 1 user steer");
        assert_eq!(history[0]["role"], "tool");
        assert_eq!(history[0]["tool_call_id"], "call_ok");
        assert_eq!(history[1]["role"], "tool");
        assert_eq!(history[1]["tool_call_id"], "call_bad");
        assert_eq!(history[2]["role"], "user");
    }

    // ── TurnState::check_idempotent_write ──────────────────────────────────

    /// Non-idempotent tools are NEVER skipped (bash, read_file, etc.).
    #[test]
    fn idempotent_check_passes_through_non_idempotent_tools() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let args = json!({"command": "ls"});
        assert!(s.check_idempotent_write("bash", &args, "x", &mut history).is_none());
        // Calling again with same args → still passes through (not idempotent).
        assert!(s.check_idempotent_write("bash", &args, "y", &mut history).is_none());
    }

    /// First memory_remember with given args is allowed; second is Skip.
    #[test]
    fn idempotent_check_dedupes_memory_remember() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let args = json!({"type":"decision","title":"x","content":"y"});
        // First time → allowed.
        assert!(s.check_idempotent_write("memory_remember", &args, "1", &mut history).is_none());
        // Second time with same args → Skip.
        let r = s.check_idempotent_write("memory_remember", &args, "2", &mut history);
        assert!(matches!(r, Some(GuardAction::Skip)),
            "duplicate memory_remember must be Skip; got {r:?}");
        // The skip pushes an explanatory tool message.
        assert_eq!(history.len(), 1);
        assert!(history[0]["content"].as_str().unwrap().contains("identical call skipped")
            || history[0]["content"].as_str().unwrap().contains("DUPLICATE"));
    }

    /// Different args → not deduped (it's a distinct write).
    #[test]
    fn idempotent_check_doesnt_dedup_different_args() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        let args_a = json!({"type":"decision","title":"a","content":"x"});
        let args_b = json!({"type":"decision","title":"b","content":"y"});
        assert!(s.check_idempotent_write("memory_remember", &args_a, "1", &mut history).is_none());
        assert!(s.check_idempotent_write("memory_remember", &args_b, "2", &mut history).is_none(),
            "different args must NOT collapse to the same idempotent key");
    }

    // ── TurnState::should_stop ────────────────────────────────────────────

    #[test]
    fn should_stop_at_max_tool_calls() {
        let mut s = TurnState::new("t".into(), "coding", None, 3);
        assert!(!s.should_stop());
        s.tool_calls_this_turn = 2;
        assert!(!s.should_stop());
        s.tool_calls_this_turn = 3;
        assert!(s.should_stop(), "must stop AT max (>= comparison)");
        s.tool_calls_this_turn = 4;
        assert!(s.should_stop(), "must remain stopped above max");
    }

    // ── TurnState::new initial state ──────────────────────────────────────

    #[test]
    fn turn_state_new_has_clean_counters() {
        let s = TurnState::new("hi".into(), "coding", Some("plan".into()), 50);
        assert_eq!(s.user_msg, "hi");
        assert_eq!(s.augmented, "hi", "augmented must mirror user_msg initially");
        assert_eq!(s.task_type, "coding");
        assert_eq!(s.current_category.as_deref(), Some("plan"));
        assert_eq!(s.tool_calls_this_turn, 0);
        assert_eq!(s.max_tool_calls, 50);
        assert_eq!(s.consecutive_blocks, 0);
        assert!(!s.had_mutating_call);
        assert!(!s.empty_retry_injected);
        assert!(s.edited_files.is_empty());
        assert!(s.per_turn_repeats.is_empty());
        assert!(s.per_turn_write_seen.is_empty());
        assert!(s.recent_response_sigs.is_empty());
    }

    // ── stuck-repetition detector ─────────────────────────────────────────

    /// Three identical responses in a row trip the stuck flag. Anti-
    /// regression for the regex-log-VEmMyGL pattern where the same
    /// completion repeated six times until wallclock killed it.
    #[test]
    fn note_response_flags_stuck_on_three_identical() {
        let mut s = TurnState::new("hi".into(), "coding", None, 50);
        let tc = vec![json!({
            "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"}
        })];
        assert!(!s.note_response_and_check_stuck("same content", &tc));
        assert!(!s.note_response_and_check_stuck("same content", &tc));
        assert!(s.note_response_and_check_stuck("same content", &tc),
            "3rd identical response must trip stuck");
    }

    /// Different content breaks the streak.
    #[test]
    fn note_response_resets_when_content_differs() {
        let mut s = TurnState::new("hi".into(), "coding", None, 50);
        let tc: Vec<Value> = vec![];
        assert!(!s.note_response_and_check_stuck("a", &tc));
        assert!(!s.note_response_and_check_stuck("a", &tc));
        // Different content interrupts the streak.
        assert!(!s.note_response_and_check_stuck("b", &tc));
        // Now back to "a" — only 1 in the window of 3, so not stuck.
        assert!(!s.note_response_and_check_stuck("a", &tc));
        assert!(!s.note_response_and_check_stuck("a", &tc));
        // Third identical "a" lands → stuck. The window is the last 3, and
        // all 3 are "a" now.
        assert!(s.note_response_and_check_stuck("a", &tc));
    }

    /// Different tool-call args also break identity — same text content
    /// with a different tool_call argument is NOT stuck.
    #[test]
    fn note_response_distinguishes_tool_call_args() {
        let mut s = TurnState::new("hi".into(), "coding", None, 50);
        let tc1 = vec![json!({"function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}})];
        let tc2 = vec![json!({"function":{"name":"read_file","arguments":"{\"path\":\"b\"}"}})];
        assert!(!s.note_response_and_check_stuck("X", &tc1));
        assert!(!s.note_response_and_check_stuck("X", &tc2));
        assert!(!s.note_response_and_check_stuck("X", &tc1),
            "alternating tool args is NOT stuck");
    }

    #[test]
    fn note_response_detects_period_2_3_4_tool_cycles() {
        let mk = |cmd: &str| vec![json!({"function":{"name":"bash","arguments":format!("{{\"command\":\"{cmd}\"}}")}})];

        // Period 2: A, B, A, B -> Some(2), even with varied prose chatter.
        let mut s2 = TurnState::new("hi".into(), "coding", None, 50);
        assert_eq!(s2.note_response_and_detect_cycle("try 1", &mk("start")), None);
        assert_eq!(s2.note_response_and_detect_cycle("check 1", &mk("curl")), None);
        assert_eq!(s2.note_response_and_detect_cycle("try 2", &mk("start")), None);
        assert_eq!(s2.note_response_and_detect_cycle("check 2", &mk("curl")), Some(2));

        // Period 3: A, B, C, A, B, C -> Some(3) (e.g. kill -> start -> curl).
        let mut s3 = TurnState::new("hi".into(), "coding", None, 50);
        for (i, cmd) in ["kill", "start", "curl", "kill", "start"].iter().enumerate() {
            assert_eq!(s3.note_response_and_detect_cycle(&format!("step {i}"), &mk(cmd)), None);
        }
        assert_eq!(s3.note_response_and_detect_cycle("step 5", &mk("curl")), Some(3));

        // Period 4: A, B, C, D, A, B, C, D -> Some(4).
        let mut s4 = TurnState::new("hi".into(), "coding", None, 50);
        for cmd in ["a", "b", "c", "d", "a", "b", "c"] {
            assert_eq!(s4.note_response_and_detect_cycle("", &mk(cmd)), None);
        }
        assert_eq!(s4.note_response_and_detect_cycle("", &mk("d")), Some(4));
    }

    #[test]
    fn check_loop_detection_blocks_on_third_identical_call_without_mid_batch_user_msg() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());
        let mut s = fresh_state();
        let args = json!({"command": "curl localhost:8080"});

        assert!(s.check_loop_detection("bash", &args, "c1", &mut m).is_none());
        assert!(s.check_loop_detection("bash", &args, "c2", &mut m).is_none());
        // 3rd identical call is blocked immediately.
        assert!(matches!(
            s.check_loop_detection("bash", &args, "c3", &mut m),
            Some(GuardAction::Inject { .. })
        ));
        // Repeated blocks only ever push `role: "tool"` replies (never mid-batch `role: "user"`).
        for i in 4..=7 {
            let _ = s.check_loop_detection("bash", &args, &format!("c{i}"), &mut m);
        }
        assert!(m.history.iter().all(|msg| msg["role"] == "tool"));
    }

    #[test]
    fn prune_trailing_loop_blocks_strips_rejected_repeats_only() {
        let mut h = vec![
            json!({"role": "user", "content": "fix server"}),
            json!({"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "real output"}),
            json!({"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "{\"result\":\"[LOOP DETECTED] called 3 times\"}"}),
            json!({"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c3", "content": "{\"result\":\"[LOOP DETECTED] called 4 times\"}"}),
        ];
        let removed = prune_trailing_loop_blocks(&mut h);
        assert_eq!(removed, 2);
        assert_eq!(h.len(), 3, "must preserve real prior tool output while stripping blocked copies");
        assert_eq!(h[2]["content"], "real output");
    }

    #[test]
    fn detected_cycle_bans_constituent_commands_until_file_edit() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());
        let mut s = fresh_state();
        let a_args = json!({"command": "git apply /tmp/p.patch"});
        let b_args = json!({"command": "git checkout -- a.md"});
        let tc_a = vec![json!({"function": {"name": "bash", "arguments": a_args.to_string()}})];
        let tc_b = vec![json!({"function": {"name": "bash", "arguments": b_args.to_string()}})];

        assert_eq!(s.note_response_and_detect_cycle("", &tc_a), None);
        assert_eq!(s.note_response_and_detect_cycle("", &tc_b), None);
        assert_eq!(s.note_response_and_detect_cycle("", &tc_a), None);
        assert_eq!(s.note_response_and_detect_cycle("", &tc_b), Some(2));

        // Both A and B are now immediately blocked even on their first post-cycle call.
        assert!(matches!(
            s.check_loop_detection("bash", &a_args, "c1", &mut m),
            Some(GuardAction::Inject { .. })
        ));
        assert!(matches!(
            s.check_loop_detection("bash", &b_args, "c2", &mut m),
            Some(GuardAction::Inject { .. })
        ));

        // After a real file edit clears cycle state, commands are allowed again.
        s.clear_cycle_state_after_file_edit();
        assert!(s.check_loop_detection("bash", &a_args, "c3", &mut m).is_none());
    }

    #[test]
    fn consecutive_thinking_aborts_trigger_three_turn_cooldown() {
        let mut s = fresh_state();
        // Single abort doesn't trigger cooldown yet.
        assert!(!s.record_thinking_outcome(true, true));
        assert_eq!(s.thinking_cooldown_turns, 0);
        // Clean thinking turn resets streak.
        assert!(!s.record_thinking_outcome(false, true));
        assert_eq!(s.consecutive_thinking_aborts, 0);
        // Two consecutive aborts engage a 3-turn cooldown.
        assert!(!s.record_thinking_outcome(true, true));
        assert!(s.record_thinking_outcome(true, true));
        assert_eq!(s.thinking_cooldown_turns, 3);
    }
}
