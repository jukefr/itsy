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
    /// Pinned `<itsy:context>` blocks keyed by user-message index in `history`
    /// so earlier user turns remain byte-identical across multi-turn sessions
    /// (preserving local KV prefix caches without polluting saved history).
    pub turn_contexts: HashMap<usize, String>,
    /// Session-scoped static `messages[0]` system prompt, computed once per
    /// session (cleared on `/clear`, session switch, or model change) so
    /// creating project files mid-turn (e.g. `setup.py`, `tests/`) never
    /// mutates `messages[0]` and busts local KV prefix caches.
    pub cached_system_prompt: Option<String>,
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

/// Collapse consecutive identical trailing `assistant(tool_calls)` + `tool`
/// exchanges down to the first copy so stuck-loop recovery does not leave
/// back-to-back duplicate assistant calls acting as a copy-paste attractor.
pub fn prune_duplicate_trailing_calls(history: &mut Vec<Value>) -> usize {
    fn trailing_exchange(history: &[Value]) -> Option<(usize, String)> {
        let mut idx = history.len();
        let mut saw_tool = false;
        while idx > 0 {
            if history[idx - 1].get("role").and_then(|v| v.as_str()) == Some("tool") {
                saw_tool = true;
                idx -= 1;
            } else {
                break;
            }
        }
        if !saw_tool || idx == 0 {
            return None;
        }
        let a_idx = idx - 1;
        let msg = &history[a_idx];
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            return None;
        }
        let calls = msg.get("tool_calls")?.as_array()?;
        if calls.is_empty() {
            return None;
        }
        let mut sig = String::new();
        for tc in calls {
            sig.push_str(tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or(""));
            sig.push(':');
            sig.push_str(tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or(""));
            sig.push('|');
        }
        Some((a_idx, sig))
    }

    let mut removed = 0usize;
    while let Some((last_start, last_sig)) = trailing_exchange(history) {
        let Some((_, prev_sig)) = trailing_exchange(&history[..last_start]) else {
            break;
        };
        if last_sig == prev_sig {
            history.truncate(last_start);
            removed += 1;
        } else {
            break;
        }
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
    /// Remaining turns to keep `recovery_temp` elevated (cleared early on a
    /// real workspace edit) so one unblocked probe doesn't snap right back to
    /// greedy decoding mid-recovery.
    pub recovery_temp_turns: u32,
    /// Consecutive tool-call batches with zero workspace mutations (neither
    /// file-editing tools nor workspace-writing bash) on action tasks.
    pub turns_without_workspace_edit: u32,
    /// Stuck-cycle recoveries consumed since the last workspace edit (capped
    /// at 3 so an unedited loop still terminates promptly).
    pub stuck_recoveries_since_edit: u32,
    /// Total stuck-cycle recoveries consumed across the entire turn (hard cap
    /// of 6 so edit-then-loop spirals still terminate cleanly).
    pub total_stuck_recoveries: u32,
    pub had_mutating_call: bool,
    pub empty_retry_injected: bool,
    /// Set whenever a workspace file is created/edited or modified by bash;
    /// cleared when an authoritative project verification command succeeds.
    pub edited_since_last_verify: bool,
    /// Set to `true` whenever a non-writing `bash`/`run` command exits 0 after
    /// the most recent workspace edit. Used by the pre-completion checklist
    /// fallback when no formal project test runner (`pytest`/`cargo`/etc.) exists.
    pub ran_check_since_last_edit: bool,
    /// Number of pre-completion verification nudges injected this turn (max 1).
    pub pre_completion_verify_nudges: u8,
    /// Number of pre-completion workspace hygiene nudges injected this turn (max 1).
    pub pre_completion_hygiene_nudges: u8,
    /// Consecutive `new_str == old_str` no-op patch rejections; cleared on any
    /// real file edit.
    pub consecutive_noop_patches: u32,
    /// True once the one-shot 80% tool-call step-budget notice has been emitted.
    pub budget_warning_sent: bool,
    /// Consecutive non-zero shell runs with explicit error/traceback signatures
    /// (including exit-code 1 script/compiler failures) without any workspace
    /// file edit in between.
    pub consecutive_script_failures_no_edit: u32,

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
    /// Recent `(digit_normalized_cmd, output_hash)` pairs for consecutive
    /// `bash` calls without workspace file edits, to catch near-duplicate
    /// stagnation spirals (e.g. tweaking a digit or grep pattern 4+ times
    /// while getting identical output).
    pub recent_bash_steps: std::collections::VecDeque<(String, u64)>,
    /// Digit-normalized base commands (with trailing `| grep`/`| head`/`| tail`
    /// output filters stripped) for consecutive non-read-only bash calls without
    /// workspace edits — catches re-running the same failing build/install command
    /// 4+ times while only changing the trailing output filter.
    pub recent_filter_pipe_bases: std::collections::VecDeque<String>,
    /// Digit-normalized bash command patterns banned after stagnation detection
    /// (4 consecutive near-identical commands with identical output) until a
    /// real workspace file edit occurs.
    pub blocked_stagnant_patterns: Vec<String>,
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
            recovery_temp_turns: 0,
            turns_without_workspace_edit: 0,
            stuck_recoveries_since_edit: 0,
            total_stuck_recoveries: 0,
            had_mutating_call: false,
            empty_retry_injected: false,
            edited_since_last_verify: false,
            ran_check_since_last_edit: false,
            pre_completion_verify_nudges: 0,
            pre_completion_hygiene_nudges: 0,
            consecutive_noop_patches: 0,
            budget_warning_sent: false,
            consecutive_script_failures_no_edit: 0,
            edited_files: Vec::new(),
            improvement_attempts: HashMap::new(),
            per_turn_repeats: HashMap::new(),
            per_turn_write_seen: HashSet::new(),
            recent_tool_failures: HashMap::new(),
            recent_response_sigs: std::collections::VecDeque::with_capacity(12),
            recent_response_keys: std::collections::VecDeque::with_capacity(12),
            blocked_cycle_keys: HashSet::new(),
            recent_bash_steps: std::collections::VecDeque::with_capacity(8),
            recent_filter_pipe_bases: std::collections::VecDeque::with_capacity(6),
            blocked_stagnant_patterns: Vec::new(),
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
        self.recent_bash_steps.clear();
        self.recent_filter_pipe_bases.clear();
        self.blocked_stagnant_patterns.clear();
        self.thinking_cooldown_turns = 0;
        self.consecutive_thinking_aborts = 0;
        self.recovery_temp = None;
        self.recovery_temp_turns = 0;
        self.turns_without_workspace_edit = 0;
        self.stuck_recoveries_since_edit = 0;
        self.consecutive_script_failures_no_edit = 0;
        self.consecutive_noop_patches = 0;
    }

    /// Record a non-workspace-writing `bash`/`run` execution outcome to detect
    /// spinning script/compiler failure loops (4 consecutive failing runs with
    /// zero workspace edits in between, including exit-1 Python/compiler errors).
    /// Returns `true` when the threshold is hit (resetting the counter).
    pub fn record_script_failure_no_edit(&mut self, is_hard_failure: bool) -> bool {
        if !is_hard_failure {
            self.consecutive_script_failures_no_edit = 0;
            return false;
        }
        self.consecutive_script_failures_no_edit += 1;
        if self.consecutive_script_failures_no_edit >= 4 {
            self.consecutive_script_failures_no_edit = 0;
            return true;
        }
        false
    }

    /// Consume one stuck-recovery attempt if both the per-segment (without a
    /// workspace edit, max 3) and whole-turn (max 6) budgets still have room.
    /// Returns `Some((used_since_edit, max_since_edit))` when recovery may
    /// proceed, or `None` when the turn should terminate.
    pub fn try_consume_stuck_recovery(&mut self) -> Option<(u32, u32)> {
        const MAX_WITHOUT_EDIT: u32 = 3;
        const MAX_TOTAL: u32 = 6;
        if self.stuck_recoveries_since_edit >= MAX_WITHOUT_EDIT
            || self.total_stuck_recoveries >= MAX_TOTAL
        {
            return None;
        }
        self.stuck_recoveries_since_edit += 1;
        self.total_stuck_recoveries += 1;
        Some((self.stuck_recoveries_since_edit, MAX_WITHOUT_EDIT))
    }

    /// Engage or escalate recovery temperature for `turns` upcoming LLM calls.
    pub fn set_recovery_temp(&mut self, temp: f64, turns: u32) {
        let next = self.recovery_temp.map(|cur| cur.max(temp)).unwrap_or(temp);
        self.recovery_temp = Some(next.clamp(0.3, 0.85));
        self.recovery_temp_turns = self.recovery_temp_turns.max(turns);
    }

    /// Consume one turn of elevated recovery temperature (returns the override
    /// to use on this LLM call, clearing once the counter reaches 0).
    pub fn take_turn_recovery_temp(&mut self) -> Option<f64> {
        let t = self.recovery_temp;
        if self.recovery_temp_turns > 0 {
            self.recovery_temp_turns -= 1;
            if self.recovery_temp_turns == 0 {
                self.recovery_temp = None;
            }
        } else {
            self.recovery_temp = None;
        }
        t
    }

    /// Track consecutive tool-call batches that did not modify any workspace
    /// file on action tasks (catching prolonged `/tmp/` scratch or inspection
    /// loops where `bash_is_read_only` is false). Fires every 14 turns.
    pub fn check_workspace_progress(
        &mut self,
        batch_wrote_workspace: bool,
        total_workspace_edits: u32,
        batch_had_error: bool,
        history: &mut Vec<Value>,
    ) -> Option<GuardAction> {
        if batch_wrote_workspace {
            self.turns_without_workspace_edit = 0;
            return None;
        }
        if !matches!(
            self.task_type,
            "coding" | "editing" | "backend" | "debugging" | "multi_step"
        ) {
            return None;
        }
        self.turns_without_workspace_edit += 1;
        const THRESHOLD: u32 = 14;
        if self.turns_without_workspace_edit >= THRESHOLD {
            let count = self.turns_without_workspace_edit;
            self.turns_without_workspace_edit = 0;
            let content = if total_workspace_edits == 0 || batch_had_error {
                format!(
                    "[SYSTEM] You have taken {count} tool rounds without modifying any workspace files. \
                     Stop exploring or running scratch probes — apply your concrete implementation or fix \
                     in the workspace now (write_file / read_and_patch / workspace command) and verify it."
                )
            } else {
                format!(
                    "[SYSTEM] You have taken {count} tool rounds since your last workspace edit. \
                     Either apply the remaining fix in the workspace now or, if everything is already \
                     verified, stop calling tools and present your concise summary."
                )
            };
            history.push(json!({"role": "user", "content": content}));
            return Some(GuardAction::Inject {
                message: format!(
                    "workspace-progress nudge: {count} tool rounds without workspace edits"
                ),
            });
        }
        None
    }

    /// Test whether a shell command exiting with code 1 represents a real
    /// script/compiler/runtime failure rather than an informational non-zero
    /// probe (`grep` no-match, `diff` differences, `test`/`[`).
    pub fn is_hard_script_exit_one(command: &str, output: &str) -> bool {
        if crate::tools_impl::dedup::bash_is_read_only(&json!({"command": command})) {
            return false;
        }
        const ERROR_MARKERS: &[&str] = &[
            "Traceback (most recent call last)",
            "SyntaxError:",
            "TypeError:",
            "ValueError:",
            "NameError:",
            "AttributeError:",
            "ImportError:",
            "ModuleNotFoundError:",
            "AssertionError",
            "IndentationError:",
            "KeyError:",
            "IndexError:",
            "RuntimeError:",
            "error[E",
            "error:",
            "fatal:",
            "FAILED",
            "FAIL:",
            "command not found",
            "No such file or directory",
            "Permission denied",
        ];
        ERROR_MARKERS.iter().any(|m| output.contains(m))
    }

    /// Strip trailing read-only output-filter pipe stages (`| grep`, `| head`,
    /// `| tail`, `| wc`, `| cut`, `| sed` without `-i`, `| awk`, `| sort`, `| uniq`)
    /// from a single-line non-read-only shell command and return the normalized
    /// underlying base command. Returns `None` when no filter pipe was present,
    /// when the command uses heredocs/multiline scripts, or when the base
    /// command itself is read-only.
    pub fn strip_trailing_filter_pipes(cmd: &str) -> Option<String> {
        if cmd.contains('\n') || cmd.contains("<<") {
            return None;
        }
        // Split on top-level single `|` (not `||` and not inside quotes).
        let bytes = cmd.as_bytes();
        let mut pipe_positions: Vec<usize> = Vec::new();
        let mut in_single = false;
        let mut in_double = false;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_single {
                if b == b'\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            if in_double {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    in_double = false;
                }
                i += 1;
                continue;
            }
            if b == b'\'' {
                in_single = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_double = true;
                i += 1;
                continue;
            }
            if b == b'|' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    i += 2;
                    continue; // logical OR `||`
                }
                pipe_positions.push(i);
            }
            i += 1;
        }
        if pipe_positions.is_empty() {
            return None;
        }

        const FILTER_CMDS: &[&str] = &[
            "grep", "egrep", "fgrep", "rg", "head", "tail", "wc", "cut", "tr", "sort", "uniq",
            "awk", "sed", "cat", "nl",
        ];

        let mut end = cmd.len();
        let mut stripped = 0usize;
        for &pos in pipe_positions.iter().rev() {
            let seg = cmd[pos + 1..end].trim();
            // Stop stripping if the trailing segment chains another command via `;` / `&&` / `||`.
            if seg.contains(';') || seg.contains("&&") || seg.contains("||") || seg.contains('>') {
                break;
            }
            let head = seg.split_whitespace().next().unwrap_or("");
            if FILTER_CMDS.contains(&head) && !((head == "sed" || head == "awk") && seg.contains("-i"))
            {
                end = pos;
                stripped += 1;
            } else {
                break;
            }
        }
        if stripped == 0 {
            return None;
        }
        let base = cmd[..end].trim();
        if base.is_empty()
            || crate::tools_impl::dedup::bash_is_read_only(&json!({"command": base}))
        {
            return None;
        }
        Some(normalize_bash_for_stagnation(base))
    }

    /// Detect when a non-read-only command piped through a filter (`| tail`,
    /// `| head`, `| grep`) exited 0 ONLY because bash masked the upstream
    /// command's failure, while the captured output clearly shows an error.
    pub fn output_has_masked_pipe_failure(command: &str, output: &str) -> bool {
        if Self::strip_trailing_filter_pipes(command).is_none() {
            return false;
        }
        const PIPE_FAIL_MARKERS: &[&str] = &[
            "ERROR:",
            "subprocess-exited-with-error",
            "Could not find a version",
            "No matching distribution",
            "Traceback (most recent call last)",
            "ModuleNotFoundError:",
            "ImportError:",
            "SyntaxError:",
            "error[E",
            "error:",
            "fatal:",
            "FAILED",
            "command not found",
            "Permission denied",
        ];
        PIPE_FAIL_MARKERS.iter().any(|m| output.contains(m))
    }

    /// Track consecutive non-read-only `bash` calls that re-run the exact same
    /// base command while only tweaking trailing output-filter pipes (`| grep`,
    /// `| head`, `| tail`) without editing workspace files. Returns `Some(base)`
    /// on the 4th consecutive repeat (clearing the window).
    pub fn record_filter_pipe_base(&mut self, command: &str) -> Option<String> {
        let Some(base) = Self::strip_trailing_filter_pipes(command) else {
            self.recent_filter_pipe_bases.clear();
            return None;
        };
        const WINDOW: usize = 4;
        self.recent_filter_pipe_bases.push_back(base.clone());
        while self.recent_filter_pipe_bases.len() > 6 {
            self.recent_filter_pipe_bases.pop_front();
        }
        if self.recent_filter_pipe_bases.len() >= WINDOW {
            let start = self.recent_filter_pipe_bases.len() - WINDOW;
            if self.recent_filter_pipe_bases.iter().skip(start).all(|b| b == &base) {
                self.recent_filter_pipe_bases.clear();
                return Some(base);
            }
        }
        None
    }

    /// Record a `bash` command and its sanitized output to detect near-duplicate
    /// stagnation spirals (4 consecutive near-identical commands that all yield
    /// the exact same output with no workspace file edits in between).
    /// Returns `true` when stagnation is detected (and clears the buffer).
    pub fn record_bash_outcome(&mut self, command: &str, output: &str) -> bool {
        use std::hash::{Hash, Hasher};
        let norm = normalize_bash_for_stagnation(command);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        output.trim().hash(&mut h);
        let out_hash = h.finish();

        const WINDOW: usize = 4;
        self.recent_bash_steps.push_back((norm, out_hash));
        while self.recent_bash_steps.len() > 8 {
            self.recent_bash_steps.pop_front();
        }
        if self.recent_bash_steps.len() < WINDOW {
            return false;
        }
        let start = self.recent_bash_steps.len() - WINDOW;
        let (ref anchor_cmd, anchor_out) = self.recent_bash_steps[start];
        let stagnant = self.recent_bash_steps.iter().skip(start + 1).all(|(cmd, oh)| {
            *oh == anchor_out && commands_are_near_duplicates(anchor_cmd, cmd)
        });
        if stagnant {
            // Ban every distinct digit-normalized pattern in the stagnant window
            // (not only the anchor command) so subsequent numeric sweeps of
            // commands 2–4 (e.g. `| head -30`, `-40`, `-50`, `-60` after an
            // initial `| tail -15`) are also caught immediately.
            for (cmd_pat, _) in self.recent_bash_steps.iter().skip(start) {
                if !self.blocked_stagnant_patterns.iter().any(|p| p == cmd_pat) {
                    self.blocked_stagnant_patterns.push(cmd_pat.clone());
                }
            }
            self.recent_bash_steps.clear();
            true
        } else {
            false
        }
    }

    /// Return `true` when `name == "bash"` and `args.command` matches a
    /// previously banned stagnant command pattern verbatim after digit
    /// normalization (and is not a workspace write). Requiring exact
    /// digit-normalized equality avoids false-blocking commands where the model
    /// genuinely edited the tail of a script while still catching pure numeric
    /// sweeps (`-A160 -> -A180`, `/tmp/run4.py -> /tmp/run5.py` with identical body).
    pub fn is_bash_stagnation_blocked(&self, name: &str, args: &Value) -> bool {
        if name != "bash" || self.blocked_stagnant_patterns.is_empty() {
            return false;
        }
        if crate::tools_impl::dedup::bash_writes_workspace_file(args) {
            return false;
        }
        let Some(cmd) = ["command", "cmd"]
            .iter()
            .find_map(|k| args.get(*k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()))
        else {
            return false;
        };
        let norm = normalize_bash_for_stagnation(cmd);
        self.blocked_stagnant_patterns.iter().any(|p| p == &norm)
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
                if let Ok(mut parsed) = serde_json::from_str::<Value>(a) {
                    crate::executor::normalize_tool_args(n, &mut parsed);
                    let canon = serde_json::to_string(&parsed).unwrap_or_else(|_| a.to_string());
                    canon.hash(&mut h);
                    turn_keys.push(tool_repeat_key(n, &parsed));
                } else {
                    a.hash(&mut h);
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
        batch_had_error: bool,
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
                let content = if total_mutations == 0 || batch_had_error {
                    format!(
                        "[SYSTEM] You have spent {} consecutive rounds on read-only inspection \
                         without making any changes. Do NOT wrap up while a check is still failing — \
                         make your next concrete edit or command directly to fix the issue.",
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
                let msg = if total_mutations == 0 || batch_had_error {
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
        self.check_loop_detection_in(name, args, id, session, std::path::Path::new("."))
    }

    pub fn check_loop_detection_in(
        &mut self,
        name: &str,
        args: &Value,
        id: &str,
        session: &mut AgentSessionMutable,
        cwd: &std::path::Path,
    ) -> Option<GuardAction> {
        let history = &mut session.history;
        let tool_repeat_counts = &mut session.tool_repeat_counts;
        let mutated_paths = &mut session.mutated_paths;
        let bash_loop_keys = &mut session.bash_loop_keys;
        let repeat_key = tool_repeat_key(name, args);
        let max_repeats: u32 = 2;

        // If `write_file` targets a file that does NOT currently exist on disk
        // (e.g. a temporary test runner that was deleted via `rm` between runs),
        // recreating it is never a no-op duplicate — clear its repeat/cycle lock.
        if name == "write_file" {
            if let Some(p) = args.get("path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let raw = std::path::Path::new(p);
                let resolved = if raw.is_absolute() {
                    raw.to_path_buf()
                } else {
                    cwd.join(raw)
                };
                if !resolved.exists() {
                    tool_repeat_counts.remove(&repeat_key);
                    self.blocked_cycle_keys.remove(&repeat_key);
                }
            }
        }

        let target_preview = args
            .get("command")
            .or_else(|| args.get("path"))
            .and_then(|v| v.as_str())
            .map(|s| {
                let one_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
                format!(" (`{}`)", crate::security::truncate_utf8(&one_line, 80))
            })
            .unwrap_or_default();

        // If this exact call was already part of a detected dead cycle (and no
        // real file edit has occurred since), block it immediately so the model
        // cannot resume the same A -> B -> C cycle after recovery.
        if self.blocked_cycle_keys.contains(&repeat_key) {
            let msg = format!(
                "[LOOP DETECTED] `{name}`{target_preview} is BANNED because it was part of \
                 a repeating cycle that made no progress. Do NOT emit this command again — \
                 run a genuinely different command or edit files directly with read_and_patch/write_file."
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

        if self.is_bash_stagnation_blocked(name, args) {
            let msg = format!(
                "[LOOP DETECTED] `{name}`{target_preview} is BANNED because near-identical \
                 variations of this command already produced identical output 4 times in a row. \
                 Do NOT tweak numbers/flags on this same command again — inspect source files, \
                 read `--help`, change approach, or make a concrete file edit."
            );
            history.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": serde_json::to_string(&json!({"result": msg})).unwrap_or_default(),
            }));
            return Some(GuardAction::Inject {
                message: format!("stagnation-blocked: {name} matched a banned stagnant command pattern"),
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

fn normalize_bash_for_stagnation(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len());
    let mut in_digits = false;
    let mut in_ws = false;
    for ch in cmd.trim().chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('#');
                in_digits = true;
            }
            in_ws = false;
        } else if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
            in_digits = false;
        } else {
            out.push(ch);
            in_digits = false;
            in_ws = false;
        }
    }
    out
}

fn commands_are_near_duplicates(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let min_len = a.len().min(b.len());
    if min_len < 24 {
        return false;
    }
    let shared_prefix = a
        .bytes()
        .zip(b.bytes())
        .take_while(|(x, y)| x == y)
        .count();
    let threshold = (min_len * 3 / 4).max(20);
    shared_prefix >= threshold
}

fn contains_ascii_word_phrase(haystack: &str, phrase: &str) -> bool {
    let hb = haystack.as_bytes();
    let pb = phrase.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let check_left = is_word(pb[0]);
    let check_right = is_word(pb[pb.len() - 1]);
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(phrase) {
        let start = from + rel;
        let end = start + pb.len();
        let left_ok = !check_left || start == 0 || !is_word(hb[start - 1]);
        let right_ok = !check_right || end == hb.len() || !is_word(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Return `true` when a short text-only assistant reply on an action task
/// merely announces an upcoming action (e.g. `"Now I'll configure foo.cfg."`,
/// `"Let me edit the file next."`) without calling any tool or claiming
/// completion. Used to steer the model to actually execute its announced step
/// instead of ending the turn prematurely.
pub fn looks_like_unfinished_intent(content: &str) -> bool {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.len() > 260 || trimmed.contains('?') {
        return false;
    }
    let lower = trimmed.replace('\u{2019}', "'").to_ascii_lowercase();

    const CLOSING_OR_HANDOFF_CUES: &[&str] = &[
        "let me know",
        "i'll let you know",
        "i will let you know",
        "i'll leave",
        "i will leave",
        "i'll be here",
        "i will be here",
        "i'll gladly",
        "i will gladly",
        "if you need",
        "if you want",
        "if you'd like",
        "if you would like",
        "feel free to",
        "you can now ",
        "next, you can ",
    ];
    if CLOSING_OR_HANDOFF_CUES.iter().any(|p| lower.contains(p)) {
        return false;
    }

    const COMPLETION_OR_REFUSAL_CUES: &[&str] = &[
        "done",
        "complete",
        "completed",
        "finished",
        "verified",
        "summary",
        "all set",
        "already",
        "no changes",
        "nothing to",
        "cannot",
        "can't",
        "unable",
        "failed",
        "error:",
        "fixed",
        "created",
        "updated",
        "installed",
    ];
    if COMPLETION_OR_REFUSAL_CUES
        .iter()
        .any(|w| contains_ascii_word_phrase(&lower, w))
    {
        return false;
    }
    const INTENT_PREFIXES: &[&str] = &[
        "now i'll ",
        "now i will ",
        "now let me ",
        "i'll now ",
        "i will now ",
        "i'll ",
        "i will ",
        "let me ",
        "next, i'll ",
        "next i'll ",
        "next, i will ",
        "next i will ",
        "next, let me ",
        "first, i'll ",
        "first i'll ",
        "i'm going to ",
        "i am going to ",
    ];
    fn strip_lead(s: &str) -> &str {
        s.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '*' | '_' | '-' | '>'))
    }
    if INTENT_PREFIXES.iter().any(|p| strip_lead(&lower).starts_with(p)) {
        return true;
    }
    for sep in [". ", "! ", "\n"] {
        let mut rest = lower.as_str();
        while let Some(pos) = rest.find(sep) {
            rest = &rest[pos + sep.len()..];
            if INTENT_PREFIXES.iter().any(|p| strip_lead(rest).starts_with(p)) {
                return true;
            }
        }
    }
    false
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
            turn_contexts: HashMap::new(),
            cached_system_prompt: None,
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

    #[test]
    fn bash_stagnation_catches_digit_tweaks_and_growing_grep_with_identical_output() {
        let mut s = fresh_state();
        // Digit-only variations with identical output trigger on the 4th call.
        assert!(!s.record_bash_outcome("cat > /tmp/run1.py && python3 /tmp/run1.py", "same"));
        assert!(!s.record_bash_outcome("cat > /tmp/run2.py && python3 /tmp/run2.py", "same"));
        assert!(!s.record_bash_outcome("cat > /tmp/run3.py && python3 /tmp/run3.py", "same"));
        assert!(
            s.record_bash_outcome("cat > /tmp/run4.py && python3 /tmp/run4.py", "same"),
            "4 digit-tweaked commands with identical output must trigger stagnation"
        );

        // Growing grep alternations with identical output also trigger on the 4th call.
        assert!(!s.record_bash_outcome(r#"python3 -m tool --help 2>&1 | grep -i "port\|host""#, "(no matches found)"));
        assert!(!s.record_bash_outcome(r#"python3 -m tool --help 2>&1 | grep -i "port\|host\|bind""#, "(no matches found)"));
        assert!(!s.record_bash_outcome(r#"python3 -m tool --help 2>&1 | grep -i "port\|host\|bind\|port""#, "(no matches found)"));
        assert!(
            s.record_bash_outcome(r#"python3 -m tool --help 2>&1 | grep -i "port\|host\|bind\|port\|port""#, "(no matches found)"),
            "4 growing prefix-similar commands with identical output must trigger stagnation"
        );

        // Distinct outputs must NOT trigger stagnation even for digit-tweaked commands.
        assert!(!s.record_bash_outcome("cat /app/file1.txt", "alpha"));
        assert!(!s.record_bash_outcome("cat /app/file2.txt", "beta"));
        assert!(!s.record_bash_outcome("cat /app/file3.txt", "gamma"));
        assert!(!s.record_bash_outcome("cat /app/file4.txt", "delta"));
    }

    #[test]
    fn prune_duplicate_trailing_calls_collapses_back_to_back_repeats() {
        let mut h = vec![
            json!({"role": "user", "content": "build package"}),
            json!({"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "a\nb"}),
            json!({"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "a\nb"}),
        ];
        assert_eq!(prune_duplicate_trailing_calls(&mut h), 1);
        assert_eq!(h.len(), 3, "must keep one copy of the call + its real output");
    }

    #[test]
    fn recovery_temp_persists_across_configured_turns_and_clears_on_file_edit() {
        let mut s = fresh_state();
        s.set_recovery_temp(0.6, 2);
        assert_eq!(s.take_turn_recovery_temp(), Some(0.6));
        assert_eq!(s.take_turn_recovery_temp(), Some(0.6));
        assert_eq!(s.take_turn_recovery_temp(), None);

        s.set_recovery_temp(0.7, 2);
        s.clear_cycle_state_after_file_edit();
        assert_eq!(s.take_turn_recovery_temp(), None);
    }

    #[test]
    fn stuck_recovery_budget_resets_after_file_edit_within_total_cap() {
        let mut s = fresh_state();
        assert_eq!(s.try_consume_stuck_recovery(), Some((1, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), Some((2, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), Some((3, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), None, "4th recovery without edit must stop");

        // A real workspace edit refreshes the per-segment budget while keeping
        // the total turn cap of 6 intact.
        s.clear_cycle_state_after_file_edit();
        assert_eq!(s.try_consume_stuck_recovery(), Some((1, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), Some((2, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), Some((3, 3)));
        assert_eq!(s.try_consume_stuck_recovery(), None, "total turn cap (6) must still stop");

        s.clear_cycle_state_after_file_edit();
        assert_eq!(s.try_consume_stuck_recovery(), None, "file edit must not bypass total turn cap");
    }

    #[test]
    fn looks_like_unfinished_intent_catches_plan_only_replies_without_false_positives() {
        // Real mid-task plan-announcement replies without tool calls:
        assert!(looks_like_unfinished_intent("Now I'll configure mailman.cfg with the required settings."));
        assert!(looks_like_unfinished_intent("Let me edit the config file next."));
        assert!(looks_like_unfinished_intent("I'll inspect /etc/nginx/nginx.conf next."));
        assert!(looks_like_unfinished_intent("Found the issue. Now I will patch main.rs."));
        assert!(looks_like_unfinished_intent("Found the bug!\nNow I\u{2019}ll patch main.rs."));
        assert!(looks_like_unfinished_intent("**Now I'll update foo.rs.**"));
        // Word-boundary check: words merely containing completion substrings must NOT suppress detection.
        assert!(looks_like_unfinished_intent("Let me fix the prefixed paths."));
        assert!(looks_like_unfinished_intent("Now I'll inspect the incomplete response."));
        assert!(looks_like_unfinished_intent("Let me check the unverified cert."));
        assert!(looks_like_unfinished_intent("Now I'll check why run_done hangs."));

        // Must NOT trigger on completed summaries, polite closings, questions, refusals, or empty text:
        assert!(!looks_like_unfinished_intent(""));
        assert!(!looks_like_unfinished_intent("Done. Configured mailman.cfg and restarted the service."));
        assert!(!looks_like_unfinished_intent("All tests are verified and passing."));
        assert!(!looks_like_unfinished_intent("Already configured — no changes needed."));
        assert!(!looks_like_unfinished_intent("Should I update mailman.cfg now?"));
        assert!(!looks_like_unfinished_intent("I'll let you know that the fix is complete and verified."));
        assert!(!looks_like_unfinished_intent("The config is saved. Let me know if you need anything else."));
        assert!(!looks_like_unfinished_intent("Let me know if you'd like any adjustments."));
        assert!(!looks_like_unfinished_intent("I'll leave the tests to you."));
        assert!(!looks_like_unfinished_intent("Next, you can run cargo build to verify."));
        assert!(!looks_like_unfinished_intent("Cannot proceed without root privileges."));
        assert!(!looks_like_unfinished_intent(&format!("I'll {}", "a".repeat(300))));
    }

    #[test]
    fn bash_stagnation_bans_subsequent_parameter_sweeps_until_file_edit() {
        let tmp = tempfile::tempdir().unwrap();
        let mut s = fresh_state();
        let mut sess = fresh_mutable(tmp.path());

        for n in [100, 120, 140] {
            assert!(!s.record_bash_outcome(
                &format!("strings /usr/bin/qemu | grep -A{n} -B{n} vnc | head -40"),
                "same_output",
            ));
        }
        assert!(
            s.record_bash_outcome(
                "strings /usr/bin/qemu | grep -A160 -B160 vnc | head -40",
                "same_output",
            ),
            "4th near-identical command with identical output must trigger stagnation"
        );

        // 5th parameter sweep must be blocked immediately by check_loop_detection.
        let blocked = s.check_loop_detection(
            "bash",
            &json!({"command": "strings /usr/bin/qemu | grep -A180 -B180 vnc | head -40"}),
            "call_5",
            &mut sess,
        );
        assert!(
            matches!(blocked, Some(GuardAction::Inject { ref message }) if message.contains("stagnation-blocked")),
            "5th sweep variation must be stagnation-blocked: {blocked:?}"
        );

        // A genuinely different command must remain allowed.
        let other = s.check_loop_detection(
            "bash",
            &json!({"command": "qemu-system-x86_64 --help | head -30"}),
            "call_6",
            &mut sess,
        );
        assert!(other.is_none(), "different command must not be blocked: {other:?}");

        // Editing the logic at the tail of a long script must NOT be falsely
        // blocked even if the first 75% shares the same prefix.
        let mut s2 = fresh_state();
        let mut sess2 = fresh_mutable(tmp.path());
        for i in 1..=4 {
            let cmd = format!(
                "cat > /tmp/run{i}.py <<'EOF'\nimport json, math, sys\ndata = [1, 2, 3, 4, 5]\nprint(sum(data))\nEOF\npython3 /tmp/run{i}.py"
            );
            let _ = s2.record_bash_outcome(&cmd, "15");
        }
        let identical_sweep = "cat > /tmp/run5.py <<'EOF'\nimport json, math, sys\ndata = [1, 2, 3, 4, 5]\nprint(sum(data))\nEOF\npython3 /tmp/run5.py";
        assert!(
            s2.check_loop_detection("bash", &json!({"command": identical_sweep}), "c_dup", &mut sess2).is_some(),
            "identical-body numeric sweep must still be blocked"
        );
        let edited_tail = "cat > /tmp/run6.py <<'EOF'\nimport json, math, sys\ndata = [1, 2, 3, 4, 5]\nprint(len(data))\nEOF\npython3 /tmp/run6.py";
        assert!(
            s2.check_loop_detection("bash", &json!({"command": edited_tail}), "c_edit", &mut sess2).is_none(),
            "script with genuinely edited tail logic must NOT be stagnation-blocked"
        );

        // After a real workspace edit, the ban clears.
        s.clear_cycle_state_after_file_edit();
        let after_edit = s.check_loop_detection(
            "bash",
            &json!({"command": "strings /usr/bin/qemu | grep -A180 -B180 vnc | head -40"}),
            "call_7",
            &mut sess,
        );
        assert!(after_edit.is_none(), "workspace edit must clear stagnation bans: {after_edit:?}");

        // Banning all distinct patterns in the stagnant window catches sweeps of
        // commands 2–4 (e.g. `head -60` after `tail -15` + `head -30/-40/-50`).
        let mut s3 = fresh_state();
        let mut sess3 = fresh_mutable(tmp.path());
        assert!(!s3.record_bash_outcome("pip wheel pkg --no-deps --no-index -w /tmp/dist 2>&1 | tail -15", "err"));
        assert!(!s3.record_bash_outcome("pip wheel pkg --no-deps --no-index -w /tmp/dist 2>&1 | head -30", "err"));
        assert!(!s3.record_bash_outcome("pip wheel pkg --no-deps --no-index -w /tmp/dist 2>&1 | head -40", "err"));
        assert!(s3.record_bash_outcome("pip wheel pkg --no-deps --no-index -w /tmp/dist 2>&1 | head -50", "err"));
        assert!(
            s3.check_loop_detection(
                "bash",
                &json!({"cmd": "pip wheel pkg --no-deps --no-index -w /tmp/dist 2>&1 | head -60"}),
                "c_head60",
                &mut sess3,
            )
            .is_some(),
            "sweep of commands 2–4 (including via cmd alias) must be stagnation-blocked"
        );
    }

    #[test]
    fn cycle_detection_normalizes_aliased_tool_args_to_match_loop_blocking() {
        let tmp = tempfile::tempdir().unwrap();
        let mut s = fresh_state();
        let mut sess = fresh_mutable(tmp.path());

        let tc_alias = vec![json!({
            "id": "call_1",
            "function": {"name": "read_file", "arguments": "{\"file_path\":\"src/lib.rs\"}"}
        })];
        let tc_canon = vec![json!({
            "id": "call_2",
            "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}
        })];

        assert_eq!(s.note_response_and_detect_cycle("", &tc_alias), None);
        assert_eq!(s.note_response_and_detect_cycle("", &tc_canon), None);
        assert_eq!(
            s.note_response_and_detect_cycle("", &tc_alias),
            Some(1),
            "alternating aliased and canonical args must still trigger cycle detection"
        );

        // `check_loop_detection` receives normalized args and must hit `blocked_cycle_keys`.
        let mut normalized = json!({"file_path": "src/lib.rs"});
        crate::executor::normalize_tool_args("read_file", &mut normalized);
        let blocked = s.check_loop_detection("read_file", &normalized, "call_4", &mut sess);
        assert!(
            matches!(blocked, Some(GuardAction::Inject { ref message }) if message.contains("cycle-blocked")),
            "normalized args must hit blocked_cycle_keys populated from aliased cycle: {blocked:?}"
        );
    }

    #[test]
    fn workspace_progress_nudge_never_prompts_wrap_up_when_batch_errored() {
        let mut s = fresh_state();
        let mut history = Vec::new();
        for _ in 0..13 {
            assert!(s.check_workspace_progress(false, 2, false, &mut history).is_none());
        }
        let action = s.check_workspace_progress(false, 2, true, &mut history);
        assert!(action.is_some());
        let injected = history.last().unwrap()["content"].as_str().unwrap();
        assert!(
            !injected.contains("stop calling tools"),
            "must not suggest wrapping up when latest batch errored: {injected:?}"
        );
    }

    #[test]
    fn hard_script_exit_one_distinguishes_tracebacks_from_read_only_probes() {
        assert!(TurnState::is_hard_script_exit_one(
            "python3 -c 'import missing'",
            "Traceback (most recent call last):\nModuleNotFoundError: No module named 'missing'"
        ));
        assert!(TurnState::is_hard_script_exit_one(
            "gcc main.c",
            "main.c:3:1: error: expected ';'"
        ));
        // Read-only grep/diff exit 1 must NEVER be flagged as hard script failure.
        assert!(!TurnState::is_hard_script_exit_one(
            "grep -rn 'error:' src/",
            "src/a.rs:10: error: literal string"
        ));
        assert!(!TurnState::is_hard_script_exit_one(
            "diff a.txt b.txt",
            "1c1\n< FAILED\n---\n> OK"
        ));
        // Benign non-read-only exit 1 without failure markers is ignored.
        assert!(!TurnState::is_hard_script_exit_one(
            "python3 check.py",
            "status: pending"
        ));
    }

    #[test]
    fn script_failure_no_edit_loop_fires_at_four_and_resets_on_edit() {
        let mut s = fresh_state();
        assert!(!s.record_script_failure_no_edit(true));
        assert!(!s.record_script_failure_no_edit(true));
        assert!(!s.record_script_failure_no_edit(true));
        // File edit resets the streak so edit -> test -> edit -> test never false-triggers.
        s.clear_cycle_state_after_file_edit();
        assert!(!s.record_script_failure_no_edit(true));
        assert!(!s.record_script_failure_no_edit(true));
        assert!(!s.record_script_failure_no_edit(true));
        assert!(s.record_script_failure_no_edit(true), "4th consecutive failure without edit must fire");
        assert!(!s.record_script_failure_no_edit(true), "counter must reset after firing");
    }

    #[test]
    fn filter_pipe_loop_and_masked_pipe_failure_detect_repeated_grep_tweaks() {
        let mut s = fresh_state();
        assert_eq!(
            TurnState::strip_trailing_filter_pipes(
                "cd /app && pip install foo 2>&1 | grep -E 'error|warn' | head -10"
            )
            .as_deref(),
            Some("cd /app && pip install foo #>&#")
        );
        // Read-only base commands must NOT trigger filter-pipe loop detection.
        assert!(TurnState::strip_trailing_filter_pipes("git log --oneline | grep fix | head -5").is_none());

        // 4 consecutive runs of the same failing install with different grep/tail filters must trigger.
        let cmds = [
            "cd /app && pip install pkg 2>&1 | tail -5",
            "cd /app && pip install pkg 2>&1 | grep -E 'error|Collecting' | head -20",
            "cd /app && pip install pkg 2>&1 | grep -B3 'ImportError' | head -15",
            "cd /app && pip install pkg 2>&1 | grep 'Preparing' | tail -10",
        ];
        for c in &cmds[..3] {
            assert!(s.record_filter_pipe_base(c).is_none());
        }
        let caught = s.record_filter_pipe_base(cmds[3]);
        assert!(caught.is_some(), "4th re-run with different filter pipes must fire");

        // Masked pipe failure detects `pip install ... | tail -3` that exited 0 with error output.
        assert!(TurnState::output_has_masked_pipe_failure(
            "cd /app && pip install pkg 2>&1 | tail -3",
            "ERROR: subprocess-exited-with-error"
        ));
        assert!(!TurnState::output_has_masked_pipe_failure(
            "cd /app && pip install pkg 2>&1 | tail -3",
            "Successfully installed pkg-1.0.0"
        ));
    }

    #[test]
    fn loop_detection_allows_recreating_deleted_file_while_blocking_existing_duplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let mut m = fresh_mutable(tmp.path());
        let mut s = fresh_state();
        let target = tmp.path().join("_test_run.py");
        let args = json!({"path": target.to_str().unwrap(), "content": "print('hi')\n"});

        // Create file on disk and repeat write_file 3x while it exists -> 3rd must block.
        std::fs::write(&target, "print('hi')\n").unwrap();
        assert!(s.check_loop_detection_in("write_file", &args, "1", &mut m, tmp.path()).is_none());
        assert!(s.check_loop_detection_in("write_file", &args, "2", &mut m, tmp.path()).is_none());
        assert!(
            s.check_loop_detection_in("write_file", &args, "3", &mut m, tmp.path()).is_some(),
            "duplicate write_file on existing file must still block"
        );

        // Once the file is deleted externally (e.g. `rm -f _test_run.py`), recreating it must succeed.
        std::fs::remove_file(&target).unwrap();
        assert!(
            s.check_loop_detection_in("write_file", &args, "4", &mut m, tmp.path()).is_none(),
            "write_file recreating a deleted file must not be loop-blocked"
        );
    }
}
