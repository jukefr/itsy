//! Full-Screen TUI runtime — ratatui port of `src/tui/fullscreen.js`.
//!
//! The JS source is a hand-rolled ANSI framebuffer renderer; the Rust port
//! achieves feature parity using `ratatui` widgets + `crossterm` events. The
//! public API mirrors the JS methods (snake_case) so the executor and the
//! command dispatcher can drive both implementations from the same call sites.
//!
//! Features ported:
//!   * Scrollback buffer with viewport + PageUp/PageDown nav
//!   * Streaming token rendering into a trailing assistant line
//!   * Tool indicators (running / ok / err) with coloured glyphs
//!   * Diff blocks (red `-` / green `+`) inside a bordered region
//!   * Status bar: model, token counts, cwd, task type, latency
//!   * Multi-line input area with cursor, history (Up/Down), Home/End edits
//!   * Slash command palette with fuzzy match against `crate::commands`
//!   * Approval modal (Yes/No) via `show_modal`
//!   * Multi-session tabs (top bar, Tab to cycle)
//!   * Toast notifications (`set_status`)
//!   * Themes (`ITSY_THEME=dark|light|minimal`)
//!   * Quit modal (Esc / Ctrl+Q)
//!   * Terminal resize handling

use std::env;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::{
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
        KeyModifiers, MouseEvent, MouseEventKind,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Tabs, Wrap};
use ratatui::Terminal;
use unicode_width::UnicodeWidthStr;

// ─── Themes ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub bg: Color,
    pub fg: Color,
    pub accent: Color,
    pub muted: Color,
    pub success: Color,
    pub error: Color,
    pub warning: Color,
    pub border: Color,
    pub status_bg: Color,
    pub input_bg: Color,
    pub brand: Color,
    pub brand_dim: Color,
    pub cmd_highlight: Color,
}

impl Theme {
    pub const fn dark() -> Self {
        Self {
            bg: Color::Rgb(15, 15, 15),
            fg: Color::Rgb(190, 190, 195),
            accent: Color::Rgb(180, 180, 185),
            muted: Color::Rgb(90, 90, 100),
            success: Color::Rgb(140, 200, 140),
            error: Color::Rgb(220, 90, 90),
            warning: Color::Rgb(220, 180, 80),
            border: Color::Rgb(50, 50, 55),
            status_bg: Color::Rgb(20, 20, 22),
            input_bg: Color::Rgb(18, 18, 20),
            brand: Color::Rgb(220, 220, 225),
            brand_dim: Color::Rgb(120, 120, 130),
            cmd_highlight: Color::Rgb(160, 140, 200),
        }
    }

    pub const fn light() -> Self {
        Self {
            bg: Color::Rgb(250, 250, 252),
            fg: Color::Rgb(30, 30, 40),
            accent: Color::Rgb(60, 60, 70),
            muted: Color::Rgb(140, 140, 160),
            success: Color::Rgb(20, 160, 60),
            error: Color::Rgb(200, 40, 40),
            warning: Color::Rgb(180, 130, 0),
            border: Color::Rgb(200, 200, 210),
            status_bg: Color::Rgb(235, 235, 240),
            input_bg: Color::Rgb(245, 245, 248),
            brand: Color::Rgb(40, 40, 50),
            brand_dim: Color::Rgb(120, 120, 130),
            cmd_highlight: Color::Rgb(100, 80, 160),
        }
    }

    pub const fn minimal() -> Self {
        Self {
            bg: Color::Reset,
            fg: Color::Reset,
            accent: Color::Gray,
            muted: Color::DarkGray,
            success: Color::Green,
            error: Color::Red,
            warning: Color::Yellow,
            border: Color::DarkGray,
            status_bg: Color::Reset,
            input_bg: Color::Reset,
            brand: Color::White,
            brand_dim: Color::Gray,
            cmd_highlight: Color::Magenta,
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "light" => Self::light(),
            "minimal" => Self::minimal(),
            _ => Self::dark(),
        }
    }

    pub fn from_env() -> Self {
        Self::from_name(&env::var("ITSY_THEME").unwrap_or_else(|_| "dark".into()))
    }
}

// ─── Chat model ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatRole {
    User,
    Assistant,
    System,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Ok,
    Err,
}

#[derive(Debug, Clone)]
pub enum ChatLine {
    /// Plain text line for the given role. May contain newlines (wrapped at
    /// render time by ratatui).
    Text { role: ChatRole, text: String },
    /// Reasoning / thinking text from the model. Rendered dim + italic when
    /// `show_thinking` is on, hidden when off. The text may contain newlines.
    Thinking(String),
    /// Tool indicator: `[⚙ name] running... <msg>` or `[✓ name] <msg>`.
    Tool { name: String, status: ToolStatus, msg: String },
    /// Diff header introducing a block.
    DiffHeader { path: String, line: u32 },
    /// `-` line inside a diff block.
    DiffOld(String),
    /// `+` line inside a diff block.
    DiffNew(String),
    /// `... (N more)` truncation marker.
    DiffMore(String),
    /// Spacer between chat messages.
    Spacer,
}

#[derive(Debug, Clone, Default)]
pub struct SessionTab {
    pub title: String,
    pub chat_lines: Vec<ChatLine>,
    pub scroll: i32, // 0 = pinned to bottom, negative = scrolled up
    /// Maximum wrapped scroll offset computed on the most recent render frame.
    pub max_scroll: i32,
    pub streaming: bool,
}

#[derive(Debug, Clone)]
pub struct CommandSpec {
    pub cmd: &'static str,
    pub alias: Option<&'static str>,
    pub desc: &'static str,
}

const COMMANDS: &[CommandSpec] = &[
    CommandSpec { cmd: "/quit", alias: Some("/q"), desc: "Exit itsy" },
    CommandSpec { cmd: "/clear", alias: None, desc: "Reset conversation" },
    CommandSpec { cmd: "/model", alias: None, desc: "Show/switch model" },
    CommandSpec { cmd: "/endpoint", alias: None, desc: "Switch API endpoint" },
    CommandSpec { cmd: "/stats", alias: None, desc: "Session statistics" },
    CommandSpec { cmd: "/tokens", alias: None, desc: "Token usage report" },
    CommandSpec { cmd: "/budget", alias: None, desc: "Context window budget" },
    CommandSpec { cmd: "/files", alias: None, desc: "List project files" },
    CommandSpec { cmd: "/diff", alias: None, desc: "Git diff summary" },
    CommandSpec { cmd: "/git", alias: None, desc: "Run git command" },
    CommandSpec { cmd: "/memory", alias: None, desc: "View project memory" },
    CommandSpec { cmd: "/trace", alias: None, desc: "View execution traces" },
    CommandSpec { cmd: "/eval", alias: None, desc: "Run prompt evaluation" },
    CommandSpec { cmd: "/profile", alias: None, desc: "Model profile + routing" },
    CommandSpec { cmd: "/skill", alias: Some("/skills"), desc: "Manage reusable skills" },
    CommandSpec { cmd: "/plugin", alias: Some("/plugins"), desc: "Manage plugins" },
    CommandSpec { cmd: "/lsp", alias: None, desc: "Language server control" },
    CommandSpec { cmd: "/web", alias: None, desc: "Toggle web search/fetch" },
    CommandSpec { cmd: "/auto-approve", alias: None, desc: "Toggle auto-approve" },
    CommandSpec { cmd: "/checkpoint", alias: None, desc: "Manual snapshot" },
    CommandSpec { cmd: "/rollback", alias: None, desc: "Restore last snapshot" },
    CommandSpec { cmd: "/sessions", alias: None, desc: "List/resume sessions" },
    CommandSpec { cmd: "/session", alias: Some("/multi"), desc: "Parallel sessions" },
    CommandSpec { cmd: "/share", alias: None, desc: "Export session" },
    CommandSpec { cmd: "/undo", alias: None, desc: "Revert last edit" },
    CommandSpec { cmd: "/compact", alias: None, desc: "Trim conversation history" },
    CommandSpec { cmd: "/version", alias: None, desc: "Show itsy version" },
    CommandSpec { cmd: "/help", alias: Some("/?"), desc: "Show all commands" },
];

/// Result returned from a blocking modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionResult {
    Selected(usize),
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct PendingModal {
    pub prompt: String,
    pub options: Vec<String>,
    pub selection: usize,
    /// Set to `Some` by the event loop once a choice is made.
    pub resolved: Option<SelectionResult>,
}

const MAX_CHAT_LINES: usize = 5000;
const MAX_HISTORY: usize = 500;

/// Tick counter advanced once per render frame — used to drive the OMP
/// status-line spinner.
pub static SPINNER_TICK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Condvar signalling modal resolution or quit so `show_modal` never busy-waits.
static MODAL_CV: parking_lot::Condvar = parking_lot::Condvar::new();

#[derive(Debug)]
pub struct FullscreenState {
    pub theme: Theme,
    pub sessions: Vec<SessionTab>,
    pub active_session: usize,
    pub input: String,
    pub input_cursor: usize, // byte offset into input
    pub history: Vec<String>,
    pub history_idx: usize,
    pub palette_open: bool,
    pub palette_selection: usize,
    pub palette_scroll: usize,
    pub status: String,
    pub status_set_at: Option<Instant>,
    pub model: String,
    pub token_prompt: u32,
    pub token_completion: u32,
    pub task_type: String,
    pub latency_ms: u64,
    pub cwd: PathBuf,
    pub modal: Option<PendingModal>,
    pub quit_confirm: bool,
    pub quit: bool,
    /// True while an agent turn is actively running. Ctrl+C triggers a
    /// cooperative interrupt first while busy rather than abandoning the turn.
    pub busy: bool,
    /// Set by Ctrl+L to force a full terminal clear + repaint on next frame.
    pub force_redraw: bool,
    /// Whether to render `ChatLine::Thinking(_)` lines. Default off — toggle
    /// with Ctrl+T. When off, thinking content is still stored so flipping
    /// the toggle reveals already-streamed reasoning.
    pub show_thinking: bool,

    // ── OMP-style widget surface (additive — old fields above still used) ──
    /// Rich color palette used by the new OMP widgets. Reads `ITSY_THEME=light`
    /// / `=minimal` / `=dark` (default).
    pub omp_theme: crate::fullscreen_widgets::theme::Theme,
    /// Symbol preset (unicode / ascii). Reads `ITSY_SYMBOLS=ascii`.
    pub omp_symbols: crate::fullscreen_widgets::symbols::SymbolTheme,
    /// Plan / TODO tracker rendered above the status line. Empty → hidden.
    pub todo: crate::fullscreen_widgets::todo::TodoWidget,
    /// USD cost surfaced in the status line.
    pub cost_usd: f64,
    /// Total turns + tool calls (for status-line counters).
    pub turn_count: u32,
    pub tool_count: u32,
    /// Detected context window (for status-line "used/window" segment).
    pub context_window: u32,
}

impl Default for FullscreenState {
    fn default() -> Self {
        let theme_name = env::var("ITSY_THEME").unwrap_or_else(|_| "dark".into());
        let symbol_name = env::var("ITSY_SYMBOLS").unwrap_or_else(|_| "unicode".into());
        let settings_model = crate::settings::get().model_name.clone();
        let initial_model = if settings_model.is_empty() {
            "unknown".to_string()
        } else {
            settings_model
        };
        Self {
            theme: Theme::from_env(),
            sessions: vec![SessionTab { title: "main".into(), ..Default::default() }],
            active_session: 0,
            input: String::new(),
            input_cursor: 0,
            history: Vec::new(),
            history_idx: 0,
            palette_open: false,
            palette_selection: 0,
            palette_scroll: 0,
            status: String::new(),
            status_set_at: None,
            model: initial_model,
            token_prompt: 0,
            token_completion: 0,
            task_type: String::new(),
            latency_ms: 0,
            cwd: env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            modal: None,
            quit_confirm: false,
            quit: false,
            busy: false,
            force_redraw: false,
            show_thinking: env::var("ITSY_SHOW_THINKING").ok().as_deref() == Some("1"),
            omp_theme: crate::fullscreen_widgets::theme::Theme::from_name(&theme_name),
            omp_symbols: crate::fullscreen_widgets::symbols::SymbolTheme::from_name(&symbol_name),
            todo: crate::fullscreen_widgets::todo::TodoWidget::new("Plan"),
            cost_usd: 0.0,
            turn_count: 0,
            tool_count: 0,
            context_window: 0,
        }
    }
}

impl FullscreenState {
    fn active_mut(&mut self) -> &mut SessionTab {
        let idx = self.active_session.min(self.sessions.len().saturating_sub(1));
        &mut self.sessions[idx]
    }

    fn active(&self) -> &SessionTab {
        let idx = self.active_session.min(self.sessions.len().saturating_sub(1));
        &self.sessions[idx]
    }

    fn push_line(&mut self, line: ChatLine) {
        let tab = self.active_mut();
        tab.chat_lines.push(line);
        tab.scroll = 0;
        if tab.chat_lines.len() > MAX_CHAT_LINES {
            let drop = tab.chat_lines.len() - MAX_CHAT_LINES;
            tab.chat_lines.drain(0..drop);
        }
    }
}

pub type SharedState = Arc<Mutex<FullscreenState>>;

pub struct Fullscreen {
    pub state: SharedState,
}

impl Fullscreen {
    pub fn new() -> Self {
        Self { state: Arc::new(Mutex::new(FullscreenState::default())) }
    }

    pub fn with_theme(theme: Theme) -> Self {
        Self { state: Arc::new(Mutex::new(FullscreenState { theme, ..Default::default() })) }
    }

    pub fn with_theme_name(name: &str) -> Self {
        Self {
            state: Arc::new(Mutex::new(FullscreenState {
                theme: Theme::from_name(name),
                omp_theme: crate::fullscreen_widgets::theme::Theme::from_name(name),
                ..Default::default()
            })),
        }
    }

    pub fn set_busy(&self, busy: bool) {
        self.state.lock().busy = busy;
    }

    // ── Public API mirroring the JS class ────────────────────────────────

    pub fn add_chat(&self, role: ChatRole, text: impl Into<String>) {
        let text = text.into();
        let role_label = match role {
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::System => "system",
            ChatRole::Tool => "tool",
        };
        crate::session_log::log(&format!("[chat:{role_label}] {text}"));
        let mut st = self.state.lock();
        st.push_line(ChatLine::Text { role, text });
        st.push_line(ChatLine::Spacer);
    }

    pub fn add_tool(&self, name: &str, status: &str, msg: &str) {
        crate::session_log::log(&format!("[tool] {name} status={status} msg={msg}"));
        let status = match status {
            "ok" => ToolStatus::Ok,
            "err" | "error" => ToolStatus::Err,
            _ => ToolStatus::Running,
        };
        let mut st = self.state.lock();
        st.push_line(ChatLine::Tool {
            name: name.to_string(),
            status,
            msg: msg.to_string(),
        });
    }

    /// Find the most recent `Tool` line that matches `name` and is still
    /// `Running`, and update it in place with the terminal status + message.
    /// Falls back to pushing a fresh tool line if no running line is found —
    /// guarantees the result is always visible.
    pub fn finish_tool(&self, name: &str, status: &str, msg: &str) {
        crate::session_log::log(&format!("[tool-finish] {name} status={status} msg={msg}"));
        let new_status = match status {
            "ok" => ToolStatus::Ok,
            "err" | "error" => ToolStatus::Err,
            _ => ToolStatus::Running,
        };
        let mut st = self.state.lock();
        let tab = st.active_mut();
        for line in tab.chat_lines.iter_mut().rev() {
            if let ChatLine::Tool { name: n, status: s, msg: m } = line {
                if n == name && *s == ToolStatus::Running {
                    *s = new_status;
                    *m = msg.to_string();
                    return;
                }
            }
        }
        // No running line — push a fresh one.
        tab.chat_lines.push(ChatLine::Tool {
            name: name.to_string(),
            status: new_status,
            msg: msg.to_string(),
        });
    }

    pub fn add_diff(&self, path: &str, old_str: &str, new_str: &str, line: u32) {
        const MAX: usize = 8;
        let mut st = self.state.lock();
        st.push_line(ChatLine::DiffHeader { path: path.into(), line });
        let old_lines: Vec<&str> = old_str.split('\n').collect();
        let new_lines: Vec<&str> = new_str.split('\n').collect();
        for l in old_lines.iter().take(MAX) {
            st.push_line(ChatLine::DiffOld((*l).into()));
        }
        if old_lines.len() > MAX {
            st.push_line(ChatLine::DiffMore(format!("... ({} more)", old_lines.len() - MAX)));
        }
        for l in new_lines.iter().take(MAX) {
            st.push_line(ChatLine::DiffNew((*l).into()));
        }
        if new_lines.len() > MAX {
            st.push_line(ChatLine::DiffMore(format!("... ({} more)", new_lines.len() - MAX)));
        }
        st.push_line(ChatLine::Spacer);
    }

    pub fn set_streaming(&self, s: bool) {
        let mut st = self.state.lock();
        st.active_mut().streaming = s;
    }

    pub fn stream_token(&self, token: &str) {
        let mut st = self.state.lock();
        // Append to a trailing Assistant Text line; otherwise create one.
        let need_new = !matches!(st.active().chat_lines.last(), Some(ChatLine::Text { role: ChatRole::Assistant, .. }));
        if need_new {
            st.push_line(ChatLine::Text { role: ChatRole::Assistant, text: String::new() });
        }
        // Now mutate the trailing text in place.
        let tab = st.active_mut();
        if let Some(ChatLine::Text { text, .. }) = tab.chat_lines.last_mut() {
            text.push_str(token);
        }
        tab.scroll = 0;
    }

    pub fn end_stream(&self) {
        let mut st = self.state.lock();
        st.active_mut().streaming = false;
        st.push_line(ChatLine::Spacer);
    }

    pub fn set_status(&self, status: impl Into<String>) {
        let mut st = self.state.lock();
        st.status = status.into();
        st.status_set_at = Some(Instant::now());
    }

    pub fn set_model(&self, name: impl Into<String>) {
        self.state.lock().model = name.into();
    }

    pub fn set_token_count(&self, prompt: u32, completion: u32) {
        let mut st = self.state.lock();
        st.token_prompt = prompt;
        st.token_completion = completion;
    }

    pub fn set_task_type(&self, s: impl Into<String>) {
        self.state.lock().task_type = s.into();
    }

    pub fn set_latency(&self, ms: u64) {
        self.state.lock().latency_ms = ms;
    }

    /// Append a thinking / reasoning block to the chat. Shown dim + italic
    /// when `show_thinking` is on; preserved in state when off (toggle later).
    pub fn add_thinking(&self, text: impl Into<String>) {
        let text = text.into();
        crate::session_log::log(&format!("[thinking] {text}"));
        let mut st = self.state.lock();
        st.push_line(ChatLine::Thinking(text));
    }

    /// Stream-append a thinking token to the trailing `Thinking(_)` line.
    /// Creates a new thinking line if the last entry isn't already one.
    pub fn stream_thinking_token(&self, token: &str) {
        let mut st = self.state.lock();
        let needs_new = !matches!(st.active().chat_lines.last(), Some(ChatLine::Thinking(_)));
        if needs_new {
            st.push_line(ChatLine::Thinking(String::new()));
        }
        let tab = st.active_mut();
        if let Some(ChatLine::Thinking(buf)) = tab.chat_lines.last_mut() {
            buf.push_str(token);
        }
        tab.scroll = 0;
    }

    /// Toggle the show-thinking flag. Useful for binding to Ctrl+T from a
    /// programmatic caller; the TUI does its own binding internally.
    pub fn toggle_thinking(&self) {
        let mut st = self.state.lock();
        st.show_thinking = !st.show_thinking;
    }

    pub fn set_show_thinking(&self, on: bool) {
        self.state.lock().show_thinking = on;
    }

    // ── OMP widget setters ─────────────────────────────────────────────

    /// Replace the plan/TODO list shown above the status line.
    /// Pass `&[]` to hide the widget.
    pub fn set_todo(&self, items: Vec<crate::fullscreen_widgets::todo::TodoItem>) {
        let mut st = self.state.lock();
        st.todo.items = items;
    }

    /// Add a single TODO item.
    pub fn push_todo(
        &self,
        label: impl Into<String>,
        state: crate::fullscreen_widgets::todo::TodoState,
    ) {
        let mut st = self.state.lock();
        st.todo.push(label.into(), state);
    }

    /// Toggle the plan/TODO widget between compact (header only) and expanded.
    pub fn set_todo_expanded(&self, expanded: bool) {
        self.state.lock().todo.expanded = expanded;
    }

    /// Update accumulated USD cost surfaced in the status line.
    pub fn set_cost_usd(&self, cost: f64) {
        self.state.lock().cost_usd = cost;
    }

    /// Bump the per-turn / per-tool counters surfaced in the status line.
    pub fn record_turn(&self) { self.state.lock().turn_count += 1; }
    pub fn record_tool_call(&self) { self.state.lock().tool_count += 1; }

    /// Set the detected context window (used for the `12k/32k` segment).
    pub fn set_context_window(&self, window: u32) {
        self.state.lock().context_window = window;
    }

    pub fn new_session(&self, title: impl Into<String>) {
        let mut st = self.state.lock();
        st.sessions.push(SessionTab { title: title.into(), ..Default::default() });
        st.active_session = st.sessions.len() - 1;
    }

    /// Request a blocking modal. Blocks on a condition variable until the event
    /// loop resolves the user's choice or the UI quits (returning `Cancelled`).
    pub fn show_modal(&self, prompt: impl Into<String>, options: Vec<String>) -> SelectionResult {
        let mut st = self.state.lock();
        if st.quit {
            return SelectionResult::Cancelled;
        }
        st.modal = Some(PendingModal {
            prompt: prompt.into(),
            options,
            selection: 0,
            resolved: None,
        });
        loop {
            if let Some(m) = st.modal.as_mut() {
                if let Some(res) = m.resolved.take() {
                    st.modal = None;
                    return res;
                }
            }
            if st.quit {
                st.modal = None;
                return SelectionResult::Cancelled;
            }
            MODAL_CV.wait(&mut st);
        }
    }

    pub fn request_quit(&self) {
        self.state.lock().quit = true;
        MODAL_CV.notify_all();
    }
}

impl Default for Fullscreen {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Helpers ──────────────────────────────────────────────────────────────

fn cursor_byte_to_char_idx(s: &str, byte_idx: usize) -> usize {
    s.char_indices().take_while(|(b, _)| *b < byte_idx).count()
}

fn insert_str_at(s: &mut String, byte_idx: usize, text: &str) {
    s.insert_str(byte_idx, text);
}

fn remove_prev_char(s: &mut String, byte_idx: usize) -> usize {
    if byte_idx == 0 {
        return 0;
    }
    // Find previous char boundary.
    let mut prev = byte_idx - 1;
    while prev > 0 && !s.is_char_boundary(prev) {
        prev -= 1;
    }
    s.replace_range(prev..byte_idx, "");
    prev
}

fn remove_next_char(s: &mut String, byte_idx: usize) {
    if byte_idx >= s.len() {
        return;
    }
    let mut end = byte_idx + 1;
    while end < s.len() && !s.is_char_boundary(end) {
        end += 1;
    }
    s.replace_range(byte_idx..end, "");
}

fn next_char_boundary(s: &str, byte_idx: usize) -> usize {
    if byte_idx >= s.len() {
        return s.len();
    }
    let mut end = byte_idx + 1;
    while end < s.len() && !s.is_char_boundary(end) {
        end += 1;
    }
    end
}

fn prev_char_boundary(s: &str, byte_idx: usize) -> usize {
    if byte_idx == 0 {
        return 0;
    }
    let mut prev = byte_idx - 1;
    while prev > 0 && !s.is_char_boundary(prev) {
        prev -= 1;
    }
    prev
}

fn palette_items() -> Vec<crate::fullscreen_widgets::slash_overlay::SlashItem> {
    COMMANDS
        .iter()
        .map(|c| crate::fullscreen_widgets::slash_overlay::SlashItem {
            name: c.cmd.into(),
            description: c.desc.into(),
            alias: c.alias.map(|s| s.into()),
        })
        .collect()
}

/// Unified palette match list used by BOTH rendering and keyboard selection
/// (Up/Down/Enter), so the highlighted row is always the command executed.
fn palette_matches(filter: &str) -> Vec<crate::fullscreen_widgets::slash_overlay::Match> {
    let items = palette_items();
    crate::fullscreen_widgets::slash_overlay::filter(&items, filter)
}

#[cfg(test)]
fn filtered_commands(filter: &str) -> Vec<&'static CommandSpec> {
    palette_matches(filter)
        .into_iter()
        .filter_map(|m| COMMANDS.iter().find(|c| c.cmd == m.item.name))
        .collect()
}

// ─── Rendering ────────────────────────────────────────────────────────────

/// Compute the wrapped visual row count for a list of `Line`s at `width`
/// columns (word-wrap aware, matching Ratatui's `Wrap { trim: false }`).
fn wrapped_visual_line_count(lines: &[Line<'_>], width: u16) -> usize {
    let max_w = width as usize;
    if max_w == 0 {
        return 0;
    }
    let mut total = 0usize;
    for line in lines {
        let mut col = 0usize;
        let mut rows = 1usize;
        let full: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        if full.is_empty() {
            total += 1;
            continue;
        }
        // Word-wrap simulation matching Ratatui's WordWrapper (`trim: false`).
        for word in full.split_inclusive(|c: char| c.is_whitespace()) {
            let w = UnicodeWidthStr::width(word);
            if col > 0 && col + w > max_w {
                rows += 1;
                col = 0;
            }
            if w > max_w {
                // Single word longer than viewport wraps across multiple rows.
                let extra = w.saturating_sub(1) / max_w;
                rows += extra;
                col = ((w - 1) % max_w) + 1;
            } else {
                col += w;
            }
        }
        total += rows;
    }
    total
}

fn render_chat_lines<'a>(
    lines: &'a [ChatLine],
    theme: &Theme,
    show_thinking: bool,
    omp_theme: &crate::fullscreen_widgets::theme::Theme,
) -> Vec<Line<'a>> {
    let mut out = Vec::with_capacity(lines.len() * 2);
    for cl in lines.iter() {
        match cl {
            ChatLine::Text { role, text } => {
                let (prefix, prefix_style) = match role {
                    ChatRole::User => (
                        " You: ",
                        Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                    ),
                    ChatRole::Assistant => (
                        " AI:  ",
                        Style::default().fg(theme.success).add_modifier(Modifier::BOLD),
                    ),
                    ChatRole::System => ("      ", Style::default().fg(theme.muted)),
                    ChatRole::Tool => ("      ", Style::default().fg(theme.accent)),
                };
                let body_style = match role {
                    ChatRole::System => Style::default().fg(theme.muted),
                    _ => Style::default().fg(theme.fg),
                };
                // Split on newlines so the prefix appears only on the first line.
                let parts: Vec<&str> = text.split('\n').collect();
                for (i, part) in parts.iter().enumerate() {
                    if i == 0 {
                        out.push(Line::from(vec![
                            Span::styled(prefix, prefix_style),
                            Span::styled((*part).to_string(), body_style),
                        ]));
                    } else {
                        out.push(Line::from(vec![
                            Span::raw("      "),
                            Span::styled((*part).to_string(), body_style),
                        ]));
                    }
                }
            }
            ChatLine::Tool { name, status, msg } => {
                let (glyph, glyph_style) = match status {
                    ToolStatus::Running => (
                        "⚙",
                        Style::default().fg(theme.accent),
                    ),
                    ToolStatus::Ok => (
                        "✓",
                        Style::default().fg(theme.success),
                    ),
                    ToolStatus::Err => (
                        "✗",
                        Style::default().fg(theme.error),
                    ),
                };
                let mut spans = vec![
                    Span::raw(" "),
                    Span::styled(glyph, glyph_style),
                    Span::raw(" ["),
                    Span::styled(name.clone(), Style::default().fg(theme.accent)),
                    Span::raw("] "),
                ];
                if matches!(status, ToolStatus::Running) && !msg.contains("running") {
                    spans.push(Span::styled("running... ", Style::default().fg(theme.muted)));
                }
                spans.push(Span::styled(msg.clone(), Style::default().fg(theme.muted)));
                out.push(Line::from(spans));
            }
            ChatLine::DiffHeader { path, line } => {
                out.push(Line::from(vec![
                    Span::styled("  ┌─ ", Style::default().fg(theme.border)),
                    Span::styled(
                        format!("{path}:{line}"),
                        Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            ChatLine::DiffOld(s) => {
                out.push(Line::from(vec![
                    Span::styled("  │ ", Style::default().fg(theme.border)),
                    Span::styled(format!("- {s}"), Style::default().fg(theme.error)),
                ]));
            }
            ChatLine::DiffNew(s) => {
                out.push(Line::from(vec![
                    Span::styled("  │ ", Style::default().fg(theme.border)),
                    Span::styled(format!("+ {s}"), Style::default().fg(theme.success)),
                ]));
            }
            ChatLine::DiffMore(s) => {
                out.push(Line::from(vec![
                    Span::styled("  │ ", Style::default().fg(theme.border)),
                    Span::styled(s.clone(), Style::default().fg(theme.muted)),
                ]));
            }
            ChatLine::Thinking(text) => {
                // Hidden unless show_thinking is on. Anti-regression: the
                // text is preserved in state, only the render is suppressed.
                if !show_thinking { continue; }
                let style = Style::default()
                    .fg(omp_theme.thinking_text)
                    .add_modifier(Modifier::ITALIC | Modifier::DIM);
                let parts: Vec<&str> = text.split('\n').collect();
                for (i, part) in parts.iter().enumerate() {
                    let prefix = if i == 0 { " ⠁ " } else { "   " };
                    out.push(Line::from(vec![
                        Span::styled(prefix, Style::default().fg(omp_theme.thinking_text)),
                        Span::styled((*part).to_string(), style),
                    ]));
                }
            }
            ChatLine::Spacer => {
                out.push(Line::from(""));
            }
        }
    }
    out
}

fn render_welcome(theme: &Theme, width: u16) -> Vec<Line<'static>> {
    let logo: &[&str] = if width >= 80 {
        &[
            "██╗████████╗███████╗██╗   ██╗",
            "██║╚══██╔══╝██╔════╝╚██╗ ██╔╝",
            "██║   ██║   ███████╗ ╚████╔╝ ",
            "██║   ██║   ╚════██║  ╚██╔╝  ",
            "██║   ██║   ███████║   ██║   ",
            "╚═╝   ╚═╝   ╚══════╝   ╚═╝   ",
        ]
    } else {
        &["i t s y"]
    };
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(""));
    for l in logo {
        lines.push(Line::from(Span::styled(
            (*l).to_string(),
            Style::default().fg(theme.brand).add_modifier(Modifier::BOLD),
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!("v{}", env!("CARGO_PKG_VERSION")),
        Style::default().fg(theme.muted),
    )));
    lines.push(Line::from(""));
    let hints = [
        ("/help", "show help", "ctrl+l"),
        ("/model", "switch model", ""),
        ("/memory", "project memory", ""),
        ("/skill", "manage skills", ""),
        ("/quit", "exit", "ctrl+c"),
    ];
    for (c, d, s) in hints {
        lines.push(Line::from(vec![
            Span::styled(format!("  {:<10}", c), Style::default().fg(theme.cmd_highlight)),
            Span::styled(format!(" {:<18}", d), Style::default().fg(theme.fg)),
            Span::styled(s.to_string(), Style::default().fg(theme.muted)),
        ]));
    }
    lines
}

fn render_status_bar(st: &FullscreenState, width: u16) -> Line<'static> {
    use crate::fullscreen_widgets::status_line::{GitState, StatusLine};

    let cwd = st.cwd.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| st.cwd.display().to_string());

    let busy_label = if !st.status.is_empty() {
        Some(st.status.clone())
    } else if !st.task_type.is_empty() {
        Some(st.task_type.clone())
    } else {
        None
    };
    let spinner_tick = if st.active().streaming || busy_label.is_some() {
        Some(SPINNER_TICK.load(std::sync::atomic::Ordering::Relaxed))
    } else {
        None
    };

    let sl = StatusLine {
        model: Some(st.model.clone()),
        path: Some(cwd),
        git: GitState::None, // populated by the agent when a git probe runs
        context_used: (st.token_prompt + st.token_completion) as u64,
        context_window: st.context_window as u64,
        cost_usd: st.cost_usd,
        turn_count: st.turn_count,
        tool_count: st.tool_count,
        spinner_tick,
        busy_label,
    };
    sl.render(width, &st.omp_theme, &st.omp_symbols)
}

fn render_input<'a>(st: &'a FullscreenState) -> Paragraph<'a> {
    let theme = &st.theme;
    let mut title = if st.palette_open {
        "itsy  ↑↓ navigate  enter select  esc cancel".to_string()
    } else {
        "itsy".to_string()
    };
    // Show the thinking-toggle state as a small badge in the input title.
    // OFF: blank. ON: "  · thinking on  (ctrl+t)".
    if st.show_thinking {
        title.push_str("  · thinking on  (ctrl+t)");
    }
    Paragraph::new(Line::from(vec![
        Span::styled(" > ", Style::default().fg(theme.muted)),
        Span::styled(st.input.clone(), Style::default().fg(theme.fg)),
    ]))
    .wrap(Wrap { trim: false })
    .style(Style::default().bg(theme.input_bg))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme.border))
            .title(Span::styled(
                title,
                Style::default().fg(theme.accent),
            )),
    )
}

fn render_palette(st: &FullscreenState, area: Rect) -> (Paragraph<'static>, Rect) {
    use crate::fullscreen_widgets::slash_overlay::render_overlay;

    let matches = palette_matches(&st.input);

    // Selection is clamped against the live match count so a narrow filter
    // never points past the end.
    let visible_max: usize = (area.y.saturating_sub(2).clamp(3, 12)) as usize;
    let visible = matches.len().min(visible_max);
    let sel = st.palette_selection.min(matches.len().saturating_sub(1));

    let width = area.width.min(70);
    let lines = render_overlay(&matches, sel, width, visible_max, &st.omp_theme, &st.omp_symbols);
    let h = (visible.max(1) as u16) + 2; // body + top/bottom borders
    let x = area.x;
    let y = area.y.saturating_sub(h);
    let rect = Rect { x, y, width, height: h };
    (Paragraph::new(lines), rect)
}

fn render_modal<'a>(modal: &'a PendingModal, area: Rect, theme: &Theme) -> (Paragraph<'a>, Rect) {
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        modal.prompt.clone(),
        Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(""));
    for (i, opt) in modal.options.iter().enumerate() {
        let style = if i == modal.selection {
            Style::default().fg(theme.accent).add_modifier(Modifier::REVERSED)
        } else {
            Style::default().fg(theme.fg)
        };
        lines.push(Line::from(Span::styled(format!(" {}. {} ", i + 1, opt), style)));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  ↑↓ select   enter confirm   esc cancel ".to_string(),
        Style::default().fg(theme.muted),
    )));
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.warning))
        .title(Span::styled(" confirm ", Style::default().fg(theme.warning)));
    let p = Paragraph::new(lines).block(block).alignment(Alignment::Left);
    let w = area.width.clamp(20, 60);
    let h = (modal.options.len() as u16 + 5).min(area.height.saturating_sub(2)).max(5);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (p, Rect { x, y, width: w, height: h })
}

fn render_quit_confirm<'a>(area: Rect, theme: &Theme) -> (Paragraph<'a>, Rect) {
    let lines = vec![
        Line::from(""),
        Line::from(Span::styled(
            "Quit itsy?".to_string(),
            Style::default().fg(theme.warning).add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "  y to confirm    n / esc to cancel  ".to_string(),
            Style::default().fg(theme.muted),
        )),
    ];
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme.warning))
        .title(Span::styled(" quit? ", Style::default().fg(theme.warning)));
    let p = Paragraph::new(lines).block(block).alignment(Alignment::Center);
    let w = 36u16.min(area.width.saturating_sub(2));
    let h = 6u16.min(area.height.saturating_sub(2));
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (p, Rect { x, y, width: w, height: h })
}

// ─── Event loop ───────────────────────────────────────────────────────────

/// Run an interactive fullscreen loop. `on_submit` is invoked when the user
struct FullscreenTerminalGuard;

impl FullscreenTerminalGuard {
    fn restore() {
        let _ = execute!(io::stdout(), DisableBracketedPaste, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

impl Drop for FullscreenTerminalGuard {
    fn drop(&mut self) {
        Self::restore();
    }
}

static PANIC_HOOK_INSTALLED: std::sync::Once = std::sync::Once::new();

fn install_terminal_panic_hook() {
    PANIC_HOOK_INSTALLED.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            FullscreenTerminalGuard::restore();
            prev(info);
        }));
    });
}

/// presses Enter on non-slash text. `on_command` is invoked for `/...` lines.
pub fn run_loop<F, G>(state: SharedState, mut on_submit: F, mut on_command: G) -> io::Result<()>
where
    F: FnMut(String),
    G: FnMut(String),
{
    install_terminal_panic_hook();
    enable_raw_mode()?;
    let _term_guard = FullscreenTerminalGuard;
    let mut stdout = io::stdout();
    // Note: mouse capture intentionally NOT enabled. Some terminals leak
    // partial SGR mouse-tracking bytes (e.g. "<35;50;15M") onto stdout when
    // the TUI interleaves crossterm event reads with raw `println!` writes
    // from the agent loop, leaving garbled digits on screen. PageUp/PageDown
    // cover scroll; no other interaction needs the mouse.
    execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)?;
    let backend = CrosstermBackend::new(stdout);
    let mut term = Terminal::new(backend)?;

    let res = (|| -> io::Result<()> {
        loop {
            let (need_quit, need_clear) = {
                let mut st = state.lock();
                let clear = std::mem::take(&mut st.force_redraw);
                (st.quit, clear)
            };
            if need_quit {
                break;
            }
            if need_clear {
                let _ = term.clear();
            }

            // Auto-clear status toast after 5s.
            {
                let mut st = state.lock();
                if let Some(t) = st.status_set_at {
                    if t.elapsed() > Duration::from_secs(5) {
                        st.status.clear();
                        st.status_set_at = None;
                    }
                }
            }

            term.draw(|f| {
                let area = f.area();
                let mut st = state.lock();
                let theme = st.theme;

                // Dynamic multi-line input height (3..=6 rows) so wrapped
                // prompts remain visible instead of overflowing off-screen.
                let inner_input_w = area.width.saturating_sub(2).max(1) as usize;
                let prompt_plus_input = format!(" > {}", st.input);
                let input_visual_lines: usize = prompt_plus_input
                    .split('\n')
                    .map(|seg| {
                        let w = UnicodeWidthStr::width(seg);
                        w.div_ceil(inner_input_w).max(1)
                    })
                    .sum();
                let input_h = (input_visual_lines as u16 + 2).clamp(3, 6);

                // Layout: tabs (1) | chat (min) | todo (N or 0) | input (3..=6) | status (1)
                let todo_lines = st.todo.render(&st.omp_theme, &st.omp_symbols);
                let todo_h = todo_lines.len() as u16;
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(1),
                        Constraint::Min(1),
                        Constraint::Length(todo_h),
                        Constraint::Length(input_h),
                        Constraint::Length(1),
                    ])
                    .split(area);

                // Tabs
                let tabs: Vec<Line> = st
                    .sessions
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let style = if i == st.active_session {
                            Style::default()
                                .fg(theme.brand)
                                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
                        } else {
                            Style::default().fg(theme.muted)
                        };
                        Line::from(Span::styled(format!(" {} ", s.title), style))
                    })
                    .collect();
                let tabs_widget = Tabs::new(tabs)
                    .select(st.active_session)
                    .divider("│")
                    .style(Style::default().bg(theme.status_bg));
                f.render_widget(tabs_widget, chunks[0]);

                // Chat — compute exact wrapped visual line count via Ratatui's
                // `Paragraph::line_count` so long wrapped replies never clip off
                // the bottom and PageUp/ScrollUp can reach the true top.
                let chat_area = chunks[1];
                let body_lines: Vec<Line<'static>> = if st.active().chat_lines.is_empty() {
                    render_welcome(&theme, chat_area.width)
                } else {
                    render_chat_lines(&st.active().chat_lines, &theme, st.show_thinking, &st.omp_theme)
                        .into_iter()
                        .map(|l| Line::from(
                            l.spans
                                .into_iter()
                                .map(|sp| Span::styled(sp.content.into_owned(), sp.style))
                                .collect::<Vec<_>>(),
                        ))
                        .collect()
                };
                let total = wrapped_visual_line_count(&body_lines, chat_area.width) as i32;
                let chat_base = Paragraph::new(body_lines)
                    .wrap(Wrap { trim: false })
                    .block(Block::default().borders(Borders::NONE));
                let view_h = chat_area.height as i32;
                let max_top = (total - view_h).max(0);
                let top = {
                    let tab = st.active_mut();
                    tab.max_scroll = max_top;
                    tab.scroll = tab.scroll.clamp(-max_top, 0);
                    (max_top + tab.scroll).clamp(0, max_top) as u16
                };
                f.render_widget(chat_base.scroll((top, 0)), chat_area);

                // Todo / plan tracker (between chat and input — empty when no items).
                if todo_h > 0 {
                    let todo_widget = Paragraph::new(todo_lines)
                        .style(Style::default().bg(theme.bg));
                    f.render_widget(todo_widget, chunks[2]);
                }

                // Input
                let input_area = chunks[3];
                let input_widget = render_input(&st);
                f.render_widget(input_widget, input_area);

                // Status bar — OMP-style segments. Bump the spinner so it animates.
                SPINNER_TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let status_widget = Paragraph::new(render_status_bar(&st, chunks[4].width))
                    .style(Style::default().bg(theme.status_bg));
                f.render_widget(status_widget, chunks[4]);

                // Cursor position inside the (possibly wrapped/multi-line) input area.
                let cursor_char_idx = cursor_byte_to_char_idx(&st.input, st.input_cursor);
                let before_cursor: String = st.input.chars().take(cursor_char_idx).collect();
                let before_with_prefix = format!(" > {before_cursor}");
                let mut cur_row: usize = 0;
                let mut cur_col: usize = 0;
                let segs: Vec<&str> = before_with_prefix.split('\n').collect();
                for (i, seg) in segs.iter().enumerate() {
                    let w = UnicodeWidthStr::width(*seg);
                    if i + 1 < segs.len() {
                        cur_row += w.div_ceil(inner_input_w).max(1);
                    } else {
                        cur_row += w / inner_input_w;
                        cur_col = w % inner_input_w;
                    }
                }
                let inner_max_rows = input_area.height.saturating_sub(2).max(1) as usize;
                let clamped_row = cur_row.min(inner_max_rows.saturating_sub(1)) as u16;
                let cursor_x = input_area.x.saturating_add(1).saturating_add(cur_col as u16);
                let cursor_y = input_area.y.saturating_add(1).saturating_add(clamped_row);
                let max_x = area.x.saturating_add(area.width.saturating_sub(1));
                let max_y = area.y.saturating_add(area.height.saturating_sub(1));
                if area.width > 0 && area.height > 0 {
                    f.set_cursor_position((cursor_x.min(max_x), cursor_y.min(max_y)));
                }

                // Palette overlay (above the input box).
                if st.palette_open {
                    let (pal, rect) = render_palette(&st, input_area);
                    f.render_widget(Clear, rect);
                    f.render_widget(pal, rect);
                }

                // Modal overlay.
                if let Some(modal) = &st.modal {
                    let (m, r) = render_modal(modal, area, &theme);
                    f.render_widget(Clear, r);
                    f.render_widget(m, r);
                }

                // Quit confirmation overlay.
                if st.quit_confirm {
                    let (q, r) = render_quit_confirm(area, &theme);
                    f.render_widget(Clear, r);
                    f.render_widget(q, r);
                }
            })?;

            if !event::poll(Duration::from_millis(50))? {
                continue;
            }

            match event::read()? {
                Event::Key(key) => {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    handle_key(key, &state, &mut on_submit, &mut on_command);
                }
                Event::Paste(text) => {
                    let mut st = state.lock();
                    if st.modal.is_none() && !st.quit_confirm {
                        let cleaned = text.replace("\r\n", "\n").replace('\r', "\n");
                        let pos = st.input_cursor.min(st.input.len());
                        let pos = crate::security::truncate_utf8(&st.input, pos).len();
                        st.input.insert_str(pos, &cleaned);
                        st.input_cursor = pos + cleaned.len();
                    }
                }
                Event::Mouse(m) => handle_mouse(m, &state),
                Event::Resize(_, _) => { /* ratatui redraws on next iteration */ }
                _ => {}
            }
        }
        Ok(())
    })();

    drop(term);
    drop(_term_guard);
    res
}

fn handle_mouse(m: MouseEvent, state: &SharedState) {
    let mut st = state.lock();
    match m.kind {
        MouseEventKind::ScrollUp => {
            let tab = st.active_mut();
            let max_back = -tab.max_scroll.max((tab.chat_lines.len() as i32) - 1).max(0);
            tab.scroll = (tab.scroll - 3).max(max_back);
        }
        MouseEventKind::ScrollDown => {
            let tab = st.active_mut();
            tab.scroll = (tab.scroll + 3).min(0);
        }
        _ => {}
    }
}

fn handle_key<F, G>(key: KeyEvent, state: &SharedState, on_submit: &mut F, on_command: &mut G)
where
    F: FnMut(String),
    G: FnMut(String),
{
    // Modal first — eats all keys.
    {
        let mut st = state.lock();
        if let Some(modal) = st.modal.as_mut() {
            match key.code {
                KeyCode::Up
                    if modal.selection > 0 => {
                        modal.selection -= 1;
                    }
                KeyCode::Down
                    if modal.selection + 1 < modal.options.len() => {
                        modal.selection += 1;
                    }
                KeyCode::Enter => {
                    modal.resolved = Some(SelectionResult::Selected(modal.selection));
                }
                KeyCode::Esc => {
                    modal.resolved = Some(SelectionResult::Cancelled);
                }
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    // Convention: y = first option.
                    modal.resolved = Some(SelectionResult::Selected(0));
                }
                KeyCode::Char('n') | KeyCode::Char('N') => {
                    modal.resolved = Some(SelectionResult::Cancelled);
                }
                KeyCode::Char(c) => {
                    if let Some(d) = c.to_digit(10) {
                        let idx = (d as usize).saturating_sub(1);
                        if idx < modal.options.len() {
                            modal.resolved = Some(SelectionResult::Selected(idx));
                        }
                    }
                }
                _ => {}
            }
            if modal.resolved.is_some() {
                MODAL_CV.notify_all();
            }
            return;
        }
    }

    // Quit confirmation
    {
        let mut st = state.lock();
        if st.quit_confirm {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    st.quit = true;
                    crate::interrupt::trigger();
                    MODAL_CV.notify_all();
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    st.quit_confirm = false;
                }
                _ => {}
            }
            return;
        }
    }

    // Ctrl combos
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c') => {
                let mut st = state.lock();
                if st.busy && crate::interrupt::pending() == 0 {
                    crate::interrupt::trigger();
                    st.status = "Interrupting turn… (Ctrl+C again to quit)".into();
                    st.status_set_at = Some(Instant::now());
                } else {
                    crate::interrupt::trigger();
                    st.quit = true;
                    MODAL_CV.notify_all();
                }
                return;
            }
            KeyCode::Char('d') => {
                crate::interrupt::trigger();
                state.lock().quit = true;
                MODAL_CV.notify_all();
                return;
            }
            KeyCode::Char('q') => {
                state.lock().quit_confirm = true;
                return;
            }
            KeyCode::Char('l') => {
                // Force full clear + repaint on next frame.
                state.lock().force_redraw = true;
                return;
            }
            KeyCode::Char('a') => {
                state.lock().input_cursor = 0;
                return;
            }
            KeyCode::Char('e') => {
                let mut st = state.lock();
                st.input_cursor = st.input.len();
                return;
            }
            KeyCode::Char('t') => {
                // Toggle thinking visibility.
                let mut st = state.lock();
                st.show_thinking = !st.show_thinking;
                return;
            }
            KeyCode::Char('u') => {
                let mut st = state.lock();
                st.input.clear();
                st.input_cursor = 0;
                st.palette_open = false;
                return;
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::Tab => {
            let mut st = state.lock();
            if !st.sessions.is_empty() {
                st.active_session = (st.active_session + 1) % st.sessions.len();
            }
        }
        KeyCode::BackTab => {
            let mut st = state.lock();
            if !st.sessions.is_empty() {
                if st.active_session == 0 {
                    st.active_session = st.sessions.len() - 1;
                } else {
                    st.active_session -= 1;
                }
            }
        }
        KeyCode::Esc => {
            let mut st = state.lock();
            if st.palette_open {
                st.palette_open = false;
                st.palette_selection = 0;
                st.palette_scroll = 0;
            } else {
                st.quit_confirm = true;
            }
        }
        KeyCode::Enter => {
            let payload = {
                let mut st = state.lock();
                // Palette select-on-enter — uses the exact same fuzzy matcher
                // as `render_palette`.
                if st.palette_open {
                    let has_args = st.input.contains(' ');
                    if !has_args {
                        let matches = palette_matches(&st.input);
                        if !matches.is_empty() {
                            let sel = st.palette_selection.min(matches.len() - 1);
                            st.input = matches[sel].item.name.clone();
                            st.input_cursor = st.input.len();
                        }
                    }
                    st.palette_open = false;
                    st.palette_selection = 0;
                    st.palette_scroll = 0;
                }
                let text = std::mem::take(&mut st.input);
                st.input_cursor = 0;
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    st.history.push(trimmed.clone());
                    if st.history.len() > MAX_HISTORY {
                        let drop = st.history.len() - MAX_HISTORY;
                        st.history.drain(0..drop);
                    }
                    st.history_idx = st.history.len();
                }
                trimmed
            };
            if payload.is_empty() {
                return;
            }
            if payload.starts_with('/') {
                on_command(payload);
            } else {
                state.lock().push_line(ChatLine::Text {
                    role: ChatRole::User,
                    text: payload.clone(),
                });
                state.lock().push_line(ChatLine::Spacer);
                on_submit(payload);
            }
        }
        KeyCode::Backspace => {
            let mut st = state.lock();
            let pos = st.input_cursor;
            let new_pos = remove_prev_char(&mut st.input, pos);
            st.input_cursor = new_pos;
            st.palette_open = st.input.starts_with('/') && !st.input.contains(' ');
            if !st.palette_open {
                st.palette_selection = 0;
                st.palette_scroll = 0;
            } else {
                let max = palette_matches(&st.input).len().saturating_sub(1);
                st.palette_selection = st.palette_selection.min(max);
            }
        }
        KeyCode::Delete => {
            let mut st = state.lock();
            let pos = st.input_cursor;
            remove_next_char(&mut st.input, pos);
        }
        KeyCode::Left => {
            let mut st = state.lock();
            st.input_cursor = prev_char_boundary(&st.input, st.input_cursor);
        }
        KeyCode::Right => {
            let mut st = state.lock();
            st.input_cursor = next_char_boundary(&st.input, st.input_cursor);
        }
        KeyCode::Home => {
            state.lock().input_cursor = 0;
        }
        KeyCode::End => {
            let mut st = state.lock();
            st.input_cursor = st.input.len();
        }
        KeyCode::Up => {
            let mut st = state.lock();
            if st.palette_open {
                if st.palette_selection > 0 {
                    st.palette_selection -= 1;
                }
                if st.palette_selection < st.palette_scroll {
                    st.palette_scroll = st.palette_selection;
                }
            } else if st.history_idx > 0 {
                st.history_idx -= 1;
                st.input = st.history.get(st.history_idx).cloned().unwrap_or_default();
                st.input_cursor = st.input.len();
            }
        }
        KeyCode::Down => {
            let mut st = state.lock();
            if st.palette_open {
                let max = palette_matches(&st.input).len().saturating_sub(1);
                if st.palette_selection < max {
                    st.palette_selection += 1;
                }
            } else {
                let hist_len = st.history.len();
                if st.history_idx + 1 < hist_len {
                    st.history_idx += 1;
                    st.input = st.history.get(st.history_idx).cloned().unwrap_or_default();
                } else {
                    st.history_idx = hist_len;
                    st.input.clear();
                }
                let len = st.input.len();
                st.input_cursor = len;
            }
        }
        KeyCode::PageUp => {
            let mut st = state.lock();
            let h = 10i32;
            let tab = st.active_mut();
            let max_back = -tab.max_scroll.max((tab.chat_lines.len() as i32) - 1).max(0);
            tab.scroll = (tab.scroll - h).max(max_back);
        }
        KeyCode::PageDown => {
            let mut st = state.lock();
            let h = 10i32;
            let tab = st.active_mut();
            tab.scroll = (tab.scroll + h).min(0);
        }
        KeyCode::Char(c) => {
            let mut st = state.lock();
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let pos = st.input_cursor;
            insert_str_at(&mut st.input, pos, s);
            st.input_cursor = pos + s.len();
            if st.input.starts_with('/') && !st.input.contains(' ') {
                st.palette_open = true;
                let max = palette_matches(&st.input).len().saturating_sub(1);
                st.palette_selection = st.palette_selection.min(max);
            } else {
                st.palette_open = false;
                st.palette_selection = 0;
                st.palette_scroll = 0;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_movement_is_char_boundary_aware() {
        let mut s = String::from("a日b");
        // Cursor between 'a' and '日'
        let p = next_char_boundary(&s, 0);
        assert_eq!(p, 1);
        // Past '日' (3 bytes in UTF-8)
        let p2 = next_char_boundary(&s, p);
        assert_eq!(p2, 4);
        // Backspace at end
        let len = s.len();
        let new = remove_prev_char(&mut s, len);
        assert_eq!(s, "a日");
        assert_eq!(new, 4);
    }

    #[test]
    fn filtered_commands_matches_quit() {
        let m = filtered_commands("q");
        assert!(m.iter().any(|c| c.cmd == "/quit"));
    }

    #[test]
    fn stream_token_appends_to_assistant_line() {
        let fs = Fullscreen::new();
        fs.stream_token("hello ");
        fs.stream_token("world");
        let st = fs.state.lock();
        let tab = st.active();
        match tab.chat_lines.last().unwrap() {
            ChatLine::Text { role: ChatRole::Assistant, text } => {
                assert_eq!(text, "hello world");
            }
            _ => panic!("expected trailing assistant line"),
        }
    }

    #[test]
    fn add_diff_emits_expected_lines() {
        let fs = Fullscreen::new();
        fs.add_diff("foo.rs", "a\nb", "c\nd", 7);
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        assert!(matches!(lines.first(), Some(ChatLine::DiffHeader { .. })));
        let has_old = lines.iter().any(|l| matches!(l, ChatLine::DiffOld(s) if s == "a"));
        let has_new = lines.iter().any(|l| matches!(l, ChatLine::DiffNew(s) if s == "d"));
        assert!(has_old && has_new);
    }

    #[test]
    fn set_token_count_updates_state() {
        let fs = Fullscreen::new();
        fs.set_token_count(10, 20);
        let st = fs.state.lock();
        assert_eq!(st.token_prompt, 10);
        assert_eq!(st.token_completion, 20);
    }

    // ── Theme selection ────────────────────────────────────────────────────

    #[test]
    fn theme_from_name_handles_known_names() {
        let light = Theme::from_name("light");
        let dark = Theme::from_name("dark");
        let _minimal = Theme::from_name("minimal");
        // Themes differ in at least one color attribute (bg / fg).
        assert!(light.bg != dark.bg || light.fg != dark.fg,
            "light/dark themes must differ somewhere");
    }

    #[test]
    fn theme_from_name_falls_back_to_dark() {
        let unknown = Theme::from_name("nonsense");
        let dark = Theme::from_name("dark");
        // Unknown falls back to dark — bg/fg must match.
        assert_eq!(unknown.bg, dark.bg);
        assert_eq!(unknown.fg, dark.fg);
    }

    // ── ChatRole / ChatLine variants ───────────────────────────────────────

    /// `add_chat` appends the message + a trailing Spacer line.
    #[test]
    fn add_chat_inserts_message_and_spacer() {
        let fs = Fullscreen::new();
        fs.add_chat(ChatRole::User, "hi");
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        assert_eq!(lines.len(), 2, "must push message + spacer");
        match &lines[0] {
            ChatLine::Text { role: ChatRole::User, text } => assert_eq!(text, "hi"),
            other => panic!("expected user text, got {other:?}"),
        }
        assert!(matches!(lines[1], ChatLine::Spacer));
    }

    /// `add_tool` maps status strings to enum variants.
    #[test]
    fn add_tool_maps_status_strings() {
        let fs = Fullscreen::new();
        fs.add_tool("bash", "ok", "completed");
        fs.add_tool("read", "err", "failed");
        fs.add_tool("patch", "running", "...");
        fs.add_tool("write", "something_unknown", "msg");
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        let tools: Vec<&ToolStatus> = lines.iter().filter_map(|l| match l {
            ChatLine::Tool { status, .. } => Some(status),
            _ => None,
        }).collect();
        assert_eq!(tools.len(), 4);
        assert_eq!(tools[0], &ToolStatus::Ok);
        assert_eq!(tools[1], &ToolStatus::Err);
        // unknown / "running" both fall to Running.
        assert_eq!(tools[2], &ToolStatus::Running);
        assert_eq!(tools[3], &ToolStatus::Running);
    }

    /// `finish_tool` mutates the matching Running line in place rather than
    /// pushing a second line — anti-regression for the bug where every tool
    /// produced two chat lines (running + ok) instead of one updated line.
    #[test]
    fn finish_tool_updates_running_line_in_place() {
        let fs = Fullscreen::new();
        fs.add_tool("bash", "running", "");
        fs.finish_tool("bash", "ok", "$ ls (12ms)");

        let st = fs.state.lock();
        let tool_lines: Vec<&ChatLine> = st.active().chat_lines.iter()
            .filter(|l| matches!(l, ChatLine::Tool { .. }))
            .collect();
        assert_eq!(tool_lines.len(), 1, "should mutate, not push a second line");
        match tool_lines[0] {
            ChatLine::Tool { name, status, msg } => {
                assert_eq!(name, "bash");
                assert_eq!(*status, ToolStatus::Ok);
                assert_eq!(msg, "$ ls (12ms)");
            }
            _ => unreachable!(),
        }
    }

    /// `finish_tool` with no matching running line falls back to pushing —
    /// guarantees the user always sees the result.
    #[test]
    fn finish_tool_pushes_when_no_running_line() {
        let fs = Fullscreen::new();
        fs.finish_tool("bash", "ok", "no prior running line");

        let st = fs.state.lock();
        let tool_lines: Vec<&ChatLine> = st.active().chat_lines.iter()
            .filter(|l| matches!(l, ChatLine::Tool { .. }))
            .collect();
        assert_eq!(tool_lines.len(), 1);
    }

    /// Multiple parallel runs: finish_tool finds the right one by name +
    /// status. Updates the most recent matching Running entry only.
    #[test]
    fn finish_tool_picks_most_recent_matching_running() {
        let fs = Fullscreen::new();
        fs.add_tool("bash", "running", "");
        fs.add_tool("read_file", "running", "");
        fs.add_tool("bash", "running", "");
        fs.finish_tool("bash", "ok", "done");

        let st = fs.state.lock();
        let bash_lines: Vec<&ChatLine> = st.active().chat_lines.iter()
            .filter(|l| matches!(l, ChatLine::Tool { name, .. } if name == "bash"))
            .collect();
        assert_eq!(bash_lines.len(), 2);
        // First bash is still Running, second (most recent) is now Ok.
        match bash_lines[0] {
            ChatLine::Tool { status, .. } => assert_eq!(*status, ToolStatus::Running),
            _ => unreachable!(),
        }
        match bash_lines[1] {
            ChatLine::Tool { status, msg, .. } => {
                assert_eq!(*status, ToolStatus::Ok);
                assert_eq!(msg, "done");
            }
            _ => unreachable!(),
        }
    }

    /// `add_diff` truncates large old/new at 8 lines and emits a "more" marker.
    #[test]
    fn add_diff_truncates_long_blocks() {
        let fs = Fullscreen::new();
        let old: String = (0..20).map(|i| format!("o{i}")).collect::<Vec<_>>().join("\n");
        let new: String = (0..20).map(|i| format!("n{i}")).collect::<Vec<_>>().join("\n");
        fs.add_diff("big.rs", &old, &new, 1);
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        let more_count = lines.iter().filter(|l| matches!(l, ChatLine::DiffMore(_))).count();
        assert_eq!(more_count, 2, "must emit a 'more' marker for both old and new (20>8)");
        let old_count = lines.iter().filter(|l| matches!(l, ChatLine::DiffOld(_))).count();
        let new_count = lines.iter().filter(|l| matches!(l, ChatLine::DiffNew(_))).count();
        assert_eq!(old_count, 8, "must cap old lines at 8");
        assert_eq!(new_count, 8, "must cap new lines at 8");
    }

    /// `add_diff` keeps short blocks intact (no truncation marker).
    #[test]
    fn add_diff_short_blocks_unchanged() {
        let fs = Fullscreen::new();
        fs.add_diff("a.rs", "a\nb", "c\nd", 1);
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        assert!(!lines.iter().any(|l| matches!(l, ChatLine::DiffMore(_))),
            "short diff must NOT show truncation marker");
    }

    // ── stream_token ───────────────────────────────────────────────────────

    /// `stream_token` after a User message starts a NEW Assistant line.
    /// Anti-regression: streaming must not append to the wrong role.
    #[test]
    fn stream_token_starts_new_line_after_other_role() {
        let fs = Fullscreen::new();
        fs.add_chat(ChatRole::User, "hi");
        fs.stream_token("hello");
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        // Find the last Text line — must be Assistant, not User.
        let last_text = lines.iter().rev().find_map(|l| match l {
            ChatLine::Text { role, text } => Some((role, text)),
            _ => None,
        }).expect("must have a text line");
        assert_eq!(last_text.0, &ChatRole::Assistant);
        assert_eq!(last_text.1, "hello");
    }

    /// `end_stream` pushes a Spacer and sets streaming=false.
    #[test]
    fn end_stream_appends_spacer() {
        let fs = Fullscreen::new();
        fs.stream_token("hello");
        fs.set_streaming(true);
        fs.end_stream();
        let st = fs.state.lock();
        assert!(!st.active().streaming);
        assert!(matches!(st.active().chat_lines.last(), Some(ChatLine::Spacer)));
    }

    // ── new_session ────────────────────────────────────────────────────────

    #[test]
    fn new_session_switches_active() {
        let fs = Fullscreen::new();
        let before = fs.state.lock().sessions.len();
        fs.new_session("Second");
        let st = fs.state.lock();
        assert_eq!(st.sessions.len(), before + 1);
        assert_eq!(st.active_session, st.sessions.len() - 1);
        assert_eq!(st.sessions.last().unwrap().title, "Second");
    }

    // ── State setters ──────────────────────────────────────────────────────

    #[test]
    fn set_status_records_text_and_timestamp() {
        let fs = Fullscreen::new();
        fs.set_status("doing thing");
        let st = fs.state.lock();
        assert_eq!(st.status, "doing thing");
        assert!(st.status_set_at.is_some());
    }

    #[test]
    fn set_model_records_name() {
        let fs = Fullscreen::new();
        fs.set_model("qwen-3-coder");
        assert_eq!(fs.state.lock().model, "qwen-3-coder");
    }

    #[test]
    fn set_task_type_records_value() {
        let fs = Fullscreen::new();
        fs.set_task_type("coding");
        assert_eq!(fs.state.lock().task_type, "coding");
    }

    #[test]
    fn set_latency_records_ms() {
        let fs = Fullscreen::new();
        fs.set_latency(150);
        assert_eq!(fs.state.lock().latency_ms, 150);
    }

    // ── filtered_commands ──────────────────────────────────────────────────

    /// Empty filter returns all commands.
    #[test]
    fn filtered_commands_empty_returns_all() {
        let m = filtered_commands("");
        assert!(m.len() >= 10, "must return many commands; got {}", m.len());
    }

    /// Filter matches commands or aliases.
    #[test]
    fn filtered_commands_matches_alias() {
        // /quit has alias /q
        let m = filtered_commands("/q");
        assert!(m.iter().any(|c| c.cmd == "/quit"),
            "filter '/q' must match /quit via alias or prefix");
    }

    /// Filter that matches nothing returns empty.
    #[test]
    fn filtered_commands_no_match_is_empty() {
        let m = filtered_commands("xyzabc-no-such-command");
        assert!(m.is_empty());
    }

    // ── Char-boundary helpers ──────────────────────────────────────────────

    #[test]
    fn prev_char_boundary_multibyte() {
        // "a日b" — bytes: 0='a' 1='日' 4='b' 5=end
        let s = "a日b";
        assert_eq!(prev_char_boundary(s, 5), 4);
        assert_eq!(prev_char_boundary(s, 4), 1);
        assert_eq!(prev_char_boundary(s, 1), 0);
        assert_eq!(prev_char_boundary(s, 0), 0, "at start, must not go negative");
    }

    #[test]
    fn next_char_boundary_at_end_is_clamped() {
        let s = "abc";
        assert_eq!(next_char_boundary(s, 3), 3, "at end, must not exceed len");
    }

    #[test]
    fn insert_str_at_appends_correctly() {
        let mut s = String::from("hello");
        insert_str_at(&mut s, 5, " world");
        assert_eq!(s, "hello world");
    }

    #[test]
    fn insert_str_at_middle_position() {
        let mut s = String::from("hello world");
        insert_str_at(&mut s, 6, "tiny ");
        assert_eq!(s, "hello tiny world");
    }

    #[test]
    fn remove_next_char_drops_one_char() {
        let mut s = String::from("abc");
        remove_next_char(&mut s, 1);
        assert_eq!(s, "ac");
    }

    #[test]
    fn remove_next_char_multibyte() {
        let mut s = String::from("a日b");
        remove_next_char(&mut s, 1); // remove '日'
        assert_eq!(s, "ab");
    }

    #[test]
    fn cursor_byte_to_char_idx_mapping() {
        let s = "a日b";
        // Byte 0 → char 0
        assert_eq!(cursor_byte_to_char_idx(s, 0), 0);
        // Byte 1 (start of '日') → char 1
        assert_eq!(cursor_byte_to_char_idx(s, 1), 1);
        // Byte 4 (start of 'b', '日' is 3 bytes) → char 2
        assert_eq!(cursor_byte_to_char_idx(s, 4), 2);
    }

    #[test]
    fn show_modal_unblocks_and_cancels_on_request_quit() {
        let fs = Arc::new(Fullscreen::new());
        let fs2 = fs.clone();
        let handle = std::thread::spawn(move || {
            fs2.show_modal("Continue?", vec!["Yes".into(), "No".into()])
        });
        // Wait until modal is installed, then quit.
        for _ in 0..50 {
            if fs.state.lock().modal.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        fs.request_quit();
        let res = handle.join().unwrap();
        assert_eq!(res, SelectionResult::Cancelled);
    }

    #[test]
    fn slash_command_with_args_is_not_clobbered_by_palette() {
        let fs = Fullscreen::new();
        let mut submitted_cmd = String::new();
        for ch in "/model qwen3".chars() {
            handle_key(
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &fs.state,
                &mut |_| {},
                &mut |cmd| submitted_cmd = cmd,
            );
        }
        assert!(!fs.state.lock().palette_open, "space should dismiss slash palette");
        handle_key(
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &fs.state,
            &mut |_| {},
            &mut |cmd| submitted_cmd = cmd,
        );
        assert_eq!(submitted_cmd, "/model qwen3");
    }

    #[test]
    fn palette_enter_executes_same_item_as_fuzzy_renderer() {
        let fs = Fullscreen::new();
        let mut submitted_cmd = String::new();
        for ch in "/mem".chars() {
            handle_key(
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &fs.state,
                &mut |_| {},
                &mut |cmd| submitted_cmd = cmd,
            );
        }
        let expected = palette_matches("/mem")[0].item.name.clone();
        handle_key(
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &fs.state,
            &mut |_| {},
            &mut |cmd| submitted_cmd = cmd,
        );
        assert_eq!(submitted_cmd, expected);
    }

    #[test]
    fn wrapped_visual_line_count_accounts_for_long_lines() {
        let lines = vec![
            Line::from("short"),
            Line::from("a".repeat(25)), // wraps to 3 rows at width 10
            Line::from(""),
        ];
        assert_eq!(wrapped_visual_line_count(&lines, 10), 1 + 3 + 1);
        assert_eq!(wrapped_visual_line_count(&lines, 0), 0);
    }
}
