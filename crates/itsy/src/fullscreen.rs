//! Full-Screen Ratatui TUI for `itsy`.
//!
//! Modern coding-agent interface featuring:
//!   * 8 named theme presets (`tokyo-night`, `catppuccin-mocha`, `dracula`,
//!     `gruvbox-dark`, `rose-pine`, `adaptive`, `light`, `minimal`)
//!   * Sleek top header bar with provider/model badge, git branch, live
//!     context-window progress bar, and update availability pill
//!   * Rich Markdown rendering for assistant responses, elevated user cards,
//!     collapsible thinking pills (`Ctrl+T`), animated tool cards, and rounded
//!     inline diff blocks
//!   * Rounded multi-line input composer with `/` inline slash-command palette
//!     (`Ctrl+P` shortcut, `Tab` autocomplete, fuzzy match)
//!   * Interactive Config Panel (`Ctrl+,` / `/config`) with provider presets,
//!     discovered model cycling, 32k/custom context window, and live theme preview
//!   * Non-blocking update modal (`Ctrl+U` when a newer GitHub Release exists)

use std::env;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, MouseEvent,
        MouseEventKind, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use unicode_width::UnicodeWidthStr;

use crate::fullscreen_widgets::config_panel::{
    render_config_panel, ConfigField, ConfigPanelAction, ConfigPanelState, ConfigSave,
    ConfigValues,
};
use crate::fullscreen_widgets::markdown::render_markdown_lines;
use crate::fullscreen_widgets::theme::Theme as Palette;
use crate::updater::UpdateInfo;

// ─── Legacy compact Theme wrapper (derived from Palette) ──────────────────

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
    pub fn from_palette(p: &Palette) -> Self {
        Self {
            bg: p.bg,
            fg: p.text,
            accent: p.accent,
            muted: p.muted,
            success: p.success,
            error: p.error,
            warning: p.warning,
            border: p.border,
            status_bg: p.status_line_bg,
            input_bg: p.surface_bg,
            brand: p.accent,
            brand_dim: p.muted,
            cmd_highlight: p.md_heading,
        }
    }

    pub fn dark() -> Self {
        Self::from_palette(&Palette::tokyo_night())
    }

    pub fn light() -> Self {
        Self::from_palette(&Palette::light())
    }

    pub fn minimal() -> Self {
        Self::from_palette(&Palette::minimal())
    }

    pub fn from_name(name: &str) -> Self {
        Self::from_palette(&Palette::from_name(name))
    }

    pub fn from_env() -> Self {
        Self::from_name(&env::var("ITSY_THEME").unwrap_or_else(|_| "tokyo-night".into()))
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
    /// Text message for the given role (Assistant lines render as Markdown).
    Text { role: ChatRole, text: String },
    /// Reasoning / thinking text from the model. Collapsed to a compact pill
    /// when `show_thinking` is off; expanded dim + italic when on (`Ctrl+T`).
    Thinking(String),
    /// Tool indicator: spinner while running, `✓` / `✗` when finished.
    Tool { name: String, status: ToolStatus, msg: String },
    /// Diff header introducing a rounded diff card.
    DiffHeader { path: String, line: u32 },
    /// `-` line inside a diff card.
    DiffOld(String),
    /// `+` line inside a diff card.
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
    pub max_scroll: i32,
    pub streaming: bool,
}

impl SessionTab {
    pub fn scroll_by(&mut self, delta: i32) {
        let min_scroll = -self.max_scroll.max(0);
        self.scroll = (self.scroll + delta).clamp(min_scroll, 0);
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll = -self.max_scroll.max(0);
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll = 0;
    }
}

#[derive(Debug, Clone)]
pub struct CommandSpec {
    pub cmd: &'static str,
    pub alias: Option<&'static str>,
    pub desc: &'static str,
}

const COMMANDS: &[CommandSpec] = &[
    CommandSpec { cmd: "/config", alias: Some("/settings"), desc: "Open settings & provider panel (Ctrl+,)" },
    CommandSpec { cmd: "/model", alias: None, desc: "List or switch model" },
    CommandSpec { cmd: "/status", alias: None, desc: "Version, model, context usage, and stats" },
    CommandSpec { cmd: "/clear", alias: None, desc: "Reset conversation" },
    CommandSpec { cmd: "/compact", alias: None, desc: "Trim conversation history" },
    CommandSpec { cmd: "/resume", alias: Some("/sessions"), desc: "Browse and resume saved chats" },
    CommandSpec { cmd: "/undo", alias: None, desc: "Restore or save a file snapshot" },
    CommandSpec { cmd: "/memory", alias: None, desc: "View or manage project memory" },
    CommandSpec { cmd: "/skill", alias: Some("/skills"), desc: "Manage reusable skills" },
    CommandSpec { cmd: "/record", alias: None, desc: "Record session for bug report (● REC)" },
    CommandSpec { cmd: "/update", alias: None, desc: "Check or install updates" },
    CommandSpec { cmd: "/help", alias: Some("/?"), desc: "Show commands & shortcuts" },
    CommandSpec { cmd: "/quit", alias: Some("/q"), desc: "Exit itsy" },
];

/// High-level UI actions forwarded from the TUI event loop to the async runtime.
#[derive(Debug, Clone)]
pub enum UiEvent {
    Submit(String),
    Command(String),
    OpenConfig,
    SaveConfig(ConfigSave),
    RefreshConfigModels {
        base_url: String,
        api_key: Option<String>,
    },
    InstallUpdate(UpdateInfo),
    OpenResume,
    ResumeSession(String),
    NewSession,
    DeleteSession(String),
}

/// One saved chat shown inside the interactive `/resume` picker overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeItem {
    pub id: String,
    pub title: String,
    pub msg_count: usize,
    pub model: Option<String>,
    pub age: String,
    pub active: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ResumeModalState {
    pub items: Vec<ResumeItem>,
    pub selection: usize,
    pub scroll: usize,
}

impl ResumeModalState {
    pub fn move_up(&mut self, step: usize) {
        if self.items.is_empty() {
            return;
        }
        self.selection = self.selection.saturating_sub(step);
        if self.selection < self.scroll {
            self.scroll = self.selection;
        }
    }

    pub fn move_down(&mut self, step: usize, visible: usize) {
        if self.items.is_empty() {
            return;
        }
        let max_idx = self.items.len() - 1;
        self.selection = (self.selection + step).min(max_idx);
        let vis = visible.max(1);
        if self.selection >= self.scroll + vis {
            self.scroll = self.selection + 1 - vis;
        }
    }

    pub fn selected_id(&self) -> Option<String> {
        self.items.get(self.selection).map(|i| i.id.clone())
    }
}

/// Result returned from a blocking approval modal.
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
    pub resolved: Option<SelectionResult>,
}

const MAX_CHAT_LINES: usize = 5000;
const MAX_HISTORY: usize = 500;
const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub static SPINNER_TICK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

static FULLSCREEN_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

static KITTY_KEYBOARD_PUSHED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Returns `true` while the fullscreen Ratatui alternate-screen event loop owns
/// the terminal. Background modules must never write raw `println!`/`eprintln!`
/// bytes to stdout/stderr while this is true, or they will bleed over the TUI.
pub fn is_active() -> bool {
    FULLSCREEN_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

static MODAL_CV: parking_lot::Condvar = parking_lot::Condvar::new();

/// Interactive update prompt state machine (matching `paneo`'s confirmation popup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdatePromptPhase {
    Confirm { selected_button: usize },
    Installing,
    Error { message: String, selected_button: usize },
}

impl Default for UpdatePromptPhase {
    fn default() -> Self {
        Self::Confirm { selected_button: 0 }
    }
}

#[derive(Debug)]
pub struct FullscreenState {
    pub theme_name: String,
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
    pub provider: String,
    pub model: String,
    pub git_branch: Option<String>,
    pub token_prompt: u32,
    pub token_completion: u32,
    pub token_compressed: u32,
    pub task_type: String,
    pub latency_ms: u64,
    pub cwd: PathBuf,
    pub modal: Option<PendingModal>,
    pub config_panel: Option<ConfigPanelState>,
    pub resume_modal: Option<ResumeModalState>,
    pub available_update: Option<UpdateInfo>,
    pub update_modal_open: bool,
    pub update_phase: UpdatePromptPhase,
    /// When set on exit, the CLI cleanly `exec`s into this newly installed binary.
    pub relaunch_exe: Option<PathBuf>,
    pub quit_confirm: bool,
    pub quit: bool,
    pub busy: bool,
    pub force_redraw: bool,
    pub show_thinking: bool,

    // Rich widget surface
    pub omp_theme: Palette,
    pub omp_symbols: crate::fullscreen_widgets::symbols::SymbolTheme,
    pub todo: crate::fullscreen_widgets::todo::TodoWidget,
    pub cost_usd: f64,
    pub turn_count: u32,
    pub tool_count: u32,
    pub context_window: u32,
}

impl Default for FullscreenState {
    fn default() -> Self {
        let theme_raw = env::var("ITSY_THEME").unwrap_or_else(|_| "adaptive".into());
        let theme_name = Palette::canonical_name(&theme_raw).to_string();
        let omp_theme = Palette::from_name(&theme_name);
        let symbol_name = env::var("ITSY_SYMBOLS").unwrap_or_else(|_| "unicode".into());
        let settings_model = crate::settings::get().model_name.clone();
        let initial_model = if settings_model.is_empty() {
            "unknown".to_string()
        } else {
            settings_model
        };
        Self {
            theme: Theme::from_palette(&omp_theme),
            theme_name,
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
            provider: String::new(),
            model: initial_model,
            git_branch: None,
            token_prompt: 0,
            token_completion: 0,
            token_compressed: 0,
            task_type: String::new(),
            latency_ms: 0,
            cwd: env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            modal: None,
            config_panel: None,
            resume_modal: None,
            available_update: None,
            update_modal_open: false,
            update_phase: UpdatePromptPhase::default(),
            relaunch_exe: None,
            quit_confirm: false,
            quit: false,
            busy: false,
            force_redraw: false,
            show_thinking: env::var("ITSY_SHOW_THINKING").ok().as_deref() == Some("1"),
            omp_theme,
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
    pub fn apply_theme_name(&mut self, name: &str) {
        let canonical = Palette::canonical_name(name);
        self.theme_name = canonical.to_string();
        self.omp_theme = Palette::from_name(canonical);
        self.theme = Theme::from_palette(&self.omp_theme);
    }

    fn active_mut(&mut self) -> &mut SessionTab {
        let idx = self.active_session.min(self.sessions.len().saturating_sub(1));
        &mut self.sessions[idx]
    }

    fn active(&self) -> &SessionTab {
        let idx = self.active_session.min(self.sessions.len().saturating_sub(1));
        &self.sessions[idx]
    }

    pub fn active_streaming(&self) -> bool {
        self.active().streaming
    }

    fn push_line(&mut self, line: ChatLine) {
        let tab = self.active_mut();
        tab.chat_lines.push(line);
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
        let mut st = FullscreenState::default();
        st.apply_theme_name(name);
        Self { state: Arc::new(Mutex::new(st)) }
    }

    pub fn set_busy(&self, busy: bool) {
        self.state.lock().busy = busy;
    }

    pub fn set_provider(&self, provider: impl Into<String>) {
        self.state.lock().provider = provider.into();
    }

    pub fn set_git_branch(&self, branch: Option<String>) {
        self.state.lock().git_branch = branch;
    }

    pub fn set_theme_name(&self, name: &str) {
        self.state.lock().apply_theme_name(name);
    }

    pub fn set_available_update(&self, info: Option<UpdateInfo>) {
        let mut st = self.state.lock();
        st.available_update = info;
        if st.available_update.is_none() {
            st.update_modal_open = false;
            st.update_phase = UpdatePromptPhase::default();
        }
    }

    /// Record a newly discovered GitHub release and automatically pop open the
    /// confirmation modal (like `paneo`) when the user is idle and no setup/modal
    /// overlay is currently active.
    pub fn notify_available_update(&self, info: UpdateInfo) {
        let mut st = self.state.lock();
        let can_auto_open = st.config_panel.is_none()
            && st.modal.is_none()
            && !st.quit_confirm
            && !st.busy
            && st.input.is_empty();
        st.available_update = Some(info);
        st.update_phase = UpdatePromptPhase::Confirm { selected_button: 0 };
        if can_auto_open {
            st.palette_open = false;
            st.update_modal_open = true;
        }
    }

    pub fn set_update_installing(&self) {
        let mut st = self.state.lock();
        st.update_phase = UpdatePromptPhase::Installing;
        st.update_modal_open = true;
    }

    pub fn set_update_error(&self, message: impl Into<String>) {
        let mut st = self.state.lock();
        st.update_phase = UpdatePromptPhase::Error {
            message: message.into(),
            selected_button: 0,
        };
        st.update_modal_open = true;
    }

    pub fn request_relaunch(&self, exe: PathBuf) {
        let mut st = self.state.lock();
        st.relaunch_exe = Some(exe);
        st.quit = true;
        MODAL_CV.notify_all();
    }

    pub fn take_relaunch_exe(&self) -> Option<PathBuf> {
        self.state.lock().relaunch_exe.take()
    }

    pub fn open_config_panel(&self, values: ConfigValues, models: Vec<String>) {
        let mut st = self.state.lock();
        st.palette_open = false;
        st.resume_modal = None;
        st.update_modal_open = false;
        st.config_panel = Some(ConfigPanelState::open(values, models));
    }

    pub fn open_setup_panel(&self, values: ConfigValues, models: Vec<String>) {
        let mut st = self.state.lock();
        st.palette_open = false;
        st.resume_modal = None;
        st.update_modal_open = false;
        st.config_panel = Some(ConfigPanelState::open_setup(values, models));
    }

    pub fn open_resume_modal(&self, items: Vec<ResumeItem>) {
        let mut st = self.state.lock();
        st.palette_open = false;
        st.config_panel = None;
        st.update_modal_open = false;
        let initial_sel = items.iter().position(|i| i.active).unwrap_or(0);
        st.resume_modal = Some(ResumeModalState {
            items,
            selection: initial_sel,
            scroll: 0,
        });
    }

    pub fn refresh_resume_modal(&self, items: Vec<ResumeItem>) {
        let mut st = self.state.lock();
        if let Some(rm) = st.resume_modal.as_mut() {
            let max_sel = items.len().saturating_sub(1);
            rm.items = items;
            rm.selection = rm.selection.min(max_sel);
            rm.scroll = rm.scroll.min(rm.selection);
        }
    }

    pub fn close_resume_modal(&self) {
        self.state.lock().resume_modal = None;
    }

    pub fn clear_chat(&self) {
        let mut st = self.state.lock();
        let tab = st.active_mut();
        tab.chat_lines.clear();
        tab.scroll = 0;
        tab.max_scroll = 0;
        tab.streaming = false;
        st.token_prompt = 0;
        st.token_completion = 0;
        st.token_compressed = 0;
        st.turn_count = 0;
        st.tool_count = 0;
        st.todo.items.clear();
    }

    pub fn set_session_title(&self, title: impl Into<String>) {
        self.state.lock().active_mut().title = title.into();
    }

    pub fn set_compressed_tokens(&self, tokens: u32) {
        self.state.lock().token_compressed = tokens;
    }

    pub fn apply_detected_servers_to_panel(&self, servers: &[crate::providers_detect::DetectedServer]) {
        let mut st = self.state.lock();
        if let Some(panel) = st.config_panel.as_mut() {
            panel.apply_detected_servers(servers);
        }
    }

    pub fn set_config_models(&self, models: Vec<String>) {
        let mut st = self.state.lock();
        if let Some(panel) = st.config_panel.as_mut() {
            panel.set_available_models(models);
        }
    }

    pub fn open_update_modal(&self) {
        let mut st = self.state.lock();
        if st.available_update.is_some() {
            st.palette_open = false;
            st.update_phase = UpdatePromptPhase::Confirm { selected_button: 0 };
            st.update_modal_open = true;
        }
    }

    // ── Public chat / tool / diff API ────────────────────────────────────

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
        let need_new = !matches!(
            st.active().chat_lines.last(),
            Some(ChatLine::Text { role: ChatRole::Assistant, .. })
        );
        if need_new {
            st.push_line(ChatLine::Text { role: ChatRole::Assistant, text: String::new() });
        }
        let tab = st.active_mut();
        if let Some(ChatLine::Text { text, .. }) = tab.chat_lines.last_mut() {
            text.push_str(token);
        }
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

    pub fn add_thinking(&self, text: impl Into<String>) {
        let text = text.into();
        crate::session_log::log(&format!("[thinking] {text}"));
        let mut st = self.state.lock();
        st.push_line(ChatLine::Thinking(text));
    }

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
    }

    pub fn toggle_thinking(&self) {
        let mut st = self.state.lock();
        st.show_thinking = !st.show_thinking;
    }

    pub fn set_show_thinking(&self, on: bool) {
        self.state.lock().show_thinking = on;
    }

    pub fn set_todo(&self, items: Vec<crate::fullscreen_widgets::todo::TodoItem>) {
        let mut st = self.state.lock();
        st.todo.items = items;
    }

    pub fn push_todo(
        &self,
        label: impl Into<String>,
        state: crate::fullscreen_widgets::todo::TodoState,
    ) {
        let mut st = self.state.lock();
        st.todo.push(label.into(), state);
    }

    pub fn set_todo_expanded(&self, expanded: bool) {
        self.state.lock().todo.expanded = expanded;
    }

    pub fn set_cost_usd(&self, cost: f64) {
        self.state.lock().cost_usd = cost;
    }

    pub fn record_turn(&self) { self.state.lock().turn_count += 1; }
    pub fn record_tool_call(&self) { self.state.lock().tool_count += 1; }

    pub fn set_context_window(&self, window: u32) {
        self.state.lock().context_window = window;
    }

    pub fn new_session(&self, title: impl Into<String>) {
        let mut st = self.state.lock();
        st.sessions.push(SessionTab { title: title.into(), ..Default::default() });
        st.active_session = st.sessions.len() - 1;
    }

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

fn insert_str_at(s: &mut String, byte_idx: usize, text: &str) -> usize {
    let safe = crate::security::truncate_utf8(s, byte_idx.min(s.len())).len();
    s.insert_str(safe, text);
    safe + text.len()
}

fn sync_palette_state(st: &mut FullscreenState) {
    st.palette_open =
        st.input.starts_with('/') && !st.input.contains(' ') && !st.input.contains('\n');
    if !st.palette_open {
        st.palette_selection = 0;
        st.palette_scroll = 0;
    } else {
        let max = palette_matches(&st.input).len().saturating_sub(1);
        st.palette_selection = st.palette_selection.min(max);
    }
}

fn remove_prev_char(s: &mut String, byte_idx: usize) -> usize {
    if byte_idx == 0 {
        return 0;
    }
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

fn format_k(n: u32) -> String {
    if n >= 4096 && n % 1024 == 0 {
        format!("{}k", n / 1024)
    } else if n >= 1000 {
        let k = n as f64 / 1000.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{}k", k.round() as u32)
        } else {
            format!("{k:.1}k")
        }
    } else {
        n.to_string()
    }
}

fn short_cwd_label(cwd: &std::path::Path) -> String {
    cwd.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| cwd.display().to_string())
}

// ─── Rendering ────────────────────────────────────────────────────────────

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
        for word in full.split_inclusive(|c: char| c.is_whitespace()) {
            let w = UnicodeWidthStr::width(word);
            if col > 0 && col + w > max_w {
                rows += 1;
                col = 0;
            }
            if w > max_w {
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

fn render_chat_lines(
    lines: &[ChatLine],
    show_thinking: bool,
    p: &Palette,
    tick: usize,
    width: u16,
) -> Vec<Line<'static>> {
    let mut out = Vec::with_capacity(lines.len() * 2 + 2);
    let total_w = width as usize;

    // Gentle top breathing room.
    out.push(Line::from(""));

    for (idx, cl) in lines.iter().enumerate() {
        match cl {
            ChatLine::Text { role: ChatRole::User, text } => {
                if idx > 0 && !out.last().is_some_and(|l| l.spans.is_empty()) {
                    out.push(Line::from(""));
                }
                let bg = p.user_message_bg;
                for (i, part) in text.split('\n').enumerate() {
                    let prefix = if i == 0 { "  ❯ " } else { "    " };
                    let used = UnicodeWidthStr::width(prefix) + UnicodeWidthStr::width(part);
                    let mut spans = vec![
                        Span::styled(
                            prefix.to_string(),
                            Style::default()
                                .fg(p.accent)
                                .bg(bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            part.to_string(),
                            Style::default().fg(p.user_message_text).bg(bg),
                        ),
                    ];
                    if bg != Color::Reset && total_w > used {
                        spans.push(Span::styled(
                            " ".repeat(total_w - used),
                            Style::default().bg(bg),
                        ));
                    }
                    out.push(Line::from(spans));
                }
                out.push(Line::from(""));
            }
            ChatLine::Text { role: ChatRole::Assistant, text } => {
                if !out.last().is_some_and(|l| l.spans.is_empty()) {
                    out.push(Line::from(""));
                }
                let rendered = render_markdown_lines(text, p, "    ");
                let mut attached_bullet = false;
                for mut line in rendered {
                    if !attached_bullet && !line.spans.is_empty() {
                        // Replace the leading 4-space indent on the first content
                        // line with a clean Claude Code / Codex bullet marker.
                        if line.spans[0].content.as_ref() == "    " {
                            line.spans.remove(0);
                            line.spans.insert(
                                0,
                                Span::styled("  ● ", Style::default().fg(p.accent)),
                            );
                        }
                        attached_bullet = true;
                    }
                    out.extend(wrap_line_with_indent(line, total_w, "    "));
                }
                out.push(Line::from(""));
            }
            ChatLine::Text { role: ChatRole::System, text } => {
                for part in text.split('\n') {
                    out.push(Line::from(vec![
                        Span::styled("  · ", Style::default().fg(p.dim)),
                        Span::styled(part.to_string(), Style::default().fg(p.muted)),
                    ]));
                }
            }
            ChatLine::Text { role: ChatRole::Tool, text } => {
                for part in text.split('\n') {
                    out.push(Line::from(vec![
                        Span::raw("    "),
                        Span::styled(part.to_string(), Style::default().fg(p.tool_output)),
                    ]));
                }
            }
            ChatLine::Tool { name, status, msg } => {
                let (glyph, glyph_style) = match status {
                    ToolStatus::Running => (
                        SPINNER_FRAMES[tick % SPINNER_FRAMES.len()],
                        Style::default().fg(p.accent),
                    ),
                    ToolStatus::Ok => ("✓", Style::default().fg(p.success)),
                    ToolStatus::Err => ("✗", Style::default().fg(p.error)),
                };
                let mut spans = vec![
                    Span::styled(format!("  {glyph} "), glyph_style),
                    Span::styled(
                        name.clone(),
                        Style::default()
                            .fg(p.tool_title)
                            .add_modifier(Modifier::BOLD),
                    ),
                ];
                if matches!(status, ToolStatus::Running) && msg.is_empty() {
                    spans.push(Span::styled("  running…", Style::default().fg(p.dim)));
                } else if !msg.is_empty() {
                    spans.push(Span::styled(
                        format!("  {msg}"),
                        Style::default().fg(p.muted),
                    ));
                }
                out.push(Line::from(spans));
            }
            ChatLine::DiffHeader { path, line } => {
                out.push(Line::from(vec![
                    Span::styled("    └ ", Style::default().fg(p.dim)),
                    Span::styled(format!("{path}:{line}"), Style::default().fg(p.muted)),
                ]));
            }
            ChatLine::DiffOld(s) => {
                out.push(Line::from(vec![
                    Span::raw("      "),
                    Span::styled(format!("- {s}"), Style::default().fg(p.tool_diff_removed)),
                ]));
            }
            ChatLine::DiffNew(s) => {
                out.push(Line::from(vec![
                    Span::raw("      "),
                    Span::styled(format!("+ {s}"), Style::default().fg(p.tool_diff_added)),
                ]));
            }
            ChatLine::DiffMore(s) => {
                out.push(Line::from(vec![
                    Span::raw("      "),
                    Span::styled(s.clone(), Style::default().fg(p.dim)),
                ]));
            }
            ChatLine::Thinking(text) => {
                if !show_thinking {
                    let chars = text.chars().count();
                    if chars > 0 {
                        out.push(Line::from(vec![
                            Span::styled("  ▸ ", Style::default().fg(p.dim)),
                            Span::styled(
                                format!("Thought ({chars} chars · Ctrl+T)"),
                                Style::default()
                                    .fg(p.thinking_text)
                                    .add_modifier(Modifier::ITALIC),
                            ),
                        ]));
                    }
                    continue;
                }
                let style = Style::default()
                    .fg(p.thinking_text)
                    .add_modifier(Modifier::ITALIC);
                for (i, part) in text.split('\n').enumerate() {
                    let prefix = if i == 0 { "  ▾ " } else { "  │ " };
                    out.push(Line::from(vec![
                        Span::styled(prefix, Style::default().fg(p.dim)),
                        Span::styled(part.to_string(), style),
                    ]));
                }
            }
            ChatLine::Spacer => {
                if !out.last().is_some_and(|l| l.spans.is_empty()) {
                    out.push(Line::from(""));
                }
            }
        }
    }
    out
}

fn render_welcome(st: &FullscreenState, width: u16) -> Vec<Line<'static>> {
    let p = &st.omp_theme;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let pad = "  ";

    let provider_str = if st.provider.is_empty() {
        "custom".to_string()
    } else {
        st.provider.clone()
    };
    let ctx_suffix = if st.context_window > 0 {
        format!(" ({})", format_k(st.context_window))
    } else {
        String::new()
    };
    let model_line = format!("{} · {}{}", st.model, provider_str, ctx_suffix);
    let cwd_display = match &st.git_branch {
        Some(b) => format!("{} ({b})", st.cwd.display()),
        None => st.cwd.display().to_string(),
    };

    let inner_w = (width as usize).saturating_sub(6).clamp(36, 62);
    let border_style = Style::default().fg(p.border);
    let label_style = Style::default().fg(p.dim);

    let make_row = |label: &str, val: &str, val_style: Style| -> Line<'static> {
        let lbl = format!("{label:<11}");
        let max_val = inner_w.saturating_sub(15);
        let shown = truncate_mid(val, max_val);
        let used = 2 + 11 + UnicodeWidthStr::width(shown.as_str());
        let trail = " ".repeat(inner_w.saturating_sub(used));
        Line::from(vec![
            Span::raw(pad),
            Span::styled("│", border_style),
            Span::raw("  "),
            Span::styled(lbl, label_style),
            Span::styled(shown, val_style),
            Span::raw(trail),
            Span::styled("│", border_style),
        ])
    };

    let title_text = format!("itsy v{}", env!("CARGO_PKG_VERSION"));
    let title_used = 2 + UnicodeWidthStr::width(title_text.as_str());
    let title_trail = " ".repeat(inner_w.saturating_sub(title_used));

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::raw(pad),
        Span::styled(format!("╭{}╮", "─".repeat(inner_w)), border_style),
    ]));
    lines.push(Line::from(vec![
        Span::raw(pad),
        Span::styled("│", border_style),
        Span::raw("  "),
        Span::styled(
            title_text,
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
        Span::raw(title_trail),
        Span::styled("│", border_style),
    ]));
    lines.push(Line::from(vec![
        Span::raw(pad),
        Span::styled(format!("│{}│", " ".repeat(inner_w)), border_style),
    ]));
    lines.push(make_row("model", &model_line, Style::default().fg(p.text)));
    lines.push(make_row("directory", &cwd_display, Style::default().fg(p.muted)));
    lines.push(Line::from(vec![
        Span::raw(pad),
        Span::styled(format!("╰{}╯", "─".repeat(inner_w)), border_style),
    ]));
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::raw(pad),
        Span::styled(
            "Type a message, ",
            Style::default().fg(p.dim),
        ),
        Span::styled("/", Style::default().fg(p.muted)),
        Span::styled(" for commands, or ", Style::default().fg(p.dim)),
        Span::styled("Ctrl+,", Style::default().fg(p.muted)),
        Span::styled(" for settings.", Style::default().fg(p.dim)),
    ]));
    lines
}

fn wrap_line_with_indent(
    line: Line<'static>,
    max_width: usize,
    cont_indent: &str,
) -> Vec<Line<'static>> {
    let usable = max_width.saturating_sub(2);
    if usable < 20 {
        return vec![line];
    }
    let total_w: usize = line
        .spans
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum();
    if total_w <= usable {
        return vec![line];
    }

    let indent_w = UnicodeWidthStr::width(cont_indent);
    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for (span_idx, span) in line.spans.into_iter().enumerate() {
        let style = span.style;
        let text = span.content.into_owned();
        // Keep the leading prefix span (bullet or indent) intact on row 0.
        if span_idx == 0 && cur.is_empty() {
            cur_w += UnicodeWidthStr::width(text.as_str());
            cur.push(Span::styled(text, style));
            continue;
        }
        for token in text.split_inclusive(|c: char| c.is_whitespace()) {
            let tw = UnicodeWidthStr::width(token);
            if cur_w > indent_w && cur_w + tw > usable {
                rows.push(Line::from(std::mem::take(&mut cur)));
                cur.push(Span::raw(cont_indent.to_string()));
                cur_w = indent_w;
                let trimmed = token.trim_start();
                if !trimmed.is_empty() {
                    cur_w += UnicodeWidthStr::width(trimmed);
                    cur.push(Span::styled(trimmed.to_string(), style));
                }
            } else {
                cur_w += tw;
                cur.push(Span::styled(token.to_string(), style));
            }
        }
    }
    if !cur.is_empty() {
        rows.push(Line::from(cur));
    }
    if rows.is_empty() {
        rows.push(Line::from(""));
    }
    rows
}

fn truncate_mid(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let tail: String = chars[chars.len().saturating_sub(keep)..].iter().collect();
    format!("…{tail}")
}

fn render_footer_bar(st: &FullscreenState, width: u16, tick: usize) -> Line<'static> {
    let p = &st.omp_theme;
    let total_w = width as usize;

    let spans_width = |ss: &[Span<'static>]| -> usize {
        ss.iter()
            .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
            .sum()
    };

    // Build progressive left-side candidates (most complete -> most compact)
    // so narrow terminals (~80 cols) never drop the live context counter.
    let build_left = |detail: u8| -> Vec<Span<'static>> {
        let mut left: Vec<Span<'static>> = vec![Span::raw("  ")];
        if crate::recorder::is_recording() {
            left.push(Span::styled(
                "● REC ",
                Style::default().fg(p.error).add_modifier(Modifier::BOLD),
            ));
            left.push(Span::styled("· ", Style::default().fg(p.dim)));
        }
        if st.busy || st.active().streaming {
            let spinner = SPINNER_FRAMES[tick % SPINNER_FRAMES.len()];
            let label = if !st.status.is_empty() {
                st.status.clone()
            } else {
                "working…".to_string()
            };
            left.push(Span::styled(format!("{spinner} "), Style::default().fg(p.accent)));
            left.push(Span::styled(label, Style::default().fg(p.text)));
            if detail >= 2 {
                left.push(Span::styled("  ·  Ctrl+C stop", Style::default().fg(p.dim)));
            }
            return left;
        }
        if !st.status.is_empty() {
            left.push(Span::styled("· ", Style::default().fg(p.accent)));
            left.push(Span::styled(st.status.clone(), Style::default().fg(p.text)));
            return left;
        }
        left.push(Span::styled(st.model.clone(), Style::default().fg(p.muted)));
        if detail >= 1 && !st.provider.is_empty() {
            left.push(Span::styled(
                format!(" · {}", st.provider),
                Style::default().fg(p.dim),
            ));
        }
        if detail >= 2 {
            let dir = short_cwd_label(&st.cwd);
            let dir_label = match &st.git_branch {
                Some(b) => format!(" · {dir} ({b})"),
                None => format!(" · {dir}"),
            };
            left.push(Span::styled(dir_label, Style::default().fg(p.dim)));
            if st.sessions.len() > 1 {
                left.push(Span::styled(" · ", Style::default().fg(p.dim)));
                for (i, tab) in st.sessions.iter().enumerate() {
                    let style = if i == st.active_session {
                        Style::default().fg(p.text).add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(p.dim)
                    };
                    left.push(Span::styled(format!("{} ", tab.title), style));
                }
            }
        }
        left
    };

    // Right side: optional update pill + segmented two-color context bar + usage.
    // Compressed context renders in `p.syntax_keyword` (`▓`), active conversation
    // renders in `p.accent` (shifting to warning/error near cap, `█`), and free
    // context renders in `p.dim` (`░`).
    let build_right = |detail: u8| -> Vec<Span<'static>> {
        let mut right: Vec<Span<'static>> = Vec::new();
        if let Some(upd) = &st.available_update {
            let tag_str = if detail >= 1 {
                format!("↑ v{} (Ctrl+U) · ", upd.latest_version)
            } else {
                format!("↑ v{} · ", upd.latest_version)
            };
            right.push(Span::styled(tag_str, Style::default().fg(p.warning)));
        }

        if st.context_window > 0 {
            let win = st.context_window;
            let used = st.token_prompt.saturating_add(st.token_completion);
            let compressed = st.token_compressed.min(used);
            let live = used.saturating_sub(compressed);
            let pct = ((used as f64 / win as f64) * 100.0).min(100.0);
            let live_color = if pct >= 85.0 {
                p.error
            } else if pct >= 70.0 {
                p.warning
            } else {
                p.accent
            };
            let txt_color = if pct >= 85.0 {
                p.error
            } else if pct >= 70.0 {
                p.warning
            } else {
                p.muted
            };

            let bar_w: usize = match detail {
                2.. => 10,
                1 => 6,
                _ => 0,
            };
            if bar_w > 0 {
                let mut comp_cells = if compressed > 0 {
                    (((compressed as f64 / win as f64) * bar_w as f64).round() as usize)
                        .clamp(1, bar_w)
                } else {
                    0
                };
                let mut live_cells = if live > 0 {
                    (((live as f64 / win as f64) * bar_w as f64).round() as usize)
                        .min(bar_w.saturating_sub(comp_cells))
                } else {
                    0
                };
                if live > 0 && live_cells == 0 && comp_cells < bar_w {
                    live_cells = 1;
                } else if live > 0 && live_cells == 0 && comp_cells == bar_w && bar_w > 1 {
                    comp_cells -= 1;
                    live_cells = 1;
                }
                let empty_cells = bar_w.saturating_sub(comp_cells + live_cells);
                if comp_cells > 0 {
                    right.push(Span::styled(
                        "▓".repeat(comp_cells),
                        Style::default().fg(p.syntax_keyword),
                    ));
                }
                if live_cells > 0 {
                    right.push(Span::styled(
                        "█".repeat(live_cells),
                        Style::default().fg(live_color),
                    ));
                }
                if empty_cells > 0 {
                    right.push(Span::styled(
                        "░".repeat(empty_cells),
                        Style::default().fg(p.dim),
                    ));
                }
                right.push(Span::raw(" "));
            }

            let pct_int = pct.round() as u32;
            let ctx_str = if detail >= 1 {
                format!("{} / {} ({pct_int}%)", format_k(used), format_k(win))
            } else {
                format!("{}/{}", format_k(used), format_k(win))
            };
            right.push(Span::styled(ctx_str, Style::default().fg(txt_color)));
        }
        right.push(Span::raw("  "));
        right
    };

    // Pick the richest (left_detail, right_detail) combination that fits cleanly
    // with at least 2 spaces of breathing room between left and right.
    let tiers: [(u8, u8); 7] = [
        (2, 2),
        (1, 2),
        (2, 1),
        (1, 1),
        (0, 2),
        (0, 1),
        (0, 0),
    ];
    for (ld, rd) in tiers {
        let left = build_left(ld);
        let right = build_right(rd);
        let lw = spans_width(&left);
        let rw = spans_width(&right);
        if total_w >= lw + rw + 2 {
            let mut spans = left;
            spans.push(Span::raw(" ".repeat(total_w - lw - rw)));
            spans.extend(right);
            return Line::from(spans);
        }
    }

    Line::from(build_left(0))
}

fn render_input<'a>(st: &'a FullscreenState, width: u16) -> Paragraph<'a> {
    let p = &st.omp_theme;
    let rule_color = if st.busy || st.active().streaming {
        p.border_accent
    } else {
        p.border
    };
    let rule = "─".repeat(width as usize);

    let mut lines: Vec<Line<'a>> = Vec::with_capacity(4);
    let scrolled_up = -st.active().scroll;
    if scrolled_up > 0 && width >= 28 {
        let badge = format!(" ↑ {scrolled_up} lines · PgDn/End ");
        let badge_w = UnicodeWidthStr::width(badge.as_str());
        let right_rule_w = 2usize;
        let left_rule_w = (width as usize).saturating_sub(badge_w + right_rule_w);
        lines.push(Line::from(vec![
            Span::styled("─".repeat(left_rule_w), Style::default().fg(rule_color)),
            Span::styled(badge, Style::default().fg(p.accent)),
            Span::styled("─".repeat(right_rule_w), Style::default().fg(rule_color)),
        ]));
    } else {
        lines.push(Line::from(Span::styled(
            rule.clone(),
            Style::default().fg(rule_color),
        )));
    }

    if st.input.is_empty() && !st.busy {
        lines.push(Line::from(vec![
            Span::styled("  ❯ ", Style::default().fg(p.accent).add_modifier(Modifier::BOLD)),
            Span::styled(
                "Ask anything, @file, or /command…",
                Style::default().fg(p.dim),
            ),
        ]));
    } else {
        for (i, seg) in st.input.split('\n').enumerate() {
            let prefix = if i == 0 { "  ❯ " } else { "    " };
            lines.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(p.accent).add_modifier(Modifier::BOLD)),
                Span::styled(seg, Style::default().fg(p.text)),
            ]));
        }
    }

    lines.push(Line::from(Span::styled(
        rule,
        Style::default().fg(rule_color),
    )));

    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .style(Style::default().bg(p.bg))
}

fn render_palette(st: &FullscreenState, input_area: Rect) -> (Paragraph<'static>, Rect) {
    let p = &st.omp_theme;
    let matches = palette_matches(&st.input);
    let visible_max: usize = input_area.y.saturating_sub(1).clamp(1, 10) as usize;
    let visible = matches.len().min(visible_max);
    let sel = st.palette_selection.min(matches.len().saturating_sub(1));
    let width = input_area.width;
    let total_w = width as usize;

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(visible + 1);
    lines.push(Line::from(Span::styled(
        "─".repeat(total_w),
        Style::default().fg(p.border),
    )));

    if matches.is_empty() {
        let msg = "    no matching commands";
        let pad = " ".repeat(total_w.saturating_sub(UnicodeWidthStr::width(msg)));
        lines.push(Line::from(vec![
            Span::styled(msg.to_string(), Style::default().fg(p.dim).bg(p.surface_bg)),
            Span::styled(pad, Style::default().bg(p.surface_bg)),
        ]));
    } else {
        let start = if sel >= visible_max { sel + 1 - visible_max } else { 0 };
        for (idx, m) in matches.iter().enumerate().skip(start).take(visible_max) {
            let is_sel = idx == sel;
            let row_bg = if is_sel { p.selected_bg } else { p.surface_bg };
            let marker = if is_sel { "  ▸ " } else { "    " };
            let cmd_col = format!("{:<15}", m.item.name);
            let desc = &m.item.description;
            let used = 4 + UnicodeWidthStr::width(cmd_col.as_str()) + UnicodeWidthStr::width(desc.as_str());
            let pad = " ".repeat(total_w.saturating_sub(used));

            lines.push(Line::from(vec![
                Span::styled(
                    marker.to_string(),
                    Style::default()
                        .fg(if is_sel { p.selected_accent } else { p.accent })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    cmd_col,
                    if is_sel {
                        Style::default()
                            .fg(p.selected_accent)
                            .bg(row_bg)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(p.text).bg(row_bg)
                    },
                ),
                Span::styled(
                    desc.clone(),
                    Style::default()
                        .fg(if is_sel { p.selected_muted } else { p.muted })
                        .bg(row_bg),
                ),
                Span::styled(pad, Style::default().bg(row_bg)),
            ]));
        }
    }

    let h = (lines.len() as u16).min(input_area.y);
    let y = input_area.y.saturating_sub(h);
    let rect = Rect { x: input_area.x, y, width, height: h };
    (
        Paragraph::new(lines).style(Style::default().bg(p.surface_bg)),
        rect,
    )
}

fn render_modal<'a>(modal: &'a PendingModal, area: Rect, p: &Palette) -> (Paragraph<'a>, Rect) {
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!("  {}", modal.prompt),
        Style::default().fg(p.text).add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(""));
    for (i, opt) in modal.options.iter().enumerate() {
        let style = if i == modal.selection {
            Style::default()
                .fg(p.accent_fg)
                .bg(p.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.text).bg(p.surface_bg)
        };
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(format!(" {}. {} ", i + 1, opt), style),
        ]));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  ↑↓ select   Enter confirm   Esc cancel ",
        Style::default().fg(p.muted),
    )));
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(p.warning))
        .style(Style::default().bg(p.surface_bg))
        .title(Span::styled(
            " ⚠ Confirm ",
            Style::default().fg(p.warning).add_modifier(Modifier::BOLD),
        ));
    let par = Paragraph::new(lines)
        .block(block)
        .alignment(Alignment::Left)
        .style(Style::default().bg(p.surface_bg));
    let w = area.width.clamp(28, 64).min(area.width);
    let h = (modal.options.len() as u16 + 7)
        .min(area.height.saturating_sub(2))
        .max(7)
        .min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (par, Rect { x, y, width: w, height: h }.intersection(area))
}

fn truncate_end(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let head: String = chars[..keep].iter().collect();
    format!("{head}…")
}

fn render_resume_modal(
    modal: &ResumeModalState,
    area: Rect,
    p: &Palette,
) -> (Paragraph<'static>, Rect) {
    let w = area.width.saturating_sub(4).clamp(44, 82).min(area.width);
    let inner_w = w.saturating_sub(2) as usize;
    let visible_rows = area.height.saturating_sub(9).clamp(1, 10) as usize;

    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(""));

    if modal.items.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No saved chats yet for this directory.",
            Style::default().fg(p.muted),
        )));
        lines.push(Line::from(Span::styled(
            "  Send a message to start a session, or press n for a new chat.",
            Style::default().fg(p.dim),
        )));
    } else {
        let total = modal.items.len();
        let start = if modal.selection >= modal.scroll + visible_rows {
            modal.selection + 1 - visible_rows
        } else {
            modal.scroll.min(modal.selection)
        };
        let end = (start + visible_rows).min(total);

        for idx in start..end {
            let item = &modal.items[idx];
            let selected = idx == modal.selection;
            let row_bg = if selected { p.selected_bg } else { p.surface_bg };
            let title_fg = if selected { p.selected_fg } else { p.text };
            let accent_fg = if selected { p.selected_accent } else { p.accent };
            let meta_fg = if selected { p.selected_muted } else { p.muted };

            let mut meta_parts = vec![format!("{} msgs", item.msg_count)];
            if let Some(m) = item.model.as_deref() {
                if !m.is_empty() {
                    meta_parts.push(truncate_end(m, 18));
                }
            }
            meta_parts.push(item.age.clone());
            let meta = format!(" {} ", meta_parts.join(" · "));
            let meta_w = UnicodeWidthStr::width(meta.as_str());

            let prefix = if selected { " ▸ " } else { "   " };
            let active_mark = if item.active { " ●" } else { "" };
            let prefix_w = UnicodeWidthStr::width(prefix);
            let active_w = UnicodeWidthStr::width(active_mark);
            let avail_title = inner_w
                .saturating_sub(prefix_w + active_w + meta_w + 1)
                .max(10);
            let title_str = truncate_end(&item.title, avail_title);
            let title_w = UnicodeWidthStr::width(title_str.as_str());
            let gap = inner_w.saturating_sub(prefix_w + title_w + active_w + meta_w);

            let mut title_style = Style::default().fg(title_fg).bg(row_bg);
            if selected {
                title_style = title_style.add_modifier(Modifier::BOLD);
            }

            let mut spans = vec![
                Span::styled(prefix.to_string(), Style::default().fg(accent_fg).bg(row_bg)),
                Span::styled(title_str, title_style),
            ];
            if item.active {
                spans.push(Span::styled(
                    active_mark.to_string(),
                    Style::default().fg(accent_fg).bg(row_bg),
                ));
            }
            if gap > 0 {
                spans.push(Span::styled(" ".repeat(gap), Style::default().bg(row_bg)));
            }
            spans.push(Span::styled(meta, Style::default().fg(meta_fg).bg(row_bg)));
            lines.push(Line::from(spans));
        }

        if total > visible_rows {
            let range_hint = format!("  Showing {}-{} of {}", start + 1, end, total);
            lines.push(Line::from(Span::styled(
                range_hint,
                Style::default().fg(p.dim),
            )));
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::raw("  "),
        Span::styled("↑↓", Style::default().fg(p.accent)),
        Span::styled(" navigate  ", Style::default().fg(p.muted)),
        Span::styled("Enter", Style::default().fg(p.accent)),
        Span::styled(" resume  ", Style::default().fg(p.muted)),
        Span::styled("n", Style::default().fg(p.accent)),
        Span::styled(" new  ", Style::default().fg(p.muted)),
        Span::styled("d", Style::default().fg(p.accent)),
        Span::styled(" delete  ", Style::default().fg(p.muted)),
        Span::styled("Esc", Style::default().fg(p.accent)),
        Span::styled(" close", Style::default().fg(p.muted)),
    ]));

    let header = if modal.items.is_empty() {
        " Resume Chat ".to_string()
    } else {
        format!(" Resume Chat ({}) ", modal.items.len())
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(p.border_accent))
        .style(Style::default().bg(p.surface_bg))
        .title(Span::styled(
            header,
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ));
    let h = (lines.len() as u16 + 2)
        .min(area.height.saturating_sub(2))
        .max(7)
        .min(area.height);
    let par = Paragraph::new(lines)
        .block(block)
        .style(Style::default().bg(p.surface_bg));
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (par, Rect { x, y, width: w, height: h }.intersection(area))
}

fn render_update_modal(
    info: &UpdateInfo,
    phase: &UpdatePromptPhase,
    area: Rect,
    p: &Palette,
    tick: usize,
) -> (Paragraph<'static>, Rect) {
    let w = area.width.saturating_sub(4).clamp(46, 66).min(area.width);
    let inner_w = w.saturating_sub(2) as usize;
    let note_max = inner_w.saturating_sub(6).max(8);

    let mut lines: Vec<Line<'static>> = vec![
        Line::from(""),
        Line::from(vec![
            Span::raw("  "),
            Span::styled("itsy ", Style::default().fg(p.muted)),
            Span::styled(
                format!("v{}", info.current_version),
                Style::default().fg(p.text).add_modifier(Modifier::BOLD),
            ),
            Span::styled("  →  ", Style::default().fg(p.muted)),
            Span::styled(
                format!("v{}", info.latest_version),
                Style::default().fg(p.success).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
    ];

    match phase {
        UpdatePromptPhase::Confirm { selected_button } => {
            let max_notes = if area.height >= 20 {
                4
            } else if area.height >= 15 {
                3
            } else if area.height >= 12 {
                2
            } else {
                0
            };
            let shown = info.notes.len().min(max_notes);
            for note in info.notes.iter().take(shown) {
                lines.push(Line::from(vec![
                    Span::styled("  • ", Style::default().fg(p.muted)),
                    Span::styled(truncate_end(note, note_max), Style::default().fg(p.text)),
                ]));
            }
            if info.notes.len() > shown {
                let extra = info.notes.len() - shown;
                lines.push(Line::from(Span::styled(
                    format!("    +{extra} more in release notes"),
                    Style::default().fg(p.dim),
                )));
            } else if info.notes.is_empty() {
                lines.push(Line::from(Span::styled(
                    "  A new release is available on GitHub.",
                    Style::default().fg(p.muted),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  Verifies SHA-256 and hot-reloads automatically.",
                Style::default().fg(p.dim),
            )));
            lines.push(Line::from(""));
            let btn_primary = if *selected_button == 0 {
                Style::default()
                    .fg(p.selected_fg)
                    .bg(p.selected_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            let btn_secondary = if *selected_button == 1 {
                Style::default()
                    .fg(p.selected_fg)
                    .bg(p.selected_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(" Update now ", btn_primary),
                Span::raw("   "),
                Span::styled(" Later ", btn_secondary),
            ]));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  ←→ select   Enter confirm   Esc dismiss",
                Style::default().fg(p.dim),
            )));
        }
        UpdatePromptPhase::Installing => {
            let spinner = SPINNER_FRAMES[tick % SPINNER_FRAMES.len()];
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(format!("{spinner} "), Style::default().fg(p.accent)),
                Span::styled(
                    truncate_end(
                        &format!("Downloading v{} and verifying SHA-256…", info.latest_version),
                        note_max,
                    ),
                    Style::default().fg(p.text),
                ),
            ]));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  itsy will hot-reload automatically once installed.",
                Style::default().fg(p.dim),
            )));
        }
        UpdatePromptPhase::Error { message, selected_button } => {
            lines.push(Line::from(vec![
                Span::styled("  ✗ ", Style::default().fg(p.error)),
                Span::styled(truncate_end(message, note_max), Style::default().fg(p.error)),
            ]));
            lines.push(Line::from(""));
            let btn_retry = if *selected_button == 0 {
                Style::default()
                    .fg(p.selected_fg)
                    .bg(p.selected_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            let btn_close = if *selected_button == 1 {
                Style::default()
                    .fg(p.selected_fg)
                    .bg(p.selected_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(p.muted)
            };
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(" Retry ", btn_retry),
                Span::raw("   "),
                Span::styled(" Close ", btn_close),
            ]));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  ←→ select   Enter confirm   Esc close",
                Style::default().fg(p.dim),
            )));
        }
    }

    let border_col = match phase {
        UpdatePromptPhase::Error { .. } => p.error,
        _ => p.border,
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_col))
        .style(Style::default().bg(p.surface_bg))
        .title(Span::styled(
            " update available ",
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ));
    let visual_rows = wrapped_visual_line_count(&lines, inner_w as u16) as u16;
    let h = (visual_rows + 3)
        .min(area.height.saturating_sub(2))
        .max(9)
        .min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false })
            .style(Style::default().bg(p.surface_bg)),
        Rect { x, y, width: w, height: h }.intersection(area),
    )
}

fn render_quit_confirm<'a>(area: Rect, p: &Palette) -> (Paragraph<'a>, Rect) {
    let lines = vec![
        Line::from(""),
        Line::from(Span::styled(
            "Quit itsy?",
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled(
                " y ",
                Style::default()
                    .fg(p.selected_fg)
                    .bg(p.selected_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" quit    ", Style::default().fg(p.text)),
            Span::styled(" n / Esc ", Style::default().fg(p.muted)),
            Span::styled(" cancel", Style::default().fg(p.dim)),
        ]),
    ];
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(p.warning))
        .style(Style::default().bg(p.surface_bg))
        .title(Span::styled(
            " quit ",
            Style::default().fg(p.warning).add_modifier(Modifier::BOLD),
        ));
    let par = Paragraph::new(lines)
        .block(block)
        .alignment(Alignment::Center)
        .style(Style::default().bg(p.surface_bg));
    let w = 38u16.min(area.width.saturating_sub(2));
    let h = 6u16.min(area.height.saturating_sub(2));
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    (par, Rect { x, y, width: w, height: h })
}

/// Render a complete fullscreen TUI frame into `f`. Exposed publicly so tests
/// and visual screenshot generators can render authentic frames on `TestBackend`.
pub fn render_frame(st: &mut FullscreenState, f: &mut Frame) {
    let area = f.area();
    let p = st.omp_theme;
    let tick = SPINNER_TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    // Fill viewport background cleanly.
    f.render_widget(Block::default().style(Style::default().bg(p.bg)), area);

    // Dynamic multi-line hairline-framed input height (3..=6 rows: top rule + 1..4 text lines + bottom rule).
    // Every logical line renders with a 4-column gutter ("  ❯ " on line 0, "    " on continuation lines).
    let inner_input_w = area.width.max(1) as usize;
    let input_visual_lines: usize = st
        .input
        .split('\n')
        .map(|seg| {
            let w = 4 + UnicodeWidthStr::width(seg);
            w.div_ceil(inner_input_w).max(1)
        })
        .sum();
    let input_h = (input_visual_lines as u16 + 2).clamp(3, 6);

    let todo_lines = st.todo.render(&p, &st.omp_symbols);
    let todo_h = todo_lines.len() as u16;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(todo_h),
            Constraint::Length(input_h),
            Constraint::Length(1),
        ])
        .split(area);

    // Open conversation / Welcome canvas (no duplicate top bar!)
    let chat_area = chunks[0];
    let first_run_modal = st.config_panel.as_ref().is_some_and(|c| c.first_run);
    let body_lines: Vec<Line<'static>> = if st.active().chat_lines.is_empty() {
        if first_run_modal {
            Vec::new()
        } else {
            render_welcome(st, chat_area.width)
        }
    } else {
        render_chat_lines(&st.active().chat_lines, st.show_thinking, &p, tick, chat_area.width)
    };
    let total = wrapped_visual_line_count(&body_lines, chat_area.width) as i32;
    let chat_base = Paragraph::new(body_lines)
        .wrap(Wrap { trim: false })
        .style(Style::default().bg(p.bg))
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

    // Optional Todo widget
    if todo_h > 0 {
        let todo_widget = Paragraph::new(todo_lines).style(Style::default().bg(p.bg));
        f.render_widget(todo_widget, chunks[1]);
    }

    // Minimal hairline-framed composer
    let input_area = chunks[2];
    let input_widget = render_input(st, input_area.width);
    f.render_widget(input_widget, input_area);

    // Single quiet bottom footer
    let footer_widget = Paragraph::new(render_footer_bar(st, chunks[3].width, tick))
        .style(Style::default().bg(p.bg));
    f.render_widget(footer_widget, chunks[3]);

    // Cursor position inside composer (hidden when an overlay modal is active).
    let overlay_open = st.modal.is_some()
        || st.config_panel.is_some()
        || st.resume_modal.is_some()
        || st.update_modal_open
        || st.quit_confirm;
    if !overlay_open && area.width > 0 && area.height > 0 {
        let cursor_char_idx = cursor_byte_to_char_idx(&st.input, st.input_cursor);
        let before_cursor: String = st.input.chars().take(cursor_char_idx).collect();
        let mut cur_row: usize = 0;
        let mut cur_col: usize = 0;
        let segs: Vec<&str> = before_cursor.split('\n').collect();
        for (i, seg) in segs.iter().enumerate() {
            let w = 4 + UnicodeWidthStr::width(*seg);
            if i + 1 < segs.len() {
                cur_row += w.div_ceil(inner_input_w).max(1);
            } else {
                cur_row += w / inner_input_w;
                cur_col = w % inner_input_w;
            }
        }
        let inner_max_rows = input_area.height.saturating_sub(2).max(1) as usize;
        let clamped_row = cur_row.min(inner_max_rows.saturating_sub(1)) as u16;
        let cursor_x = input_area.x.saturating_add(cur_col as u16);
        let cursor_y = input_area.y.saturating_add(1).saturating_add(clamped_row);
        let max_x = area.x.saturating_add(area.width.saturating_sub(1));
        let max_y = area.y.saturating_add(area.height.saturating_sub(1));
        f.set_cursor_position((cursor_x.min(max_x), cursor_y.min(max_y)));
    }

    // Inline slash-command palette overlay
    if st.palette_open && !overlay_open {
        let (pal, rect) = render_palette(st, input_area);
        if rect.width > 0 && rect.height > 0 {
            f.render_widget(Clear, rect);
            f.render_widget(pal, rect);
        }
    }

    // Config Panel overlay
    if let Some(panel) = &st.config_panel {
        let (par, rect) = render_config_panel(panel, area, &p);
        f.render_widget(Clear, rect);
        f.render_widget(par, rect);
    }

    // Resume Chat picker overlay
    if let Some(rm) = &st.resume_modal {
        let (par, rect) = render_resume_modal(rm, area, &p);
        f.render_widget(Clear, rect);
        f.render_widget(par, rect);
    }

    // Update modal
    if st.update_modal_open {
        if let Some(info) = &st.available_update {
            let (par, rect) = render_update_modal(info, &st.update_phase, area, &p, tick);
            f.render_widget(Clear, rect);
            f.render_widget(par, rect);
        }
    }

    // Approval modal
    if let Some(modal) = &st.modal {
        let (m, r) = render_modal(modal, area, &p);
        f.render_widget(Clear, r);
        f.render_widget(m, r);
    }

    // Quit confirmation
    if st.quit_confirm {
        let (q, r) = render_quit_confirm(area, &p);
        f.render_widget(Clear, r);
        f.render_widget(q, r);
    }
}

// ─── Event loop ───────────────────────────────────────────────────────────

struct FullscreenTerminalGuard;

impl FullscreenTerminalGuard {
    fn restore() {
        FULLSCREEN_ACTIVE.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut stdout = io::stdout();
        if KITTY_KEYBOARD_PUSHED.swap(false, std::sync::atomic::Ordering::Relaxed) {
            let _ = execute!(stdout, PopKeyboardEnhancementFlags);
        }
        let _ = execute!(
            stdout,
            DisableMouseCapture,
            DisableBracketedPaste,
            LeaveAlternateScreen
        );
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

/// Legacy callback entry point kept for backwards compatibility.
pub fn run_loop<F, G>(state: SharedState, mut on_submit: F, mut on_command: G) -> io::Result<()>
where
    F: FnMut(String),
    G: FnMut(String),
{
    run_loop_with_events(state, move |ev| match ev {
        UiEvent::Submit(s) => on_submit(s),
        UiEvent::Command(c) => on_command(c),
        UiEvent::OpenConfig => on_command("/config".into()),
        UiEvent::SaveConfig(_)
        | UiEvent::RefreshConfigModels { .. }
        | UiEvent::InstallUpdate(_)
        | UiEvent::OpenResume
        | UiEvent::ResumeSession(_)
        | UiEvent::NewSession
        | UiEvent::DeleteSession(_) => {}
    })
}

/// Primary fullscreen event loop delivering rich [`UiEvent`] values.
pub fn run_loop_with_events<F>(state: SharedState, mut on_event: F) -> io::Result<()>
where
    F: FnMut(UiEvent),
{
    install_terminal_panic_hook();
    FULLSCREEN_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    enable_raw_mode()?;
    let _term_guard = FullscreenTerminalGuard;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableBracketedPaste,
        EnableMouseCapture
    )?;
    // Enable Kitty keyboard protocol (same as `paneo`) so terminals like
    // Ghostty, Alacritty, Kitty, Foot, and WezTerm report `Ctrl+,` distinctly.
    let term_env = env::var("TERM").unwrap_or_default();
    let allow_kitty = !matches!(term_env.as_str(), "" | "dumb" | "linux" | "vt100");
    if allow_kitty
        && execute!(
            stdout,
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )
        .is_ok()
    {
        KITTY_KEYBOARD_PUSHED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let backend = CrosstermBackend::new(stdout);
    let mut term = Terminal::new(backend)?;
    if let Ok(sz) = term.size() {
        crate::recorder::record_session_start(sz.width, sz.height);
    }
    let mut need_frame_capture = true;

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

            {
                let mut st = state.lock();
                if let Some(t) = st.status_set_at {
                    if t.elapsed() > Duration::from_secs(5) {
                        st.status.clear();
                        st.status_set_at = None;
                    }
                }
            }

            let mut captured_frame: Option<(u16, u16, u16, u16, Vec<String>)> = None;
            let capture_now = need_frame_capture && crate::recorder::is_recording();
            term.draw(|f| {
                let mut st = state.lock();
                render_frame(&mut st, f);
                if capture_now {
                    let buf = f.buffer_mut();
                    let area = buf.area;
                    let mut rows_text = Vec::with_capacity(area.height as usize);
                    for y in 0..area.height {
                        let line: String = (0..area.width)
                            .map(|x| buf[(x, y)].symbol())
                            .collect();
                        rows_text.push(line.trim_end().to_string());
                    }
                    captured_frame = Some((area.width, area.height, 0, 0, rows_text));
                }
            })?;
            if let Some((w, h, cx, cy, lines)) = captured_frame {
                crate::recorder::record_frame_snapshot(w, h, cx, cy, lines);
                need_frame_capture = false;
            }

            if !event::poll(Duration::from_millis(50))? {
                continue;
            }

            match event::read()? {
                Event::Key(key) => {
                    if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
                        continue;
                    }
                    crate::recorder::record_key(
                        format!("{:?}", key.code),
                        format!("{:?}", key.modifiers),
                    );
                    handle_key_event(key, &state, &mut on_event);
                    need_frame_capture = true;
                }
                Event::Paste(text) => {
                    crate::recorder::record_paste(&text);
                    let mut st = state.lock();
                    if let Some(panel) = st.config_panel.as_mut() {
                        if panel.editing {
                            panel.paste(&text);
                        }
                    } else if st.modal.is_none()
                        && st.resume_modal.is_none()
                        && !st.update_modal_open
                        && !st.quit_confirm
                    {
                        let cleaned = text.replace("\r\n", "\n").replace('\r', "\n");
                        let pos = st.input_cursor;
                        st.input_cursor = insert_str_at(&mut st.input, pos, &cleaned);
                        sync_palette_state(&mut st);
                    }
                    need_frame_capture = true;
                }
                Event::Mouse(m) => {
                    handle_mouse(m, &state);
                    need_frame_capture = true;
                }
                Event::Resize(cols, rows) => {
                    crate::recorder::record_resize(cols, rows);
                    need_frame_capture = true;
                }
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
    if st.modal.is_some() || st.update_modal_open || st.quit_confirm {
        return;
    }
    if let Some(panel) = st.config_panel.as_mut() {
        let code = match m.kind {
            MouseEventKind::ScrollUp => KeyCode::Up,
            MouseEventKind::ScrollDown => KeyCode::Down,
            _ => return,
        };
        let act = panel.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
        if let ConfigPanelAction::PreviewTheme(name) = act {
            st.apply_theme_name(&name);
        }
        return;
    }
    if let Some(rm) = st.resume_modal.as_mut() {
        match m.kind {
            MouseEventKind::ScrollUp => rm.move_up(1),
            MouseEventKind::ScrollDown => rm.move_down(1, 10),
            _ => {}
        }
        return;
    }
    if st.palette_open {
        match m.kind {
            MouseEventKind::ScrollUp => {
                if st.palette_selection > 0 {
                    st.palette_selection -= 1;
                }
                if st.palette_selection < st.palette_scroll {
                    st.palette_scroll = st.palette_selection;
                }
            }
            MouseEventKind::ScrollDown => {
                let max = palette_matches(&st.input).len().saturating_sub(1);
                if st.palette_selection < max {
                    st.palette_selection += 1;
                }
            }
            _ => {}
        }
        return;
    }
    match m.kind {
        MouseEventKind::ScrollUp => {
            st.active_mut().scroll_by(-3);
        }
        MouseEventKind::ScrollDown => {
            st.active_mut().scroll_by(3);
        }
        _ => {}
    }
}

#[cfg(test)]
fn handle_key<F, G>(key: KeyEvent, state: &SharedState, on_submit: &mut F, on_command: &mut G)
where
    F: FnMut(String),
    G: FnMut(String),
{
    handle_key_event(key, state, &mut |ev| match ev {
        UiEvent::Submit(s) => on_submit(s),
        UiEvent::Command(c) => on_command(c),
        UiEvent::OpenConfig => on_command("/config".into()),
        _ => {}
    });
}

fn handle_key_event<F>(key: KeyEvent, state: &SharedState, on_event: &mut F)
where
    F: FnMut(UiEvent),
{
    // 1. Approval modal — consumes all keys.
    {
        let mut st = state.lock();
        if let Some(modal) = st.modal.as_mut() {
            match key.code {
                KeyCode::Up if modal.selection > 0 => modal.selection -= 1,
                KeyCode::Down if modal.selection + 1 < modal.options.len() => modal.selection += 1,
                KeyCode::Enter => {
                    modal.resolved = Some(SelectionResult::Selected(modal.selection));
                }
                KeyCode::Esc => {
                    modal.resolved = Some(SelectionResult::Cancelled);
                }
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    modal.resolved = Some(SelectionResult::Selected(0));
                }
                KeyCode::Char('n') | KeyCode::Char('N') => {
                    modal.resolved = Some(SelectionResult::Cancelled);
                }
                KeyCode::Char(c) => {
                    if let Some(d) = c.to_digit(10) {
                        if d >= 1 {
                            let idx = (d as usize) - 1;
                            if idx < modal.options.len() {
                                modal.resolved = Some(SelectionResult::Selected(idx));
                            }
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

    // 2. Interactive Config Panel — consumes all keys when open.
    {
        let action = {
            let mut st = state.lock();
            if let Some(panel) = st.config_panel.as_mut() {
                let act = panel.handle_key(key);
                match &act {
                    ConfigPanelAction::PreviewTheme(name) => {
                        let name = name.clone();
                        st.apply_theme_name(&name);
                    }
                    ConfigPanelAction::Cancel { original_theme } => {
                        let orig = original_theme.clone();
                        st.apply_theme_name(&orig);
                        st.config_panel = None;
                    }
                    ConfigPanelAction::Save(save) => {
                        st.apply_theme_name(&save.values.theme);
                        let norm_url = crate::config::normalize_base_url(&save.values.base_url);
                        st.provider = crate::providers_detect::resolve_provider_label(
                            &save.values.provider,
                            &norm_url,
                        );
                        if !save.values.model.trim().is_empty()
                            && (save.endpoint_edited() || save.first_run)
                        {
                            st.model = save.values.model.trim().to_string();
                        }
                        if save.is_edited(ConfigField::ContextWindow) {
                            st.context_window = save.values.context_window.max(2048);
                        }
                        st.config_panel = None;
                        st.status = "Saving settings…".into();
                        st.status_set_at = Some(Instant::now());
                    }
                    _ => {}
                }
                Some(act)
            } else {
                None
            }
        };
        if let Some(act) = action {
            match act {
                ConfigPanelAction::Save(save) => on_event(UiEvent::SaveConfig(save)),
                ConfigPanelAction::RefreshModels { base_url, api_key } => {
                    on_event(UiEvent::RefreshConfigModels { base_url, api_key });
                }
                _ => {}
            }
            return;
        }
    }

    // 2b. Interactive Resume Chat picker — consumes all keys when open.
    {
        let ev: Option<Option<UiEvent>> = {
            let mut st = state.lock();
            if let Some(rm) = st.resume_modal.as_mut() {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        rm.move_up(1);
                        Some(None)
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        rm.move_down(1, 10);
                        Some(None)
                    }
                    KeyCode::PageUp => {
                        rm.move_up(5);
                        Some(None)
                    }
                    KeyCode::PageDown => {
                        rm.move_down(5, 10);
                        Some(None)
                    }
                    KeyCode::Enter => {
                        let chosen = rm.selected_id();
                        st.resume_modal = None;
                        Some(chosen.map(UiEvent::ResumeSession))
                    }
                    KeyCode::Char('n') | KeyCode::Char('N') => {
                        st.resume_modal = None;
                        Some(Some(UiEvent::NewSession))
                    }
                    KeyCode::Char('d') | KeyCode::Delete => {
                        let chosen = rm.selected_id();
                        Some(chosen.map(UiEvent::DeleteSession))
                    }
                    KeyCode::Esc | KeyCode::Char('q') => {
                        st.resume_modal = None;
                        Some(None)
                    }
                    _ => Some(None),
                }
            } else {
                None
            }
        };
        if let Some(maybe_ev) = ev {
            if let Some(action) = maybe_ev {
                on_event(action);
            }
            return;
        }
    }

    // 3. Update modal
    {
        let install_info = {
            let mut st = state.lock();
            if st.update_modal_open {
                match &mut st.update_phase {
                    UpdatePromptPhase::Installing => {
                        // Do not dismiss mid-download.
                        Some(None)
                    }
                    UpdatePromptPhase::Confirm { selected_button }
                    | UpdatePromptPhase::Error { selected_button, .. } => match key.code {
                        KeyCode::Left
                        | KeyCode::Right
                        | KeyCode::Tab
                        | KeyCode::Char('h')
                        | KeyCode::Char('l') => {
                            *selected_button = if *selected_button == 0 { 1 } else { 0 };
                            Some(None)
                        }
                        KeyCode::Char('y') | KeyCode::Char('Y') => {
                            st.update_phase = UpdatePromptPhase::Installing;
                            Some(st.available_update.clone())
                        }
                        KeyCode::Enter => {
                            if *selected_button == 0 {
                                st.update_phase = UpdatePromptPhase::Installing;
                                Some(st.available_update.clone())
                            } else {
                                st.update_modal_open = false;
                                Some(None)
                            }
                        }
                        KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                            st.update_modal_open = false;
                            Some(None)
                        }
                        _ => Some(None),
                    },
                }
            } else {
                None
            }
        };
        if let Some(maybe_info) = install_info {
            if let Some(info) = maybe_info {
                on_event(UiEvent::InstallUpdate(info));
            }
            return;
        }
    }

    // 4. Quit confirmation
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

    // 5. Settings universal shortcuts (Alt+, / Alt+Shift+, / F2 work even in
    // legacy terminals that don't support Kitty's Ctrl+, encoding).
    if key.code == KeyCode::F(2)
        || (key.modifiers.contains(KeyModifiers::ALT)
            && matches!(key.code, KeyCode::Char(',' | '<')))
    {
        crate::recorder::record_action("open_config");
        on_event(UiEvent::OpenConfig);
        return;
    }

    // 6. Ctrl combos
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c' | 'C') => {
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
            KeyCode::Char('j') => {
                let mut st = state.lock();
                let pos = st.input_cursor;
                st.input_cursor = insert_str_at(&mut st.input, pos, "\n");
                sync_palette_state(&mut st);
                return;
            }
            KeyCode::Char('l') => {
                state.lock().force_redraw = true;
                return;
            }
            KeyCode::Char(',' | '<') => {
                crate::recorder::record_action("open_config");
                on_event(UiEvent::OpenConfig);
                return;
            }
            KeyCode::Char('p') => {
                let mut st = state.lock();
                if st.palette_open {
                    st.palette_open = false;
                    if st.input == "/" {
                        st.input.clear();
                        st.input_cursor = 0;
                    }
                } else {
                    if !st.input.starts_with('/') {
                        st.input = "/".into();
                        st.input_cursor = 1;
                    }
                    st.palette_open = true;
                    st.palette_selection = 0;
                    st.palette_scroll = 0;
                }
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
                let mut st = state.lock();
                st.show_thinking = !st.show_thinking;
                return;
            }
            KeyCode::Char('u') => {
                let mut st = state.lock();
                if st.input.is_empty() && st.available_update.is_some() {
                    st.update_modal_open = true;
                } else {
                    st.input.clear();
                    st.input_cursor = 0;
                    st.palette_open = false;
                }
                return;
            }
            KeyCode::Up => {
                state.lock().active_mut().scroll_by(-3);
                return;
            }
            KeyCode::Down => {
                state.lock().active_mut().scroll_by(3);
                return;
            }
            KeyCode::Home => {
                state.lock().active_mut().scroll_to_top();
                return;
            }
            KeyCode::End => {
                state.lock().active_mut().scroll_to_bottom();
                return;
            }
            _ => {}
        }
    }

    // 7. Shift+arrow / Shift+Home / Shift+End scroll shortcuts
    if key.modifiers.contains(KeyModifiers::SHIFT) {
        match key.code {
            KeyCode::Up => {
                state.lock().active_mut().scroll_by(-1);
                return;
            }
            KeyCode::Down => {
                state.lock().active_mut().scroll_by(1);
                return;
            }
            KeyCode::Home => {
                state.lock().active_mut().scroll_to_top();
                return;
            }
            KeyCode::End => {
                state.lock().active_mut().scroll_to_bottom();
                return;
            }
            _ => {}
        }
    }

    // 8. Standard navigation & editing keys
    match key.code {
        KeyCode::Tab => {
            let mut st = state.lock();
            if st.palette_open {
                let matches = palette_matches(&st.input);
                if !matches.is_empty() {
                    let sel = st.palette_selection.min(matches.len() - 1);
                    st.input = format!("{} ", matches[sel].item.name);
                    st.input_cursor = st.input.len();
                    st.palette_open = false;
                    st.palette_selection = 0;
                    st.palette_scroll = 0;
                }
            } else if st.sessions.len() > 1 {
                st.active_session = (st.active_session + 1) % st.sessions.len();
            }
        }
        KeyCode::BackTab => {
            let mut st = state.lock();
            if st.sessions.len() > 1 {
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
            // Shift+Enter or Alt+Enter inserts a newline for multi-line prompts
            // rather than submitting immediately.
            if key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) {
                let mut st = state.lock();
                let pos = st.input_cursor;
                st.input_cursor = insert_str_at(&mut st.input, pos, "\n");
                sync_palette_state(&mut st);
                return;
            }
            let payload = {
                let mut st = state.lock();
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
            state.lock().active_mut().scroll_to_bottom();
            if payload == "/config" || payload == "/settings" {
                on_event(UiEvent::OpenConfig);
            } else if payload == "/resume" || payload == "/sessions" {
                on_event(UiEvent::OpenResume);
            } else if payload.starts_with('/') {
                on_event(UiEvent::Command(payload));
            } else {
                state.lock().push_line(ChatLine::Text {
                    role: ChatRole::User,
                    text: payload.clone(),
                });
                state.lock().push_line(ChatLine::Spacer);
                on_event(UiEvent::Submit(payload));
            }
        }
        KeyCode::Backspace => {
            let mut st = state.lock();
            let pos = st.input_cursor;
            let new_pos = remove_prev_char(&mut st.input, pos);
            st.input_cursor = new_pos;
            sync_palette_state(&mut st);
        }
        KeyCode::Delete => {
            let mut st = state.lock();
            let pos = st.input_cursor;
            remove_next_char(&mut st.input, pos);
            sync_palette_state(&mut st);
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
            state.lock().active_mut().scroll_by(-10);
        }
        KeyCode::PageDown => {
            state.lock().active_mut().scroll_by(10);
        }
        KeyCode::Char(c)
            if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            let mut st = state.lock();
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let pos = st.input_cursor;
            st.input_cursor = insert_str_at(&mut st.input, pos, s);
            sync_palette_state(&mut st);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    #[test]
    fn cursor_movement_is_char_boundary_aware() {
        let mut s = String::from("a日b");
        let p = next_char_boundary(&s, 0);
        assert_eq!(p, 1);
        let p2 = next_char_boundary(&s, p);
        assert_eq!(p2, 4);
        let len = s.len();
        let new = remove_prev_char(&mut s, len);
        assert_eq!(s, "a日");
        assert_eq!(new, 4);
    }

    #[test]
    fn filtered_commands_matches_quit_and_config() {
        let m = filtered_commands("q");
        assert!(m.iter().any(|c| c.cmd == "/quit"));
        let c = filtered_commands("conf");
        assert!(c.iter().any(|c| c.cmd == "/config"));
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

    #[test]
    fn theme_from_name_handles_known_names() {
        let light = Theme::from_name("light");
        let dark = Theme::from_name("dark");
        let dracula = Theme::from_name("dracula");
        let _minimal = Theme::from_name("minimal");
        assert!(light.bg != dark.bg || light.fg != dark.fg);
        assert_ne!(dracula.accent, dark.accent);
    }

    #[test]
    fn theme_from_name_falls_back_to_dark() {
        let unknown = Theme::from_name("nonsense");
        let dark = Theme::from_name("dark");
        assert_eq!(unknown.bg, dark.bg);
        assert_eq!(unknown.fg, dark.fg);
    }

    #[test]
    fn add_chat_inserts_message_and_spacer() {
        let fs = Fullscreen::new();
        fs.add_chat(ChatRole::User, "hi");
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        assert_eq!(lines.len(), 2);
        match &lines[0] {
            ChatLine::Text { role: ChatRole::User, text } => assert_eq!(text, "hi"),
            other => panic!("expected user text, got {other:?}"),
        }
        assert!(matches!(lines[1], ChatLine::Spacer));
    }

    #[test]
    fn add_tool_maps_status_strings() {
        let fs = Fullscreen::new();
        fs.add_tool("bash", "ok", "completed");
        fs.add_tool("read", "err", "failed");
        fs.add_tool("patch", "running", "...");
        fs.add_tool("write", "something_unknown", "msg");
        let st = fs.state.lock();
        let tools: Vec<&ToolStatus> = st.active().chat_lines.iter().filter_map(|l| match l {
            ChatLine::Tool { status, .. } => Some(status),
            _ => None,
        }).collect();
        assert_eq!(tools, vec![&ToolStatus::Ok, &ToolStatus::Err, &ToolStatus::Running, &ToolStatus::Running]);
    }

    #[test]
    fn finish_tool_updates_running_line_in_place() {
        let fs = Fullscreen::new();
        fs.add_tool("bash", "running", "");
        fs.finish_tool("bash", "ok", "$ ls (12ms)");
        let st = fs.state.lock();
        let tool_lines: Vec<&ChatLine> = st.active().chat_lines.iter()
            .filter(|l| matches!(l, ChatLine::Tool { .. }))
            .collect();
        assert_eq!(tool_lines.len(), 1);
    }

    #[test]
    fn add_diff_truncates_long_blocks() {
        let fs = Fullscreen::new();
        let old: String = (0..20).map(|i| format!("o{i}")).collect::<Vec<_>>().join("\n");
        let new: String = (0..20).map(|i| format!("n{i}")).collect::<Vec<_>>().join("\n");
        fs.add_diff("big.rs", &old, &new, 1);
        let st = fs.state.lock();
        let lines = &st.active().chat_lines;
        assert_eq!(lines.iter().filter(|l| matches!(l, ChatLine::DiffMore(_))).count(), 2);
        assert_eq!(lines.iter().filter(|l| matches!(l, ChatLine::DiffOld(_))).count(), 8);
        assert_eq!(lines.iter().filter(|l| matches!(l, ChatLine::DiffNew(_))).count(), 8);
    }

    #[test]
    fn stream_token_starts_new_line_after_other_role() {
        let fs = Fullscreen::new();
        fs.add_chat(ChatRole::User, "hi");
        fs.stream_token("hello");
        let st = fs.state.lock();
        let last_text = st.active().chat_lines.iter().rev().find_map(|l| match l {
            ChatLine::Text { role, text } => Some((role, text)),
            _ => None,
        }).expect("must have a text line");
        assert_eq!(last_text.0, &ChatRole::Assistant);
        assert_eq!(last_text.1, "hello");
    }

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

    #[test]
    fn new_session_switches_active() {
        let fs = Fullscreen::new();
        let before = fs.state.lock().sessions.len();
        fs.new_session("Second");
        let st = fs.state.lock();
        assert_eq!(st.sessions.len(), before + 1);
        assert_eq!(st.active_session, st.sessions.len() - 1);
    }

    #[test]
    fn show_modal_unblocks_and_cancels_on_request_quit() {
        let fs = Arc::new(Fullscreen::new());
        let fs2 = fs.clone();
        let handle = std::thread::spawn(move || {
            fs2.show_modal("Continue?", vec!["Yes".into(), "No".into()])
        });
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
        assert!(!fs.state.lock().palette_open);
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
    fn ctrl_comma_emits_open_config_event() {
        let fs = Fullscreen::new();
        let mut opened = false;
        handle_key_event(
            KeyEvent::new(KeyCode::Char(','), KeyModifiers::CONTROL),
            &fs.state,
            &mut |ev| {
                if matches!(ev, UiEvent::OpenConfig) {
                    opened = true;
                }
            },
        );
        assert!(opened);
    }

    #[test]
    fn render_frame_renders_welcome_chat_palette_and_config_panel_cleanly() {
        let backend = TestBackend::new(110, 32);
        let mut term = Terminal::new(backend).unwrap();
        let fs = Fullscreen::with_theme_name("tokyo-night");
        fs.set_provider("ollama");
        fs.set_model("mimo-v2.6:latest");
        fs.set_context_window(32_768);
        fs.set_git_branch(Some("main".into()));

        // 1. Welcome canvas
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

        // 2. Active conversation with thinking, tools, diff, and markdown
        fs.add_chat(ChatRole::User, "Fix the timeout retry logic");
        fs.add_thinking("Checking client retry loop in model_client.rs");
        fs.add_tool("read_file", "ok", "crates/itsy/src/model_client.rs (4ms)");
        fs.add_diff("crates/itsy/src/model_client.rs", "if status == 429 {", "if status == 429 || status >= 500 {", 214);
        fs.add_chat(ChatRole::Assistant, "## Updated retry logic\n\n- Retries on `429` and `5xx`\n```rust\nlet retry = status == 429 || status >= 500;\n```");
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

        // 3. Slash palette open
        {
            let mut st = fs.state.lock();
            st.input = "/co".into();
            st.input_cursor = 3;
            st.palette_open = true;
        }
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

        // 4. Config panel open
        fs.open_config_panel(
            ConfigValues {
                provider: "ollama".into(),
                base_url: "http://localhost:11434/v1".into(),
                model: "mimo-v2.6:latest".into(),
                context_window: 32_768,
                api_key: String::new(),
                theme: "tokyo-night".into(),
                auto_approve: false,
                thinking_budget: 0,
                web_browse: false,
                shell_persist: true,
                allow_outside_paths: true,
                check_updates: true,
            },
            vec!["mimo-v2.6:latest".into()],
        );
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
    }

    #[test]
    fn wrapped_visual_line_count_accounts_for_long_lines() {
        let lines = vec![
            Line::from("short"),
            Line::from("a".repeat(25)),
            Line::from(""),
        ];
        assert_eq!(wrapped_visual_line_count(&lines, 10), 1 + 3 + 1);
        assert_eq!(wrapped_visual_line_count(&lines, 0), 0);
    }

    #[test]
    fn update_popup_renders_compact_changelog_and_buttons_without_clipping() {
        let backend = TestBackend::new(100, 26);
        let mut term = Terminal::new(backend).unwrap();
        let fs = Fullscreen::with_theme_name("adaptive");
        fs.notify_available_update(UpdateInfo {
            current_version: "0.2.0".into(),
            latest_version: "0.2.1".into(),
            tag: "v0.2.1".into(),
            asset_url: "https://example.com/itsy.tar.gz".into(),
            asset_name: "itsy-v0.2.1-x86_64-unknown-linux-musl.tar.gz".into(),
            sha256_url: Some("https://example.com/SHA256SUMS.txt".into()),
            release_url: "https://example.com/releases/v0.2.1".into(),
            notes: vec![
                "A very long changelog bullet describing the full Claude Code and Codex style TUI redesign and streaming usage fix".into(),
                "Fixed selected-row contrast across adaptive and RGB themes".into(),
                "Added automatic update confirmation popup with exec hot-reload".into(),
                "Fourth release highlight item".into(),
                "Fifth release highlight item that folds into +1 more".into(),
            ],
        });

        let buffer_text = |term: &Terminal<TestBackend>| -> String {
            let b = term.backend().buffer();
            (0..b.area.height)
                .map(|y| {
                    (0..b.area.width)
                        .map(|x| b[(x, y)].symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        // 1. Confirm phase shows versions, changelog, +1 more, and BOTH buttons cleanly.
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let txt = buffer_text(&term);
        assert!(txt.contains("v0.2.0"));
        assert!(txt.contains("v0.2.1"));
        assert!(txt.contains("+1 more"));
        assert!(txt.contains("Update now"));
        assert!(txt.contains("Later"));

        // 2. Installing phase shows spinner + verifying text.
        fs.set_update_installing();
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let txt2 = buffer_text(&term);
        assert!(txt2.contains("Downloading v0.2.1"));

        // 3. Error phase shows error message + Retry + Close buttons.
        fs.set_update_error("network timeout");
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let txt3 = buffer_text(&term);
        assert!(txt3.contains("network timeout"));
        assert!(txt3.contains("Retry"));
        assert!(txt3.contains("Close"));
    }

    #[test]
    fn footer_keeps_context_visible_at_80_columns() {
        let fs = Fullscreen::with_theme_name("adaptive");
        fs.set_provider("ollama");
        fs.set_model("mimo-v2.6:latest");
        fs.set_context_window(32_768);
        fs.set_token_count(7_840, 620);
        fs.set_git_branch(Some("main".into()));
        let line = render_footer_bar(&fs.state.lock(), 80, 0);
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(text.contains("mimo-v2.6:latest"), "model missing: {text}");
        assert!(text.contains("8.5k / 32k (26%)"), "context missing at 80 cols: {text}");
    }

    #[test]
    fn mouse_wheel_and_keys_scroll_chat_and_streaming_preserves_position() {
        let backend = TestBackend::new(80, 20);
        let mut term = Terminal::new(backend).unwrap();
        let fs = Fullscreen::with_theme_name("adaptive");
        for i in 0..40 {
            fs.add_chat(ChatRole::Assistant, format!("message line {i}"));
        }
        // Render once so `max_scroll` is populated from exact Paragraph::line_count.
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let max_scroll = fs.state.lock().active().max_scroll;
        assert!(max_scroll > 20, "expected scrollable history, got max_scroll={max_scroll}");

        // Mouse wheel up scrolls by 3 lines and renders the scroll badge.
        handle_mouse(
            MouseEvent {
                kind: MouseEventKind::ScrollUp,
                column: 10,
                row: 5,
                modifiers: KeyModifiers::NONE,
            },
            &fs.state,
        );
        assert_eq!(fs.state.lock().active().scroll, -3);
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let b = term.backend().buffer();
        let screen: String = (0..b.area.height)
            .map(|y| (0..b.area.width).map(|x| b[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(screen.contains("↑ 3 lines"), "expected scroll badge in divider:\n{screen}");

        // Incoming streaming tokens must not yank the user back to bottom.
        fs.stream_token("extra streamed output");
        assert_eq!(fs.state.lock().active().scroll, -3);

        // Keyboard Shift+Up, Ctrl+Up, and Ctrl+End work cleanly.
        handle_key_event(KeyEvent::new(KeyCode::Up, KeyModifiers::SHIFT), &fs.state, &mut |_| {});
        assert_eq!(fs.state.lock().active().scroll, -4);
        handle_key_event(KeyEvent::new(KeyCode::Up, KeyModifiers::CONTROL), &fs.state, &mut |_| {});
        assert_eq!(fs.state.lock().active().scroll, -7);
        handle_key_event(KeyEvent::new(KeyCode::End, KeyModifiers::CONTROL), &fs.state, &mut |_| {});
        assert_eq!(fs.state.lock().active().scroll, 0);
    }

    #[test]
    fn footer_shows_two_color_context_bar_and_no_config_help_hint() {
        let fs = Fullscreen::with_theme_name("tokyo-night");
        fs.set_provider("ollama");
        fs.set_model("mimo-v2.6:latest");
        fs.set_context_window(32_768);
        fs.set_token_count(12_000, 1_100);
        fs.set_compressed_tokens(4_000);

        let line = render_footer_bar(&fs.state.lock(), 120, 0);
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(!text.contains("Ctrl+, config"), "config/help hint should be removed: {text}");
        assert!(!text.contains("/ help"), "help hint should be removed: {text}");
        assert!(text.contains("▓"), "compressed segment missing: {text}");
        assert!(text.contains("█"), "active conversation segment missing: {text}");
        assert!(text.contains("░"), "empty segment missing: {text}");
        assert!(text.contains("13.1k / 32k (40%)"), "usage text missing: {text}");

        // Verify compressed and active segments use distinct colors.
        let comp_fg = line.spans.iter().find(|s| s.content.contains('▓')).unwrap().style.fg;
        let live_fg = line.spans.iter().find(|s| s.content.contains('█')).unwrap().style.fg;
        assert_ne!(comp_fg, live_fg, "compressed and active segments must have distinct colors");
    }

    #[test]
    fn resume_modal_renders_navigates_and_selects() {
        let backend = TestBackend::new(90, 24);
        let mut term = Terminal::new(backend).unwrap();
        let fs = Fullscreen::with_theme_name("adaptive");
        fs.open_resume_modal(vec![
            ResumeItem {
                id: "s1".into(),
                title: "Fix mouse scrolling in TUI".into(),
                msg_count: 12,
                model: Some("mimo-v2.6:latest".into()),
                age: "2m ago".into(),
                active: true,
            },
            ResumeItem {
                id: "s2".into(),
                title: "Refactor CLI launch flags".into(),
                msg_count: 8,
                model: Some("mimo-v2.6:latest".into()),
                age: "1h ago".into(),
                active: false,
            },
        ]);

        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let b = term.backend().buffer();
        let screen: String = (0..b.area.height)
            .map(|y| (0..b.area.width).map(|x| b[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(screen.contains("Resume Chat (2)"));
        assert!(screen.contains("Fix mouse scrolling in TUI"));
        assert!(screen.contains("Refactor CLI launch flags"));

        // Move down to s2 and press Enter.
        let mut picked: Option<String> = None;
        handle_key_event(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &fs.state, &mut |_| {});
        handle_key_event(
            KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
            &fs.state,
            &mut |ev| {
                if let UiEvent::ResumeSession(id) = ev {
                    picked = Some(id);
                }
            },
        );
        assert_eq!(picked.as_deref(), Some("s2"));
        assert!(fs.state.lock().resume_modal.is_none());
    }

    #[test]
    fn tiny_terminal_renders_all_modals_and_overlays_without_panicking() {
        for (w, h) in [(20u16, 8u16), (12, 6), (4, 4), (1, 1)] {
            // 1. Approval modal
            let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
            let fs = Fullscreen::new();
            fs.state.lock().modal = Some(PendingModal {
                prompt: "Approve bash?".into(),
                options: vec!["Allow once".into(), "Allow all".into()],
                selection: 0,
                resolved: None,
            });
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

            // 2. Resume modal
            let fs = Fullscreen::new();
            fs.open_resume_modal(vec![ResumeItem {
                id: "s1".into(),
                title: "Long title for narrow pane".into(),
                msg_count: 4,
                model: Some("model".into()),
                age: "1m ago".into(),
                active: true,
            }]);
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

            // 3. Config panel
            let fs = Fullscreen::new();
            let cfg = crate::config::load_config(&crate::config::Flags::default());
            fs.open_config_panel(ConfigValues::from_config(&cfg), Vec::new());
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

            // 4. Update modal
            let fs = Fullscreen::new();
            fs.notify_available_update(UpdateInfo {
                current_version: "0.2.7".into(),
                latest_version: "0.3.0".into(),
                tag: "v0.3.0".into(),
                notes: vec!["Fix bugs".into()],
                asset_name: "itsy.tar.gz".into(),
                asset_url: "https://example.com/itsy.tar.gz".into(),
                sha256_url: None,
                release_url: "https://example.com/releases/v0.3.0".into(),
            });
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

            // 5. Slash palette
            let fs = Fullscreen::new();
            {
                let mut st = fs.state.lock();
                st.input = "/he".into();
                st.input_cursor = 3;
                st.palette_open = true;
            }
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();

            // 6. Quit confirm
            let fs = Fullscreen::new();
            fs.state.lock().quit_confirm = true;
            term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        }
    }

    #[test]
    fn multiline_composer_cursor_accounts_for_continuation_gutter() {
        let backend = TestBackend::new(80, 20);
        let mut term = Terminal::new(backend).unwrap();
        let fs = Fullscreen::new();
        {
            let mut st = fs.state.lock();
            st.input = "first\nab".into();
            st.input_cursor = st.input.len();
        }
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let pos = term.get_cursor_position().unwrap();
        assert_eq!(pos.x, 6, "continuation line cursor must include 4-col gutter: {pos:?}");
    }

    #[test]
    fn approval_modal_ignores_zero_key_and_delete_updates_palette() {
        let fs = Fullscreen::new();
        fs.state.lock().modal = Some(PendingModal {
            prompt: "Run?".into(),
            options: vec!["Allow".into(), "Deny".into()],
            selection: 1,
            resolved: None,
        });
        handle_key_event(KeyEvent::new(KeyCode::Char('0'), KeyModifiers::NONE), &fs.state, &mut |_| {});
        assert!(
            fs.state.lock().modal.as_ref().unwrap().resolved.is_none(),
            "pressing '0' must not select option 1"
        );
        handle_key_event(KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE), &fs.state, &mut |_| {});
        assert!(matches!(
            fs.state.lock().modal.as_ref().unwrap().resolved,
            Some(SelectionResult::Selected(0))
        ));

        // Clear modal and test Delete key updating palette_open when '/' is deleted.
        {
            let mut st = fs.state.lock();
            st.modal = None;
            st.input = "/help".into();
            st.input_cursor = 0;
            st.palette_open = true;
        }
        handle_key_event(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE), &fs.state, &mut |_| {});
        let st = fs.state.lock();
        assert_eq!(st.input, "help");
        assert!(!st.palette_open, "deleting leading '/' with Delete must close slash palette");
    }

    #[test]
    fn shift_enter_inserts_newline_ctrl_chars_do_not_leak_and_multiline_slash_stays_closed() {
        let fs = Fullscreen::new();
        let mut submitted = Vec::new();

        // Typing "/path" opens palette; Shift+Enter inserts newline and closes palette
        // instead of submitting.
        for ch in "/path".chars() {
            handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE), &fs.state, &mut |ev| {
                if let UiEvent::Submit(s) = ev {
                    submitted.push(s);
                }
            });
        }
        assert!(fs.state.lock().palette_open);

        handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT), &fs.state, &mut |ev| {
            if let UiEvent::Submit(s) = ev {
                submitted.push(s);
            }
        });
        assert!(submitted.is_empty(), "Shift+Enter must insert newline, not submit");
        assert_eq!(fs.state.lock().input, "/path\n");
        assert!(!fs.state.lock().palette_open, "multiline /path\\n must close slash palette");

        // Continuing to type on line 2 must NOT reopen slash palette.
        handle_key_event(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE), &fs.state, &mut |_| {});
        assert_eq!(fs.state.lock().input, "/path\nx");
        assert!(!fs.state.lock().palette_open, "typing on line 2 must not reopen slash palette");

        // Unhandled Ctrl+W and Alt+X must NOT leak 'w'/'x' into the composer.
        handle_key_event(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL), &fs.state, &mut |_| {});
        handle_key_event(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT), &fs.state, &mut |_| {});
        assert_eq!(
            fs.state.lock().input,
            "/path\nx",
            "unhandled Ctrl/Alt key combos must not insert literal characters"
        );

        // Ctrl+J also inserts a newline cleanly.
        handle_key_event(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL), &fs.state, &mut |_| {});
        assert_eq!(fs.state.lock().input, "/path\nx\n");
    }

    #[test]
    fn clear_chat_resets_messages_tokens_counters_and_todos() {
        let fs = Fullscreen::new();
        fs.add_chat(ChatRole::User, "hello");
        fs.add_chat(ChatRole::Assistant, "world");
        fs.set_token_count(120, 45);
        fs.set_compressed_tokens(30);
        fs.record_turn();
        fs.set_streaming(true);
        fs.state.lock().tool_count = 3;
        fs.state.lock().todo.push("step 1", crate::fullscreen_widgets::todo::TodoState::Pending);

        fs.clear_chat();

        let st = fs.state.lock();
        assert!(st.active().chat_lines.is_empty());
        assert_eq!(st.active().scroll, 0);
        assert_eq!(st.active().max_scroll, 0);
        assert!(!st.active().streaming);
        assert_eq!(st.token_prompt, 0);
        assert_eq!(st.token_completion, 0);
        assert_eq!(st.token_compressed, 0);
        assert_eq!(st.turn_count, 0);
        assert_eq!(st.tool_count, 0);
        assert!(st.todo.items.is_empty());
    }

    #[test]
    fn footer_renders_idle_status_toast() {
        let fs = Fullscreen::new();
        fs.set_model("demo-model");
        fs.set_status("Session cleared");

        let backend = TestBackend::new(80, 24);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| render_frame(&mut fs.state.lock(), f)).unwrap();
        let buf = term.backend().buffer();
        let footer_row: String = (0..80)
            .map(|x| buf[(x, 23)].symbol())
            .collect();
        assert!(
            footer_row.contains("Session cleared"),
            "idle footer must display status toast; got footer row: {footer_row:?}"
        );
    }

    #[test]
    fn config_panel_save_normalizes_provider_url_and_emits_edited_fields() {
        let fs = Fullscreen::new();
        fs.set_context_window(1024);
        fs.open_config_panel(
            ConfigValues {
                provider: String::new(),
                base_url: String::new(), // normalizes to http://localhost:1234/v1 -> lmstudio
                model: "live-model".into(),
                context_window: 1024,
                api_key: "sk-temp".into(),
                theme: "adaptive".into(),
                auto_approve: true,
                thinking_budget: 0,
                web_browse: true,
                shell_persist: true,
                allow_outside_paths: true,
                check_updates: true,
            },
            Vec::new(),
        );

        // Move down 5 rows to Theme, press Right, then press 's'.
        let mut emitted: Option<ConfigSave> = None;
        for _ in 0..5 {
            handle_key_event(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &fs.state, &mut |_| {});
        }
        handle_key_event(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE), &fs.state, &mut |_| {});
        handle_key_event(
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
            &fs.state,
            &mut |ev| {
                if let UiEvent::SaveConfig(save) = ev {
                    emitted = Some(save);
                }
            },
        );

        let save = emitted.expect("expected UiEvent::SaveConfig");
        assert_eq!(save.edited_fields, vec![ConfigField::Theme]);
        let st = fs.state.lock();
        assert_eq!(st.provider, "lmstudio", "blank base_url normalizes to localhost:1234 -> lmstudio");
        assert_eq!(st.context_window, 1024, "unedited context_window must not be clobbered");
        assert!(st.config_panel.is_none());
    }
}
