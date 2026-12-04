//! Interactive Config Panel overlay (`Ctrl+,` or `/config`), modeled on
//! `paneo`'s sectioned settings modal.
//!
//! Allows switching local/cloud provider presets (Ollama, LM Studio,
//! llama.cpp, vLLM, Jan, OpenRouter, OpenAI, Anthropic, DeepSeek, Custom),
//! cycling discovered models or typing a custom model, setting the context
//! window (e.g. `32768`), live-previewing TUI themes, and toggling agent +
//! auto-update settings without leaving the TUI.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph};

use crate::config::Config;
use crate::providers_detect::{self, PRESETS};

use super::theme::{Theme, THEME_NAMES};

const CONTEXT_WINDOWS: &[u32] = &[8_192, 16_384, 32_768, 65_536, 131_072, 262_144];
const THINKING_BUDGETS: &[u32] = &[0, 512, 1_024, 2_048, 4_096, 8_192];

/// Editable snapshot of user-facing settings managed by the Config Panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigValues {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub context_window: u32,
    pub api_key: String,
    pub theme: String,
    pub auto_approve: bool,
    pub thinking_budget: u32,
    pub web_browse: bool,
    pub shell_persist: bool,
    pub allow_outside_paths: bool,
    pub check_updates: bool,
}

impl ConfigValues {
    pub fn from_config(cfg: &Config) -> Self {
        let inferred_provider =
            providers_detect::resolve_provider_label(&cfg.model.provider, &cfg.model.base_url);
        Self {
            provider: inferred_provider,
            base_url: cfg.model.base_url.clone(),
            model: cfg.model.name.clone(),
            context_window: cfg.context.detected_window,
            api_key: cfg.model.api_key.clone().unwrap_or_default(),
            theme: Theme::canonical_name(&cfg.tui.theme).to_string(),
            auto_approve: cfg.tui.auto_approve,
            thinking_budget: cfg.features.thinking_budget,
            web_browse: cfg.tools.web_browse,
            shell_persist: cfg.tools.shell_persist,
            allow_outside_paths: cfg.security.allow_outside_paths,
            check_updates: cfg.updates.check,
        }
    }

    pub fn apply_to_config(&self, cfg: &mut Config) {
        cfg.model.base_url = crate::config::normalize_base_url(&self.base_url);
        cfg.model.provider =
            providers_detect::resolve_provider_label(&self.provider, &cfg.model.base_url);
        cfg.model.name = self.model.trim().to_string();
        cfg.model.api_key = if self.api_key.trim().is_empty() {
            None
        } else {
            Some(self.api_key.trim().to_string())
        };
        cfg.context.detected_window = self.context_window.max(2048);
        cfg.tui.theme = self.theme.clone();
        cfg.tui.auto_approve = self.auto_approve;
        cfg.features.thinking_budget = self.thinking_budget;
        cfg.tools.web_browse = self.web_browse;
        cfg.tools.shell_persist = self.shell_persist;
        cfg.security.allow_outside_paths = self.allow_outside_paths;
        cfg.updates.check = self.check_updates;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigField {
    ProviderPreset,
    EndpointUrl,
    Model,
    ContextWindow,
    ApiKey,
    Theme,
    AutoApprove,
    ThinkingBudget,
    WebBrowse,
    ShellPersist,
    AllowOutsidePaths,
    CheckUpdates,
}

const FIELDS: &[ConfigField] = &[
    ConfigField::ProviderPreset,
    ConfigField::EndpointUrl,
    ConfigField::Model,
    ConfigField::ContextWindow,
    ConfigField::ApiKey,
    ConfigField::Theme,
    ConfigField::AutoApprove,
    ConfigField::ThinkingBudget,
    ConfigField::WebBrowse,
    ConfigField::ShellPersist,
    ConfigField::AllowOutsidePaths,
    ConfigField::CheckUpdates,
];

/// Payload emitted when the user saves from the Config Panel.
///
/// Tracks which fields were actually edited in the panel (and whether the
/// panel was opened in first-run Setup mode) so callers can persist ONLY
/// intentional edits onto the on-disk config without leaking transient CLI
/// flags or `--set` overrides (including panel-visible ones like
/// `--auto-approve`, `--model`, `--set tools.web_browse=true`, or
/// `--set model.api_key=...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSave {
    pub values: ConfigValues,
    pub edited_fields: Vec<ConfigField>,
    pub first_run: bool,
}

impl ConfigSave {
    /// Construct a save payload marking every field edited (full overlay).
    pub fn all(values: ConfigValues) -> Self {
        Self {
            values,
            edited_fields: FIELDS.to_vec(),
            first_run: false,
        }
    }

    pub fn is_edited(&self, field: ConfigField) -> bool {
        self.edited_fields.contains(&field)
    }

    pub fn endpoint_edited(&self) -> bool {
        self.is_edited(ConfigField::ProviderPreset)
            || self.is_edited(ConfigField::EndpointUrl)
            || self.is_edited(ConfigField::Model)
    }

    /// Apply edited fields to the live in-memory session [`Config`], leaving
    /// untouched fields (including active session CLI/`--set` overrides) intact.
    pub fn apply_to_live_config(&self, cfg: &mut Config) {
        self.apply_inner(cfg, self.first_run);
    }

    /// Apply edited fields onto a clean on-disk [`Config`].
    ///
    /// - Endpoint fields `(provider, base_url, model)` are persisted atomically
    ///   whenever any of them was edited in the panel (so picking a model on a
    ///   CLI-overridden endpoint never writes a mismatched model onto the old
    ///   endpoint), or when creating a new config / saving first-run setup.
    /// - Every other field (`context_window`, `api_key`, `theme`, `auto_approve`,
    ///   `thinking_budget`, `web_browse`, `shell_persist`, `allow_outside_paths`,
    ///   `check_updates`) is persisted ONLY when explicitly edited in the panel,
    ///   preventing transient CLI/`--set` values from leaking to `config.toml`.
    pub fn apply_to_persisted_config(&self, cfg: &mut Config, file_exists: bool) {
        self.apply_inner(cfg, self.first_run || !file_exists);
    }

    fn apply_inner(&self, cfg: &mut Config, include_setup_endpoint: bool) {
        if self.endpoint_edited() || include_setup_endpoint {
            cfg.model.base_url = crate::config::normalize_base_url(&self.values.base_url);
            cfg.model.provider =
                providers_detect::resolve_provider_label(&self.values.provider, &cfg.model.base_url);
            cfg.model.name = self.values.model.trim().to_string();
        } else {
            cfg.model.base_url = crate::config::normalize_base_url(&cfg.model.base_url);
            cfg.model.provider =
                providers_detect::resolve_provider_label(&cfg.model.provider, &cfg.model.base_url);
        }

        if self.is_edited(ConfigField::ContextWindow) {
            cfg.context.detected_window = self.values.context_window.max(2048);
        }
        if self.is_edited(ConfigField::ApiKey) {
            cfg.model.api_key = if self.values.api_key.trim().is_empty() {
                None
            } else {
                Some(self.values.api_key.trim().to_string())
            };
        }
        if self.is_edited(ConfigField::Theme) {
            cfg.tui.theme = self.values.theme.clone();
        }
        if self.is_edited(ConfigField::AutoApprove) {
            cfg.tui.auto_approve = self.values.auto_approve;
        }
        if self.is_edited(ConfigField::ThinkingBudget) {
            cfg.features.thinking_budget = self.values.thinking_budget;
        }
        if self.is_edited(ConfigField::WebBrowse) {
            cfg.tools.web_browse = self.values.web_browse;
        }
        if self.is_edited(ConfigField::ShellPersist) {
            cfg.tools.shell_persist = self.values.shell_persist;
        }
        if self.is_edited(ConfigField::AllowOutsidePaths) {
            cfg.security.allow_outside_paths = self.values.allow_outside_paths;
        }
        if self.is_edited(ConfigField::CheckUpdates) {
            cfg.updates.check = self.values.check_updates;
        }
    }
}

/// Action returned from [`ConfigPanelState::handle_key`] to the fullscreen loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigPanelAction {
    None,
    /// Preview a new theme immediately while the panel stays open.
    PreviewTheme(String),
    /// Ask the async host loop to probe models for the newly selected endpoint.
    RefreshModels { base_url: String, api_key: Option<String> },
    /// Save changes to disk and hot-apply to the live session.
    Save(ConfigSave),
    /// Close without saving (reverting any previewed theme).
    Cancel { original_theme: String },
}

#[derive(Debug, Clone)]
pub struct ConfigPanelState {
    pub original: ConfigValues,
    pub values: ConfigValues,
    pub available_models: Vec<String>,
    pub selected: usize,
    pub editing: bool,
    pub edit_buf: String,
    pub dirty: bool,
    pub first_run: bool,
    pub notice: Option<String>,
    pub edited_fields: Vec<ConfigField>,
}

impl ConfigPanelState {
    pub fn open(values: ConfigValues, available_models: Vec<String>) -> Self {
        Self {
            original: values.clone(),
            values,
            available_models,
            selected: 0,
            editing: false,
            edit_buf: String::new(),
            dirty: false,
            first_run: false,
            notice: None,
            edited_fields: Vec::new(),
        }
    }

    /// Open the panel in first-run Setup mode (shown automatically on top of
    /// the TUI when no config exists yet or when launched with `--init`).
    pub fn open_setup(values: ConfigValues, available_models: Vec<String>) -> Self {
        Self {
            original: values.clone(),
            values,
            available_models,
            selected: 0,
            editing: false,
            edit_buf: String::new(),
            dirty: true,
            first_run: true,
            notice: Some("Scanning for local Ollama / LM Studio / llama.cpp / vLLM servers…".into()),
            edited_fields: Vec::new(),
        }
    }

    fn mark_edited(&mut self, field: ConfigField) {
        if !self.edited_fields.contains(&field) {
            self.edited_fields.push(field);
        }
    }

    /// Populate fields from auto-detected local servers during first-run setup
    /// (skipped if the user has already started typing/editing).
    pub fn apply_detected_servers(&mut self, servers: &[providers_detect::DetectedServer]) {
        if !self.first_run || self.editing {
            return;
        }
        let Some(best) = servers
            .iter()
            .find(|s| !s.models.is_empty())
            .or_else(|| servers.first())
        else {
            self.notice = Some(
                "No local servers running — choose a provider preset with ←→, then press s to save."
                    .into(),
            );
            return;
        };
        self.values.provider = best.preset_id.to_string();
        self.values.base_url = best.base_url.clone();
        self.mark_edited(ConfigField::ProviderPreset);
        self.mark_edited(ConfigField::EndpointUrl);
        if let Some(first_model) = best.models.first() {
            self.values.model = first_model.clone();
            self.mark_edited(ConfigField::Model);
        }
        if let Some(ctx) = best.active_context_window {
            self.values.context_window = ctx;
            self.mark_edited(ConfigField::ContextWindow);
        } else if let Some(preset) = providers_detect::preset_by_id(best.preset_id) {
            if let Some(ctx) = preset.default_context_window {
                self.values.context_window = ctx;
                self.mark_edited(ConfigField::ContextWindow);
            }
        }
        self.available_models = best.models.clone();
        let ctx_k = self.values.context_window / 1024;
        self.notice = Some(format!(
            "✓ Detected {} ({} model(s), {}k ctx) — press s to save & start",
            best.label,
            best.models.len(),
            ctx_k
        ));
    }

    pub fn current_field(&self) -> ConfigField {
        FIELDS[self.selected.min(FIELDS.len() - 1)]
    }

    pub fn set_available_models(&mut self, models: Vec<String>) {
        self.available_models = models;
        // If current model is blank and we discovered models, pre-fill the first one.
        if self.values.model.trim().is_empty() {
            if let Some(first) = self.available_models.first() {
                self.values.model = first.clone();
                self.mark_edited(ConfigField::Model);
                self.dirty = self.values != self.original;
            }
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> ConfigPanelAction {
        if self.editing {
            return self.handle_edit_key(key);
        }

        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => ConfigPanelAction::Cancel {
                original_theme: self.original.theme.clone(),
            },
            KeyCode::Up | KeyCode::Char('k') => {
                if self.selected > 0 {
                    self.selected -= 1;
                } else {
                    self.selected = FIELDS.len() - 1;
                }
                ConfigPanelAction::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.selected = (self.selected + 1) % FIELDS.len();
                ConfigPanelAction::None
            }
            KeyCode::Left | KeyCode::Char('h') => self.step_field(-1),
            KeyCode::Right | KeyCode::Char('l') => self.step_field(1),
            KeyCode::Char(' ') => self.activate_field(false),
            KeyCode::Enter => self.activate_field(true),
            KeyCode::Char('s') | KeyCode::Char('S') => {
                self.notice = Some("Saved".into());
                ConfigPanelAction::Save(ConfigSave {
                    values: self.values.clone(),
                    edited_fields: self.edited_fields.clone(),
                    first_run: self.first_run,
                })
            }
            KeyCode::Char('r') | KeyCode::Char('R') => {
                self.values = self.original.clone();
                self.dirty = false;
                self.edited_fields.clear();
                self.notice = Some("Reset to saved values".into());
                ConfigPanelAction::PreviewTheme(self.values.theme.clone())
            }
            _ => ConfigPanelAction::None,
        }
    }

    fn handle_edit_key(&mut self, key: KeyEvent) -> ConfigPanelAction {
        match key.code {
            KeyCode::Esc => {
                self.editing = false;
                self.edit_buf.clear();
                ConfigPanelAction::None
            }
            KeyCode::Enter => {
                self.editing = false;
                let committed = std::mem::take(&mut self.edit_buf).trim().to_string();
                let mut action = ConfigPanelAction::None;
                match self.current_field() {
                    ConfigField::EndpointUrl => {
                        if !committed.is_empty() {
                            let norm = crate::config::normalize_base_url(&committed);
                            let next_provider = providers_detect::preset_for_url(&norm)
                                .map(|p| p.id.to_string())
                                .unwrap_or_else(|| "custom".to_string());
                            let changed = norm != self.values.base_url
                                || next_provider != self.values.provider;
                            self.values.base_url = norm;
                            self.values.provider = next_provider;
                            if changed {
                                self.mark_edited(ConfigField::EndpointUrl);
                                self.mark_edited(ConfigField::ProviderPreset);
                            }
                            action = ConfigPanelAction::RefreshModels {
                                base_url: self.values.base_url.clone(),
                                api_key: non_empty(&self.values.api_key),
                            };
                        }
                    }
                    ConfigField::Model => {
                        if !committed.is_empty() && committed != self.values.model {
                            self.values.model = committed;
                            self.mark_edited(ConfigField::Model);
                        }
                    }
                    ConfigField::ContextWindow => {
                        if let Ok(n) = committed.parse::<u32>() {
                            if n >= 2048 && n != self.values.context_window {
                                self.values.context_window = n;
                                self.mark_edited(ConfigField::ContextWindow);
                            }
                        }
                    }
                    ConfigField::ApiKey if committed != self.values.api_key => {
                        self.values.api_key = committed;
                        self.mark_edited(ConfigField::ApiKey);
                    }
                    _ => {}
                }
                self.dirty = self.values != self.original;
                action
            }
            KeyCode::Backspace => {
                self.edit_buf.pop();
                ConfigPanelAction::None
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.edit_buf.clear();
                ConfigPanelAction::None
            }
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.edit_buf.push(c);
                ConfigPanelAction::None
            }
            _ => ConfigPanelAction::None,
        }
    }

    /// Append pasted clipboard text while inline-editing a text field (e.g.
    /// API keys or endpoint URLs), stripping line breaks and control chars.
    pub fn paste(&mut self, text: &str) {
        if !self.editing {
            return;
        }
        for ch in text.chars() {
            if !ch.is_control() {
                self.edit_buf.push(ch);
            }
        }
    }

    fn activate_field(&mut self, prefer_text_edit: bool) -> ConfigPanelAction {
        match self.current_field() {
            ConfigField::EndpointUrl => {
                self.editing = true;
                self.edit_buf = self.values.base_url.clone();
                ConfigPanelAction::None
            }
            ConfigField::Model => {
                if prefer_text_edit || self.available_models.is_empty() {
                    self.editing = true;
                    self.edit_buf = self.values.model.clone();
                    ConfigPanelAction::None
                } else {
                    self.step_field(1)
                }
            }
            ConfigField::ContextWindow => {
                if prefer_text_edit {
                    self.editing = true;
                    self.edit_buf = self.values.context_window.to_string();
                    ConfigPanelAction::None
                } else {
                    self.step_field(1)
                }
            }
            ConfigField::ApiKey => {
                self.editing = true;
                self.edit_buf = self.values.api_key.clone();
                ConfigPanelAction::None
            }
            _ => self.step_field(1),
        }
    }

    fn step_field(&mut self, delta: isize) -> ConfigPanelAction {
        let mut action = ConfigPanelAction::None;
        match self.current_field() {
            ConfigField::ProviderPreset => {
                let idx = PRESETS
                    .iter()
                    .position(|p| p.id == self.values.provider)
                    .unwrap_or(0);
                let next = wrap_idx(idx, PRESETS.len(), delta);
                let preset = &PRESETS[next];
                self.values.provider = preset.id.to_string();
                self.mark_edited(ConfigField::ProviderPreset);
                if !preset.default_url.is_empty() {
                    self.values.base_url = if preset.id == "ollama" {
                        providers_detect::default_ollama_base_url()
                    } else {
                        preset.default_url.to_string()
                    };
                    self.mark_edited(ConfigField::EndpointUrl);
                }
                if let Some(ctx) = preset.default_context_window {
                    self.values.context_window = ctx;
                    self.mark_edited(ConfigField::ContextWindow);
                }
                self.notice = Some(format!("Preset: {} ({})", preset.label, preset.hint));
                action = ConfigPanelAction::RefreshModels {
                    base_url: self.values.base_url.clone(),
                    api_key: non_empty(&self.values.api_key),
                };
            }
            ConfigField::Model => {
                if !self.available_models.is_empty() {
                    let idx = self
                        .available_models
                        .iter()
                        .position(|m| m == &self.values.model)
                        .unwrap_or(0);
                    let next = wrap_idx(idx, self.available_models.len(), delta);
                    let next_model = self.available_models[next].clone();
                    if next_model != self.values.model {
                        self.values.model = next_model;
                        self.mark_edited(ConfigField::Model);
                    }
                }
            }
            ConfigField::ContextWindow => {
                let idx = CONTEXT_WINDOWS
                    .iter()
                    .position(|&w| w == self.values.context_window)
                    .unwrap_or(2);
                let next = wrap_idx(idx, CONTEXT_WINDOWS.len(), delta);
                self.values.context_window = CONTEXT_WINDOWS[next];
                self.mark_edited(ConfigField::ContextWindow);
            }
            ConfigField::Theme => {
                let idx = THEME_NAMES
                    .iter()
                    .position(|&t| t == self.values.theme)
                    .unwrap_or(0);
                let next = wrap_idx(idx, THEME_NAMES.len(), delta);
                self.values.theme = THEME_NAMES[next].to_string();
                self.mark_edited(ConfigField::Theme);
                action = ConfigPanelAction::PreviewTheme(self.values.theme.clone());
            }
            ConfigField::AutoApprove => {
                self.values.auto_approve = !self.values.auto_approve;
                self.mark_edited(ConfigField::AutoApprove);
            }
            ConfigField::ThinkingBudget => {
                let idx = THINKING_BUDGETS
                    .iter()
                    .position(|&b| b == self.values.thinking_budget)
                    .unwrap_or(0);
                let next = wrap_idx(idx, THINKING_BUDGETS.len(), delta);
                self.values.thinking_budget = THINKING_BUDGETS[next];
                self.mark_edited(ConfigField::ThinkingBudget);
            }
            ConfigField::WebBrowse => {
                self.values.web_browse = !self.values.web_browse;
                self.mark_edited(ConfigField::WebBrowse);
            }
            ConfigField::ShellPersist => {
                self.values.shell_persist = !self.values.shell_persist;
                self.mark_edited(ConfigField::ShellPersist);
            }
            ConfigField::AllowOutsidePaths => {
                self.values.allow_outside_paths = !self.values.allow_outside_paths;
                self.mark_edited(ConfigField::AllowOutsidePaths);
            }
            ConfigField::CheckUpdates => {
                self.values.check_updates = !self.values.check_updates;
                self.mark_edited(ConfigField::CheckUpdates);
            }
            ConfigField::EndpointUrl | ConfigField::ApiKey => {}
        }
        self.dirty = self.values != self.original;
        action
    }
}

fn wrap_idx(current: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    ((current as isize + delta).rem_euclid(len as isize)) as usize
}

fn non_empty(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

fn mask_key(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() {
        "(none)".to_string()
    } else if t.len() <= 6 {
        "••••••".to_string()
    } else {
        let tail: String = t.chars().rev().take(4).collect::<String>().chars().rev().collect();
        format!("••••••••{tail}")
    }
}

/// Render the centered Config Panel modal and its target [`Rect`].
pub fn render_config_panel(
    panel: &ConfigPanelState,
    area: Rect,
    theme: &Theme,
) -> (Paragraph<'static>, Rect) {
    let w = area.width.saturating_sub(4).clamp(48, 76).min(area.width);
    let inner_w = w.saturating_sub(2) as usize;
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(24);

    let section = |title: &str| -> Line<'static> {
        Line::from(vec![
            Span::raw("  "),
            Span::styled(title.to_string(), Style::default().fg(theme.dim)),
        ])
    };

    lines.push(Line::from(""));
    if panel.first_run {
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(
                "Pick your local server or cloud provider, then press s to save.",
                Style::default().fg(theme.text),
            ),
        ]));
        lines.push(Line::from(""));
    }
    lines.push(section("Provider"));
    push_row(&mut lines, panel, 0, "Provider", format_provider(&panel.values.provider), theme, inner_w);
    push_row(&mut lines, panel, 1, "Endpoint", crate::config::redact_url_credentials(&panel.values.base_url), theme, inner_w);
    let model_val = if panel.available_models.len() > 1 {
        format!("{}  ({} found)", panel.values.model, panel.available_models.len())
    } else if panel.values.model.is_empty() {
        "(not set)".to_string()
    } else {
        panel.values.model.clone()
    };
    push_row(&mut lines, panel, 2, "Model", model_val, theme, inner_w);
    push_row(
        &mut lines,
        panel,
        3,
        "Context window",
        format!("{} ({}k)", panel.values.context_window, panel.values.context_window / 1024),
        theme,
        inner_w,
    );
    push_row(&mut lines, panel, 4, "API key", mask_key(&panel.values.api_key), theme, inner_w);

    lines.push(Line::from(""));
    lines.push(section("Appearance"));
    push_row(
        &mut lines,
        panel,
        5,
        "Theme",
        format!("◀ {} ▶", panel.values.theme),
        theme,
        inner_w,
    );

    lines.push(Line::from(""));
    lines.push(section("Behavior"));
    push_row(&mut lines, panel, 6, "Auto-approve tools", bool_chip(panel.values.auto_approve), theme, inner_w);
    let think_label = if panel.values.thinking_budget == 0 {
        "auto".to_string()
    } else {
        format!("{} tokens", panel.values.thinking_budget)
    };
    push_row(&mut lines, panel, 7, "Thinking budget", think_label, theme, inner_w);
    push_row(&mut lines, panel, 8, "Web search & fetch", bool_chip(panel.values.web_browse), theme, inner_w);
    push_row(&mut lines, panel, 9, "Persistent shell", bool_chip(panel.values.shell_persist), theme, inner_w);
    push_row(&mut lines, panel, 10, "Allow outside paths", bool_chip(panel.values.allow_outside_paths), theme, inner_w);
    push_row(&mut lines, panel, 11, "Check for updates", bool_chip(panel.values.check_updates), theme, inner_w);

    lines.push(Line::from(""));
    if let Some(note) = &panel.notice {
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(note.clone(), Style::default().fg(theme.success)),
        ]));
    }
    let footer_text = if panel.editing {
        "  Enter commit   Esc cancel"
    } else {
        "  ↑↓ move   ←→/Enter edit   s save   r reset   Esc close"
    };
    lines.push(Line::from(Span::styled(
        footer_text.to_string(),
        Style::default().fg(theme.dim),
    )));

    let title = if panel.first_run {
        " itsy · quick setup "
    } else if panel.dirty {
        " settings · unsaved "
    } else {
        " settings "
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.surface_bg))
        .title(Span::styled(
            title,
            Style::default()
                .fg(theme.text)
                .add_modifier(Modifier::BOLD),
        ));

    let h = (lines.len() as u16 + 2)
        .min(area.height.saturating_sub(2))
        .max(12)
        .min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    let rect = Rect { x, y, width: w, height: h }.intersection(area);

    let p = Paragraph::new(lines)
        .block(block)
        .alignment(Alignment::Left)
        .style(Style::default().bg(theme.surface_bg));
    (p, rect)
}

fn push_row(
    lines: &mut Vec<Line<'static>>,
    panel: &ConfigPanelState,
    idx: usize,
    label: &str,
    value: String,
    theme: &Theme,
    inner_w: usize,
) {
    let selected = panel.selected == idx;
    let is_editing = selected && panel.editing;
    let shown_value = if is_editing {
        format!("{}▏", panel.edit_buf)
    } else {
        value
    };

    let row_bg = if selected {
        theme.selected_bg
    } else {
        theme.surface_bg
    };
    let marker = if selected { " ▸ " } else { "   " };
    let marker_style = if selected {
        Style::default()
            .fg(theme.selected_accent)
            .bg(row_bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.accent).bg(row_bg)
    };
    let label_style = if selected {
        Style::default()
            .fg(theme.selected_fg)
            .bg(row_bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.muted).bg(row_bg)
    };
    let val_style = if is_editing {
        Style::default()
            .fg(theme.selected_fg)
            .bg(row_bg)
            .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
    } else if selected {
        Style::default()
            .fg(theme.selected_accent)
            .bg(row_bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme.text).bg(row_bg)
    };

    let label_col = format!("{label:<20}");
    let used = 3 + label_col.chars().count() + shown_value.chars().count();
    let pad = " ".repeat(inner_w.saturating_sub(used));

    // When a multi-select value includes a parenthetical hint like
    // `◀ Ollama ▶  (local · port 11434)`, render the hint with selected_muted
    // so both the active choice and its hint stay high-contrast on selected_bg.
    let mut spans = vec![
        Span::styled(marker.to_string(), marker_style),
        Span::styled(label_col, label_style),
    ];
    if !is_editing {
        if let Some((main, hint)) = shown_value.split_once("  (") {
            let hint_style = if selected {
                Style::default().fg(theme.selected_muted).bg(row_bg)
            } else {
                Style::default().fg(theme.muted).bg(row_bg)
            };
            spans.push(Span::styled(main.to_string(), val_style));
            spans.push(Span::styled(format!("  ({hint}"), hint_style));
        } else {
            spans.push(Span::styled(shown_value, val_style));
        }
    } else {
        spans.push(Span::styled(shown_value, val_style));
    }
    spans.push(Span::styled(pad, Style::default().bg(row_bg)));

    lines.push(Line::from(spans));
}

fn format_provider(id: &str) -> String {
    if let Some(p) = providers_detect::preset_by_id(id) {
        format!("◀ {} ▶  ({})", p.label, p.hint)
    } else {
        format!("◀ {id} ▶")
    }
}

fn bool_chip(on: bool) -> String {
    if on {
        "● ON".to_string()
    } else {
        "○ OFF".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyModifiers;

    fn sample_values() -> ConfigValues {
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
        }
    }

    #[test]
    fn switching_provider_preset_updates_endpoint_and_requests_model_refresh() {
        let mut panel = ConfigPanelState::open(sample_values(), vec!["mimo-v2.6:latest".into()]);
        let action = panel.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(panel.values.provider, "lmstudio");
        assert_eq!(panel.values.base_url, "http://localhost:1234/v1");
        assert!(panel.dirty);
        assert!(matches!(action, ConfigPanelAction::RefreshModels { .. }));
    }

    #[test]
    fn switching_theme_emits_live_preview_and_reset_reverts() {
        let mut panel = ConfigPanelState::open(sample_values(), Vec::new());
        panel.selected = 5; // Theme row
        let action = panel.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(panel.values.theme, "catppuccin-mocha");
        assert_eq!(action, ConfigPanelAction::PreviewTheme("catppuccin-mocha".into()));

        let reset = panel.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
        assert_eq!(panel.values.theme, "tokyo-night");
        assert!(!panel.dirty);
        assert_eq!(reset, ConfigPanelAction::PreviewTheme("tokyo-night".into()));
    }

    #[test]
    fn inline_text_editing_commits_context_window() {
        let mut panel = ConfigPanelState::open(sample_values(), Vec::new());
        panel.selected = 3; // ContextWindow
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(panel.editing);
        panel.edit_buf = "65536".into();
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(!panel.editing);
        assert_eq!(panel.values.context_window, 65_536);
        assert!(panel.dirty);
    }

    #[test]
    fn save_key_emits_save_action() {
        let mut panel = ConfigPanelState::open(sample_values(), Vec::new());
        panel.selected = 6; // AutoApprove
        panel.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(panel.values.auto_approve);
        let act = panel.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        assert!(matches!(
            act,
            ConfigPanelAction::Save(s)
                if s.values.auto_approve && s.edited_fields == vec![ConfigField::AutoApprove]
        ));
    }

    #[test]
    fn save_tracks_only_edited_fields_and_reset_clears_them() {
        let mut vals = sample_values();
        vals.auto_approve = true;
        vals.web_browse = true;
        vals.api_key = "sk-ephemeral".into();
        let mut panel = ConfigPanelState::open(vals, Vec::new());

        // Opening ApiKey edit mode and pressing Enter unchanged must NOT mark it edited.
        panel.selected = 4;
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(panel.edited_fields.is_empty());

        // Edit only Theme.
        panel.selected = 5;
        panel.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        let act = panel.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        let ConfigPanelAction::Save(save) = act else {
            panic!("expected Save action");
        };
        assert_eq!(save.edited_fields, vec![ConfigField::Theme]);

        // Applying onto clean persisted config only changes Theme; untouched
        // transient fields (auto_approve, web_browse, api_key) are NOT leaked.
        let mut persisted = crate::config::load_config(&crate::config::Flags::default());
        persisted.model.provider = "ollama".into();
        persisted.model.base_url = "http://localhost:11434/v1".into();
        persisted.model.name = "disk-model".into();
        persisted.model.api_key = None;
        persisted.tui.auto_approve = false;
        persisted.tools.web_browse = false;
        persisted.tui.theme = "adaptive".into();

        save.apply_to_persisted_config(&mut persisted, true);
        assert_eq!(persisted.tui.theme, "catppuccin-mocha");
        assert!(!persisted.tui.auto_approve);
        assert!(!persisted.tools.web_browse);
        assert_eq!(persisted.model.api_key, None);
        assert_eq!(persisted.model.name, "disk-model");

        // Pressing 'r' clears edited_fields.
        panel.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
        assert!(panel.edited_fields.is_empty());
    }

    #[test]
    fn editing_model_on_overridden_endpoint_persists_endpoint_tuple_atomically_without_leaking_secrets() {
        let mut vals = sample_values();
        vals.provider = "openai".into();
        vals.base_url = "https://api.openai.com/v1".into();
        vals.model = "gpt-4o".into();
        vals.api_key = "sk-transient".into();
        vals.auto_approve = true;

        let mut panel = ConfigPanelState::open(vals, vec!["gpt-4o".into(), "gpt-4.1".into()]);
        panel.selected = 2; // Model
        panel.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        let ConfigPanelAction::Save(save) =
            panel.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
        else {
            panic!("expected Save");
        };

        let mut persisted = crate::config::load_config(&crate::config::Flags::default());
        persisted.model.provider = "ollama".into();
        persisted.model.base_url = "http://localhost:11434/v1".into();
        persisted.model.name = "qwen3:8b".into();
        persisted.model.api_key = None;
        persisted.tui.auto_approve = false;

        save.apply_to_persisted_config(&mut persisted, true);
        assert_eq!(persisted.model.provider, "openai");
        assert_eq!(persisted.model.base_url, "https://api.openai.com/v1");
        assert_eq!(persisted.model.name, "gpt-4.1");
        assert_eq!(persisted.model.api_key, None, "untouched transient api_key must not leak");
        assert!(!persisted.tui.auto_approve, "untouched transient auto_approve must not leak");
    }

    #[test]
    fn paste_appends_only_when_editing_and_strips_control_chars() {
        let mut panel = ConfigPanelState::open(sample_values(), Vec::new());
        panel.selected = 4; // API key
        // Not editing: paste is ignored.
        panel.paste("sk-ignored");
        assert!(panel.edit_buf.is_empty());

        // Enter edit mode and paste key with trailing newline.
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(panel.editing);
        panel.paste("sk-test-123\r\n");
        assert_eq!(panel.edit_buf, "sk-test-123");
    }

    #[test]
    fn edit_mode_handles_ctrl_u_and_ignores_other_ctrl_alt_chords() {
        let mut panel = ConfigPanelState::open(sample_values(), Vec::new());
        panel.selected = 4; // API key
        panel.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        panel.paste("sk-live");
        // Unhandled Ctrl+C / Ctrl+S / Alt+X must not corrupt the edit buffer.
        panel.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        panel.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        panel.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT));
        assert_eq!(panel.edit_buf, "sk-live");
        // Ctrl+U clears the edit buffer cleanly.
        panel.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert!(panel.edit_buf.is_empty());
    }
}
