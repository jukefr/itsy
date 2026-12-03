//! Color-token theme palette and presets for the fullscreen TUI.
//!
//! Ships 8 named presets (inspired by `paneo` and modern coding TUIs):
//! `tokyo-night` (default), `catppuccin-mocha`, `dracula`, `gruvbox-dark`,
//! `rose-pine`, `adaptive` (inherits terminal ANSI palette), `light`, and
//! `minimal`. Legacy `"dark"` maps to `"tokyo-night"`.

use ratatui::style::Color;

/// Ordered list of all selectable theme names (used by the Config Panel).
pub const THEME_NAMES: &[&str] = &[
    "tokyo-night",
    "catppuccin-mocha",
    "dracula",
    "gruvbox-dark",
    "rose-pine",
    "adaptive",
    "light",
    "minimal",
];

/// Rich color palette. Every widget pulls its colors from this struct so a
/// theme swap is one assignment.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    // ── Core text + borders ────────────────────────────────────────────
    pub accent: Color,
    pub accent_fg: Color,
    pub border: Color,
    pub border_accent: Color,
    pub border_muted: Color,
    pub success: Color,
    pub error: Color,
    pub warning: Color,
    pub muted: Color,
    pub dim: Color,
    pub text: Color,
    pub thinking_text: Color,

    // ── Backgrounds (for chips / message blocks / modals) ──────────────
    pub bg: Color,
    pub surface_bg: Color,
    pub selected_bg: Color,
    pub selected_fg: Color,
    pub selected_accent: Color,
    pub selected_muted: Color,
    pub user_message_bg: Color,
    pub custom_message_bg: Color,
    pub tool_pending_bg: Color,
    pub tool_success_bg: Color,
    pub tool_error_bg: Color,
    pub status_line_bg: Color,

    // ── Message / tool text ─────────────────────────────────────────────
    pub user_message_text: Color,
    pub custom_message_text: Color,
    pub custom_message_label: Color,
    pub tool_title: Color,
    pub tool_output: Color,

    // ── Markdown ────────────────────────────────────────────────────────
    pub md_heading: Color,
    pub md_link: Color,
    pub md_link_url: Color,
    pub md_code: Color,
    pub md_code_block: Color,
    pub md_code_block_border: Color,
    pub md_quote: Color,
    pub md_quote_border: Color,
    pub md_hr: Color,
    pub md_list_bullet: Color,

    // ── Tool diff + syntax highlighting ─────────────────────────────────
    pub tool_diff_added: Color,
    pub tool_diff_removed: Color,
    pub tool_diff_context: Color,
    pub syntax_comment: Color,
    pub syntax_keyword: Color,
    pub syntax_function: Color,
    pub syntax_variable: Color,
    pub syntax_string: Color,
    pub syntax_number: Color,
    pub syntax_type: Color,
    pub syntax_operator: Color,
    pub syntax_punctuation: Color,

    // ── Status-line segments ────────────────────────────────────────────
    pub sl_sep: Color,
    pub sl_model: Color,
    pub sl_path: Color,
    pub sl_git_clean: Color,
    pub sl_git_dirty: Color,
    pub sl_context: Color,
    pub sl_spend: Color,
    pub sl_staged: Color,
    pub sl_dirty: Color,
    pub sl_untracked: Color,
    pub sl_output: Color,
    pub sl_cost: Color,
    pub sl_subagents: Color,
}

impl Theme {
    /// Default dark preset — calm neutral Tokyo Night (Codex / Claude Code inspired).
    pub fn tokyo_night() -> Self {
        Self {
            accent: Color::Rgb(0x7a, 0xa2, 0xf7),
            accent_fg: Color::Rgb(0x0f, 0x11, 0x17),
            border: Color::Rgb(0x2a, 0x2f, 0x3d),
            border_accent: Color::Rgb(0x52, 0x62, 0x85),
            border_muted: Color::Rgb(0x1f, 0x24, 0x30),
            success: Color::Rgb(0x8c, 0xc2, 0x65),
            error: Color::Rgb(0xe0, 0x6c, 0x75),
            warning: Color::Rgb(0xd9, 0xa9, 0x62),
            muted: Color::Rgb(0x88, 0x90, 0xa4),
            dim: Color::Rgb(0x56, 0x5d, 0x70),
            text: Color::Rgb(0xe2, 0xe6, 0xf0),
            thinking_text: Color::Rgb(0x6d, 0x74, 0x88),

            bg: Color::Rgb(0x11, 0x13, 0x18),
            surface_bg: Color::Rgb(0x17, 0x1a, 0x22),
            selected_bg: Color::Rgb(0x22, 0x27, 0x34),
            selected_fg: Color::Rgb(0xf0, 0xf3, 0xfa),
            selected_accent: Color::Rgb(0x89, 0xb4, 0xfa),
            selected_muted: Color::Rgb(0xb8, 0xc2, 0xd9),
            user_message_bg: Color::Rgb(0x18, 0x1c, 0x25),
            custom_message_bg: Color::Rgb(0x1c, 0x20, 0x2b),
            tool_pending_bg: Color::Rgb(0x17, 0x1a, 0x22),
            tool_success_bg: Color::Rgb(0x17, 0x1a, 0x22),
            tool_error_bg: Color::Rgb(0x17, 0x1a, 0x22),
            status_line_bg: Color::Rgb(0x11, 0x13, 0x18),

            user_message_text: Color::Rgb(0xf0, 0xf3, 0xfa),
            custom_message_text: Color::Rgb(0xe2, 0xe6, 0xf0),
            custom_message_label: Color::Rgb(0x7a, 0xa2, 0xf7),
            tool_title: Color::Rgb(0xc8, 0xd0, 0xe4),
            tool_output: Color::Rgb(0x9a, 0xa2, 0xb6),

            md_heading: Color::Rgb(0xf2, 0xf5, 0xfc),
            md_link: Color::Rgb(0x7a, 0xa2, 0xf7),
            md_link_url: Color::Rgb(0x6d, 0x74, 0x88),
            md_code: Color::Rgb(0x7d, 0xcf, 0xff),
            md_code_block: Color::Rgb(0xd2, 0xd8, 0xe6),
            md_code_block_border: Color::Rgb(0x2a, 0x2f, 0x3d),
            md_quote: Color::Rgb(0x9a, 0xa2, 0xb6),
            md_quote_border: Color::Rgb(0x3a, 0x42, 0x56),
            md_hr: Color::Rgb(0x2a, 0x2f, 0x3d),
            md_list_bullet: Color::Rgb(0x6d, 0x74, 0x88),

            tool_diff_added: Color::Rgb(0x8c, 0xc2, 0x65),
            tool_diff_removed: Color::Rgb(0xe0, 0x6c, 0x75),
            tool_diff_context: Color::Rgb(0x6d, 0x74, 0x88),
            syntax_comment: Color::Rgb(0x56, 0x5d, 0x70),
            syntax_keyword: Color::Rgb(0xbb, 0x9a, 0xf7),
            syntax_function: Color::Rgb(0x7a, 0xa2, 0xf7),
            syntax_variable: Color::Rgb(0xe2, 0xe6, 0xf0),
            syntax_string: Color::Rgb(0x8c, 0xc2, 0x65),
            syntax_number: Color::Rgb(0xd9, 0xa9, 0x62),
            syntax_type: Color::Rgb(0x7d, 0xcf, 0xff),
            syntax_operator: Color::Rgb(0x88, 0x90, 0xa4),
            syntax_punctuation: Color::Rgb(0x88, 0x90, 0xa4),

            sl_sep: Color::Rgb(0x3a, 0x42, 0x56),
            sl_model: Color::Rgb(0xc8, 0xd0, 0xe4),
            sl_path: Color::Rgb(0x88, 0x90, 0xa4),
            sl_git_clean: Color::Rgb(0x8c, 0xc2, 0x65),
            sl_git_dirty: Color::Rgb(0xd9, 0xa9, 0x62),
            sl_context: Color::Rgb(0x88, 0x90, 0xa4),
            sl_spend: Color::Rgb(0x88, 0x90, 0xa4),
            sl_staged: Color::Rgb(0x8c, 0xc2, 0x65),
            sl_dirty: Color::Rgb(0xd9, 0xa9, 0x62),
            sl_untracked: Color::Rgb(0x88, 0x90, 0xa4),
            sl_output: Color::Rgb(0x88, 0x90, 0xa4),
            sl_cost: Color::Rgb(0x88, 0x90, 0xa4),
            sl_subagents: Color::Rgb(0x6d, 0x74, 0x88),
        }
    }

    /// Alias for the default dark theme (`tokyo-night`).
    pub fn dark() -> Self {
        Self::tokyo_night()
    }

    /// Catppuccin Mocha preset.
    pub fn catppuccin_mocha() -> Self {
        Self {
            accent: Color::Rgb(0x89, 0xb4, 0xfa),
            accent_fg: Color::Rgb(0x11, 0x11, 0x1b),
            border: Color::Rgb(0x45, 0x47, 0x5a),
            border_accent: Color::Rgb(0x89, 0xb4, 0xfa),
            border_muted: Color::Rgb(0x31, 0x32, 0x44),
            success: Color::Rgb(0xa6, 0xe3, 0xa1),
            error: Color::Rgb(0xf3, 0x8b, 0xa8),
            warning: Color::Rgb(0xf9, 0xe2, 0xaf),
            muted: Color::Rgb(0x93, 0x99, 0xb2),
            dim: Color::Rgb(0x6c, 0x70, 0x86),
            text: Color::Rgb(0xcd, 0xd6, 0xf4),
            thinking_text: Color::Rgb(0x7f, 0x84, 0x9c),

            bg: Color::Rgb(0x1e, 0x1e, 0x2e),
            surface_bg: Color::Rgb(0x25, 0x25, 0x38),
            selected_bg: Color::Rgb(0x31, 0x32, 0x44),
            selected_fg: Color::Rgb(0xcd, 0xd6, 0xf4),
            selected_accent: Color::Rgb(0x89, 0xb4, 0xfa),
            selected_muted: Color::Rgb(0xba, 0xc2, 0xde),
            user_message_bg: Color::Rgb(0x2a, 0x2b, 0x3d),
            custom_message_bg: Color::Rgb(0x31, 0x32, 0x44),
            tool_pending_bg: Color::Rgb(0x2a, 0x2b, 0x3d),
            tool_success_bg: Color::Rgb(0x21, 0x30, 0x29),
            tool_error_bg: Color::Rgb(0x36, 0x23, 0x2d),
            status_line_bg: Color::Rgb(0x18, 0x18, 0x25),

            user_message_text: Color::Rgb(0xe2, 0xe8, 0xff),
            custom_message_text: Color::Rgb(0xcd, 0xd6, 0xf4),
            custom_message_label: Color::Rgb(0xcb, 0xa6, 0xf7),
            tool_title: Color::Rgb(0x89, 0xdc, 0xeb),
            tool_output: Color::Rgb(0xcd, 0xd6, 0xf4),

            md_heading: Color::Rgb(0xcb, 0xa6, 0xf7),
            md_link: Color::Rgb(0x89, 0xdc, 0xeb),
            md_link_url: Color::Rgb(0x89, 0xb4, 0xfa),
            md_code: Color::Rgb(0x94, 0xe2, 0xd5),
            md_code_block: Color::Rgb(0xcd, 0xd6, 0xf4),
            md_code_block_border: Color::Rgb(0x45, 0x47, 0x5a),
            md_quote: Color::Rgb(0xba, 0xc2, 0xde),
            md_quote_border: Color::Rgb(0x89, 0xb4, 0xfa),
            md_hr: Color::Rgb(0x45, 0x47, 0x5a),
            md_list_bullet: Color::Rgb(0x89, 0xb4, 0xfa),

            tool_diff_added: Color::Rgb(0xa6, 0xe3, 0xa1),
            tool_diff_removed: Color::Rgb(0xf3, 0x8b, 0xa8),
            tool_diff_context: Color::Rgb(0x93, 0x99, 0xb2),
            syntax_comment: Color::Rgb(0x6c, 0x70, 0x86),
            syntax_keyword: Color::Rgb(0xcb, 0xa6, 0xf7),
            syntax_function: Color::Rgb(0x89, 0xb4, 0xfa),
            syntax_variable: Color::Rgb(0xcd, 0xd6, 0xf4),
            syntax_string: Color::Rgb(0xa6, 0xe3, 0xa1),
            syntax_number: Color::Rgb(0xfa, 0xb3, 0x87),
            syntax_type: Color::Rgb(0x94, 0xe2, 0xd5),
            syntax_operator: Color::Rgb(0x89, 0xdc, 0xeb),
            syntax_punctuation: Color::Rgb(0xba, 0xc2, 0xde),

            sl_sep: Color::Rgb(0x45, 0x47, 0x5a),
            sl_model: Color::Rgb(0x89, 0xb4, 0xfa),
            sl_path: Color::Rgb(0x89, 0xdc, 0xeb),
            sl_git_clean: Color::Rgb(0xa6, 0xe3, 0xa1),
            sl_git_dirty: Color::Rgb(0xf9, 0xe2, 0xaf),
            sl_context: Color::Rgb(0xcb, 0xa6, 0xf7),
            sl_spend: Color::Rgb(0xf9, 0xe2, 0xaf),
            sl_staged: Color::Rgb(0xa6, 0xe3, 0xa1),
            sl_dirty: Color::Rgb(0xf9, 0xe2, 0xaf),
            sl_untracked: Color::Rgb(0x93, 0x99, 0xb2),
            sl_output: Color::Rgb(0x89, 0xdc, 0xeb),
            sl_cost: Color::Rgb(0xf9, 0xe2, 0xaf),
            sl_subagents: Color::Rgb(0xcb, 0xa6, 0xf7),
        }
    }

    /// Dracula preset.
    pub fn dracula() -> Self {
        Self {
            accent: Color::Rgb(0xbd, 0x93, 0xf9),
            accent_fg: Color::Rgb(0x21, 0x22, 0x2c),
            border: Color::Rgb(0x44, 0x47, 0x5a),
            border_accent: Color::Rgb(0xbd, 0x93, 0xf9),
            border_muted: Color::Rgb(0x34, 0x37, 0x46),
            success: Color::Rgb(0x50, 0xfa, 0x7b),
            error: Color::Rgb(0xff, 0x55, 0x55),
            warning: Color::Rgb(0xf1, 0xfa, 0x8c),
            muted: Color::Rgb(0x96, 0xa3, 0xd4),
            dim: Color::Rgb(0x62, 0x72, 0xa4),
            text: Color::Rgb(0xf8, 0xf8, 0xf2),
            thinking_text: Color::Rgb(0x62, 0x72, 0xa4),

            bg: Color::Rgb(0x28, 0x2a, 0x36),
            surface_bg: Color::Rgb(0x2f, 0x32, 0x42),
            selected_bg: Color::Rgb(0x38, 0x3b, 0x4d),
            selected_fg: Color::Rgb(0xf8, 0xf8, 0xf2),
            selected_accent: Color::Rgb(0xd6, 0xac, 0xff),
            selected_muted: Color::Rgb(0xc0, 0xc9, 0xeb),
            user_message_bg: Color::Rgb(0x34, 0x37, 0x46),
            custom_message_bg: Color::Rgb(0x38, 0x3b, 0x4d),
            tool_pending_bg: Color::Rgb(0x34, 0x37, 0x46),
            tool_success_bg: Color::Rgb(0x24, 0x38, 0x2d),
            tool_error_bg: Color::Rgb(0x3d, 0x24, 0x2c),
            status_line_bg: Color::Rgb(0x21, 0x22, 0x2c),

            user_message_text: Color::Rgb(0xf8, 0xf8, 0xf2),
            custom_message_text: Color::Rgb(0xf8, 0xf8, 0xf2),
            custom_message_label: Color::Rgb(0xff, 0x79, 0xc6),
            tool_title: Color::Rgb(0x8b, 0xe9, 0xfd),
            tool_output: Color::Rgb(0xf8, 0xf8, 0xf2),

            md_heading: Color::Rgb(0xbd, 0x93, 0xf9),
            md_link: Color::Rgb(0x8b, 0xe9, 0xfd),
            md_link_url: Color::Rgb(0xbd, 0x93, 0xf9),
            md_code: Color::Rgb(0x50, 0xfa, 0x7b),
            md_code_block: Color::Rgb(0xf8, 0xf8, 0xf2),
            md_code_block_border: Color::Rgb(0x44, 0x47, 0x5a),
            md_quote: Color::Rgb(0xba, 0xc4, 0xe8),
            md_quote_border: Color::Rgb(0xbd, 0x93, 0xf9),
            md_hr: Color::Rgb(0x44, 0x47, 0x5a),
            md_list_bullet: Color::Rgb(0xff, 0x79, 0xc6),

            tool_diff_added: Color::Rgb(0x50, 0xfa, 0x7b),
            tool_diff_removed: Color::Rgb(0xff, 0x55, 0x55),
            tool_diff_context: Color::Rgb(0x62, 0x72, 0xa4),
            syntax_comment: Color::Rgb(0x62, 0x72, 0xa4),
            syntax_keyword: Color::Rgb(0xff, 0x79, 0xc6),
            syntax_function: Color::Rgb(0x50, 0xfa, 0x7b),
            syntax_variable: Color::Rgb(0xf8, 0xf8, 0xf2),
            syntax_string: Color::Rgb(0xf1, 0xfa, 0x8c),
            syntax_number: Color::Rgb(0xbd, 0x93, 0xf9),
            syntax_type: Color::Rgb(0x8b, 0xe9, 0xfd),
            syntax_operator: Color::Rgb(0xff, 0x79, 0xc6),
            syntax_punctuation: Color::Rgb(0xf8, 0xf8, 0xf2),

            sl_sep: Color::Rgb(0x44, 0x47, 0x5a),
            sl_model: Color::Rgb(0xbd, 0x93, 0xf9),
            sl_path: Color::Rgb(0x8b, 0xe9, 0xfd),
            sl_git_clean: Color::Rgb(0x50, 0xfa, 0x7b),
            sl_git_dirty: Color::Rgb(0xf1, 0xfa, 0x8c),
            sl_context: Color::Rgb(0xff, 0x79, 0xc6),
            sl_spend: Color::Rgb(0xf1, 0xfa, 0x8c),
            sl_staged: Color::Rgb(0x50, 0xfa, 0x7b),
            sl_dirty: Color::Rgb(0xf1, 0xfa, 0x8c),
            sl_untracked: Color::Rgb(0x96, 0xa3, 0xd4),
            sl_output: Color::Rgb(0x8b, 0xe9, 0xfd),
            sl_cost: Color::Rgb(0xf1, 0xfa, 0x8c),
            sl_subagents: Color::Rgb(0xff, 0x79, 0xc6),
        }
    }

    /// Gruvbox Dark preset.
    pub fn gruvbox_dark() -> Self {
        Self {
            accent: Color::Rgb(0xfa, 0xbd, 0x2f),
            accent_fg: Color::Rgb(0x28, 0x28, 0x28),
            border: Color::Rgb(0x50, 0x49, 0x45),
            border_accent: Color::Rgb(0xfa, 0xbd, 0x2f),
            border_muted: Color::Rgb(0x3c, 0x38, 0x36),
            success: Color::Rgb(0xb8, 0xbb, 0x26),
            error: Color::Rgb(0xfb, 0x49, 0x34),
            warning: Color::Rgb(0xfe, 0x80, 0x19),
            muted: Color::Rgb(0xa8, 0x99, 0x84),
            dim: Color::Rgb(0x7c, 0x6f, 0x64),
            text: Color::Rgb(0xeb, 0xdb, 0xb2),
            thinking_text: Color::Rgb(0x92, 0x83, 0x74),

            bg: Color::Rgb(0x28, 0x28, 0x28),
            surface_bg: Color::Rgb(0x32, 0x30, 0x2f),
            selected_bg: Color::Rgb(0x3c, 0x38, 0x36),
            selected_fg: Color::Rgb(0xfb, 0xf1, 0xc7),
            selected_accent: Color::Rgb(0xfa, 0xbd, 0x2f),
            selected_muted: Color::Rgb(0xd5, 0xc4, 0xa1),
            user_message_bg: Color::Rgb(0x36, 0x32, 0x30),
            custom_message_bg: Color::Rgb(0x3c, 0x38, 0x36),
            tool_pending_bg: Color::Rgb(0x36, 0x32, 0x30),
            tool_success_bg: Color::Rgb(0x32, 0x36, 0x24),
            tool_error_bg: Color::Rgb(0x3d, 0x26, 0x24),
            status_line_bg: Color::Rgb(0x1d, 0x20, 0x21),

            user_message_text: Color::Rgb(0xfb, 0xf1, 0xc7),
            custom_message_text: Color::Rgb(0xeb, 0xdb, 0xb2),
            custom_message_label: Color::Rgb(0xd3, 0x86, 0x9b),
            tool_title: Color::Rgb(0x83, 0xa5, 0x98),
            tool_output: Color::Rgb(0xeb, 0xdb, 0xb2),

            md_heading: Color::Rgb(0xfa, 0xbd, 0x2f),
            md_link: Color::Rgb(0x83, 0xa5, 0x98),
            md_link_url: Color::Rgb(0x8e, 0xc0, 0x7c),
            md_code: Color::Rgb(0x8e, 0xc0, 0x7c),
            md_code_block: Color::Rgb(0xeb, 0xdb, 0xb2),
            md_code_block_border: Color::Rgb(0x50, 0x49, 0x45),
            md_quote: Color::Rgb(0xd5, 0xc4, 0xa1),
            md_quote_border: Color::Rgb(0xfa, 0xbd, 0x2f),
            md_hr: Color::Rgb(0x50, 0x49, 0x45),
            md_list_bullet: Color::Rgb(0xfe, 0x80, 0x19),

            tool_diff_added: Color::Rgb(0xb8, 0xbb, 0x26),
            tool_diff_removed: Color::Rgb(0xfb, 0x49, 0x34),
            tool_diff_context: Color::Rgb(0xa8, 0x99, 0x84),
            syntax_comment: Color::Rgb(0x92, 0x83, 0x74),
            syntax_keyword: Color::Rgb(0xfb, 0x49, 0x34),
            syntax_function: Color::Rgb(0xb8, 0xbb, 0x26),
            syntax_variable: Color::Rgb(0xeb, 0xdb, 0xb2),
            syntax_string: Color::Rgb(0xb8, 0xbb, 0x26),
            syntax_number: Color::Rgb(0xd3, 0x86, 0x9b),
            syntax_type: Color::Rgb(0xfa, 0xbd, 0x2f),
            syntax_operator: Color::Rgb(0xfe, 0x80, 0x19),
            syntax_punctuation: Color::Rgb(0xeb, 0xdb, 0xb2),

            sl_sep: Color::Rgb(0x50, 0x49, 0x45),
            sl_model: Color::Rgb(0xfa, 0xbd, 0x2f),
            sl_path: Color::Rgb(0x83, 0xa5, 0x98),
            sl_git_clean: Color::Rgb(0xb8, 0xbb, 0x26),
            sl_git_dirty: Color::Rgb(0xfe, 0x80, 0x19),
            sl_context: Color::Rgb(0xd3, 0x86, 0x9b),
            sl_spend: Color::Rgb(0xfa, 0xbd, 0x2f),
            sl_staged: Color::Rgb(0xb8, 0xbb, 0x26),
            sl_dirty: Color::Rgb(0xfe, 0x80, 0x19),
            sl_untracked: Color::Rgb(0xa8, 0x99, 0x84),
            sl_output: Color::Rgb(0x83, 0xa5, 0x98),
            sl_cost: Color::Rgb(0xfa, 0xbd, 0x2f),
            sl_subagents: Color::Rgb(0xd3, 0x86, 0x9b),
        }
    }

    /// Rosé Pine preset.
    pub fn rose_pine() -> Self {
        Self {
            accent: Color::Rgb(0xc4, 0xa7, 0xe7),
            accent_fg: Color::Rgb(0x19, 0x17, 0x24),
            border: Color::Rgb(0x40, 0x3d, 0x52),
            border_accent: Color::Rgb(0xc4, 0xa7, 0xe7),
            border_muted: Color::Rgb(0x26, 0x23, 0x3a),
            success: Color::Rgb(0x9c, 0xcf, 0xd8),
            error: Color::Rgb(0xeb, 0x6f, 0x92),
            warning: Color::Rgb(0xf6, 0xc1, 0x77),
            muted: Color::Rgb(0x90, 0x8c, 0xaa),
            dim: Color::Rgb(0x6e, 0x6a, 0x86),
            text: Color::Rgb(0xe0, 0xde, 0xf4),
            thinking_text: Color::Rgb(0x90, 0x8c, 0xaa),

            bg: Color::Rgb(0x19, 0x17, 0x24),
            surface_bg: Color::Rgb(0x1f, 0x1d, 0x2e),
            selected_bg: Color::Rgb(0x39, 0x35, 0x52),
            selected_fg: Color::Rgb(0xe0, 0xde, 0xf4),
            selected_accent: Color::Rgb(0xc4, 0xa7, 0xe7),
            selected_muted: Color::Rgb(0xc2, 0xbe, 0xdc),
            user_message_bg: Color::Rgb(0x26, 0x23, 0x3a),
            custom_message_bg: Color::Rgb(0x2e, 0x2a, 0x45),
            tool_pending_bg: Color::Rgb(0x26, 0x23, 0x3a),
            tool_success_bg: Color::Rgb(0x1f, 0x2d, 0x33),
            tool_error_bg: Color::Rgb(0x36, 0x1e, 0x2b),
            status_line_bg: Color::Rgb(0x14, 0x12, 0x1e),

            user_message_text: Color::Rgb(0xeb, 0xe9, 0xfa),
            custom_message_text: Color::Rgb(0xe0, 0xde, 0xf4),
            custom_message_label: Color::Rgb(0xeb, 0xbc, 0xba),
            tool_title: Color::Rgb(0x9c, 0xcf, 0xd8),
            tool_output: Color::Rgb(0xe0, 0xde, 0xf4),

            md_heading: Color::Rgb(0xc4, 0xa7, 0xe7),
            md_link: Color::Rgb(0x9c, 0xcf, 0xd8),
            md_link_url: Color::Rgb(0x31, 0x74, 0x8f),
            md_code: Color::Rgb(0xeb, 0xbc, 0xba),
            md_code_block: Color::Rgb(0xe0, 0xde, 0xf4),
            md_code_block_border: Color::Rgb(0x40, 0x3d, 0x52),
            md_quote: Color::Rgb(0xb0, 0xac, 0xcc),
            md_quote_border: Color::Rgb(0xc4, 0xa7, 0xe7),
            md_hr: Color::Rgb(0x40, 0x3d, 0x52),
            md_list_bullet: Color::Rgb(0xeb, 0xbc, 0xba),

            tool_diff_added: Color::Rgb(0x9c, 0xcf, 0xd8),
            tool_diff_removed: Color::Rgb(0xeb, 0x6f, 0x92),
            tool_diff_context: Color::Rgb(0x90, 0x8c, 0xaa),
            syntax_comment: Color::Rgb(0x6e, 0x6a, 0x86),
            syntax_keyword: Color::Rgb(0x31, 0x74, 0x8f),
            syntax_function: Color::Rgb(0xeb, 0xbc, 0xba),
            syntax_variable: Color::Rgb(0xe0, 0xde, 0xf4),
            syntax_string: Color::Rgb(0xf6, 0xc1, 0x77),
            syntax_number: Color::Rgb(0xc4, 0xa7, 0xe7),
            syntax_type: Color::Rgb(0x9c, 0xcf, 0xd8),
            syntax_operator: Color::Rgb(0x90, 0x8c, 0xaa),
            syntax_punctuation: Color::Rgb(0xe0, 0xde, 0xf4),

            sl_sep: Color::Rgb(0x40, 0x3d, 0x52),
            sl_model: Color::Rgb(0xc4, 0xa7, 0xe7),
            sl_path: Color::Rgb(0x9c, 0xcf, 0xd8),
            sl_git_clean: Color::Rgb(0x9c, 0xcf, 0xd8),
            sl_git_dirty: Color::Rgb(0xf6, 0xc1, 0x77),
            sl_context: Color::Rgb(0xeb, 0xbc, 0xba),
            sl_spend: Color::Rgb(0xf6, 0xc1, 0x77),
            sl_staged: Color::Rgb(0x9c, 0xcf, 0xd8),
            sl_dirty: Color::Rgb(0xf6, 0xc1, 0x77),
            sl_untracked: Color::Rgb(0x90, 0x8c, 0xaa),
            sl_output: Color::Rgb(0x9c, 0xcf, 0xd8),
            sl_cost: Color::Rgb(0xf6, 0xc1, 0x77),
            sl_subagents: Color::Rgb(0xeb, 0xbc, 0xba),
        }
    }

    /// Adaptive preset — inherits the terminal's own ANSI color theme (ideal
    /// for Omarchy / ghostty / kitty theme sync).
    pub fn adaptive() -> Self {
        Self {
            accent: Color::Indexed(4),
            accent_fg: Color::Indexed(0),
            border: Color::Indexed(8),
            border_accent: Color::Indexed(4),
            border_muted: Color::Indexed(8),
            success: Color::Indexed(2),
            error: Color::Indexed(1),
            warning: Color::Indexed(3),
            muted: Color::Indexed(8),
            dim: Color::Indexed(8),
            text: Color::Reset,
            thinking_text: Color::Indexed(8),

            bg: Color::Reset,
            surface_bg: Color::Reset,
            selected_bg: Color::Indexed(4),
            selected_fg: Color::Indexed(0),
            selected_accent: Color::Indexed(0),
            selected_muted: Color::Indexed(0),
            user_message_bg: Color::Reset,
            custom_message_bg: Color::Reset,
            tool_pending_bg: Color::Reset,
            tool_success_bg: Color::Reset,
            tool_error_bg: Color::Reset,
            status_line_bg: Color::Reset,

            user_message_text: Color::Reset,
            custom_message_text: Color::Reset,
            custom_message_label: Color::Indexed(4),
            tool_title: Color::Reset,
            tool_output: Color::Indexed(8),

            md_heading: Color::Reset,
            md_link: Color::Indexed(4),
            md_link_url: Color::Indexed(8),
            md_code: Color::Indexed(6),
            md_code_block: Color::Reset,
            md_code_block_border: Color::Indexed(8),
            md_quote: Color::Indexed(8),
            md_quote_border: Color::Indexed(8),
            md_hr: Color::Indexed(8),
            md_list_bullet: Color::Indexed(8),

            tool_diff_added: Color::Indexed(2),
            tool_diff_removed: Color::Indexed(1),
            tool_diff_context: Color::Indexed(8),
            syntax_comment: Color::Indexed(8),
            syntax_keyword: Color::Indexed(5),
            syntax_function: Color::Indexed(4),
            syntax_variable: Color::Reset,
            syntax_string: Color::Indexed(2),
            syntax_number: Color::Indexed(3),
            syntax_type: Color::Indexed(6),
            syntax_operator: Color::Indexed(6),
            syntax_punctuation: Color::Reset,

            sl_sep: Color::Indexed(8),
            sl_model: Color::Indexed(4),
            sl_path: Color::Indexed(6),
            sl_git_clean: Color::Indexed(2),
            sl_git_dirty: Color::Indexed(3),
            sl_context: Color::Indexed(5),
            sl_spend: Color::Indexed(3),
            sl_staged: Color::Indexed(2),
            sl_dirty: Color::Indexed(3),
            sl_untracked: Color::Indexed(8),
            sl_output: Color::Indexed(6),
            sl_cost: Color::Indexed(3),
            sl_subagents: Color::Indexed(5),
        }
    }

    /// Inverted preset — light background, darker accents.
    pub fn light() -> Self {
        Self {
            accent: Color::Rgb(0x00, 0x5c, 0x91),
            accent_fg: Color::Rgb(0xff, 0xff, 0xff),
            border: Color::Rgb(0x9b, 0xa3, 0xb0),
            border_accent: Color::Rgb(0x00, 0x5c, 0x91),
            border_muted: Color::Rgb(0xd1, 0xd5, 0xdc),
            success: Color::Rgb(0x3a, 0x6b, 0x22),
            error: Color::Rgb(0xb0, 0x2a, 0x37),
            warning: Color::Rgb(0xa8, 0x6c, 0x0e),
            muted: Color::Rgb(0x68, 0x6f, 0x7d),
            dim: Color::Rgb(0xa1, 0xa8, 0xb3),
            text: Color::Rgb(0x1b, 0x1e, 0x25),
            thinking_text: Color::Rgb(0x68, 0x6f, 0x7d),

            bg: Color::Rgb(0xfa, 0xfa, 0xfa),
            surface_bg: Color::Rgb(0xf1, 0xf3, 0xf7),
            selected_bg: Color::Rgb(0xd4, 0xe0, 0xf2),
            selected_fg: Color::Rgb(0x11, 0x14, 0x1b),
            selected_accent: Color::Rgb(0x00, 0x45, 0x70),
            selected_muted: Color::Rgb(0x36, 0x3d, 0x4c),
            user_message_bg: Color::Rgb(0xe8, 0xee, 0xf6),
            custom_message_bg: Color::Rgb(0xf3, 0xed, 0xfb),
            tool_pending_bg: Color::Rgb(0xee, 0xf2, 0xf7),
            tool_success_bg: Color::Rgb(0xe9, 0xf4, 0xe4),
            tool_error_bg: Color::Rgb(0xfa, 0xe6, 0xe8),
            status_line_bg: Color::Rgb(0xe5, 0xe9, 0xf0),

            user_message_text: Color::Rgb(0x1b, 0x1e, 0x25),
            custom_message_text: Color::Rgb(0x1b, 0x1e, 0x25),
            custom_message_label: Color::Rgb(0x70, 0x3d, 0x6a),
            tool_title: Color::Rgb(0x00, 0x5c, 0x91),
            tool_output: Color::Rgb(0x1b, 0x1e, 0x25),

            md_heading: Color::Rgb(0x70, 0x3d, 0x6a),
            md_link: Color::Rgb(0x00, 0x5c, 0x91),
            md_link_url: Color::Rgb(0x2d, 0x5f, 0x9e),
            md_code: Color::Rgb(0x0e, 0x70, 0x6f),
            md_code_block: Color::Rgb(0x1b, 0x1e, 0x25),
            md_code_block_border: Color::Rgb(0xc4, 0xcb, 0xd6),
            md_quote: Color::Rgb(0x37, 0x41, 0x51),
            md_quote_border: Color::Rgb(0x00, 0x5c, 0x91),
            md_hr: Color::Rgb(0xc4, 0xcb, 0xd6),
            md_list_bullet: Color::Rgb(0x00, 0x5c, 0x91),

            tool_diff_added: Color::Rgb(0x3a, 0x6b, 0x22),
            tool_diff_removed: Color::Rgb(0xb0, 0x2a, 0x37),
            tool_diff_context: Color::Rgb(0x68, 0x6f, 0x7d),
            syntax_comment: Color::Rgb(0x68, 0x6f, 0x7d),
            syntax_keyword: Color::Rgb(0x2d, 0x5f, 0x9e),
            syntax_function: Color::Rgb(0x00, 0x5c, 0x91),
            syntax_variable: Color::Rgb(0x1b, 0x1e, 0x25),
            syntax_string: Color::Rgb(0x3a, 0x6b, 0x22),
            syntax_number: Color::Rgb(0x70, 0x3d, 0x6a),
            syntax_type: Color::Rgb(0x0e, 0x70, 0x6f),
            syntax_operator: Color::Rgb(0x2d, 0x5f, 0x9e),
            syntax_punctuation: Color::Rgb(0x1b, 0x1e, 0x25),

            sl_sep: Color::Rgb(0xa1, 0xa8, 0xb3),
            sl_model: Color::Rgb(0x00, 0x5c, 0x91),
            sl_path: Color::Rgb(0x2d, 0x5f, 0x9e),
            sl_git_clean: Color::Rgb(0x3a, 0x6b, 0x22),
            sl_git_dirty: Color::Rgb(0xa8, 0x6c, 0x0e),
            sl_context: Color::Rgb(0x70, 0x3d, 0x6a),
            sl_spend: Color::Rgb(0xa8, 0x6c, 0x0e),
            sl_staged: Color::Rgb(0x3a, 0x6b, 0x22),
            sl_dirty: Color::Rgb(0xa8, 0x6c, 0x0e),
            sl_untracked: Color::Rgb(0x68, 0x6f, 0x7d),
            sl_output: Color::Rgb(0x00, 0x5c, 0x91),
            sl_cost: Color::Rgb(0xa8, 0x6c, 0x0e),
            sl_subagents: Color::Rgb(0x70, 0x3d, 0x6a),
        }
    }

    /// Monochrome preset — single foreground for minimal terminals.
    pub fn minimal() -> Self {
        let fg = Color::Reset;
        let muted = Color::DarkGray;
        Self {
            accent: fg,
            accent_fg: Color::Black,
            border: muted,
            border_accent: fg,
            border_muted: muted,
            success: Color::Green,
            error: Color::Red,
            warning: Color::Yellow,
            muted,
            dim: muted,
            text: fg,
            thinking_text: muted,

            bg: Color::Reset,
            surface_bg: Color::Reset,
            selected_bg: Color::White,
            selected_fg: Color::Black,
            selected_accent: Color::Black,
            selected_muted: Color::Black,
            user_message_bg: Color::Reset,
            custom_message_bg: Color::Reset,
            tool_pending_bg: Color::Reset,
            tool_success_bg: Color::Reset,
            tool_error_bg: Color::Reset,
            status_line_bg: Color::Reset,

            user_message_text: fg,
            custom_message_text: fg,
            custom_message_label: fg,
            tool_title: fg,
            tool_output: fg,

            md_heading: fg,
            md_link: Color::Blue,
            md_link_url: muted,
            md_code: fg,
            md_code_block: fg,
            md_code_block_border: muted,
            md_quote: fg,
            md_quote_border: muted,
            md_hr: muted,
            md_list_bullet: fg,

            tool_diff_added: Color::Green,
            tool_diff_removed: Color::Red,
            tool_diff_context: muted,
            syntax_comment: muted,
            syntax_keyword: fg,
            syntax_function: fg,
            syntax_variable: fg,
            syntax_string: fg,
            syntax_number: fg,
            syntax_type: fg,
            syntax_operator: fg,
            syntax_punctuation: fg,

            sl_sep: muted,
            sl_model: fg,
            sl_path: fg,
            sl_git_clean: Color::Green,
            sl_git_dirty: Color::Yellow,
            sl_context: fg,
            sl_spend: Color::Yellow,
            sl_staged: Color::Green,
            sl_dirty: Color::Yellow,
            sl_untracked: muted,
            sl_output: fg,
            sl_cost: Color::Yellow,
            sl_subagents: fg,
        }
    }

    /// Pick a theme by name. Unknown names fall back to `tokyo-night` (`dark`).
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "catppuccin-mocha" | "catppuccin" => Self::catppuccin_mocha(),
            "dracula" => Self::dracula(),
            "gruvbox-dark" | "gruvbox" => Self::gruvbox_dark(),
            "rose-pine" | "rosepine" => Self::rose_pine(),
            "adaptive" => Self::adaptive(),
            "light" => Self::light(),
            "minimal" => Self::minimal(),
            "tokyo-night" | "tokyonight" | "dark" => Self::tokyo_night(),
            _ => Self::tokyo_night(),
        }
    }

    /// Canonical preset name for display in the Config Panel.
    pub fn canonical_name(name: &str) -> &'static str {
        match name.trim().to_ascii_lowercase().as_str() {
            "catppuccin-mocha" | "catppuccin" => "catppuccin-mocha",
            "dracula" => "dracula",
            "gruvbox-dark" | "gruvbox" => "gruvbox-dark",
            "rose-pine" | "rosepine" => "rose-pine",
            "adaptive" => "adaptive",
            "light" => "light",
            "minimal" => "minimal",
            _ => "tokyo-night",
        }
    }
}

/// Map a tool/status state to its semantic border color in the active theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockState {
    Running,
    Pending,
    Success,
    Warning,
    Error,
}

impl BlockState {
    pub fn border_color(self, t: &Theme) -> Color {
        match self {
            BlockState::Running | BlockState::Pending => t.accent,
            BlockState::Success => t.dim,
            BlockState::Warning => t.warning,
            BlockState::Error => t.error,
        }
    }

    pub fn bg_color(self, t: &Theme) -> Color {
        match self {
            BlockState::Running | BlockState::Pending => t.tool_pending_bg,
            BlockState::Success => t.tool_success_bg,
            BlockState::Warning => t.warning,
            BlockState::Error => t.tool_error_bg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_name_known_presets() {
        let dark = Theme::from_name("dark");
        let tokyo = Theme::from_name("tokyo-night");
        let unknown = Theme::from_name("nonsense");
        assert_eq!(dark.text, tokyo.text);
        assert_eq!(dark.text, unknown.text, "unknown name must fall back to dark");

        let light = Theme::from_name("light");
        assert_ne!(dark.bg, light.bg);
        assert_ne!(dark.text, light.text);

        let minimal = Theme::from_name("minimal");
        assert_eq!(minimal.text, Color::Reset);

        for name in THEME_NAMES {
            let _ = Theme::from_name(name);
            assert_eq!(Theme::canonical_name(name), *name);
        }
    }

    #[test]
    fn block_state_picks_running_in_accent() {
        let t = Theme::dark();
        assert_eq!(BlockState::Running.border_color(&t), t.accent);
        assert_eq!(BlockState::Pending.border_color(&t), t.accent);
    }

    #[test]
    fn block_state_picks_dim_for_success() {
        let t = Theme::dark();
        assert_eq!(BlockState::Success.border_color(&t), t.dim);
    }

    #[test]
    fn block_state_picks_error_color() {
        let t = Theme::dark();
        assert_eq!(BlockState::Error.border_color(&t), t.error);
        assert_eq!(BlockState::Warning.border_color(&t), t.warning);
    }

    #[test]
    fn overlay_themes_maintain_high_contrast_on_selected_rows() {
        fn rel_luminance(r: u8, g: u8, b: u8) -> f64 {
            let chan = |c: u8| {
                let s = c as f64 / 255.0;
                if s <= 0.03928 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * chan(r) + 0.7152 * chan(g) + 0.7220 * 0.0 + 0.0722 * chan(b)
        }
        fn contrast_ratio(a: Color, b: Color) -> f64 {
            let (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) = (a, b) else {
                panic!("expected RGB colors");
            };
            let l1 = rel_luminance(r1, g1, b1);
            let l2 = rel_luminance(r2, g2, b2);
            let (hi, lo) = if l1 > l2 { (l1, l2) } else { (l2, l1) };
            (hi + 0.05) / (lo + 0.05)
        }

        // Adaptive & minimal must never paint selected text/accent/muted the same color as selected_bg.
        for name in ["adaptive", "minimal"] {
            let t = Theme::from_name(name);
            assert_ne!(t.selected_fg, t.selected_bg, "{name}: selected_fg == selected_bg");
            assert_ne!(t.selected_accent, t.selected_bg, "{name}: selected_accent == selected_bg");
            assert_ne!(t.selected_muted, t.selected_bg, "{name}: selected_muted == selected_bg");
        }

        // Every RGB preset must meet WCAG AA (>= 4.5:1) on both overlay surface and selected rows.
        for name in [
            "tokyo-night",
            "catppuccin-mocha",
            "dracula",
            "gruvbox-dark",
            "rose-pine",
            "light",
        ] {
            let t = Theme::from_name(name);
            assert!(
                contrast_ratio(t.text, t.surface_bg) >= 4.5,
                "{name}: text/surface_bg contrast too low ({:.2})",
                contrast_ratio(t.text, t.surface_bg)
            );
            assert!(
                contrast_ratio(t.selected_fg, t.selected_bg) >= 4.5,
                "{name}: selected_fg/selected_bg contrast too low ({:.2})",
                contrast_ratio(t.selected_fg, t.selected_bg)
            );
            assert!(
                contrast_ratio(t.selected_accent, t.selected_bg) >= 4.5,
                "{name}: selected_accent/selected_bg contrast too low ({:.2})",
                contrast_ratio(t.selected_accent, t.selected_bg)
            );
            assert!(
                contrast_ratio(t.selected_muted, t.selected_bg) >= 4.5,
                "{name}: selected_muted/selected_bg contrast too low ({:.2})",
                contrast_ratio(t.selected_muted, t.selected_bg)
            );
        }
    }
}
