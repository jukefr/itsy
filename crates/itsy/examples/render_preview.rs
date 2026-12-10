//! Renders an authentic multi-frame SVG sequence of the real fullscreen TUI
//! (`TestBackend`) plus an `ffmpeg` concat manifest (`frames.txt`) for
//! assembling `assets/itsy-preview.gif`.
//!
//! Run:
//!   cargo run --example render_preview -- /tmp/itsy-preview

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier};
use ratatui::Terminal;

use itsy::fullscreen::{render_frame, ChatRole, Fullscreen, ResumeItem};
use itsy::fullscreen_widgets::config_panel::ConfigValues;

const ANSI_16: [&str; 16] = [
    "#171a22", // 0  Black
    "#e06c75", // 1  Red
    "#8cc265", // 2  Green
    "#d9a962", // 3  Yellow
    "#7aa2f7", // 4  Blue
    "#bb9af7", // 5  Magenta
    "#7dcfff", // 6  Cyan
    "#c8d0e4", // 7  White / Gray
    "#565d70", // 8  Bright Black / DarkGray
    "#f7768e", // 9  Bright Red
    "#9ece6a", // 10 Bright Green
    "#e0af68", // 11 Bright Yellow
    "#89b4fa", // 12 Bright Blue
    "#c099ff", // 13 Bright Magenta
    "#89ddff", // 14 Bright Cyan
    "#f0f3fa", // 15 Bright White
];

fn color_to_hex(c: Color, default_hex: &str) -> String {
    match c {
        Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
        Color::Reset => default_hex.to_string(),
        Color::Black => ANSI_16[0].into(),
        Color::Red => ANSI_16[1].into(),
        Color::Green => ANSI_16[2].into(),
        Color::Yellow => ANSI_16[3].into(),
        Color::Blue => ANSI_16[4].into(),
        Color::Magenta => ANSI_16[5].into(),
        Color::Cyan => ANSI_16[6].into(),
        Color::Gray => ANSI_16[7].into(),
        Color::DarkGray => ANSI_16[8].into(),
        Color::LightRed => ANSI_16[9].into(),
        Color::LightGreen => ANSI_16[10].into(),
        Color::LightYellow => ANSI_16[11].into(),
        Color::LightBlue => ANSI_16[12].into(),
        Color::LightMagenta => ANSI_16[13].into(),
        Color::LightCyan => ANSI_16[14].into(),
        Color::White => ANSI_16[15].into(),
        Color::Indexed(idx) if idx < 16 => ANSI_16[idx as usize].into(),
        Color::Indexed(idx) if idx < 232 => {
            const CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];
            let i = idx - 16;
            let r = CUBE[(i / 36) as usize];
            let g = CUBE[((i % 36) / 6) as usize];
            let b = CUBE[(i % 6) as usize];
            format!("#{r:02x}{g:02x}{b:02x}")
        }
        Color::Indexed(idx) => {
            let v = 8u8.saturating_add((idx - 232).saturating_mul(10));
            format!("#{v:02x}{v:02x}{v:02x}")
        }
    }
}

/// Resolve effective `(fg_hex, bg_hex)` for a cell, honoring `Modifier::REVERSED`.
fn cell_colors(cell: &ratatui::buffer::Cell, default_fg: &str, default_bg: &str) -> (String, String) {
    let fg = color_to_hex(cell.fg, default_fg);
    let bg = color_to_hex(cell.bg, default_bg);
    if cell.modifier.contains(Modifier::REVERSED) {
        (bg, fg)
    } else {
        (fg, bg)
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn is_vector_sym(sym: &str) -> bool {
    matches!(
        sym,
        "─" | "━"
            | "│"
            | "┃"
            | "╭"
            | "╮"
            | "╰"
            | "╯"
            | "┌"
            | "┐"
            | "└"
            | "┘"
            | "├"
            | "┤"
            | "┬"
            | "┴"
            | "┼"
            | "▎"
            | "█"
            | "▓"
            | "▒"
            | "░"
    )
}

#[allow(clippy::too_many_arguments)]
fn buffer_to_svg(
    buf: &Buffer,
    bg_hex: &str,
    fg_hex: &str,
    chrome_bg: &str,
    border_hex: &str,
    muted_hex: &str,
    accent_hex: &str,
    cursor: Option<(u16, u16)>,
    title: &str,
) -> String {
    let cols = buf.area.width as usize;
    let rows = buf.area.height as usize;

    let cell_w = 8.4f64;
    let cell_h = 19.0f64;
    let pad_x = 18.0f64;
    let pad_top = 40.0f64;
    let pad_bottom = 16.0f64;

    let inner_w = cols as f64 * cell_w;
    let inner_h = rows as f64 * cell_h;
    let svg_w = (inner_w + pad_x * 2.0).ceil() as usize;
    let svg_h = (inner_h + pad_top + pad_bottom).ceil() as usize;

    let mut s = String::with_capacity(160 * 1024);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">
  <defs>
    <clipPath id="win">
      <rect x="0" y="0" width="{svg_w}" height="{svg_h}" rx="12" ry="12"/>
    </clipPath>
  </defs>
  <g clip-path="url(#win)">
    <rect x="0" y="0" width="{svg_w}" height="{svg_h}" fill="{bg_hex}"/>
    <rect x="0" y="0" width="{svg_w}" height="32" fill="{chrome_bg}"/>
    <line x1="0" y1="32" x2="{svg_w}" y2="32" stroke="{border_hex}" stroke-width="1"/>
    <circle cx="20" cy="16" r="5" fill="#e06c75"/>
    <circle cx="38" cy="16" r="5" fill="#d9a962"/>
    <circle cx="56" cy="16" r="5" fill="#8cc265"/>
    <text x="{}" y="20" text-anchor="middle" fill="{muted_hex}" font-family="'JetBrainsMono Nerd Font','JetBrains Mono','Liberation Mono',monospace" font-size="11.5">{}</text>
"##,
        svg_w / 2,
        xml_escape(title),
    );

    // 1. Background rectangles grouped into contiguous horizontal runs
    for y in 0..rows {
        let py = pad_top + y as f64 * cell_h;
        let mut x = 0;
        while x < cols {
            let (_, bg) = cell_colors(&buf[(x as u16, y as u16)], fg_hex, bg_hex);
            let mut run = 1usize;
            while x + run < cols {
                let (_, next_bg) = cell_colors(&buf[((x + run) as u16, y as u16)], fg_hex, bg_hex);
                if next_bg == bg {
                    run += 1;
                } else {
                    break;
                }
            }
            if bg != bg_hex {
                let px = pad_x + x as f64 * cell_w;
                let rw = run as f64 * cell_w + 0.5;
                let _ = writeln!(
                    s,
                    r##"    <rect x="{px:.1}" y="{py:.1}" width="{rw:.1}" height="{:.1}" fill="{bg}"/>"##,
                    cell_h + 0.5
                );
            }
            x += run;
        }
    }

    // 2. Crisp vector strokes for box-drawing and gauge characters
    s.push_str("    <g stroke-linecap=\"square\" stroke-width=\"1.1\" fill=\"none\">\n");
    for y in 0..rows {
        let y0 = pad_top + y as f64 * cell_h;
        let ym = y0 + cell_h * 0.5;
        let y1 = y0 + cell_h;
        for x in 0..cols {
            let cell = &buf[(x as u16, y as u16)];
            let sym = cell.symbol();
            if !is_vector_sym(sym) {
                continue;
            }
            let (fg, _) = cell_colors(cell, fg_hex, bg_hex);
            let opacity_attr = if cell.modifier.contains(Modifier::DIM) {
                r#" opacity="0.65""#
            } else {
                ""
            };
            let x0 = pad_x + x as f64 * cell_w;
            let xm = x0 + cell_w * 0.5;
            let x1 = x0 + cell_w;
            match sym {
                "─" => {
                    let _ = writeln!(
                        s,
                        r##"      <line x1="{x0:.2}" y1="{ym:.2}" x2="{x1:.2}" y2="{ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "━" => {
                    let _ = writeln!(
                        s,
                        r##"      <line x1="{x0:.2}" y1="{ym:.2}" x2="{x1:.2}" y2="{ym:.2}" stroke="{fg}" stroke-width="2"{opacity_attr}/>"##
                    );
                }
                "│" => {
                    let _ = writeln!(
                        s,
                        r##"      <line x1="{xm:.2}" y1="{y0:.2}" x2="{xm:.2}" y2="{y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┃" => {
                    let _ = writeln!(
                        s,
                        r##"      <line x1="{xm:.2}" y1="{y0:.2}" x2="{xm:.2}" y2="{y1:.2}" stroke="{fg}" stroke-width="2"{opacity_attr}/>"##
                    );
                }
                "╭" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x1:.2} {ym:.2} Q {xm:.2} {ym:.2} {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "╮" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x0:.2} {ym:.2} Q {xm:.2} {ym:.2} {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "╰" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} Q {xm:.2} {ym:.2} {x1:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "╯" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} Q {xm:.2} {ym:.2} {x0:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┌" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x1:.2} {ym:.2} L {xm:.2} {ym:.2} L {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┐" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x0:.2} {ym:.2} L {xm:.2} {ym:.2} L {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "└" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {ym:.2} L {x1:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┘" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {ym:.2} L {x0:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "├" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {y1:.2} M {xm:.2} {ym:.2} L {x1:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┤" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {y1:.2} M {x0:.2} {ym:.2} L {xm:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┬" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x0:.2} {ym:.2} L {x1:.2} {ym:.2} M {xm:.2} {ym:.2} L {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┴" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x0:.2} {ym:.2} L {x1:.2} {ym:.2} M {xm:.2} {y0:.2} L {xm:.2} {ym:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "┼" => {
                    let _ = writeln!(
                        s,
                        r##"      <path d="M {x0:.2} {ym:.2} L {x1:.2} {ym:.2} M {xm:.2} {y0:.2} L {xm:.2} {y1:.2}" stroke="{fg}"{opacity_attr}/>"##
                    );
                }
                "▎" => {
                    let _ = writeln!(
                        s,
                        r##"      <rect x="{:.2}" y="{y0:.2}" width="2.4" height="{:.2}" fill="{fg}" stroke="none"{opacity_attr}/>"##,
                        x0 + 1.0,
                        cell_h + 0.2
                    );
                }
                "█" => {
                    let _ = writeln!(
                        s,
                        r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" stroke="none"/>"##,
                        y0 + 3.5,
                        cell_w + 0.3,
                        cell_h - 7.0
                    );
                }
                "▓" => {
                    let _ = writeln!(
                        s,
                        r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" fill-opacity="0.80" stroke="none"/>"##,
                        y0 + 3.5,
                        cell_w + 0.3,
                        cell_h - 7.0
                    );
                }
                "▒" => {
                    let _ = writeln!(
                        s,
                        r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" fill-opacity="0.48" stroke="none"/>"##,
                        y0 + 3.5,
                        cell_w + 0.3,
                        cell_h - 7.0
                    );
                }
                "░" => {
                    let _ = writeln!(
                        s,
                        r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" fill-opacity="0.24" stroke="none"/>"##,
                        y0 + 3.5,
                        cell_w + 0.3,
                        cell_h - 7.0
                    );
                }
                _ => {}
            }
        }
    }
    s.push_str("    </g>\n");

    // 3. Text runs grouped by matching foreground + modifiers.
    // Non-ASCII symbols are emitted individually so fallback glyph advances
    // can never shift subsequent ASCII columns out of the monospace grid.
    s.push_str(
        r##"    <g font-family="'JetBrainsMono Nerd Font','JetBrains Mono','DejaVu Sans Mono','Liberation Mono',monospace" font-size="14.0" xml:space="preserve">
"##,
    );
    for y in 0..rows {
        let baseline = pad_top + y as f64 * cell_h + 14.2;
        let mut x = 0;
        while x < cols {
            let cell = &buf[(x as u16, y as u16)];
            let sym = cell.symbol();
            if sym.trim().is_empty() || is_vector_sym(sym) {
                x += 1;
                continue;
            }
            let (fg, _) = cell_colors(cell, fg_hex, bg_hex);
            let bold = cell.modifier.contains(Modifier::BOLD);
            let italic = cell.modifier.contains(Modifier::ITALIC);
            let dim = cell.modifier.contains(Modifier::DIM);
            let underlined = cell.modifier.contains(Modifier::UNDERLINED);
            let px = pad_x + x as f64 * cell_w;

            let mut run_text = String::from(sym);
            let mut run_cols = 1usize;
            let ascii_run = sym.is_ascii();
            if ascii_run {
                while x + run_cols < cols {
                    let next = &buf[((x + run_cols) as u16, y as u16)];
                    let nsym = next.symbol();
                    if nsym.is_empty() {
                        run_cols += 1;
                        continue;
                    }
                    let (nfg, _) = cell_colors(next, fg_hex, bg_hex);
                    if nsym.is_ascii()
                        && !is_vector_sym(nsym)
                        && !nsym.chars().all(|c| c == ' ')
                        && nfg == fg
                        && next.modifier.contains(Modifier::BOLD) == bold
                        && next.modifier.contains(Modifier::ITALIC) == italic
                        && next.modifier.contains(Modifier::DIM) == dim
                        && next.modifier.contains(Modifier::UNDERLINED) == underlined
                    {
                        run_text.push_str(nsym);
                        run_cols += 1;
                    } else {
                        break;
                    }
                }
            }

            let weight = if bold { r#" font-weight="700""# } else { "" };
            let style = if italic { r#" font-style="italic""# } else { "" };
            let opacity = if dim { r#" fill-opacity="0.65""# } else { "" };
            let deco = if underlined {
                r#" text-decoration="underline""#
            } else {
                ""
            };
            let _ = writeln!(
                s,
                r##"      <text x="{px:.1}" y="{baseline:.1}" fill="{fg}"{weight}{style}{opacity}{deco}>{}</text>"##,
                xml_escape(&run_text)
            );
            x += run_cols;
        }
    }
    s.push_str("    </g>\n");

    // 4. Optional live terminal beam cursor inside the composer
    if let Some((cx, cy)) = cursor {
        if (cx as usize) < cols && (cy as usize) < rows {
            let px = pad_x + cx as f64 * cell_w;
            let py = pad_top + cy as f64 * cell_h + 2.0;
            let _ = writeln!(
                s,
                r##"    <rect x="{px:.1}" y="{py:.1}" width="2.0" height="{:.1}" fill="{accent_hex}" rx="0.8"/>"##,
                cell_h - 4.0
            );
        }
    }

    s.push_str("  </g>\n");
    let _ = write!(
        s,
        r##"  <rect x="0.5" y="0.5" width="{}" height="{}" rx="12" ry="12" fill="none" stroke="{border_hex}" stroke-width="1"/>
</svg>
"##,
        svg_w - 1,
        svg_h - 1
    );
    s
}

struct Recorder {
    out_dir: PathBuf,
    width: u16,
    height: u16,
    title: String,
    frames: Vec<(String, f32)>,
}

impl Recorder {
    fn new(out_dir: PathBuf, width: u16, height: u16, title: &str) -> Self {
        fs::create_dir_all(&out_dir).expect("create output dir");
        Self {
            out_dir,
            width,
            height,
            title: title.to_string(),
            frames: Vec::new(),
        }
    }

    fn snap(&mut self, fs: &Fullscreen, show_cursor: bool, duration_secs: f32) {
        let backend = TestBackend::new(self.width, self.height);
        let mut term = Terminal::new(backend).expect("test terminal");
        term.draw(|f| {
            let mut st = fs.state.lock();
            render_frame(&mut st, f);
        })
        .expect("draw frame");

        let cursor = if show_cursor {
            let st = fs.state.lock();
            let overlay_open = st.modal.is_some()
                || st.config_panel.is_some()
                || st.resume_modal.is_some()
                || st.update_modal_open
                || st.quit_confirm;
            if !overlay_open && !st.busy && !st.active_streaming() {
                term.get_cursor_position().ok().map(|p| (p.x, p.y))
            } else {
                None
            }
        } else {
            None
        };

        let p = fs.state.lock().omp_theme;
        let bg_hex = color_to_hex(p.bg, "#111318");
        let fg_hex = color_to_hex(p.text, "#e2e6f0");
        let chrome_bg = color_to_hex(p.surface_bg, "#171a22");
        let border_hex = color_to_hex(p.border, "#2a2f3d");
        let muted_hex = color_to_hex(p.muted, "#8890a4");
        let accent_hex = color_to_hex(p.accent, "#7aa2f7");

        let svg = buffer_to_svg(
            term.backend().buffer(),
            &bg_hex,
            &fg_hex,
            &chrome_bg,
            &border_hex,
            &muted_hex,
            &accent_hex,
            cursor,
            &self.title,
        );

        let idx = self.frames.len() + 1;
        let stem = format!("frame-{idx:03}");
        fs::write(self.out_dir.join(format!("{stem}.svg")), svg).expect("write svg");
        self.frames.push((stem, duration_secs));
    }

    fn write_manifest(&self) -> PathBuf {
        let manifest_path = self.out_dir.join("frames.txt");
        let mut out = String::new();
        for (stem, dur) in &self.frames {
            let _ = writeln!(out, "file '{stem}.png'");
            let _ = writeln!(out, "duration {dur:.3}");
        }
        // ffmpeg concat demuxer requires repeating the final file without a duration
        // so the preceding duration is honored on the last frame.
        if let Some((last_stem, _)) = self.frames.last() {
            let _ = writeln!(out, "file '{last_stem}.png'");
        }
        fs::write(&manifest_path, out).expect("write frames.txt");
        manifest_path
    }

    fn out_dir(&self) -> &Path {
        &self.out_dir
    }
}

fn base_values(theme: &str) -> ConfigValues {
    ConfigValues {
        provider: "ollama".into(),
        base_url: "http://localhost:11434/v1".into(),
        model: "mimo-v2.6:latest".into(),
        context_window: 32_768,
        api_key: String::new(),
        theme: theme.into(),
        auto_approve: false,
        thinking_budget: 1024,
        web_browse: false,
        shell_persist: true,
        allow_outside_paths: true,
        check_updates: true,
    }
}

fn set_input(fs: &Fullscreen, text: &str) {
    let mut st = fs.state.lock();
    st.input = text.to_string();
    st.input_cursor = st.input.len();
}

fn main() {
    let out_dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/itsy-preview".into()),
    );
    let (w, h) = (110, 32);
    let mut rec = Recorder::new(out_dir, w, h, "itsy · ~/projects/itsy");

    let fs = Fullscreen::with_theme_name("tokyo-night");
    fs.set_provider("ollama");
    fs.set_model("mimo-v2.6:latest");
    fs.set_context_window(32_768);
    fs.set_token_count(0, 0);
    fs.set_git_branch(Some("main".into()));
    fs.state.lock().cwd = PathBuf::from("/home/dev/projects/itsy");

    // ── Scene 1: Welcome canvas + typing prompt ─────────────────────────────
    rec.snap(&fs, true, 0.75);
    let prompt = "Retry transient 5xx responses in model_client.rs and run the unit tests";
    let type_steps = [8, 16, 25, 34, 44, 54, 63, prompt.len()];
    for (i, end) in type_steps.iter().enumerate() {
        set_input(&fs, &prompt[..*end]);
        let dur = if i + 1 == type_steps.len() { 0.45 } else { 0.11 };
        rec.snap(&fs, true, dur);
    }

    // ── Scene 2: Live thinking spinner + Ctrl+T expanded reasoning peek ─────
    set_input(&fs, "");
    fs.add_chat(ChatRole::User, prompt);
    fs.set_busy(true);
    fs.set_status("thinking…");
    fs.set_token_count(2_840, 90);
    fs.stream_thinking_token("Inspecting chat_completion retry logic in crates/itsy/src/model_client.rs.");
    rec.snap(&fs, false, 0.24);

    fs.stream_thinking_token(
        "\nOnly 429 is retried right now — extend retryable check to 5xx with backoff, then verify with cargo test.",
    );
    fs.set_token_count(3_420, 210);
    rec.snap(&fs, false, 0.26);

    // Toggle Ctrl+T to show expanded thinking, then collapse back cleanly
    fs.set_show_thinking(true);
    rec.snap(&fs, false, 1.05);
    fs.set_show_thinking(false);
    rec.snap(&fs, false, 0.28);

    // ── Scene 3: Live tool calls, inline diff, and running tests ────────────
    fs.set_status("running read_file…");
    fs.add_tool("read_file", "running", "crates/itsy/src/model_client.rs");
    rec.snap(&fs, false, 0.24);

    fs.finish_tool("read_file", "ok", "crates/itsy/src/model_client.rs (4ms)");
    fs.set_token_count(5_180, 310);
    fs.set_status("patching model_client.rs…");
    fs.add_tool("read_and_patch", "running", "crates/itsy/src/model_client.rs:214");
    rec.snap(&fs, false, 0.26);

    fs.finish_tool(
        "read_and_patch",
        "ok",
        "crates/itsy/src/model_client.rs:214 (11ms)",
    );
    fs.add_diff(
        "crates/itsy/src/model_client.rs",
        "let retryable = status == StatusCode::TOO_MANY_REQUESTS;",
        "let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();",
        214,
    );
    fs.set_token_count(6_420, 440);
    fs.set_compressed_tokens(2_100);
    fs.set_status("applied patch");
    rec.snap(&fs, false, 0.70);

    // Animated spinner while cargo test executes
    fs.set_status("running bash…");
    fs.add_tool("bash", "running", "cargo test model_client");
    for _ in 0..3 {
        rec.snap(&fs, false, 0.20);
    }

    fs.finish_tool("bash", "ok", "cargo test model_client (1.4s · 18 passed)");
    fs.set_token_count(7_940, 620);
    rec.snap(&fs, false, 0.45);

    // ── Scene 4: Streaming Markdown + syntax-highlighted Rust snippet ───────
    fs.set_status("responding…");
    let reply_chunks = [
        "Updated `chat_completion` to retry both `429` and `5xx` ",
        "responses with backoff, and verified all **18 tests** in `model_client` pass.\n\n",
        "```rust\nif status == StatusCode::TOO_MANY_REQUESTS ",
        "|| status.is_server_error() {\n",
        "    sleep_backoff(attempt).await;\n}\n```",
    ];
    for chunk in reply_chunks {
        fs.stream_token(chunk);
        rec.snap(&fs, false, 0.14);
    }
    fs.end_stream();
    fs.set_busy(false);
    fs.set_status("");
    fs.set_token_count(8_120, 740);
    rec.snap(&fs, true, 1.50);

    // ── Scene 5: Inline `/` slash-command palette ───────────────────────────
    {
        let mut st = fs.state.lock();
        st.input = "/".into();
        st.input_cursor = 1;
        st.palette_open = true;
        st.palette_selection = 0;
    }
    rec.snap(&fs, true, 0.45);

    {
        let mut st = fs.state.lock();
        st.input = "/co".into();
        st.input_cursor = 3;
        st.palette_selection = 0;
    }
    rec.snap(&fs, true, 0.35);

    {
        let mut st = fs.state.lock();
        st.palette_selection = 1;
    }
    rec.snap(&fs, true, 0.40);

    {
        let mut st = fs.state.lock();
        st.palette_selection = 0;
    }
    rec.snap(&fs, true, 0.35);

    // ── Scene 6: Interactive `/resume` saved-session picker ─────────────────
    {
        let mut st = fs.state.lock();
        st.input.clear();
        st.input_cursor = 0;
        st.palette_open = false;
    }
    fs.open_resume_modal(vec![
        ResumeItem {
            id: "20261210-114201".into(),
            title: "Retry transient 5xx responses in model_client.rs".into(),
            msg_count: 8,
            model: Some("mimo-v2.6:latest".into()),
            age: "just now".into(),
            active: true,
        },
        ResumeItem {
            id: "20261210-091522".into(),
            title: "Audit persistent shell timeout cleanup".into(),
            msg_count: 14,
            model: Some("mimo-v2.6:latest".into()),
            age: "2h ago".into(),
            active: false,
        },
        ResumeItem {
            id: "20261209-184011".into(),
            title: "Add tree-sitter symbol queries for Go and Rust".into(),
            msg_count: 22,
            model: Some("qwen3:14b".into()),
            age: "1d ago".into(),
            active: false,
        },
        ResumeItem {
            id: "20261208-142005".into(),
            title: "Verify WCAG contrast ratios across TUI themes".into(),
            msg_count: 11,
            model: Some("mimo-v2.6:latest".into()),
            age: "2d ago".into(),
            active: false,
        },
    ]);
    rec.snap(&fs, false, 0.55);

    {
        let mut st = fs.state.lock();
        if let Some(rm) = st.resume_modal.as_mut() {
            rm.move_down(1, 8);
        }
    }
    rec.snap(&fs, false, 0.35);

    {
        let mut st = fs.state.lock();
        if let Some(rm) = st.resume_modal.as_mut() {
            rm.move_down(1, 8);
        }
    }
    rec.snap(&fs, false, 0.70);

    fs.close_resume_modal();

    // ── Scene 7: Settings & Quick Setup + Live Theme Switching ──────────────
    fs.open_config_panel(
        base_values("tokyo-night"),
        vec!["mimo-v2.6:latest".into(), "qwen3:14b".into()],
    );
    {
        let mut st = fs.state.lock();
        if let Some(panel) = st.config_panel.as_mut() {
            panel.notice = Some("Auto-detected local Ollama (2 models · 32k context)".into());
        }
    }
    rec.snap(&fs, false, 0.85);

    // Move selection to row 5 ("Theme") and preview built-in palettes live
    {
        let mut st = fs.state.lock();
        if let Some(panel) = st.config_panel.as_mut() {
            panel.selected = 5;
        }
    }
    rec.snap(&fs, false, 0.45);

    for (theme_name, dur) in [
        ("catppuccin-mocha", 0.95f32),
        ("rose-pine", 0.95f32),
        ("gruvbox-dark", 0.95f32),
        ("dracula", 0.95f32),
        ("tokyo-night", 1.05f32),
    ] {
        fs.set_theme_name(theme_name);
        {
            let mut st = fs.state.lock();
            if let Some(panel) = st.config_panel.as_mut() {
                panel.values.theme = theme_name.to_string();
                panel.dirty = theme_name != "tokyo-night";
            }
        }
        rec.snap(&fs, false, dur);
    }

    let manifest = rec.write_manifest();
    println!(
        "Wrote {} SVG preview frames + manifest to {} ({})",
        rec.frames.len(),
        rec.out_dir().display(),
        manifest.display()
    );
}
