//! Renders authentic SVG frames of the real fullscreen TUI (`TestBackend`)
//! for generating `assets/itsy-preview.gif`.
//!
//! Run:
//!   cargo run --example render_preview -- /tmp/itsy-preview

use std::env;
use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier};
use ratatui::Terminal;

use itsy::fullscreen::{render_frame, ChatRole, Fullscreen};
use itsy::fullscreen_widgets::config_panel::ConfigValues;
use itsy::providers_detect::DetectedServer;

fn color_to_hex(c: Color, default_hex: &str) -> String {
    match c {
        Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
        Color::Reset => default_hex.to_string(),
        Color::Black => "#111318".into(),
        Color::Red => "#e06c75".into(),
        Color::Green => "#8cc265".into(),
        Color::Yellow => "#d9a962".into(),
        Color::Blue => "#7aa2f7".into(),
        Color::Magenta => "#bb9af7".into(),
        Color::Cyan => "#7dcfff".into(),
        Color::Gray => "#a9b1d6".into(),
        Color::DarkGray => "#565d70".into(),
        Color::White => "#e2e6f0".into(),
        Color::Indexed(0) => "#171a22".into(),
        Color::Indexed(1) => "#e06c75".into(),
        Color::Indexed(2) => "#8cc265".into(),
        Color::Indexed(3) => "#d9a962".into(),
        Color::Indexed(4) => "#7aa2f7".into(),
        Color::Indexed(5) => "#bb9af7".into(),
        Color::Indexed(6) => "#7dcfff".into(),
        Color::Indexed(7) => "#e2e6f0".into(),
        Color::Indexed(8) => "#565d70".into(),
        _ => default_hex.to_string(),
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

fn buffer_to_svg(
    buf: &Buffer,
    bg_hex: &str,
    fg_hex: &str,
    chrome_bg: &str,
    border_hex: &str,
    muted_hex: &str,
    title: &str,
) -> String {
    let cols = buf.area.width as usize;
    let rows = buf.area.height as usize;

    let cell_w = 8.1f64;
    let cell_h = 18.0f64;
    let pad_x = 18.0f64;
    let pad_top = 40.0f64;
    let pad_bottom = 16.0f64;

    let inner_w = cols as f64 * cell_w;
    let inner_h = rows as f64 * cell_h;
    let svg_w = (inner_w + pad_x * 2.0).ceil() as usize;
    let svg_h = (inner_h + pad_top + pad_bottom).ceil() as usize;

    let mut s = String::with_capacity(128 * 1024);
    s.push_str(&format!(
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
    <circle cx="20" cy="16" r="5" fill="#e06c75" fill-opacity="0.85"/>
    <circle cx="38" cy="16" r="5" fill="#d9a962" fill-opacity="0.85"/>
    <circle cx="56" cy="16" r="5" fill="#8cc265" fill-opacity="0.85"/>
    <text x="{}" y="20" text-anchor="middle" fill="{muted_hex}" font-family="'JetBrains Mono','DejaVu Sans Mono',monospace" font-size="11.5">{}</text>
"##,
        svg_w / 2,
        xml_escape(title),
    ));

    // 1. Background rectangles per cell run
    for y in 0..rows {
        let py = pad_top + y as f64 * cell_h;
        let mut x = 0;
        while x < cols {
            let cell = &buf[(x as u16, y as u16)];
            let bg = color_to_hex(cell.bg, bg_hex);
            let mut run = 1usize;
            while x + run < cols && color_to_hex(buf[((x + run) as u16, y as u16)].bg, bg_hex) == bg {
                run += 1;
            }
            if bg != bg_hex {
                let px = pad_x + x as f64 * cell_w;
                let rw = run as f64 * cell_w + 0.4;
                s.push_str(&format!(
                    r##"    <rect x="{px:.1}" y="{py:.1}" width="{rw:.1}" height="{:.1}" fill="{bg}"/>
"##,
                    cell_h + 0.4
                ));
            }
            x += run;
        }
    }

    // 2. Crisp vector strokes for box-drawing characters
    let is_vector_sym = |sym: &str| {
        matches!(
            sym,
            "─" | "│" | "╭" | "╮" | "╰" | "╯" | "┌" | "┐" | "└" | "┘" | "█" | "░" | "▒" | "▓" | "┃"
        )
    };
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
            let fg = color_to_hex(cell.fg, fg_hex);
            let x0 = pad_x + x as f64 * cell_w;
            let xm = x0 + cell_w * 0.5;
            let x1 = x0 + cell_w;
            match sym {
                "─" => s.push_str(&format!(
                    r##"      <line x1="{x0:.2}" y1="{ym:.2}" x2="{x1:.2}" y2="{ym:.2}" stroke="{fg}"/>
"##
                )),
                "│" => s.push_str(&format!(
                    r##"      <line x1="{xm:.2}" y1="{y0:.2}" x2="{xm:.2}" y2="{y1:.2}" stroke="{fg}"/>
"##
                )),
                "┃" => s.push_str(&format!(
                    r##"      <line x1="{xm:.2}" y1="{y0:.2}" x2="{xm:.2}" y2="{y1:.2}" stroke="{fg}" stroke-width="2"/>
"##
                )),
                "╭" => s.push_str(&format!(
                    r##"      <path d="M {x1:.2} {ym:.2} Q {xm:.2} {ym:.2} {xm:.2} {y1:.2}" stroke="{fg}"/>
"##
                )),
                "╮" => s.push_str(&format!(
                    r##"      <path d="M {x0:.2} {ym:.2} Q {xm:.2} {ym:.2} {xm:.2} {y1:.2}" stroke="{fg}"/>
"##
                )),
                "╰" => s.push_str(&format!(
                    r##"      <path d="M {xm:.2} {y0:.2} Q {xm:.2} {ym:.2} {x1:.2} {ym:.2}" stroke="{fg}"/>
"##
                )),
                "╯" => s.push_str(&format!(
                    r##"      <path d="M {xm:.2} {y0:.2} Q {xm:.2} {ym:.2} {x0:.2} {ym:.2}" stroke="{fg}"/>
"##
                )),
                "┌" => s.push_str(&format!(
                    r##"      <path d="M {x1:.2} {ym:.2} L {xm:.2} {ym:.2} L {xm:.2} {y1:.2}" stroke="{fg}"/>
"##
                )),
                "┐" => s.push_str(&format!(
                    r##"      <path d="M {x0:.2} {ym:.2} L {xm:.2} {ym:.2} L {xm:.2} {y1:.2}" stroke="{fg}"/>
"##
                )),
                "└" => s.push_str(&format!(
                    r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {ym:.2} L {x1:.2} {ym:.2}" stroke="{fg}"/>
"##
                )),
                "┘" => s.push_str(&format!(
                    r##"      <path d="M {xm:.2} {y0:.2} L {xm:.2} {ym:.2} L {x0:.2} {ym:.2}" stroke="{fg}"/>
"##
                )),
                "█" => s.push_str(&format!(
                    r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" stroke="none"/>
"##,
                    y0 + 3.0,
                    cell_w + 0.3,
                    cell_h - 6.0
                )),
                "░" | "▒" | "▓" => s.push_str(&format!(
                    r##"      <rect x="{x0:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{fg}" fill-opacity="0.22" stroke="none"/>
"##,
                    y0 + 3.0,
                    cell_w + 0.3,
                    cell_h - 6.0
                )),
                _ => {}
            }
        }
    }
    s.push_str("    </g>\n");

    // 3. Text runs grouped by matching foreground + modifiers
    s.push_str(r##"    <g font-family="'JetBrains Mono','Fira Code','DejaVu Sans Mono','Liberation Mono',monospace" font-size="13.5" xml:space="preserve">
"##);
    for y in 0..rows {
        let baseline = pad_top + y as f64 * cell_h + 13.5;
        let mut x = 0;
        while x < cols {
            let cell = &buf[(x as u16, y as u16)];
            let sym = cell.symbol();
            if sym.trim().is_empty() || is_vector_sym(sym) {
                x += 1;
                continue;
            }
            let fg = color_to_hex(cell.fg, fg_hex);
            let bold = cell.modifier.contains(Modifier::BOLD);
            let italic = cell.modifier.contains(Modifier::ITALIC);
            let px = pad_x + x as f64 * cell_w;

            let mut run_text = String::from(sym);
            let mut run_cols = 1usize;
            while x + run_cols < cols {
                let next = &buf[((x + run_cols) as u16, y as u16)];
                let nsym = next.symbol();
                if nsym.is_empty() {
                    run_cols += 1;
                    continue;
                }
                if !is_vector_sym(nsym)
                    && color_to_hex(next.fg, fg_hex) == fg
                    && next.modifier.contains(Modifier::BOLD) == bold
                    && next.modifier.contains(Modifier::ITALIC) == italic
                    && !nsym.chars().all(|c| c == ' ')
                {
                    run_text.push_str(nsym);
                    run_cols += 1;
                } else {
                    break;
                }
            }

            let weight = if bold { r#" font-weight="700""# } else { "" };
            let style = if italic { r#" font-style="italic""# } else { "" };
            s.push_str(&format!(
                r##"      <text x="{px:.1}" y="{baseline:.1}" fill="{fg}"{weight}{style}>{}</text>
"##,
                xml_escape(&run_text)
            ));
            x += run_cols;
        }
    }
    s.push_str("    </g>\n  </g>\n");
    s.push_str(&format!(
        r##"  <rect x="0.5" y="0.5" width="{}" height="{}" rx="12" ry="12" fill="none" stroke="{border_hex}" stroke-width="1"/>
</svg>
"##,
        svg_w - 1,
        svg_h - 1
    ));
    s
}

fn render_svg(fs: &Fullscreen, width: u16, height: u16, title: &str) -> String {
    let backend = TestBackend::new(width, height);
    let mut term = Terminal::new(backend).expect("test terminal");
    term.draw(|f| {
        let mut st = fs.state.lock();
        render_frame(&mut st, f);
    })
    .expect("draw frame");
    let p = fs.state.lock().omp_theme;
    let bg_hex = color_to_hex(p.bg, "#111318");
    let fg_hex = color_to_hex(p.text, "#e2e6f0");
    let chrome_bg = color_to_hex(p.surface_bg, "#171a22");
    let border_hex = color_to_hex(p.border, "#2a2f3d");
    let muted_hex = color_to_hex(p.muted, "#8890a4");
    buffer_to_svg(
        term.backend().buffer(),
        &bg_hex,
        &fg_hex,
        &chrome_bg,
        &border_hex,
        &muted_hex,
        title,
    )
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

fn main() {
    let out_dir = PathBuf::from(env::args().nth(1).unwrap_or_else(|| "/tmp/itsy-preview".into()));
    fs::create_dir_all(&out_dir).expect("create output dir");
    let (w, h) = (108, 30);

    // Frame 1: Clean active coding session
    let fs_chat = Fullscreen::with_theme_name("tokyo-night");
    fs_chat.set_provider("ollama");
    fs_chat.set_model("mimo-v2.6:latest");
    fs_chat.set_context_window(32_768);
    fs_chat.set_token_count(7_840, 620);
    fs_chat.set_git_branch(Some("main".into()));
    fs_chat.state.lock().cwd = PathBuf::from("/home/dev/projects/itsy");

    fs_chat.add_chat(ChatRole::User, "Retry transient 5xx responses in model_client.rs and run the unit tests");
    fs_chat.add_thinking("Checking chat_completion retry loop in crates/itsy/src/model_client.rs");
    fs_chat.add_tool("read_file", "ok", "crates/itsy/src/model_client.rs (4ms)");
    fs_chat.add_tool("patch", "ok", "crates/itsy/src/model_client.rs:214 (11ms)");
    fs_chat.add_diff(
        "crates/itsy/src/model_client.rs",
        "let retryable = status == StatusCode::TOO_MANY_REQUESTS;",
        "let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();",
        214,
    );
    fs_chat.add_tool("bash", "ok", "cargo test model_client (1.8s · 18 passed)");
    fs_chat.add_chat(
        ChatRole::Assistant,
        "Updated `chat_completion` to retry both `429` and `5xx` responses with backoff, and verified all 18 tests in `model_client` pass.\n\n```rust\nif status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {\n    sleep_backoff(attempt).await;\n}\n```",
    );
    fs::write(
        out_dir.join("01-chat.svg"),
        render_svg(&fs_chat, w, h, "itsy · ~/projects/itsy"),
    )
    .unwrap();

    // Frame 2: Clean inline `/` slash palette
    {
        let mut st = fs_chat.state.lock();
        st.input = "/co".into();
        st.input_cursor = 3;
        st.palette_open = true;
        st.palette_selection = 0;
    }
    fs::write(
        out_dir.join("02-palette.svg"),
        render_svg(&fs_chat, w, h, "itsy · ~/projects/itsy"),
    )
    .unwrap();

    // Frame 3: First-run Quick Setup popup with auto-detected local Ollama
    let fs_setup = Fullscreen::with_theme_name("tokyo-night");
    fs_setup.set_provider("ollama");
    fs_setup.set_model("mimo-v2.6:latest");
    fs_setup.set_context_window(32_768);
    fs_setup.set_git_branch(Some("main".into()));
    fs_setup.state.lock().cwd = PathBuf::from("/home/dev/projects/itsy");
    fs_setup.open_setup_panel(base_values("tokyo-night"), Vec::new());
    fs_setup.apply_detected_servers_to_panel(&[DetectedServer {
        preset_id: "ollama",
        label: "Ollama",
        base_url: "http://localhost:11434/v1".into(),
        models: vec!["mimo-v2.6:latest".into(), "qwen3:8b".into()],
        active_context_window: Some(32_768),
    }]);
    fs::write(
        out_dir.join("03-setup.svg"),
        render_svg(&fs_setup, w, h, "itsy · ~/projects/itsy"),
    )
    .unwrap();

    println!("Wrote 3 SVG preview frames to {}", out_dir.display());
}
