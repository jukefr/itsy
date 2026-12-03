//! Lightweight Ratatui Markdown renderer for assistant replies.
//!
//! Turns assistant Markdown (headings, fenced code blocks, blockquotes,
//! bulleted/numbered lists, bold, italic, and inline code) into styled
//! `ratatui::text::Line<'static>` values using the active [`Theme`].

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::theme::Theme;

/// Render a Markdown string into styled Ratatui lines with an optional left
/// margin prefix on every emitted line.
pub fn render_markdown_lines(text: &str, theme: &Theme, indent: &str) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();

    for raw in text.split('\n') {
        let trimmed = raw.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                in_code = true;
                code_lang = rest.trim().to_string();
                let label = if code_lang.is_empty() {
                    "code".to_string()
                } else {
                    code_lang.clone()
                };
                out.push(Line::from(vec![
                    Span::raw(indent.to_string()),
                    Span::styled("╭─ ", Style::default().fg(theme.md_code_block_border)),
                    Span::styled(
                        format!("{label} "),
                        Style::default()
                            .fg(theme.md_code)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        "──────────────────────────────",
                        Style::default().fg(theme.md_code_block_border),
                    ),
                ]));
            } else {
                in_code = false;
                code_lang.clear();
                out.push(Line::from(vec![
                    Span::raw(indent.to_string()),
                    Span::styled(
                        "╰────────────────────────────────────────",
                        Style::default().fg(theme.md_code_block_border),
                    ),
                ]));
            }
            continue;
        }

        if in_code {
            out.push(Line::from(vec![
                Span::raw(indent.to_string()),
                Span::styled("│ ", Style::default().fg(theme.md_code_block_border)),
                Span::styled(
                    raw.to_string(),
                    Style::default()
                        .fg(theme.md_code_block)
                        .bg(theme.surface_bg),
                ),
            ]));
            continue;
        }

        if trimmed.is_empty() {
            out.push(Line::from(""));
            continue;
        }

        // Horizontal rule
        if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            out.push(Line::from(vec![
                Span::raw(indent.to_string()),
                Span::styled(
                    "────────────────────────────────────────────",
                    Style::default().fg(theme.md_hr),
                ),
            ]));
            continue;
        }

        // Headings (#, ##, ###)
        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            out.push(Line::from(vec![
                Span::raw(indent.to_string()),
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .fg(theme.md_heading)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            continue;
        }

        // Blockquotes (> ...)
        if let Some(q) = trimmed.strip_prefix("> ") {
            let mut spans = vec![
                Span::raw(indent.to_string()),
                Span::styled("▎ ", Style::default().fg(theme.md_quote_border)),
            ];
            spans.extend(parse_inline_spans(
                q,
                Style::default()
                    .fg(theme.md_quote)
                    .add_modifier(Modifier::ITALIC),
                theme,
            ));
            out.push(Line::from(spans));
            continue;
        }

        // Unordered list items (- / *)
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let leading_spaces = raw.len().saturating_sub(trimmed.len());
            let pad = " ".repeat(leading_spaces);
            let mut spans = vec![
                Span::raw(format!("{indent}{pad}")),
                Span::styled("• ", Style::default().fg(theme.md_list_bullet)),
            ];
            spans.extend(parse_inline_spans(item, Style::default().fg(theme.text), theme));
            out.push(Line::from(spans));
            continue;
        }

        // Regular paragraph line with inline styling.
        let mut spans = vec![Span::raw(indent.to_string())];
        spans.extend(parse_inline_spans(raw, Style::default().fg(theme.text), theme));
        out.push(Line::from(spans));
    }

    // Close unclosed code fence gracefully during streaming.
    if in_code {
        out.push(Line::from(vec![
            Span::raw(indent.to_string()),
            Span::styled(
                "╰─ (streaming…)",
                Style::default().fg(theme.md_code_block_border),
            ),
        ]));
    }

    out
}

/// Parse inline Markdown (`code`, **bold**) safely on UTF-8 boundaries.
fn parse_inline_spans(line: &str, base: Style, theme: &Theme) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;

    while !rest.is_empty() {
        let next_tick = rest.find('`');
        let next_bold = rest.find("**");

        let next_special = match (next_tick, next_bold) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let Some(pos) = next_special else {
            spans.push(Span::styled(rest.to_string(), base));
            break;
        };

        if pos > 0 {
            spans.push(Span::styled(rest[..pos].to_string(), base));
            rest = &rest[pos..];
            continue;
        }

        if let Some(after) = rest.strip_prefix('`') {
            if let Some(end) = after.find('`') {
                let code = &after[..end];
                spans.push(Span::styled(
                    format!(" {code} "),
                    Style::default()
                        .fg(theme.md_code)
                        .bg(theme.surface_bg),
                ));
                rest = &after[end + 1..];
                continue;
            }
            spans.push(Span::styled("`".to_string(), base));
            rest = after;
            continue;
        }

        if let Some(after) = rest.strip_prefix("**") {
            if let Some(end) = after.find("**") {
                let bold_text = &after[..end];
                spans.push(Span::styled(
                    bold_text.to_string(),
                    base.add_modifier(Modifier::BOLD),
                ));
                rest = &after[end + 2..];
                continue;
            }
            spans.push(Span::styled("**".to_string(), base));
            rest = after;
            continue;
        }
    }

    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_headings_code_blocks_and_inline_tokens() {
        let t = Theme::tokyo_night();
        let md = "# Title\n\nUse `cargo test` with **care**.\n\n```rust\nfn main() {}\n```\n- item one";
        let lines = render_markdown_lines(md, &t, "  ");
        let text: String = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("Title"));
        assert!(text.contains("cargo test"));
        assert!(text.contains("care"));
        assert!(text.contains("rust"));
        assert!(text.contains("fn main() {}"));
        assert!(text.contains("• item one"));
    }

    #[test]
    fn handles_unclosed_code_fence_while_streaming() {
        let t = Theme::tokyo_night();
        let lines = render_markdown_lines("```py\nprint('hi')", &t, "  ");
        let text: String = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("print('hi')"));
        assert!(text.contains("streaming"));
    }
}
