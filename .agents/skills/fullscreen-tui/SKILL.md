---
name: fullscreen-tui
description: >-
  Modify or debug itsy's Ratatui fullscreen TUI, widgets, themes, overlays,
  keyboard handling, or preview GIF. Use whenever editing
  `crates/itsy/src/fullscreen.rs`, `crates/itsy/src/fullscreen_widgets/`,
  `crates/itsy/examples/render_preview.rs`, or `assets/itsy-preview.gif`.
---

# Fullscreen TUI and Widgets

Maintain `itsy`'s Ratatui fullscreen TUI with clean terminal state, readable contrast across all themes, and zero raw stderr bleed-through.

## Subsystem Map
- Core event loop, layout, viewport scrolling, and frame rendering: `crates/itsy/src/fullscreen.rs` (`Fullscreen`, `render_frame`).
- Widgets (`crates/itsy/src/fullscreen_widgets/mod.rs`):
  - `crates/itsy/src/fullscreen_widgets/theme.rs` — 8 built-in `Theme` presets (`THEME_NAMES`) and WCAG contrast tests.
  - `crates/itsy/src/fullscreen_widgets/config_panel.rs` — `Ctrl+,` / `/config` modal.
  - `crates/itsy/src/fullscreen_widgets/slash_overlay.rs` — inline `/` and `Ctrl+P` slash palette.
  - `crates/itsy/src/fullscreen_widgets/markdown.rs` — Markdown and diff rendering.
  - `crates/itsy/src/fullscreen_widgets/output_block.rs` — tool output blocks and status badges.
  - `crates/itsy/src/fullscreen_widgets/status_line.rs` — footer status bar and context occupancy gauge.
  - `crates/itsy/src/fullscreen_widgets/todo.rs` — active todo tracker widget.
  - `crates/itsy/src/fullscreen_widgets/symbols.rs` — Unicode/ASCII glyph sets.

## Conventions
1. **WCAG contrast on all themes**: Any color token or selection-row edit in `crates/itsy/src/fullscreen_widgets/theme.rs` must keep `overlay_themes_maintain_high_contrast_on_selected_rows` passing (including `adaptive` and `minimal` themes).
2. **Terminal hygiene**: Never write raw `eprintln!` or `println!` during fullscreen rendering; route diagnostics through `runtime::logger::debug`. Keep footer status usable at 80 columns.
3. **Preview media (when TUI visuals change significantly)**: Regenerate frames with the `TestBackend` preview example (`crates/itsy/examples/render_preview.rs`) before rebuilding `assets/itsy-preview.gif`:
   ```bash
   cargo run --example render_preview -- /tmp/itsy-preview
   ```

## Verification
- `cargo test -p itsy fullscreen`
- `cargo test -p itsy theme`
- `cargo test -p itsy config_panel`
- `cargo clippy --workspace --all-targets -- -D warnings`
