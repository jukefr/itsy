---
name: add-tool
description: >-
  Add, modify, or remove an agent tool in itsy. Use whenever editing tool JSON
  schemas in `crates/itsy/src/tools.rs`, tool dispatch in
  `crates/itsy/src/executor.rs`, or tool routing categories in
  `crates/itsy/src/runtime/tool_router.rs` and
  `crates/itsy/src/runtime/two_stage_router.rs`.
---

# Adding or Modifying an Agent Tool

Wire every built-in agent tool across schema definition, async execution, routing categories, and loop/mutation tracking so both direct and two-stage routing expose it consistently.

## Steps
1. **Define the schema**: Add or update the tool entry in `TOOLS` inside `crates/itsy/src/tools.rs` (via `func_tool` or `ToolDef::into_tool_json`). Keep descriptions concise for 8B-35B local models.
2. **Implement dispatch**: Add the matching arm in `execute_tool` inside `crates/itsy/src/executor.rs`. Never hold a `parking_lot` lock across `.await`, and never auto-execute user/agent code on file writes (`governor::verify_code` is syntax-check only).
3. **Register routing categories**:
   - Add the tool name to the appropriate match arms in `get_tools_for_category` inside `crates/itsy/src/runtime/tool_router.rs`.
   - Add the tool name to the matching `CategoryDef::tools` entry in `TOOL_CATEGORIES` inside `crates/itsy/src/runtime/two_stage_router.rs` (used when `context_window <= 16384`).
4. **Update mutation tracking (if the tool modifies files or state)**: Add the tool name to `is_mutating` and `MUTATING_TOOLS` in `crates/itsy/src/bin/itsy.rs` so read-only turn guards, pre-edit snapshots, and post-edit loop resets behave accurately.
5. **Add unit tests**: Add focused unit tests alongside the executor handler in `crates/itsy/src/executor.rs` and routing assertions in `crates/itsy/src/runtime/tool_router.rs` / `crates/itsy/src/runtime/two_stage_router.rs`.
6. **Measure benchmark impact**: Because tool schemas and behavior affect agent performance, follow the `benchmark-driven-development` skill before shipping agent-visible tool changes.

## Verification
- `cargo test -p itsy executor`
- `cargo test -p itsy tool_router`
- `cargo clippy --workspace --all-targets -- -D warnings`
