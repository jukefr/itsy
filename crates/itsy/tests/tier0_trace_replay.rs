//! Tier-0 Offline Trace Replay & KV-Prefix Invariance Gate (~0.1s, 0 GPU).
//!
//! Replays archived passing traces from proven release `v0.2.13` (`83f7446`)
//! directly through production loop guards, reasoning degeneration detectors,
//! output trimming, compaction, and Call #1 prompt/schema builders so
//! regressions are caught locally in milliseconds before touching Ollama or
//! Podman containers.

use itsy::config::{Flags, load_config};
use itsy::executor::trim_output;
use itsy::model_client::{
    build_system_prompt, consolidate_system_messages, output_is_degenerating, reasoning_is_looping,
};
use itsy::runtime::agent_loop::TurnState;
use itsy::session::compaction::{compact_mid_turn, mid_turn_evict_with_tokens};
use itsy::tools::{ToolDeps, get_all_tools};
use itsy::tools_impl::dedup::bash_writes_workspace_file;
use serde::Deserialize;
use serde_json::{Value, json};

const FIXTURE_JSON: &str = include_str!("fixtures/tier0_replay.json");

#[derive(Deserialize)]
struct ReplayFixture {
    passing_reasoning_blocks: Vec<TextSample>,
    passing_assistant_outputs: Vec<TextSample>,
    passing_trajectories: Vec<Trajectory>,
    dense_history: Vec<Value>,
}

#[derive(Deserialize)]
struct TextSample {
    task: String,
    text: String,
}

#[derive(Deserialize)]
struct Trajectory {
    id: String,
    task: String,
    steps: Vec<TrajectoryStep>,
}

#[derive(Deserialize)]
struct TrajectoryStep {
    content: String,
    tool_calls: Vec<Value>,
    tool_results: Vec<String>,
}

fn load_fixture() -> ReplayFixture {
    serde_json::from_str(FIXTURE_JSON).expect("valid tier0_replay.json fixture")
}

/// Lock Call #1 system prompt KV-cache invariance, prompt size ceiling, default
/// sampling fields, and the proven 14-tool `plan` schema order.
///
/// If a PR intentionally modifies the base system prompt or `plan` toolset,
/// update this snapshot explicitly after Tier-1/Tier-2 validation.
#[test]
fn tier0_call1_prompt_and_tool_schema_invariance() {
    let mut cfg = load_config(&Flags::default());
    cfg.context.detected_window = 32_768;
    cfg.tools.tool_routing = "direct".into();
    cfg.tools.web_browse = false;

    // Default runtime sampling stays unset (byte-identical to v0.2.13/v0.2.16).
    assert_eq!(cfg.model.temperature, None);
    assert_eq!(cfg.model.seed, None);

    // System prompt must be strictly invariant across task_type for KV-cache reuse.
    let p_coding = build_system_prompt(&cfg, "", "", "", Some("coding"));
    for task_type in ["debugging", "editing", "explanation", "multi_step"] {
        let p = build_system_prompt(&cfg, "", "", "", Some(task_type));
        assert_eq!(
            p, p_coding,
            "Call #1 system prompt drifted for task_type={task_type} (breaks KV prefix cache)"
        );
    }

    // Prompt body excluding variable cwd length must stay lean (< 950 bytes).
    let cwd_len = std::env::current_dir()
        .map(|p| p.to_string_lossy().len())
        .unwrap_or(0);
    let body_len = p_coding.len().saturating_sub(cwd_len);
    assert!(
        body_len <= 950,
        "Base system prompt grew to {body_len} bytes (excluding cwd); budget is <= 950 bytes"
    );

    // Direct-mode (>16k) Call #1 `plan` schema must stay locked at the proven 14 tools.
    let deps = ToolDeps::default();
    let tools = get_all_tools(&cfg, Some("plan"), &deps);
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()))
        .collect();
    let expected = vec![
        "graph_search",
        "memory_load",
        "read_file",
        "read_original",
        "write_file",
        "append_file",
        "bash",
        "search",
        "find_files",
        "memory_remember",
        "read_and_patch",
        "create_and_run",
        "find_and_read",
        "search_and_read",
    ];
    assert_eq!(
        names, expected,
        "Call #1 Direct-mode `plan` toolset drifted from proven v0.2.13 14-tool baseline"
    );

    // consolidate_system_messages must be an exact no-op for a clean single leading system prompt.
    let msgs = vec![
        json!({"role": "system", "content": p_coding}),
        json!({"role": "user", "content": "Fix the bug"}),
    ];
    let consolidated = consolidate_system_messages(msgs.clone());
    assert_eq!(consolidated, msgs);
}

/// Replay genuine passing reasoning traces (including incremental streaming
/// prefixes) through `reasoning_is_looping` and assert 0 false positives, while
/// verifying real degeneration spirals are still caught.
#[test]
fn tier0_reasoning_loop_detector_replay() {
    let fixture = load_fixture();
    assert!(
        fixture.passing_reasoning_blocks.len() >= 15,
        "expected >= 15 real >=1500-char passing reasoning blocks in fixture"
    );

    let mut false_positives = Vec::new();
    for (idx, sample) in fixture.passing_reasoning_blocks.iter().enumerate() {
        // Test full text and intermediate streaming prefixes (every 512 bytes from 1500).
        let mut cut = 1500usize;
        let mut tripped = false;
        while cut < sample.text.len() {
            let mut safe = cut;
            while safe < sample.text.len() && !sample.text.is_char_boundary(safe) {
                safe += 1;
            }
            if reasoning_is_looping(&sample.text[..safe]) {
                tripped = true;
                false_positives.push(format!(
                    "#{} ({}, cut={}/{})",
                    idx,
                    sample.task,
                    safe,
                    sample.text.len()
                ));
                break;
            }
            cut += 512;
        }
        if !tripped && reasoning_is_looping(&sample.text) {
            false_positives.push(format!(
                "#{} ({}, full={})",
                idx,
                sample.task,
                sample.text.len()
            ));
        }
    }
    assert!(
        false_positives.is_empty(),
        "reasoning_is_looping false-triggered on {} passing traces: {:?}",
        false_positives.len(),
        false_positives
    );

    // True positives: contiguous 3x repeat and prefix-varied repeat must still be caught.
    let unit = "Let me re-check the protobuf compiler plugin flag and see why grpc_tools.protoc rejected --grpc_out=. because maybe the plugin is in site-packages. ";
    let loop_contiguous = format!("Initial analysis of the service setup. {}", unit.repeat(12));
    assert!(
        reasoning_is_looping(&loop_contiguous),
        "failed to catch contiguous reasoning degeneration loop"
    );

    let core = "checking the exact binary offset in the record layout means subtracting 150 from balance and verifying the two trailing decimal digits match the output file format completely. ";
    let loop_prefixed = format!(
        "Starting check. {}Wait, {}Hmm, {}Actually, {}Wait, {}Hmm, {}Actually, {}Wait, {}Hmm, {}",
        core, core, core, core, core, core, core, core, core
    );
    assert!(
        reasoning_is_looping(&loop_prefixed),
        "failed to catch prefix-varied reasoning degeneration loop"
    );
}

/// Replay archived passing assistant replies through `output_is_degenerating`
/// and assert 0 false positives.
#[test]
fn tier0_output_degeneration_replay() {
    let fixture = load_fixture();
    assert!(!fixture.passing_assistant_outputs.is_empty());
    for (idx, sample) in fixture.passing_assistant_outputs.iter().enumerate() {
        assert!(
            !output_is_degenerating(&sample.text),
            "output_is_degenerating false-triggered on passing reply #{} ({})",
            idx,
            sample.task
        );
    }
}

/// Replay all 8 passing v0.2.13 trajectories through `TurnState` loop/stagnation
/// guards and assert zero spurious cycle or stagnation triggers.
#[test]
fn tier0_passing_trajectories_zero_spurious_blocks() {
    let fixture = load_fixture();
    assert!(fixture.passing_trajectories.len() >= 8);

    for traj in &fixture.passing_trajectories {
        let mut state = TurnState::new(
            format!("Replay {}", traj.task),
            "coding",
            Some("plan".into()),
            120,
        );
        let mut history: Vec<Value> = Vec::new();
        let mut total_workspace_edits = 0u32;

        for (step_idx, step) in traj.steps.iter().enumerate() {
            if let Some(period) = state.note_response_and_detect_cycle(&step.content, &step.tool_calls) {
                panic!(
                    "Spurious cycle (period={period}) detected on passing trajectory {} at step {}",
                    traj.id, step_idx
                );
            }

            let mut batch_wrote_workspace = false;
            let mut batch_had_error = false;

            for (tc_idx, tc) in step.tool_calls.iter().enumerate() {
                let name = tc
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let raw_args = tc
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                let out = step
                    .tool_results
                    .get(tc_idx)
                    .map(|s| s.as_str())
                    .unwrap_or("");

                if out.contains("Exit code") || out.contains("Error:") || out.contains("rejected") {
                    batch_had_error = true;
                }

                let is_file_edit = matches!(
                    name,
                    "write_file" | "read_and_patch" | "append_file" | "create_and_run"
                );
                let is_bash_write = name == "bash" && bash_writes_workspace_file(&args);
                if is_file_edit || is_bash_write {
                    batch_wrote_workspace = true;
                    total_workspace_edits += 1;
                    state.clear_cycle_state_after_file_edit();
                }

                if name == "bash" && !is_bash_write {
                    assert!(
                        !state.is_bash_stagnation_blocked(name, &args),
                        "Spurious bash stagnation block on passing trajectory {} at step {}",
                        traj.id,
                        step_idx
                    );
                    if let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
                        let stagnant = state.record_bash_outcome(cmd, out);
                        assert!(
                            !stagnant,
                            "Spurious bash stagnation detection on passing trajectory {} at step {}: {}",
                            traj.id,
                            step_idx,
                            cmd
                        );
                    }
                }
            }

            let _ = state.check_workspace_progress(
                batch_wrote_workspace,
                total_workspace_edits,
                batch_had_error,
                &mut history,
            );
        }
    }
}

/// Verify `trim_output` stays bounded while preserving BOTH leading head context
/// (guards against v0.2.14's head-shrinking truncation) AND trailing error lines.
#[test]
fn tier0_trim_output_preserves_head_and_tail_errors() {
    let mut compiler_log = String::from(
        "Compiling service v0.1.0 (/app)\nerror[E0308]: mismatched types at src/lib.rs:14:9\n",
    );
    for i in 0..220 {
        compiler_log.push_str(&format!(
            "note: candidate trait implementation #{i} for `std::ops::Div` evaluated here\n"
        ));
    }
    compiler_log.push_str("error: aborting due to 1 previous error; 0 warnings emitted\n");

    let trimmed = trim_output(&compiler_log, 4000);
    assert!(trimmed.len() <= 4100, "trimmed output exceeded budget: {}", trimmed.len());
    assert!(
        trimmed.contains("error[E0308]: mismatched types"),
        "head error signature was dropped by trim_output"
    );
    assert!(
        trimmed.contains("aborting due to 1 previous error"),
        "tail error summary was dropped by trim_output"
    );
    let head_part = trimmed
        .split("\n...(truncated)...\n")
        .next()
        .expect("truncation marker");
    assert!(
        head_part.len() >= 2000,
        "head context shrunk too aggressively ({} bytes < 2000)",
        head_part.len()
    );
}

/// Replay a dense 45-message conversation from a real passing `v0.2.13` trial
/// through eviction and mid-turn compaction, asserting structural validity
/// (system prompt intact, user goal preserved, zero orphaned `tool` messages).
#[test]
fn tier0_compaction_and_eviction_integrity_replay() {
    let fixture = load_fixture();
    assert!(
        fixture.dense_history.len() >= 20,
        "expected dense conversation history with >= 20 messages"
    );

    // `session.history` in itsy starts with the user message (the base system
    // prompt is prepended in `model_client` before sending the HTTP request).
    let orig_sys = fixture.dense_history[0].clone();
    let session_history: Vec<Value> = fixture
        .dense_history
        .iter()
        .skip_while(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"))
        .cloned()
        .collect();
    let orig_user = session_history
        .iter()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .expect("user goal message")
        .clone();

    // 1. Mid-turn eviction with high server prompt_tokens reduces payload cleanly.
    let mut evict_hist = session_history.clone();
    let before_chars: usize = evict_hist.iter().map(|m| m.to_string().len()).sum();
    let evicted = mid_turn_evict_with_tokens(&mut evict_hist, Some(28_000));
    let after_evict_chars: usize = evict_hist.iter().map(|m| m.to_string().len()).sum();
    assert!(evicted > 0, "expected mid_turn_evict_with_tokens to evict dense outputs");
    assert!(
        after_evict_chars < before_chars,
        "eviction should shrink total chars ({after_evict_chars} >= {before_chars})"
    );
    assert_eq!(evict_hist[0], orig_user, "active user goal must stay at session history[0]");
    assert_no_orphaned_tool_messages(&evict_hist);

    // 2. Mid-turn compaction preserves user goal, reduces message count, and
    // keeps tool pairing intact; prepending system prompt + consolidating yields
    // a single leading system message.
    let mut compact_hist = session_history.clone();
    let dropped = compact_mid_turn(&mut compact_hist, 6);
    assert!(dropped.is_some(), "expected compact_mid_turn to compact dense history");
    assert!(
        compact_hist.iter().any(|m| m == &orig_user),
        "active turn user goal must survive mid-turn compaction"
    );
    assert_no_orphaned_tool_messages(&compact_hist);

    let mut outgoing = vec![orig_sys];
    outgoing.extend(compact_hist);
    let consolidated = consolidate_system_messages(outgoing);
    assert_eq!(
        consolidated[0].get("role").and_then(|v| v.as_str()),
        Some("system")
    );
    assert_eq!(
        consolidated
            .iter()
            .filter(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"))
            .count(),
        1,
        "consolidate_system_messages must collapse base + compressed summary into 1 leading system message"
    );
}

fn assert_no_orphaned_tool_messages(history: &[Value]) {
    let mut in_tool_batch = false;
    for (idx, msg) in history.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "assistant" => {
                in_tool_batch = msg
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
            }
            "tool" => {
                assert!(
                    in_tool_batch,
                    "orphaned `tool` message at index {idx} without preceding assistant tool_calls"
                );
            }
            _ => {
                in_tool_batch = false;
            }
        }
    }
}
