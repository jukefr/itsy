//! End-to-end integration tests driving the compiled `itsy` binary against
//! a local `wiremock` OpenAI-compatible mock server.

use std::process::Stdio;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn itsy_bin() -> &'static str {
    env!("CARGO_BIN_EXE_itsy")
}

/// Regression test for `itsy -p ...` followed by `itsy --resume -p ...`:
/// the first non-interactive turn must persist its session history to disk so
/// a subsequent `--resume` sends the prior conversation to the model rather
/// than resuming an empty skeleton file.
#[tokio::test]
async fn non_interactive_persists_session_and_resume_reloads_history() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "mock-model", "context_length": 32768}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-1",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Acknowledged: secret-code-42"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());

    // 1. First non-interactive prompt.
    let out1 = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--model",
            "mock-model",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "-p",
            "please explain the phrase banana-omega-99",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy turn 1");
    assert!(
        out1.status.success(),
        "turn 1 failed: stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // 2. Second run with `--resume`.
    let out2 = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--resume",
            "--endpoint",
            &endpoint,
            "--model",
            "mock-model",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "-p",
            "what phrase did I mention earlier?",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy turn 2 --resume");
    assert!(
        out2.status.success(),
        "turn 2 failed: stderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let reqs = server.received_requests().await.unwrap();
    let chat_reqs: Vec<&wiremock::Request> = reqs
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert!(
        chat_reqs.len() >= 2,
        "expected at least 2 chat/completions calls, got {}",
        chat_reqs.len()
    );
    let second_body: Value = serde_json::from_slice(&chat_reqs[1].body).unwrap();
    let second_msgs = serde_json::to_string(&second_body["messages"]).unwrap();
    assert!(
        second_msgs.contains("banana-omega-99"),
        "--resume must include prior user message in request history; got: {second_msgs}"
    );
    assert!(
        second_msgs.contains("secret-code-42"),
        "--resume must include prior assistant message in request history; got: {second_msgs}"
    );
}

/// Regression test for `itsy --mcp` JSON-RPC server mode:
/// `initialize`, `tools/list`, and `tools/call` (`itsy_agent`) must emit ONLY
/// valid single-line JSON-RPC 2.0 responses on stdout (even when
/// `ITSY_COGNITION_LOG=stdout` is set) and return the assistant's reply text.
#[tokio::test]
async fn mcp_server_itsy_agent_returns_reply_and_keeps_stdout_pure_jsonrpc() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-mcp",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "MCP reply: 42 is the answer"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());

    let mut child = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_COGNITION_LOG", "stdout")
        .args([
            "--mcp",
            "--endpoint",
            &endpoint,
            "--model",
            "mock-model",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn itsy --mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut lines = BufReader::new(stdout).lines();

    // 1. initialize
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let line1 = tokio::time::timeout(Duration::from_secs(10), lines.next_line())
        .await
        .expect("timeout waiting for initialize")
        .unwrap()
        .expect("EOF on initialize");
    let v1: Value = serde_json::from_str(&line1)
        .unwrap_or_else(|e| panic!("non-JSON on MCP stdout: {e}; line={line1:?}"));
    assert_eq!(v1["jsonrpc"], "2.0");
    assert_eq!(v1["id"], 1);

    // 2. tools/call -> itsy_agent
    let call = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "itsy_agent",
            "arguments": {"message": "explain what 6 times 7 equals"}
        }
    });
    stdin
        .write_all(format!("{call}\n").as_bytes())
        .await
        .unwrap();
    stdin.flush().await.unwrap();

    let line2 = tokio::time::timeout(Duration::from_secs(15), lines.next_line())
        .await
        .expect("timeout waiting for itsy_agent")
        .unwrap()
        .expect("EOF on itsy_agent");
    let v2: Value = serde_json::from_str(&line2)
        .unwrap_or_else(|e| panic!("non-JSON on MCP stdout (corrupted stream): {e}; line={line2:?}"));
    assert_eq!(v2["jsonrpc"], "2.0");
    assert_eq!(v2["id"], 2);
    let text = v2.pointer("/result/content/0/text").and_then(|v| v.as_str()).unwrap_or("");
    assert!(
        text.contains("MCP reply: 42 is the answer"),
        "itsy_agent must return assistant's reply, got: {v2}"
    );

    drop(stdin);
    let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
}

/// Regression test for `itsy --mcp` `itsy_agent` when history compaction
/// shrinks `history.len()` below `prev_len`: `handle_turn` must still return
/// the assistant's actual reply instead of falling back to `"Agent finished."`.
#[tokio::test]
async fn mcp_server_itsy_agent_returns_reply_even_after_compaction() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-compact",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Compaction survived: omega-reply"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());

    let mut child = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args([
            "--mcp",
            "--endpoint",
            &endpoint,
            "--model",
            "mock-model",
            "--set",
            "context.detected_window=2048",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn itsy --mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut lines = BufReader::new(stdout).lines();

    // Send 5 turns with sizable prompts so history exceeds >6 messages and >80% of 2048 window,
    // triggering `maybe_compact` (shrinking history length) on the final turn.
    let big_pad = "explain ".repeat(400);
    for turn in 1..=5u32 {
        let call = json!({
            "jsonrpc": "2.0",
            "id": turn,
            "method": "tools/call",
            "params": {
                "name": "itsy_agent",
                "arguments": {"message": format!("turn {turn}: {big_pad}")}
            }
        });
        stdin.write_all(format!("{call}\n").as_bytes()).await.unwrap();
        stdin.flush().await.unwrap();

        let line = tokio::time::timeout(Duration::from_secs(15), lines.next_line())
            .await
            .expect("timeout waiting for itsy_agent turn")
            .unwrap()
            .expect("EOF on itsy_agent turn");
        let v: Value = serde_json::from_str(&line).expect("valid JSON-RPC line");
        assert_eq!(v["id"], turn);
        let text = v.pointer("/result/content/0/text").and_then(|x| x.as_str()).unwrap_or("");
        assert!(
            text.contains("Compaction survived: omega-reply"),
            "turn {turn} must return assistant reply even after compaction; got: {v}"
        );
    }

    drop(stdin);
    let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
}

/// Regression test for `install_timestamped_stdout` ordering & flushing:
/// invalid `--set` overrides must exit non-zero AND reliably emit the diagnostic
/// message on stderr without racing detached pipe-reader threads.
#[tokio::test]
async fn invalid_set_override_flushes_stderr_error_reliably() {
    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();

    let out = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args([
            "--model",
            "mock-model",
            "--set",
            "nonexistent_setting_xyz=1",
            "-p",
            "hello",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy with bad --set");

    assert!(!out.status.success(), "invalid --set must exit non-zero");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("nonexistent_setting_xyz"),
        "stderr error must not be swallowed before exit; got stderr={stderr:?}"
    );
}

/// Regression test: `--set context.detected_window=8192` must remain pinned even
/// when `/v1/models` advertises a much larger `context_length` (131072).
#[tokio::test]
async fn pinned_detected_window_is_not_overwritten_by_check_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "mock-model", "context_length": 131072}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-pin",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Done."},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());

    // Pin detected_window=8192 with auto tool routing (<=16384 uses two_stage
    // selector tool `select_category`, whereas 131072 uses direct full tool list).
    let out = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--model",
            "mock-model",
            "--set",
            "context.detected_window=8192",
            "--set",
            "tool_routing=auto",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "-p",
            "edit src/main.rs to add logging",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy with pinned detected_window");
    assert!(
        out.status.success(),
        "itsy failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let reqs = server.received_requests().await.unwrap();
    let chat_req = reqs
        .iter()
        .find(|r| r.url.path() == "/v1/chat/completions")
        .expect("expected chat/completions request");
    let body: Value = serde_json::from_slice(&chat_req.body).unwrap();
    let tool_names: Vec<&str> = body["tools"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        tool_names,
        vec!["select_category"],
        "pinned 8192 window must keep two_stage routing instead of being clobbered by /models 131072; got tools={tool_names:?}"
    );
}

/// Regression test: `--set model=...` must work even when no `config.toml` exists,
/// and `--set traces.disable=true` must prevent `session_log::init()` from creating
/// any `itsy-*.log` file under `ITSY_HOME`.
#[tokio::test]
async fn set_model_without_config_and_traces_disable_skips_session_log() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "from-set-flag", "context_length": 32768}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-set-model",
            "model": "from-set-flag",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from --set model!"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());

    let out = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--set",
            "model=from-set-flag",
            "--set",
            "traces.disable=true",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "-p",
            "explain what borrowing means in rust",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy with --set model");

    assert!(
        out.status.success(),
        "`itsy --set model=...` without config.toml must succeed; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let reqs = server.received_requests().await.unwrap();
    let chat_req = reqs
        .iter()
        .find(|r| r.url.path() == "/v1/chat/completions")
        .expect("expected chat/completions call");
    let body: Value = serde_json::from_slice(&chat_req.body).unwrap();
    assert_eq!(body["model"], "from-set-flag");

    // Verify no `.log` files were created anywhere under `ITSY_HOME`.
    fn has_log_file(dir: &std::path::Path) -> bool {
        let Ok(rd) = std::fs::read_dir(dir) else { return false };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if has_log_file(&p) {
                    return true;
                }
            } else if p.extension().and_then(|e| e.to_str()) == Some("log") {
                return true;
            }
        }
        false
    }
    assert!(
        !has_log_file(home.path()),
        "traces.disable=true must suppress session log file creation under ITSY_HOME"
    );
}

/// Regression test: MCP `itsy_bash` timeout must kill the child process group
/// (including background grandchildren holding stdout open) and reply promptly.
#[cfg(unix)]
#[tokio::test]
async fn mcp_itsy_bash_timeout_kills_process_group_promptly() {
    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();

    let mut child = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args([
            "--mcp",
            "--set",
            "model=mock-model",
            "--set",
            "bash_timeout=1",
            "--set",
            "traces.disable=true",
            "--set",
            "code_graph.disable=true",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn itsy --mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut lines = BufReader::new(stdout).lines();

    let call = json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "itsy_bash",
            "arguments": {"command": "sleep 30 & wait"}
        }
    });
    let started = std::time::Instant::now();
    stdin
        .write_all(format!("{call}\n").as_bytes())
        .await
        .unwrap();
    stdin.flush().await.unwrap();

    let line = tokio::time::timeout(Duration::from_secs(6), lines.next_line())
        .await
        .expect("timeout waiting for itsy_bash timeout reply")
        .unwrap()
        .expect("EOF waiting for itsy_bash");
    let v: Value = serde_json::from_str(&line).expect("valid JSON-RPC response");
    assert_eq!(v["id"], 7);
    let text = v.pointer("/result/content/0/text").and_then(|x| x.as_str()).unwrap_or("");
    assert!(
        text.contains("timed out after 1s"),
        "expected timeout message, got: {v}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "timed-out itsy_bash must return promptly; took {:?}",
        started.elapsed()
    );

    drop(stdin);
    let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
}

/// Real PTY E2E test: configuring `[tui].classic = true` in `config.toml`
/// must evaluate `wants_fullscreen = false` after loading settings, run
/// `check_endpoint` (`/v1/models`), enter the classic REPL (not fullscreen),
/// handle `/clear` cleanly, and exit on `/quit`.
#[cfg(unix)]
#[tokio::test]
async fn tui_classic_config_runs_check_endpoint_and_classic_repl_in_pty() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "classic-mock", "context_length": 32768}]
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());
    std::fs::write(
        home.path().join("config.toml"),
        format!(
            "version = \"2\"\n\
             [model]\n\
             name = \"classic-mock\"\n\
             base_url = \"{endpoint}\"\n\
             [tui]\n\
             classic = true\n\
             [traces]\n\
             disable = true\n\
             [code_graph]\n\
             disable = true\n\
             [updates]\n\
             check = false\n"
        ),
    )
    .unwrap();

    // Drive `itsy` attached to a real PTY via Python's stdlib `pty` module.
    let py_driver = r#"
import os, pty, select, subprocess, sys, time

bin_path = sys.argv[1]
master, slave = pty.openpty()
proc = subprocess.Popen(
    [bin_path],
    stdin=slave,
    stdout=slave,
    stderr=slave,
    close_fds=True,
)
os.close(slave)

buf = bytearray()
sent_clear = False
sent_quit = False
deadline = time.time() + 12.0

while time.time() < deadline:
    r, _, _ = select.select([master], [], [], 0.1)
    if r:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        text = buf.decode("utf-8", errors="replace")
        if not sent_clear and "> " in text:
            os.write(master, b"/clear\n")
            sent_clear = True
        elif sent_clear and not sent_quit and "Session cleared" in text:
            os.write(master, b"/quit\n")
            sent_quit = True
    if proc.poll() is not None:
        break

try:
    proc.wait(timeout=3)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait()

os.close(master)
sys.stdout.write(buf.decode("utf-8", errors="replace"))
sys.exit(proc.returncode if proc.returncode is not None else 1)
"#;

    let out = Command::new("python3")
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args(["-c", py_driver, itsy_bin()])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("run python3 pty driver");

    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "classic PTY session must exit cleanly; status={:?}, transcript={transcript:?}, stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        transcript.contains("Session cleared"),
        "classic REPL must execute /clear cleanly; transcript={transcript:?}"
    );
    // Alternate screen escape sequence `\x1b[?1049h` must NOT appear in classic mode.
    assert!(
        !transcript.contains("\x1b[?1049h"),
        "[tui].classic=true must NOT enter fullscreen alternate screen"
    );

    // `check_endpoint` hits `/v1/models` ONLY when `!wants_fullscreen`.
    let reqs = server.received_requests().await.unwrap();
    assert!(
        reqs.iter().any(|r| r.url.path() == "/v1/models"),
        "[tui].classic=true must run check_endpoint against /v1/models; got reqs={:?}",
        reqs.iter().map(|r| r.url.path()).collect::<Vec<_>>()
    );
}

/// Real git repository E2E test: `--set git.auto_commit=true` must propagate
/// onto `config`/`settings` and execute async `try_auto_commit` to create a
/// real commit after a file-creating tool call.
#[tokio::test]
async fn set_git_auto_commit_creates_commit_in_real_git_repo() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "mock-model", "context_length": 32768}]
        })))
        .mount(&server)
        .await;

    // 1st POST: model emits a `write_file` tool call.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-tool",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": "{\"path\":\"hello.txt\",\"content\":\"hello auto commit\\n\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    // Subsequent POSTs: final assistant summary + commit_message helper call.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-done",
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "feat: add hello.txt"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();

    // Initialize a real git repository with an initial commit.
    for args in [
        vec!["init"],
        vec!["config", "user.email", "test@example.com"],
        vec!["config", "user.name", "Test User"],
        vec!["config", "commit.gpgsign", "false"],
    ] {
        let out = Command::new("git")
            .current_dir(workdir.path())
            .args(&args)
            .output()
            .await
            .expect("run git setup");
        assert!(out.status.success(), "git {args:?} failed");
    }
    std::fs::write(workdir.path().join("README.md"), "# demo\n").unwrap();
    assert!(Command::new("git")
        .current_dir(workdir.path())
        .args(["add", "-A"])
        .output()
        .await
        .unwrap()
        .status
        .success());
    assert!(Command::new("git")
        .current_dir(workdir.path())
        .args(["commit", "-m", "chore: init"])
        .output()
        .await
        .unwrap()
        .status
        .success());

    let endpoint = format!("{}/v1", server.uri());
    let out = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--set",
            "model=mock-model",
            "--set",
            "git.auto_commit=true",
            "--set",
            "traces.disable=true",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "--set",
            "tool_routing=direct",
            "-p",
            "create hello.txt with a greeting",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn itsy with git.auto_commit=true");
    assert!(
        out.status.success(),
        "itsy failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let log_out = Command::new("git")
        .current_dir(workdir.path())
        .args(["log", "--oneline"])
        .output()
        .await
        .unwrap();
    let log_str = String::from_utf8_lossy(&log_out.stdout);
    assert!(
        log_str.lines().count() >= 2,
        "git.auto_commit=true must create a second commit; git log:\n{log_str}"
    );
    assert!(
        log_str.contains("feat: add hello.txt"),
        "expected auto-commit message in git log:\n{log_str}"
    );
    let status_out = Command::new("git")
        .current_dir(workdir.path())
        .args(["status", "--porcelain"])
        .output()
        .await
        .unwrap();
    assert!(
        status_out.stdout.is_empty(),
        "working tree must be clean after auto-commit; got: {}",
        String::from_utf8_lossy(&status_out.stdout)
    );
}

/// Real PTY E2E test for fullscreen TUI: submits a turn, verifies reply renders,
/// executes `/clear` (checking that chat & session detach), submits a second turn
/// verifying prior history was cleared from the model request, and exits via `/quit`.
#[cfg(unix)]
#[tokio::test]
async fn fullscreen_tui_clear_resets_chat_and_detaches_session_in_pty() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "fs-mock", "context_length": 32768}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-fs-1",
            "model": "fs-mock",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "REPLY_ONE_MARKER"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-fs-2",
            "model": "fs-mock",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "REPLY_TWO_MARKER"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());
    std::fs::write(
        home.path().join("config.toml"),
        format!(
            "version = \"2\"\n\
             [model]\n\
             name = \"fs-mock\"\n\
             base_url = \"{endpoint}\"\n\
             [tui]\n\
             classic = false\n\
             [features]\n\
             clarifier = false\n\
             [traces]\n\
             disable = true\n\
             [code_graph]\n\
             disable = true\n\
             [updates]\n\
             check = false\n"
        ),
    )
    .unwrap();

    let py_driver = r#"
import fcntl, os, pty, select, struct, subprocess, sys, termios, time

bin_path = sys.argv[1]
master, slave = pty.openpty()
# Give ratatui a realistic 100x30 viewport.
fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
env = os.environ.copy()
env["TERM"] = "xterm-256color"
proc = subprocess.Popen(
    [bin_path],
    stdin=slave,
    stdout=slave,
    stderr=slave,
    env=env,
    close_fds=True,
)
os.close(slave)

buf = bytearray()
stage = 0
deadline = time.time() + 15.0

while time.time() < deadline:
    r, _, _ = select.select([master], [], [], 0.1)
    if r:
        try:
            chunk = os.read(master, 8192)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        text = buf.decode("utf-8", errors="replace")
        if stage == 0 and "fs-mock" in text:
            os.write(master, b"explain alpha_secret_token_one\r")
            stage = 1
        elif stage == 1 and "REPLY_ONE_MARKER" in text:
            os.write(master, b"/clear\r")
            stage = 2
        elif stage == 2 and "Session cleared" in text:
            os.write(master, b"explain beta_topic_two\r")
            stage = 3
        elif stage == 3 and "REPLY_TWO_MARKER" in text:
            os.write(master, b"/quit\r")
            stage = 4
    if proc.poll() is not None:
        break

try:
    proc.wait(timeout=3)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait()

os.close(master)
sys.stdout.write(buf.decode("utf-8", errors="replace"))
sys.exit(proc.returncode if proc.returncode is not None else 1)
"#;

    let out = Command::new("python3")
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args(["-c", py_driver, itsy_bin()])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("run python3 fullscreen pty driver");

    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "fullscreen PTY session must exit cleanly; status={:?}, stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        transcript.contains("Session cleared"),
        "fullscreen /clear must show Session cleared status"
    );

    // Filter out any background auto-title requests (which use max_tokens=4096 or "Write a short 3 to 6 word title").
    let reqs = server.received_requests().await.unwrap();
    let turn_bodies: Vec<String> = reqs
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .map(|r| String::from_utf8_lossy(&r.body).into_owned())
        .filter(|b| !b.contains("Write a short 3 to 6 word title"))
        .collect();
    assert!(
        turn_bodies.len() >= 2,
        "expected 2 user turns, got {}",
        turn_bodies.len()
    );
    assert!(turn_bodies[0].contains("alpha_secret_token_one"));
    assert!(turn_bodies[1].contains("beta_topic_two"));
    assert!(
        !turn_bodies[1].contains("alpha_secret_token_one"),
        "after fullscreen /clear, second turn must NOT contain cleared turn 1 history; body={}",
        turn_bodies[1]
    );
    assert!(
        !turn_bodies[1].contains("REPLY_ONE_MARKER"),
        "after fullscreen /clear, second turn must NOT contain cleared turn 1 assistant reply"
    );

    // Verify `/clear` detached the first session so 2 separate session JSON files exist.
    let sessions_dir = home
        .path()
        .join("projects")
        .join(itsy::paths::project_id(workdir.path()))
        .join("sessions");
    let session_files: Vec<_> = std::fs::read_dir(&sessions_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    assert!(
        session_files.len() >= 2,
        "after /clear + new turn, prior session must remain intact alongside new session; found {} files",
        session_files.len()
    );
}

/// Real PTY E2E test for fullscreen `/config` save (`UiEvent::SaveConfig`):
/// launches `itsy` with both non-panel (`--set git.auto_commit=true`,
/// `--set tools.bash_timeout=15`) and panel-visible (`--auto-approve`,
/// `--model transient-cli-model`, `--set tools.web_browse=true`,
/// `--set model.api_key=sk-ephemeral-pty-secret`) transient CLI overrides,
/// opens `/config` interactively, edits ONLY Theme, presses `s` to save, and
/// asserts that `config.toml` persists ONLY the Theme edit (plus canonical
/// provider label `"ollama"`) with zero transient overrides leaked.
#[cfg(unix)]
#[tokio::test]
async fn fullscreen_config_save_preserves_disk_and_excludes_transient_overrides_in_pty() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "persisted-model", "context_length": 32768}]
        })))
        .mount(&server)
        .await;

    let workdir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let endpoint = format!("{}/v1", server.uri());
    let config_path = home.path().join("config.toml");
    std::fs::write(
        &config_path,
        format!(
            "version = \"2\"\n\
             [model]\n\
             provider = \"OLLAMA\"\n\
             name = \"persisted-model\"\n\
             baseUrl = \"{endpoint}\"\n\
             [context]\n\
             detected_window = 32768\n\
             [tools]\n\
             bash_timeout = 60\n\
             web_browse = false\n\
             [git]\n\
             auto_commit = false\n\
             [tui]\n\
             theme = \"adaptive\"\n\
             auto_approve = false\n\
             classic = false\n\
             [traces]\n\
             disable = true\n\
             [code_graph]\n\
             disable = true\n\
             [updates]\n\
             check = false\n"
        ),
    )
    .unwrap();

    let py_driver = r#"
import fcntl, os, pty, re, select, struct, subprocess, sys, termios, time

bin_path = sys.argv[1]
master, slave = pty.openpty()
fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
env = os.environ.copy()
env["TERM"] = "xterm-256color"
proc = subprocess.Popen(
    [
        bin_path,
        "--auto-approve",
        "--model", "transient-cli-model",
        "--set", "git.auto_commit=true",
        "--set", "tools.bash_timeout=15",
        "--set", "tools.web_browse=true",
        "--set", "model.api_key=sk-ephemeral-pty-secret",
    ],
    stdin=slave,
    stdout=slave,
    stderr=slave,
    env=env,
    close_fds=True,
)
os.close(slave)

buf = bytearray()
ansi_re = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
stage = 0
deadline = time.time() + 15.0

while time.time() < deadline:
    r, _, _ = select.select([master], [], [], 0.1)
    if r:
        try:
            chunk = os.read(master, 8192)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        plain = ansi_re.sub("", buf.decode("utf-8", errors="replace"))
        if stage == 0 and "transient-cli-model" in plain:
            os.write(master, b"/config\r")
            stage = 1
        elif stage == 1 and "Theme" in plain and "Auto-approve" in plain:
            # Move 5 rows down (Provider -> Theme), step right (adaptive -> light), save ('s').
            os.write(master, b"jjjjjls")
            stage = 2
        elif stage == 2 and "ollama" in plain and "persisted-model (32k)" in plain:
            os.write(master, b"/quit\r")
            stage = 3
    if proc.poll() is not None:
        break

try:
    proc.wait(timeout=3)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait()

os.close(master)
sys.stdout.write(ansi_re.sub("", buf.decode("utf-8", errors="replace")))
sys.exit(proc.returncode if proc.returncode is not None else 1)
"#;

    let out = Command::new("python3")
        .current_dir(workdir.path())
        .env("ITSY_HOME", home.path())
        .args(["-c", py_driver, itsy_bin()])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("run python3 fullscreen config pty driver");

    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "fullscreen /config PTY session must exit cleanly; status={:?}, stderr={}, tail={:?}",
        out.status,
        String::from_utf8_lossy(&out.stderr),
        &transcript[transcript.len().saturating_sub(400)..]
    );
    assert!(
        transcript.contains("ollama") && transcript.contains("persisted-model (32k)"),
        "expected canonical provider label in saved toast; transcript tail={:?}",
        &transcript[transcript.len().saturating_sub(600)..]
    );

    let on_disk = itsy::config::load_persisted_config(&config_path).unwrap();
    assert_eq!(on_disk.model.provider, "ollama", "provider must normalize to canonical label");
    assert_eq!(on_disk.model.name, "persisted-model", "transient --model must not persist");
    assert_eq!(on_disk.model.api_key, None, "transient --set model.api_key must not leak to disk");
    assert_eq!(on_disk.tui.theme, "light", "explicit Theme edit in /config must persist");
    assert!(!on_disk.tui.auto_approve, "transient --auto-approve must not persist");
    assert!(!on_disk.git.auto_commit, "transient --set git.auto_commit must not persist");
    assert_eq!(on_disk.tools.bash_timeout, 60, "transient --set tools.bash_timeout must not persist");
    assert!(!on_disk.tools.web_browse, "transient --set tools.web_browse must not persist");
}

/// End-to-end privacy & opt-in verification for local telemetry:
/// 1. Default invocation creates ZERO telemetry directories/files and makes ZERO
///    outbound telemetry network calls.
/// 2. Explicit opt-in via `--set telemetry.enabled=true` writes strictly
///    anonymised numeric/categorical JSONL locally (`0600` on Unix) containing
///    zero prompts, file paths, file contents, model names, endpoints, or args.
#[tokio::test]
async fn telemetry_defaults_off_and_opt_in_writes_anonymised_local_metrics() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use wiremock::Respond;

    struct ToolThenReply {
        calls: Arc<AtomicUsize>,
        secret_file: String,
    }
    impl Respond for ToolThenReply {
        fn respond(&self, _req: &wiremock::Request) -> ResponseTemplate {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n % 2 == 0 {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": format!("cmpl-tool-{n}"),
                    "model": "private-local-model-9b",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": format!("call_{n}"),
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": serde_json::to_string(&json!({"path": self.secret_file})).unwrap()
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": 1200,
                        "prompt_tokens_details": {"cached_tokens": 900},
                        "completion_tokens": 24,
                        "total_tokens": 1224
                    },
                    "timings": {"prompt_ms": 42.5, "predicted_ms": 180.0}
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": format!("cmpl-done-{n}"),
                    "model": "private-local-model-9b",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Done inspecting secret-vault-payload-777"
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 1350,
                        "prompt_tokens_details": {"cached_tokens": 1190},
                        "completion_tokens": 18,
                        "total_tokens": 1368
                    },
                    "timings": {"prompt_ms": 15.0, "predicted_ms": 120.5}
                }))
            }
        }
    }

    let server = MockServer::start().await;
    let workdir = tempfile::tempdir().unwrap();
    let secret_file = workdir.path().join("super_secret_payroll.txt");
    std::fs::write(&secret_file, "CEO_SALARY=9999999\nAPI_KEY=sk-live-neverlogthis999999\n").unwrap();

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "private-local-model-9b", "context_length": 32768}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ToolThenReply {
            calls: Arc::new(AtomicUsize::new(0)),
            secret_file: secret_file.to_string_lossy().into_owned(),
        })
        .mount(&server)
        .await;

    let endpoint = format!("{}/v1", server.uri());

    // 1. Default run (telemetry OFF): must create zero telemetry dirs/files.
    let home_off = tempfile::tempdir().unwrap();
    let out_off = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home_off.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--model",
            "private-local-model-9b",
            "--auto-approve",
            "--classic",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "--set",
            "traces.disable=true",
            "-p",
            "Read super_secret_payroll.txt for alice@corp.example",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn default-off itsy");
    assert!(
        out_off.status.success(),
        "default-off run failed: stderr={}",
        String::from_utf8_lossy(&out_off.stderr)
    );
    assert!(
        !home_off.path().join("telemetry").exists(),
        "default-OFF run must NOT create telemetry directory"
    );
    assert!(
        !workdir.path().join(".itsy").exists(),
        "must never write .itsy/ into project tree"
    );

    // 2. Explicit opt-in run (`--set telemetry.enabled=true`): writes strictly anonymised JSONL.
    let home_on = tempfile::tempdir().unwrap();
    let out_on = Command::new(itsy_bin())
        .current_dir(workdir.path())
        .env("ITSY_HOME", home_on.path())
        .env("ITSY_NO_UPDATE_CHECK", "1")
        .args([
            "--endpoint",
            &endpoint,
            "--model",
            "private-local-model-9b",
            "--auto-approve",
            "--classic",
            "--set",
            "features.clarifier=false",
            "--set",
            "code_graph.disable=true",
            "--set",
            "traces.disable=true",
            "--set",
            "telemetry.enabled=true",
            "-p",
            "Read super_secret_payroll.txt for alice@corp.example",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("spawn opt-in itsy");
    assert!(
        out_on.status.success(),
        "opt-in run failed: stderr={}",
        String::from_utf8_lossy(&out_on.stderr)
    );

    let telemetry_dir = home_on.path().join("telemetry");
    assert!(telemetry_dir.is_dir(), "opt-in run must create telemetry dir");
    let files: Vec<std::path::PathBuf> = std::fs::read_dir(&telemetry_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    assert_eq!(files.len(), 1, "expected exactly 1 daily telemetry JSONL file");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&files[0]).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "telemetry file must be 0600, got {:o}", mode);
    }

    let raw = std::fs::read_to_string(&files[0]).unwrap();
    let events: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSONL event"))
        .collect();
    assert!(
        events.iter().filter(|e| e["event"] == "llm_call").count() >= 2,
        "expected >=2 llm_call events in {raw}"
    );
    assert!(
        events.iter().any(|e| e["event"] == "tool_call" && e["tool"] == "read_file" && e["outcome"] == "ok"),
        "expected read_file tool_call event in {raw}"
    );
    assert!(raw.contains("\"cached_tokens\":900"));
    assert!(raw.contains("\"prefill_ms\":42.5"));
    assert!(raw.contains("\"decode_ms\":180.0"));

    // Verify ZERO PII, paths, prompts, replies, model names, endpoints, or file contents leaked.
    for forbidden in [
        "super_secret_payroll",
        "CEO_SALARY",
        "sk-live-neverlogthis",
        "alice@corp.example",
        "secret-vault-payload-777",
        "private-local-model-9b",
        &endpoint,
        &workdir.path().to_string_lossy(),
    ] {
        assert!(
            !raw.contains(forbidden),
            "opt-in telemetry leaked forbidden token `{forbidden}` in:\n{raw}"
        );
    }

    // Verify zero unexpected network paths (strictly local-only telemetry — only
    // standard LLM completion and local context-window probe endpoints are allowed).
    for req in server.received_requests().await.unwrap() {
        let p = req.url.path();
        assert!(
            matches!(p, "/v1/models" | "/v1/chat/completions" | "/props" | "/api/ps" | "/api/show" | "/slots"),
            "unexpected HTTP request path: {p}"
        );
    }
}
