//! Manages the built-in code-graph MCP server
//! lifecycle.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
#[allow(unused_imports)]
use tokio::io::AsyncWrite;
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;

type PendingMap = Arc<Mutex<std::collections::HashMap<u64, oneshot::Sender<Value>>>>;

#[derive(Default)]
struct Inner {
    proc: Option<Child>,
    pending: PendingMap,
    reader_closed: Arc<AtomicBool>,
    next_id: u64,
    started: bool,
}

pub struct McpBridge {
    stdin_tx: tokio::sync::Mutex<Option<ChildStdin>>,
    inner: Mutex<Inner>,
}

impl McpBridge {
    pub fn new() -> Self {
        Self {
            stdin_tx: tokio::sync::Mutex::new(None),
            inner: Mutex::new(Inner { next_id: 1, ..Default::default() }),
        }
    }

    fn find_mcp_path() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        let dir = exe.parent()?.to_path_buf();
        let candidates = [
            dir.join("..").join("..").join("code-graph-mcp").join("dist").join("index.js"),
            dir.join("..").join("node_modules").join("budget-aware-mcp").join("dist").join("index.js"),
            PathBuf::from(std::env::var("BUDGET_AWARE_MCP_PATH").unwrap_or_default()),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    async fn start_command(&self, mut cmd: Command) -> Result<bool> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let pending: PendingMap = Arc::new(Mutex::new(std::collections::HashMap::new()));
        let reader_closed = Arc::new(AtomicBool::new(false));
        let reader_pending = Arc::clone(&pending);
        let reader_closed_task = Arc::clone(&reader_closed);
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if let Some(id) = v.get("id").and_then(|n| n.as_u64()) {
                        let waiter = reader_pending.lock().remove(&id);
                        if let Some(tx) = waiter {
                            let _ = tx.send(v.get("result").cloned().unwrap_or(Value::Null));
                        }
                    }
                }
            }
            // Process exited — mark closed and drop remaining waiters immediately.
            let mut p = reader_pending.lock();
            reader_closed_task.store(true, Ordering::SeqCst);
            p.clear();
        });
        *self.stdin_tx.lock().await = Some(stdin);
        {
            let mut inner = self.inner.lock();
            inner.proc = Some(child);
            inner.pending = pending;
            inner.reader_closed = reader_closed;
            inner.started = true;
        }
        Ok(true)
    }

    pub async fn start(&self) -> Result<bool> {
        let mcp_path = match Self::find_mcp_path() {
            Some(p) => p,
            None => return Ok(false),
        };
        let mut cmd = Command::new("node");
        cmd.arg(&mcp_path);
        self.start_command(cmd).await
    }

    pub async fn call(&self, method: &str, params: Value) -> Option<Value> {
        self.call_with_timeout(method, params, std::time::Duration::from_secs(5))
            .await
    }

    pub async fn call_with_timeout(
        &self,
        method: &str,
        params: Value,
        timeout: std::time::Duration,
    ) -> Option<Value> {
        let (tx, rx) = oneshot::channel();
        let (id, request, pending) = {
            let mut inner = self.inner.lock();
            if !inner.started {
                return None;
            }
            let pending = inner.pending.clone();
            let reader_closed = inner.reader_closed.clone();
            let id = inner.next_id;
            inner.next_id += 1;
            {
                let mut p = pending.lock();
                if reader_closed.load(Ordering::SeqCst) {
                    return None;
                }
                p.insert(id, tx);
            }
            let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
            (id, req, pending)
        };
        let line = match serde_json::to_string(&request) {
            Ok(s) => format!("{s}\n"),
            Err(_) => {
                pending.lock().remove(&id);
                return None;
            }
        };
        {
            let mut stdin_guard = self.stdin_tx.lock().await;
            let Some(ref mut s) = *stdin_guard else {
                pending.lock().remove(&id);
                return None;
            };
            if s.write_all(line.as_bytes()).await.is_err() || s.flush().await.is_err() {
                pending.lock().remove(&id);
                return None;
            }
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(v)) => Some(v),
            _ => {
                pending.lock().remove(&id);
                None
            }
        }
    }

    pub async fn init_code_graph(&self, version: &str) -> bool {
        // ── Native (Rust) code graph: preferred, always attempted ──
        // Spawn off the indexing onto a blocking thread so the synchronous
        // tree-sitter walk doesn't stall the tokio reactor.
        let native_ok = tokio::task::spawn_blocking(|| {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            if !crate::code_graph::should_auto_index_dir(&cwd) {
                return false;
            }
            let Some(graph) = crate::code_graph::try_get_code_graph() else {
                return false;
            };
            // Skip if this repo is already indexed.
            if let Ok(repos) = graph.list_repos() {
                if !repos.is_empty() {
                    return true;
                }
            }
            let name = cwd
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "workspace".into());
            graph
                .index_repo_bounded(&cwd, &name, crate::code_graph::STARTUP_INDEX_TIMEOUT)
                .is_ok()
        })
        .await
        .unwrap_or(false);

        // ── Legacy MCP path: only used if the JS server is reachable ──
        let mcp_started = self.inner.lock().started;
        if mcp_started {
            let _ = self
                .call(
                    "initialize",
                    json!({
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "itsy", "version": version}
                    }),
                )
                .await;
            let list = self.call("tools/call", json!({"name": "list_repos", "arguments": {}})).await;
            let already = list
                .as_ref()
                .and_then(|v| v.pointer("/content/0/text"))
                .and_then(|t| t.as_str())
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .and_then(|v| v.get("total").cloned())
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            if already == 0 {
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let _ = self
                    .call(
                        "tools/call",
                        json!({
                            "name": "index_repo",
                            "arguments": {"path": cwd.to_string_lossy(), "name": cwd.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()}
                        }),
                    )
                    .await;
            }
        }

        native_ok || mcp_started
    }

    pub fn kill(&self) {
        if let Ok(mut stdin_guard) = self.stdin_tx.try_lock() {
            *stdin_guard = None;
        }
        let child_opt = {
            let mut inner = self.inner.lock();
            inner.started = false;
            {
                let mut p = inner.pending.lock();
                inner.reader_closed.store(true, Ordering::SeqCst);
                p.clear();
            }
            inner.proc.take()
        };
        if let Some(mut c) = child_opt {
            #[cfg(unix)]
            if let Some(pid) = c.id() {
                let _ = nix::sys::signal::killpg(
                    nix::unistd::Pid::from_raw(pid as i32),
                    nix::sys::signal::Signal::SIGKILL,
                );
            }
            let _ = c.start_kill();
            if c.try_wait().ok().flatten().is_none() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        let _ = tokio::time::timeout(Duration::from_secs(2), c.wait()).await;
                    });
                }
            }
        }
    }
}

impl Default for McpBridge {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `new()` builds an idle bridge with `next_id == 1`.
    #[test]
    fn new_starts_idle() {
        let b = McpBridge::new();
        let inner = b.inner.lock();
        assert!(inner.proc.is_none());
        assert!(!inner.started);
        assert!(b.stdin_tx.try_lock().unwrap().is_none());
        assert_eq!(inner.next_id, 1, "id counter must start at 1");
    }

    /// `Default` and `new` produce equivalent bridges.
    #[test]
    fn default_matches_new() {
        let a = McpBridge::default();
        let b = McpBridge::new();
        let ai = a.inner.lock();
        let bi = b.inner.lock();
        assert_eq!(ai.next_id, bi.next_id);
        assert!(ai.proc.is_none() && bi.proc.is_none());
    }

    /// `call` without a running server returns None (no panic).
    /// Anti-regression: callers must be able to invoke optimistically.
    #[tokio::test]
    async fn call_without_start_returns_none() {
        let b = McpBridge::new();
        let r = b.call("tools/list", serde_json::json!({})).await;
        assert!(r.is_none(), "call before start must safely return None");
    }

    /// `kill` on an idle bridge is a no-op (no panic).
    #[test]
    fn kill_idle_is_noop() {
        let b = McpBridge::new();
        b.kill();
        // Subsequent kill also safe.
        b.kill();
    }

    /// `find_mcp_path` returns None when no candidates exist (default test env).
    /// Anti-regression: must not panic exploring filesystem candidates.
    #[test]
    fn find_mcp_path_handles_no_candidates() {
        // We can't easily make this return Some without dropping fixtures into
        // the cargo build dir. Just confirm the function returns without panic.
        let _ = McpBridge::find_mcp_path();
    }

    /// `init_code_graph` returns true when native graph indexes successfully,
    /// false when no graph backend and no MCP server is available.
    #[tokio::test]
    async fn init_code_graph_returns_bool() {
        let b = McpBridge::new();
        // Whatever the result, the function must NOT panic and must return a bool.
        let _result: bool = b.init_code_graph("test-version").await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_calls_timeout_cleanup_and_kill_wakeup() {
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"echo"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"ok":%s}}\n' "$id" "$id"
      ;;
    *'"method":"hang"'*)
      ;;
  esac
done
"#;
        let bridge = std::sync::Arc::new(McpBridge::new());
        let mut cmd = Command::new("bash");
        cmd.args(["-c", script]);
        assert!(bridge.start_command(cmd).await.unwrap());

        // 1. Concurrent calls must all succeed without racing on stdin.
        let (r1, r2, r3, r4) = tokio::join!(
            bridge.call("echo", json!({})),
            bridge.call("echo", json!({})),
            bridge.call("echo", json!({})),
            bridge.call("echo", json!({})),
        );
        for (i, r) in [r1, r2, r3, r4].iter().enumerate() {
            assert!(r.is_some(), "concurrent call {i} must succeed");
        }

        // 2. Timeout must clean up the pending waiter map.
        let timed = bridge
            .call_with_timeout("hang", json!({}), std::time::Duration::from_millis(120))
            .await;
        assert!(timed.is_none());
        assert!(
            bridge.inner.lock().pending.lock().is_empty(),
            "timed-out call must not leak entry in pending map"
        );

        // 3. `kill()` must wake an in-flight waiter promptly rather than waiting 5s.
        let b2 = bridge.clone();
        let killer = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            b2.kill();
        });
        let started = std::time::Instant::now();
        let killed_res = bridge.call("hang", json!({})).await;
        killer.await.unwrap();
        assert!(killed_res.is_none());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "kill() must promptly fail in-flight waiters; took {:?}",
            started.elapsed()
        );
    }
}
