//! Generic MCP JSON-RPC client over a child process's stdin/stdout.
//!
//! Connects TO external MCP servers and exposes their tools (and other
//! capabilities: resources, prompts, sampling, completion, logging, ping)
//! to the agent. Maintains a shared line demuxer per server so concurrent
//! requests can interleave safely. Auto-reconnects on transport failure.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

static MCP_SERVER_MODE: AtomicBool = AtomicBool::new(false);

/// Mark this process as running in `--mcp` server mode so external MCP servers
/// cannot be spawned recursively (fork-bomb guard).
pub fn set_mcp_server_mode(enabled: bool) {
    MCP_SERVER_MODE.store(enabled, Ordering::SeqCst);
}

/// True when the current process is acting as an `--mcp` JSON-RPC server over stdio.
pub fn is_mcp_server_mode() -> bool {
    MCP_SERVER_MODE.load(Ordering::SeqCst)
}

use anyhow::{anyhow, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;

use crate::security::{sanitize_tool_output, sanitized_child_env};

const PROTOCOL_VERSION: &str = "2024-11-05";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RECONNECT_ATTEMPTS: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(rename = "inputSchema", default)]
    pub input_schema: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpResource {
    pub uri: String,
    #[serde(default)]
    pub name: String,
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpPrompt {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Default)]
pub struct ServerCapabilities {
    pub tools: bool,
    pub resources: bool,
    pub prompts: bool,
    pub sampling: bool,
    pub logging: bool,
    pub completion: bool,
}

#[derive(Debug, Clone)]
pub struct McpStatus {
    pub name: String,
    pub connected: bool,
    pub command: String,
    pub tools: Vec<String>,
    pub resources: Vec<String>,
    pub prompts: Vec<String>,
    pub capabilities: ServerCapabilities,
}

pub struct McpClient {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub auto_approve: Vec<String>,
    stdin_tx: tokio::sync::Mutex<Option<ChildStdin>>,
    inner: Mutex<Inner>,
}

type PendingMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

struct Inner {
    proc: Option<Child>,
    pending: PendingMap,
    reader_closed: Arc<AtomicBool>,
    tools: Vec<McpToolDef>,
    resources: Vec<McpResource>,
    prompts: Vec<McpPrompt>,
    capabilities: ServerCapabilities,
    connected: bool,
    next_id: u64,
}

impl McpClient {
    pub fn new(name: impl Into<String>, command: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            name: name.into(),
            command: command.into(),
            args,
            env: HashMap::new(),
            auto_approve: Vec::new(),
            stdin_tx: tokio::sync::Mutex::new(None),
            inner: Mutex::new(Inner {
                proc: None,
                pending: Arc::new(Mutex::new(HashMap::new())),
                reader_closed: Arc::new(AtomicBool::new(true)),
                tools: Vec::new(),
                resources: Vec::new(),
                prompts: Vec::new(),
                capabilities: ServerCapabilities::default(),
                connected: false,
                next_id: 1,
            }),
        }
    }

    /// Returns true if `(command, args)` would recursively launch `itsy --mcp`
    /// (fork-bomb protection, ported from upstream smallcode #82 `d19a820`).
    pub fn is_self_reference(command: &str, args: &[String]) -> bool {
        let has_mcp_flag = args.iter().any(|a| a == "--mcp");
        if !has_mcp_flag {
            return false;
        }
        let base = std::path::Path::new(command)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(command)
            .to_ascii_lowercase();
        if base == "itsy" || base == "itsy.exe" {
            return true;
        }
        if let (Ok(curr), Ok(resolved)) = (
            std::env::current_exe().and_then(|p| p.canonicalize()),
            which::which(command).ok().map(|p| p.canonicalize()).unwrap_or_else(|| std::path::Path::new(command).canonicalize()),
        ) {
            if curr == resolved {
                return true;
            }
        }
        false
    }

    /// Start (or restart) the server process and run the JSON-RPC
    /// initialize handshake. Discovers tools/resources/prompts based on
    /// advertised capabilities.
    pub async fn start(&self) -> Result<()> {
        // Refuse to act as an MCP host while already running as an MCP server,
        // or when a server entry points back at `itsy --mcp` (fork-bomb guard).
        if MCP_SERVER_MODE.load(Ordering::SeqCst)
            || std::env::var("ITSY_MCP_SERVER").ok().as_deref() == Some("1")
        {
            return Err(anyhow!(
                "refusing to spawn external MCP server '{}' while running in --mcp server mode",
                self.name
            ));
        }
        if Self::is_self_reference(&self.command, &self.args) {
            return Err(anyhow!(
                "refusing to spawn self-referential MCP server '{}' ({})",
                self.name,
                self.command
            ));
        }

        // Tear down any existing process before respawning to avoid leaking children.
        self.disconnect_async().await;

        // Build env: inherit but strip host secrets unless explicitly re-exported
        let mut env_map = sanitized_child_env();
        for (k, v) in &self.env {
            env_map.insert(k.clone(), v.clone());
        }

        let mut cmd = Command::new(&self.command);
        cmd.args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .env_clear();
        #[cfg(unix)]
        cmd.process_group(0);
        for (k, v) in &env_map {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let reader_closed = Arc::new(AtomicBool::new(false));
        let reader_pending = Arc::clone(&pending);
        let reader_closed_task = Arc::clone(&reader_closed);

        // Shared line demuxer: every line is parsed and dispatched to the
        // matching waiter by id. Unknown lines are dropped silently.
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
                if let Some(id) = v.get("id").and_then(|n| n.as_u64()) {
                    let waiter = reader_pending.lock().remove(&id);
                    if let Some(tx) = waiter {
                        if v.get("error").is_some() {
                            // Surface errors as Null result; callers see no result.
                            let _ = tx.send(Value::Null);
                        } else {
                            let _ = tx.send(v.get("result").cloned().unwrap_or(Value::Null));
                        }
                    }
                }
                // Notifications (no id) are accepted but ignored — we don't
                // yet route server->client requests like sampling/createMessage.
            }
            // Server exited or closed stdout: mark closed and wake all pending
            // callers immediately instead of letting them hang until timeout.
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
            inner.connected = false;
        }

        // Advertise client capabilities: we support sampling so MCP servers
        // know they may issue createMessage requests back to us.
        let init = self
            .call(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "sampling": {},
                        "roots": { "listChanged": false },
                    },
                    "clientInfo": { "name": "itsy", "version": env!("CARGO_PKG_VERSION") },
                }),
            )
            .await;

        let Some(init_result) = init else {
            self.disconnect_async().await;
            return Err(anyhow!("MCP initialize failed for {}", self.name));
        };

        // Parse server capabilities so we know what to discover.
        let caps = init_result.get("capabilities").cloned().unwrap_or(Value::Null);
        let server_caps = ServerCapabilities {
            tools: caps.get("tools").is_some(),
            resources: caps.get("resources").is_some(),
            prompts: caps.get("prompts").is_some(),
            sampling: caps.get("sampling").is_some(),
            logging: caps.get("logging").is_some(),
            completion: caps.get("completion").is_some(),
        };

        // Notify the server that init is complete.
        self.send_notification("notifications/initialized", json!({})).await;

        {
            let mut inner = self.inner.lock();
            inner.capabilities = server_caps.clone();
            inner.connected = true;
        }

        // Capability-gated discovery.
        if server_caps.tools {
            if let Some(result) = self.call("tools/list", json!({})).await {
                if let Some(arr) = result.get("tools").and_then(|v| v.as_array()) {
                    let parsed: Vec<McpToolDef> = arr
                        .iter()
                        .filter_map(|t| serde_json::from_value(t.clone()).ok())
                        .collect();
                    self.inner.lock().tools = parsed;
                }
            }
        }
        if server_caps.resources {
            if let Some(result) = self.call("resources/list", json!({})).await {
                if let Some(arr) = result.get("resources").and_then(|v| v.as_array()) {
                    let parsed: Vec<McpResource> = arr
                        .iter()
                        .filter_map(|r| serde_json::from_value(r.clone()).ok())
                        .collect();
                    self.inner.lock().resources = parsed;
                }
            }
        }
        if server_caps.prompts {
            if let Some(result) = self.call("prompts/list", json!({})).await {
                if let Some(arr) = result.get("prompts").and_then(|v| v.as_array()) {
                    let parsed: Vec<McpPrompt> = arr
                        .iter()
                        .filter_map(|p| serde_json::from_value(p.clone()).ok())
                        .collect();
                    self.inner.lock().prompts = parsed;
                }
            }
        }

        Ok(())
    }

    /// Issue a JSON-RPC request and await the response (10s timeout).
    /// Returns None if the call times out, the server is unreachable,
    /// or the response contains an error.
    pub async fn call(&self, method: &str, params: Value) -> Option<Value> {
        let (tx, rx) = oneshot::channel();
        let (id, pending_map, request_line) = {
            let mut inner = self.inner.lock();
            let pending_map = inner.pending.clone();
            let reader_closed = inner.reader_closed.clone();
            let id = inner.next_id;
            inner.next_id += 1;
            let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
            let line = format!("{}\n", serde_json::to_string(&req).ok()?);
            {
                let mut p = pending_map.lock();
                if reader_closed.load(Ordering::SeqCst) {
                    return None;
                }
                p.insert(id, tx);
            }
            (id, pending_map, line)
        };

        {
            let mut stdin_guard = self.stdin_tx.lock().await;
            let Some(ref mut s) = *stdin_guard else {
                pending_map.lock().remove(&id);
                return None;
            };
            if s.write_all(request_line.as_bytes()).await.is_err() || s.flush().await.is_err() {
                pending_map.lock().remove(&id);
                return None;
            }
        }

        match tokio::time::timeout(REQUEST_TIMEOUT, rx).await {
            Ok(Ok(v)) if !v.is_null() => Some(v),
            _ => {
                pending_map.lock().remove(&id);
                None
            }
        }
    }

    /// Fire-and-forget JSON-RPC notification (no `id`, no response).
    pub async fn send_notification(&self, method: &str, params: Value) {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        let line = match serde_json::to_string(&msg) {
            Ok(s) => format!("{s}\n"),
            Err(_) => return,
        };
        let mut stdin_guard = self.stdin_tx.lock().await;
        let Some(ref mut s) = *stdin_guard else { return };
        let _ = s.write_all(line.as_bytes()).await;
        let _ = s.flush().await;
    }

    /// Call a tool by name. Auto-reconnects once on transport failure.
    /// Tool output is sanitized before returning.
    pub async fn call_tool(&self, name: &str, args: Value) -> Result<Value> {
        for attempt in 0..=MAX_RECONNECT_ATTEMPTS {
            let connected = self.inner.lock().connected;
            if !connected {
                if attempt == MAX_RECONNECT_ATTEMPTS {
                    return Err(anyhow!("MCP server '{}' not connected", self.name));
                }
                let _ = self.start().await;
                continue;
            }

            let prefix = format!("mcp__{}__", self.name);
            let wire_name = name.strip_prefix(&prefix).unwrap_or(name);
            let result = self.call("tools/call", json!({"name": wire_name, "arguments": args})).await;
            if let Some(v) = result {
                // Extract text content + isError flag, mirroring JS.
                let content = v.get("content").and_then(|c| c.as_array()).cloned().unwrap_or_default();
                let text = content
                    .iter()
                    .filter(|c| c.get("type").and_then(|t| t.as_str()) == Some("text"))
                    .filter_map(|c| c.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n");
                let is_error = v.get("isError").and_then(|b| b.as_bool()).unwrap_or(false);
                let clean = sanitize_tool_output(&text);
                if is_error {
                    return Err(anyhow!(if clean.is_empty() { "MCP tool returned error".into() } else { clean }));
                }
                return Ok(json!({ "result": if clean.is_empty() { "(no output)".into() } else { clean } }));
            }

            // Transport failure / timeout — mark disconnected and retry.
            self.inner.lock().connected = false;
            if attempt == MAX_RECONNECT_ATTEMPTS {
                return Err(anyhow!("MCP call timed out after {} attempts", attempt + 1));
            }
        }
        Err(anyhow!("MCP call failed"))
    }

    // ── Resources ────────────────────────────────────────────────────

    pub async fn list_resources(&self) -> Vec<McpResource> {
        if let Some(result) = self.call("resources/list", json!({})).await {
            if let Some(arr) = result.get("resources").and_then(|v| v.as_array()) {
                let parsed: Vec<McpResource> = arr
                    .iter()
                    .filter_map(|r| serde_json::from_value(r.clone()).ok())
                    .collect();
                self.inner.lock().resources = parsed.clone();
                return parsed;
            }
        }
        self.inner.lock().resources.clone()
    }

    pub async fn read_resource(&self, uri: &str) -> Result<Value> {
        self.call("resources/read", json!({"uri": uri}))
            .await
            .ok_or_else(|| anyhow!("resource read failed for {uri}"))
    }

    // ── Prompts ──────────────────────────────────────────────────────

    pub async fn list_prompts(&self) -> Vec<McpPrompt> {
        if let Some(result) = self.call("prompts/list", json!({})).await {
            if let Some(arr) = result.get("prompts").and_then(|v| v.as_array()) {
                let parsed: Vec<McpPrompt> = arr
                    .iter()
                    .filter_map(|p| serde_json::from_value(p.clone()).ok())
                    .collect();
                self.inner.lock().prompts = parsed.clone();
                return parsed;
            }
        }
        self.inner.lock().prompts.clone()
    }

    pub async fn get_prompt(&self, name: &str, args: Value) -> Result<Value> {
        self.call("prompts/get", json!({"name": name, "arguments": args}))
            .await
            .ok_or_else(|| anyhow!("prompt fetch failed for {name}"))
    }

    // ── Sampling / Completion / Logging / Ping ───────────────────────

    /// Forward a sampling/createMessage request to the LLM. The caller
    /// supplies a closure that does the actual chat completion; this
    /// keeps this module free of model-client coupling.
    pub async fn handle_sampling<F, Fut>(&self, params: Value, sampler: F) -> Result<Value>
    where
        F: FnOnce(Value) -> Fut,
        Fut: std::future::Future<Output = Result<Value>>,
    {
        sampler(params).await
    }

    /// Issue a completion/complete request — used by some MCP servers
    /// for argument autocompletion in prompts.
    pub async fn complete(&self, reference: Value, argument: Value) -> Option<Value> {
        self.call("completion/complete", json!({"ref": reference, "argument": argument})).await
    }

    /// Adjust the log level on the server side (logging capability).
    pub async fn set_log_level(&self, level: &str) -> bool {
        self.call("logging/setLevel", json!({"level": level})).await.is_some()
    }

    /// Ping the server. Returns true if the pong arrived within the
    /// request timeout. Suitable for keepalive loops.
    pub async fn ping(&self) -> bool {
        self.call("ping", json!({})).await.is_some()
    }

    // ── Inspection ───────────────────────────────────────────────────

    pub fn get_tool_defs(&self) -> Vec<Value> {
        let inner = self.inner.lock();
        let server_name = &self.name;
        inner
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("mcp__{server_name}__{}", t.name),
                        "description": format!("[{server_name}] {}", t.description),
                        "parameters": if t.input_schema.is_null() {
                            json!({"type": "object", "properties": {}})
                        } else {
                            t.input_schema.clone()
                        },
                    }
                })
            })
            .collect()
    }

    pub fn is_mcp_tool(&self, name: &str) -> bool {
        let prefix = format!("mcp__{}__", self.name);
        if let Some(stripped) = name.strip_prefix(&prefix) {
            let tools = &self.inner.lock().tools;
            return tools.is_empty() || tools.iter().any(|t| t.name == stripped);
        }
        if name.starts_with("mcp__") {
            return false;
        }
        self.inner.lock().tools.iter().any(|t| t.name == name)
    }

    pub fn capabilities(&self) -> ServerCapabilities {
        self.inner.lock().capabilities.clone()
    }

    pub fn status(&self) -> McpStatus {
        let inner = self.inner.lock();
        McpStatus {
            name: self.name.clone(),
            connected: inner.connected && !inner.reader_closed.load(Ordering::SeqCst),
            command: self.command.clone(),
            tools: inner.tools.iter().map(|t| t.name.clone()).collect(),
            resources: inner.resources.iter().map(|r| r.uri.clone()).collect(),
            prompts: inner.prompts.iter().map(|p| p.name.clone()).collect(),
            capabilities: inner.capabilities.clone(),
        }
    }

    pub async fn disconnect_async(&self) {
        *self.stdin_tx.lock().await = None;
        let child_opt = {
            let mut inner = self.inner.lock();
            inner.connected = false;
            {
                let mut p = inner.pending.lock();
                inner.reader_closed.store(true, Ordering::SeqCst);
                p.clear();
            }
            inner.proc.take()
        };
        if let Some(mut child) = child_opt {
            kill_mcp_child_group(&mut child);
            let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        }
    }

    pub fn disconnect(&self) {
        if let Ok(mut guard) = self.stdin_tx.try_lock() {
            *guard = None;
        }
        let child_opt = {
            let mut inner = self.inner.lock();
            inner.connected = false;
            {
                let mut p = inner.pending.lock();
                inner.reader_closed.store(true, Ordering::SeqCst);
                p.clear();
            }
            inner.proc.take()
        };
        if let Some(mut child) = child_opt {
            kill_mcp_child_group(&mut child);
            if child.try_wait().ok().flatten().is_none() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                    });
                }
            }
        }
    }
}

fn kill_mcp_child_group(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = nix::sys::signal::killpg(
            nix::unistd::Pid::from_raw(pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        );
    }
    let _ = child.start_kill();
}

impl Drop for McpClient {
    fn drop(&mut self) {
        self.disconnect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_reference_detects_itsy_mcp_variants() {
        assert!(McpClient::is_self_reference("itsy", &["--mcp".into()]));
        assert!(McpClient::is_self_reference("/usr/local/bin/itsy", &["--classic".into(), "--mcp".into()]));
        assert!(!McpClient::is_self_reference("itsy", &["--version".into()]));
        assert!(!McpClient::is_self_reference("node", &["server.js".into(), "--mcp".into()]));
    }

    #[test]
    fn is_mcp_tool_isolates_prefixes_per_server() {
        let a = McpClient::new("alpha", "echo", Vec::new());
        a.inner.lock().tools.push(McpToolDef {
            name: "search".into(),
            description: "desc".into(),
            input_schema: Value::Null,
        });
        assert!(a.is_mcp_tool("mcp__alpha__search"));
        assert!(a.is_mcp_tool("search"));
        assert!(!a.is_mcp_tool("mcp__beta__search"), "must not claim another server's mcp__ tool");
        assert!(!a.is_mcp_tool("mcp__alpha__unknown"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn call_tool_strips_server_prefix_on_the_wire() {
        // Minimal stdio MCP echo server implemented with a short inline bash loop.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"capabilities":{"tools":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping","description":"ping"}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      tool=$(printf '%s\n' "$line" | sed -n 's/.*"name":"\([^"]*\)".*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"called:%s"}]}}\n' "$id" "$tool"
      ;;
  esac
done
"#;
        let client = McpClient::new("demo", "bash", vec!["-c".into(), script.into()]);
        client.start().await.unwrap();
        let defs = client.get_tool_defs();
        assert_eq!(defs[0]["function"]["name"], "mcp__demo__ping");
        let out = client.call_tool("mcp__demo__ping", json!({})).await.unwrap();
        assert_eq!(out["result"], "called:ping", "wire tool name must have mcp__demo__ stripped");
        client.disconnect_async().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn call_returns_promptly_when_server_exits_without_replying() {
        // Server completes initialize, then exits immediately on the next request without replying.
        let script = r#"
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"capabilities":{}}}\n' "$id"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *)
      exit 0
      ;;
  esac
done
"#;
        let client = McpClient::new("crasher", "bash", vec!["-c".into(), script.into()]);
        client.start().await.unwrap();
        let started = std::time::Instant::now();
        let res = client.call("ping", json!({})).await;
        assert!(res.is_none());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "in-flight call must fail immediately on stdout EOF, not wait 10s REQUEST_TIMEOUT; took {:?}",
            started.elapsed()
        );
        // Subsequent call after EOF must also fail immediately, and status must reflect disconnected.
        assert!(!client.status().connected, "status().connected must be false after server EOF");
        let started2 = std::time::Instant::now();
        assert!(client.call("ping", json!({})).await.is_none());
        assert!(started2.elapsed() < Duration::from_secs(1));
        client.disconnect_async().await;
    }
}
