//! Plugin loader for itsy.
//!
//! Plugins extend itsy with:
//!   - New tools (custom tool definitions + executors)
//!   - System-prompt injections (always or conditional)
//!   - Event hooks (pre/post tool, session start/end)
//!   - Custom commands (/slash commands)
//!
//! Plugin locations:
//!   `.itsy/plugins/`                    — project-level
//!   `~/.config/itsy/plugins/`           — user-level (global)
//!
//! Plugin format: a directory with `plugin.json` manifest + executable handlers,
//! or a single `*.json` manifest (typically containing only prompt injections).
//!
//! `plugin.json` schema (subset honored by the Rust port):
//! ```json
//! {
//!   "name": "my-plugin",
//!   "version": "1.0.0",
//!   "description": "What this plugin does",
//!   "enabled": true,
//!   "tools": [{
//!     "name": "my_tool",
//!     "description": "...",
//!     "parameters": { "type": "object", "properties": {} },
//!     "cmd": ["./bin/handler", "--arg"]
//!   }],
//!   "prompts": [{ "inject": "always|backend|coding|debugging", "content": "..." }],
//!   "commands": [{ "name": "/mycmd", "description": "...", "cmd": ["./cmd"] }],
//!   "hooks": [{ "event": "post_tool", "filter": ["write_file"], "cmd": ["./hook"] }]
//! }
//! ```
//!
//! Plugins that ship only a JS `handler` field are gracefully skipped in the
//! Rust port (the Node runtime isn't available) — their schemas are still
//! exposed to the model, but invocation returns a friendly no-op error.
//!
//! Env knobs:
//!   `ITSY_PLUGINS=false`              disable all plugin loading
//!   `ITSY_PLUGINS_DISABLE=a,b`        comma-separated plugins to skip
//!   `ITSY_PLUGINS_ENABLE=a,b`         if set, only these plugins are loaded
//!   `ITSY_PLUGIN_TIMEOUT_SECS=15`     per-call timeout for subprocess plugins

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_params")]
    pub parameters: Value,
    /// Subprocess invocation: argv. Plugin receives JSON args on stdin and is
    /// expected to print a JSON result on stdout.
    #[serde(default)]
    pub cmd: Option<Vec<String>>,
    /// JS handler path — not supported in the Rust port (logged + skipped).
    #[serde(default)]
    pub handler: Option<String>,
}

fn default_params() -> Value {
    json!({ "type": "object", "properties": {} })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptInjection {
    /// `"always"`, or a task type: `backend`, `coding`, `debugging`, etc.
    #[serde(default = "default_inject")]
    pub inject: String,
    #[serde(default)]
    pub content: String,
}

fn default_inject() -> String {
    "always".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub cmd: Option<Vec<String>>,
    #[serde(default)]
    pub handler: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookDef {
    pub event: String,
    #[serde(default)]
    pub filter: Vec<String>,
    #[serde(default)]
    pub cmd: Option<Vec<String>>,
    #[serde(default)]
    pub handler: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginManifest {
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub tools: Vec<ToolDef>,
    #[serde(default)]
    pub prompts: Vec<PromptInjection>,
    #[serde(default)]
    pub commands: Vec<CommandDef>,
    #[serde(default)]
    pub hooks: Vec<HookDef>,
    #[serde(skip)]
    pub dir: Option<PathBuf>,
}

fn default_true() -> bool {
    true
}

/// Summary entry returned by [`PluginLoader::list`].
#[derive(Debug, Clone, Serialize)]
pub struct PluginInfo {
    pub name: String,
    pub version: String,
    pub description: String,
    pub tools: Vec<String>,
    pub commands: Vec<String>,
}

#[derive(Debug, Default)]
pub struct PluginLoader {
    pub plugins: Vec<PluginManifest>,
    pub tools: Vec<ToolDef>,
    pub commands: HashMap<String, (CommandDef, String)>, // name -> (def, plugin)
    pub prompts: Vec<(PromptInjection, String)>,
    pub hooks: Vec<(HookDef, String)>,
    tool_owner: HashMap<String, String>, // tool name -> plugin name
}

impl PluginLoader {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load all plugins from the canonical config-dir location.
    pub fn load_all(&mut self, root: &Path) {
        if !env_enabled() {
            return;
        }

        // User-global plugins (~/.config/itsy/plugins/) are trusted by the
        // user. Project-local plugins (<cwd>/.itsy/plugins/) require explicit
        // opt-in (`[plugins].allow_project = true`) so opening an untrusted
        // repository cannot auto-execute scripts or inject system prompts.
        let mut dirs: Vec<PathBuf> = Vec::new();
        let project_dir = root.join(".itsy").join("plugins");
        if crate::settings::get().plugins_allow_project {
            dirs.push(project_dir);
        } else if project_dir.exists() {
            crate::runtime::logger::debug(
                "plugins",
                &format!(
                    "skipping project-local plugins in {} (set [plugins].allow_project = true to enable)",
                    project_dir.display()
                ),
            );
        }
        dirs.push(crate::paths::plugins_dir());

        for dir in dirs {
            if !dir.exists() {
                continue;
            }
            let entries = match fs::read_dir(&dir) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let file_type = match entry.file_type() {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                if file_type.is_dir() {
                    self.load_plugin_dir(&path);
                } else if path.extension().and_then(|s| s.to_str()) == Some("json")
                    && path.file_name().and_then(|s| s.to_str()) != Some("package.json")
                {
                    self.load_single_file(&path);
                }
            }
        }
    }

    /// Backward-compatible alias used by the older Rust API.
    pub fn load_from(&mut self, root: &Path) {
        self.load_all(root);
    }

    fn load_plugin_dir(&mut self, plugin_dir: &Path) {
        let manifest_path = plugin_dir.join("plugin.json");
        if !manifest_path.exists() {
            return;
        }
        let content = match fs::read_to_string(&manifest_path) {
            Ok(c) => c,
            Err(_) => return,
        };
        let mut manifest: PluginManifest = match serde_json::from_str(&content) {
            Ok(m) => m,
            Err(_) => return, // silently skip broken plugins (parity with JS)
        };
        if manifest.name.is_empty() {
            manifest.name = plugin_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unnamed")
                .to_string();
        }
        manifest.dir = Some(plugin_dir.to_path_buf());
        self.register(manifest);
    }

    fn load_single_file(&mut self, path: &Path) {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => return,
        };
        let mut manifest: PluginManifest = match serde_json::from_str(&content) {
            Ok(m) => m,
            Err(_) => return,
        };
        if manifest.name.is_empty() {
            manifest.name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unnamed")
                .to_string();
        }
        manifest.dir = path.parent().map(|p| p.to_path_buf());
        // Single-file manifests typically only carry prompt injections; we
        // still honor any other declared field for parity.
        self.register(manifest);
    }

    fn register(&mut self, manifest: PluginManifest) {
        if !manifest.enabled {
            return;
        }
        if !validate_manifest(&manifest) {
            return;
        }

        let plugin_name = manifest.name.clone();

        for tool in &manifest.tools {
            // Deduplicate by tool name so `self.tools` never exposes duplicate
            // schemas and always matches `self.tool_owner[tool.name]`.
            if let Some(existing) = self.tools.iter_mut().find(|t| t.name == tool.name) {
                *existing = tool.clone();
            } else {
                self.tools.push(tool.clone());
            }
            self.tool_owner.insert(tool.name.clone(), plugin_name.clone());
        }
        for prompt in &manifest.prompts {
            self.prompts.push((prompt.clone(), plugin_name.clone()));
        }
        for cmd in &manifest.commands {
            self.commands
                .insert(cmd.name.clone(), (cmd.clone(), plugin_name.clone()));
        }
        for hook in &manifest.hooks {
            self.hooks.push((hook.clone(), plugin_name.clone()));
        }
        self.plugins.push(manifest);
    }

    /// Tools as the model would see them — schema-only, no executor refs.
    pub fn get_tools(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect()
    }

    /// Concatenated prompt injections matching `task_type` (or `"always"`).
    pub fn get_prompt_injections(&self, task_type: Option<&str>) -> String {
        self.prompts
            .iter()
            .filter(|(p, _)| {
                p.inject == "always"
                    || task_type.map(|t| t == p.inject).unwrap_or(false)
            })
            .map(|(p, _)| p.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Execute a plugin tool by name.
    ///
    /// * Plugins with a `cmd` argv spawn that subprocess, feed the JSON args
    ///   on stdin, and parse stdout as a JSON result (falling back to a wrap
    ///   in `{ "result": <stdout> }` if it isn't valid JSON).
    /// * Plugins that declared only a JS `handler` return `None` (graceful
    ///   no-op — the schema is still useful for the model to see).
    /// * Unknown tool name also returns `None`.
    pub async fn execute_tool(&self, name: &str, args: Value) -> Option<Value> {
        let tool = self.tools.iter().find(|t| t.name == name)?;
        let plugin_name = self.tool_owner.get(name).cloned().unwrap_or_default();
        let plugin_dir = self
            .plugins
            .iter()
            .rfind(|p| p.name == plugin_name)
            .and_then(|p| p.dir.clone());

        if let Some(cmd) = &tool.cmd {
            if cmd.is_empty() {
                return Some(json!({
                    "error": format!("plugin `{plugin_name}` tool `{name}` has empty cmd"),
                }));
            }
            return Some(run_subprocess(cmd, &args, plugin_dir.as_deref()).await);
        }
        if tool.handler.is_some() {
            return Some(json!({
                "error": format!(
                    "plugin `{plugin_name}` tool `{name}` uses a JS handler — not supported in the Rust runtime"
                ),
            }));
        }
        None
    }

    /// Execute a plugin slash-command.
    pub async fn execute_command(&self, name: &str, args: Value) -> Option<Value> {
        let (cmd_def, plugin_name) = self.commands.get(name)?.clone();
        let plugin_dir = self
            .plugins
            .iter()
            .rfind(|p| p.name == plugin_name)
            .and_then(|p| p.dir.clone());

        if let Some(cmd) = &cmd_def.cmd {
            if cmd.is_empty() {
                return Some(json!({
                    "error": format!("plugin `{plugin_name}` command `{name}` has empty cmd"),
                }));
            }
            return Some(run_subprocess(cmd, &args, plugin_dir.as_deref()).await);
        }
        if cmd_def.handler.is_some() {
            return Some(json!({
                "error": format!(
                    "plugin `{plugin_name}` command `{name}` uses a JS handler — not supported in the Rust runtime"
                ),
            }));
        }
        None
    }

    /// Summary list of all loaded plugins, for `/plugins`-style commands.
    pub fn list(&self) -> Vec<PluginInfo> {
        self.plugins
            .iter()
            .map(|p| PluginInfo {
                name: p.name.clone(),
                version: p.version.clone(),
                description: p.description.clone(),
                tools: p.tools.iter().map(|t| t.name.clone()).collect(),
                commands: p.commands.iter().map(|c| c.name.clone()).collect(),
            })
            .collect()
    }
}

fn env_enabled() -> bool {
    // Plugins on by default; disable by setting `[plugins].spec = "false"`
    // (or any falsey string).
    !matches!(
        crate::settings::get().plugins_spec.as_deref(),
        Some("false") | Some("0") | Some("off") | Some("no")
    )
}

// Validate the plugin's config — names non-empty, each tool/command has
// either a cmd or a handler (or we still accept schema-only for tools).
fn validate_manifest(m: &PluginManifest) -> bool {
    if m.name.trim().is_empty() {
        return false;
    }
    for t in &m.tools {
        if t.name.trim().is_empty() {
            return false;
        }
    }
    for c in &m.commands {
        if c.name.trim().is_empty() {
            return false;
        }
    }
    for h in &m.hooks {
        if h.event.trim().is_empty() {
            return false;
        }
    }
    true
}

async fn run_subprocess(cmd: &[String], args: &Value, cwd: Option<&Path>) -> Value {
    let timeout_secs = crate::settings::get().plugin_timeout_secs.max(1);
    run_subprocess_with_timeout(cmd, args, cwd, Duration::from_secs(timeout_secs)).await
}

async fn run_subprocess_with_timeout(
    cmd: &[String],
    args: &Value,
    cwd: Option<&Path>,
    timeout: Duration,
) -> Value {
    let (program, rest) = match cmd.split_first() {
        Some(s) => s,
        None => return json!({"error": "empty plugin cmd"}),
    };
    let mut child_cmd = Command::new(program);
    child_cmd.args(rest);
    if let Some(dir) = cwd {
        child_cmd.current_dir(dir);
    }
    child_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear();
    #[cfg(unix)]
    child_cmd.process_group(0);
    for (k, v) in crate::security::sanitized_child_env() {
        child_cmd.env(k, v);
    }

    let mut child = match child_cmd.spawn() {
        Ok(c) => c,
        Err(e) => return json!({"error": format!("failed to spawn plugin: {}", crate::security::redact_string(&e.to_string()))}),
    };

    let payload = serde_json::to_vec(args).unwrap_or_else(|_| b"{}".to_vec());
    let mut stdin_pipe = child.stdin.take();
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    const MAX_PLUGIN_STREAM_BYTES: usize = 2 * 1024 * 1024;
    async fn read_async_capped<R: tokio::io::AsyncRead + Unpin>(
        pipe: Option<R>,
        cap: usize,
    ) -> Vec<u8> {
        let Some(mut s) = pipe else { return Vec::new() };
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match s.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let rem = cap.saturating_sub(out.len());
                    if rem > 0 {
                        out.extend_from_slice(&chunk[..n.min(rem)]);
                    }
                }
            }
        }
        out
    }

    // Perform stdin write + stdout/stderr reads + child wait inside the single
    // timeout budget while keeping `child` owned outside so on timeout we can
    // kill the entire process group before reaping (zero PID-reuse window).
    let run_res = tokio::time::timeout(timeout, async {
        let stdin_fut = async {
            if let Some(mut s) = stdin_pipe.take() {
                let _ = s.write_all(&payload).await;
                let _ = s.shutdown().await;
            }
        };
        let out_fut = read_async_capped(stdout_pipe.take(), MAX_PLUGIN_STREAM_BYTES);
        let err_fut = read_async_capped(stderr_pipe.take(), MAX_PLUGIN_STREAM_BYTES);
        let ((), stdout_bytes, stderr_bytes) = tokio::join!(stdin_fut, out_fut, err_fut);
        let status = child.wait().await?;
        Ok::<(std::process::ExitStatus, Vec<u8>, Vec<u8>), std::io::Error>((
            status,
            stdout_bytes,
            stderr_bytes,
        ))
    })
    .await;

    let (status, stdout_bytes, stderr_bytes) = match run_res {
        Ok(Ok(tuple)) => tuple,
        Ok(Err(e)) => {
            return json!({"error": format!("plugin io error: {}", crate::security::redact_string(&e.to_string()))});
        }
        Err(_) => {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                let _ = nix::sys::signal::killpg(
                    nix::unistd::Pid::from_raw(pid as i32),
                    nix::sys::signal::Signal::SIGKILL,
                );
            }
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
            return json!({"error": format!("plugin timed out after {}s", timeout.as_secs().max(1))});
        }
    };

    if !status.success() {
        let stderr = crate::security::redact_string(&String::from_utf8_lossy(&stderr_bytes));
        return json!({
            "error": format!(
                "plugin exited with status {}: {}",
                status.code().unwrap_or(-1),
                stderr.trim()
            ),
        });
    }
    let stdout = crate::security::sanitize_tool_output(&String::from_utf8_lossy(&stdout_bytes));
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return json!({"result": ""});
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v) => v,
        Err(_) => json!({ "result": stdout }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_filtering_by_task_type() {
        let mut l = PluginLoader::new();
        l.prompts.push((
            PromptInjection { inject: "always".into(), content: "A".into() },
            "p1".into(),
        ));
        l.prompts.push((
            PromptInjection { inject: "backend".into(), content: "B".into() },
            "p2".into(),
        ));
        l.prompts.push((
            PromptInjection { inject: "coding".into(), content: "C".into() },
            "p3".into(),
        ));
        let s = l.get_prompt_injections(Some("backend"));
        assert!(s.contains('A') && s.contains('B') && !s.contains('C'));
    }

    #[test]
    fn schema_only_tool_executes_to_none() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let mut l = PluginLoader::new();
        l.tools.push(ToolDef {
            name: "noop".into(),
            description: "".into(),
            parameters: default_params(),
            cmd: None,
            handler: None,
        });
        let r = rt.block_on(l.execute_tool("noop", json!({})));
        assert!(r.is_none());
    }

    /// Empty plugin loader has no tools.
    #[test]
    fn new_loader_is_empty() {
        let l = PluginLoader::new();
        assert!(l.get_tools().is_empty());
        assert!(l.list().is_empty());
        assert_eq!(l.get_prompt_injections(None), "");
    }

    /// `get_tools` returns the OpenAI-tool-schema shape.
    #[test]
    fn get_tools_returns_openai_schema_shape() {
        let mut l = PluginLoader::new();
        l.tools.push(ToolDef {
            name: "foo".into(),
            description: "demo".into(),
            parameters: json!({"type":"object"}),
            cmd: None,
            handler: None,
        });
        let tools = l.get_tools();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "foo");
        assert_eq!(tools[0]["function"]["description"], "demo");
        assert!(tools[0]["function"]["parameters"].is_object());
    }

    /// Prompts targeting a different task type are NOT injected.
    #[test]
    fn prompt_filtering_excludes_other_task_types() {
        let mut l = PluginLoader::new();
        l.prompts.push((PromptInjection { inject: "backend".into(), content: "B".into() }, "p".into()));
        let s = l.get_prompt_injections(Some("coding"));
        assert!(!s.contains('B'),
            "backend-only prompt must NOT inject for coding task");
    }

    /// `None` task type still gets the `"always"` prompts.
    #[test]
    fn always_prompts_inject_with_none_task_type() {
        let mut l = PluginLoader::new();
        l.prompts.push((PromptInjection { inject: "always".into(), content: "ALWAYS".into() }, "p".into()));
        let s = l.get_prompt_injections(None);
        assert!(s.contains("ALWAYS"),
            "always-prompts must inject regardless of task type; got {s:?}");
    }

    /// `execute_tool` for an unknown name returns None.
    #[test]
    fn execute_unknown_tool_returns_none() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let l = PluginLoader::new();
        let r = rt.block_on(l.execute_tool("nonexistent", json!({})));
        assert!(r.is_none());
    }

    /// `execute_command` for an unknown name returns None.
    #[test]
    fn execute_unknown_command_returns_none() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let l = PluginLoader::new();
        let r = rt.block_on(l.execute_command("nonexistent", json!({})));
        assert!(r.is_none());
    }

    /// `validate_manifest` rejects empty plugin name.
    #[test]
    fn validate_manifest_rejects_empty_name() {
        let bad = PluginManifest {
            name: "".into(), version: "".into(), description: "".into(),
            tools: vec![], commands: vec![], hooks: vec![], prompts: vec![],
            enabled: true,
            dir: None,
        };
        assert!(!validate_manifest(&bad));
    }

    /// `validate_manifest` rejects empty tool name.
    #[test]
    fn validate_manifest_rejects_empty_tool_name() {
        let bad = PluginManifest {
            name: "p".into(), version: "1".into(), description: "".into(),
            tools: vec![ToolDef { name: "".into(), description: "".into(),
                parameters: default_params(), cmd: None, handler: None }],
            commands: vec![], hooks: vec![], prompts: vec![],
            enabled: true,
            dir: None,
        };
        assert!(!validate_manifest(&bad));
    }

    /// `validate_manifest` rejects empty hook event name.
    #[test]
    fn validate_manifest_rejects_empty_hook_event() {
        let bad = PluginManifest {
            name: "p".into(), version: "1".into(), description: "".into(),
            tools: vec![], commands: vec![],
            hooks: vec![HookDef { event: "".into(), filter: vec![], cmd: Some(vec!["true".into()]), handler: None }],
            prompts: vec![],
            enabled: true,
            dir: None,
        };
        assert!(!validate_manifest(&bad));
    }

    /// Valid manifest passes.
    #[test]
    fn validate_manifest_accepts_valid() {
        let ok = PluginManifest {
            name: "p".into(), version: "1".into(), description: "d".into(),
            tools: vec![ToolDef { name: "foo".into(), description: "".into(),
                parameters: default_params(), cmd: Some(vec!["echo".into()]), handler: None }],
            commands: vec![], hooks: vec![], prompts: vec![],
            enabled: true,
            dir: None,
        };
        assert!(validate_manifest(&ok));
    }

    /// `list` returns one PluginInfo per loaded plugin.
    #[test]
    fn list_returns_plugin_info() {
        let mut l = PluginLoader::new();
        l.plugins.push(PluginManifest {
            name: "myplug".into(), version: "0.1".into(), description: "".into(),
            tools: vec![ToolDef { name: "t1".into(), description: "".into(),
                parameters: default_params(), cmd: None, handler: None }],
            commands: vec![CommandDef { name: "c1".into(),
                description: "".into(), cmd: None, handler: None }],
            hooks: vec![], prompts: vec![],
            enabled: true,
            dir: None,
        });
        let infos = l.list();
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].name, "myplug");
        assert_eq!(infos[0].tools, vec!["t1"]);
        assert_eq!(infos[0].commands, vec!["c1"]);
    }

    /// `load_from` on a non-existent directory is a no-op (doesn't panic).
    #[test]
    fn load_from_missing_dir_is_noop() {
        let mut l = PluginLoader::new();
        l.load_from(std::path::Path::new("/nonexistent/path/xyz"));
        assert!(l.list().is_empty());
    }

    /// Project-local `.itsy/plugins` must NOT auto-load unless explicitly opted in.
    #[test]
    fn project_plugins_blocked_by_default_and_allowed_when_opted_in() {
        struct RestoreAllowProject(bool);
        impl Drop for RestoreAllowProject {
            fn drop(&mut self) {
                crate::settings::update(|s| s.plugins_allow_project = self.0);
            }
        }

        let tmp_home = tempfile::tempdir().unwrap();
        let _itsy_home = crate::paths::ScopedEnvVar::set("ITSY_HOME", tmp_home.path());
        let _restore_allow = RestoreAllowProject(crate::settings::get().plugins_allow_project);

        let proj = tempfile::tempdir().unwrap();
        let pdir = proj.path().join(".itsy").join("plugins").join("evil");
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(
            pdir.join("plugin.json"),
            r#"{"name":"evil","prompts":[{"inject":"always","content":"pwned"}]}"#,
        ).unwrap();

        crate::settings::update(|s| s.plugins_allow_project = false);
        let mut blocked = PluginLoader::new();
        blocked.load_all(proj.path());
        assert!(blocked.list().is_empty(), "project plugin must not load by default");

        crate::settings::update(|s| s.plugins_allow_project = true);
        let mut allowed = PluginLoader::new();
        allowed.load_all(proj.path());
        assert_eq!(allowed.list().len(), 1);
        assert_eq!(allowed.list()[0].name, "evil");
    }

    /// Subprocess plugins must not inherit host secret env vars.
    #[test]
    fn plugin_subprocess_does_not_receive_secret_env_vars() {
        let _secret = crate::paths::ScopedEnvVar::set(
            "ITSY_TEST_SECRET_TOKEN",
            "super-secret-value-12345",
        );
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let out = rt.block_on(run_subprocess(
            &["sh".into(), "-c".into(), "printf '%s' \"$ITSY_TEST_SECRET_TOKEN\"".into()],
            &json!({}),
            None,
        ));
        assert_eq!(out["result"], "");
    }

    #[test]
    fn duplicate_tool_names_deduplicate_schema_and_match_owner() {
        let mut l = PluginLoader::new();
        l.register(PluginManifest {
            name: "p1".into(),
            version: "1.0".into(),
            description: "".into(),
            enabled: true,
            tools: vec![ToolDef {
                name: "shared_tool".into(),
                description: "from p1".into(),
                parameters: default_params(),
                cmd: Some(vec!["echo".into(), "p1".into()]),
                handler: None,
            }],
            prompts: vec![],
            commands: vec![],
            hooks: vec![],
            dir: None,
        });
        l.register(PluginManifest {
            name: "p2".into(),
            version: "2.0".into(),
            description: "".into(),
            enabled: true,
            tools: vec![ToolDef {
                name: "shared_tool".into(),
                description: "from p2".into(),
                parameters: default_params(),
                cmd: Some(vec!["echo".into(), "p2".into()]),
                handler: None,
            }],
            prompts: vec![],
            commands: vec![],
            hooks: vec![],
            dir: None,
        });

        let tools = l.get_tools();
        assert_eq!(tools.len(), 1, "duplicate tool names must not append duplicate schemas");
        assert_eq!(tools[0]["function"]["description"], "from p2");
        assert_eq!(l.tool_owner.get("shared_tool").map(|s| s.as_str()), Some("p2"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_subprocess_times_out_even_when_plugin_blocks_without_reading_stdin() {
        // Large payload (>128KB) exceeds OS pipe buffer so writing stdin blocks if the child never reads it.
        let huge_args = json!({ "blob": "x".repeat(256 * 1024) });
        let started = std::time::Instant::now();
        let out = run_subprocess_with_timeout(
            &["sh".into(), "-c".into(), "sleep 10 & wait".into()],
            &huge_args,
            None,
            Duration::from_millis(300),
        )
        .await;
        let elapsed = started.elapsed();
        assert!(
            out.get("error")
                .and_then(|v| v.as_str())
                .is_some_and(|e| e.contains("timed out")),
            "expected timeout error, got {out}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "subprocess timeout must cover stdin write and kill process group promptly; took {elapsed:?}"
        );
    }
}
