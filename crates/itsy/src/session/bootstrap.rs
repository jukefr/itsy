//! Bootstrap detection.
//!
//! On first turn, scan the workspace for key config files and produce a
//! 1-2 line project summary suitable for injection into the system
//! prompt. Without this, small models waste 3-5 tool calls just to
//! establish "this is a Node 18 project with npm test, entry at
//! src/index.js".
//!
//! Output is a compact one-liner like:
//!   `Node 20 (npm) — Next.js — entry: src/app.js — build: \`npm run build\`, test: \`npm test\``
//!
//! Configuration:
//!   * `ITSY_BOOTSTRAP=false`   — disable entirely
//!   * `ITSY_BOOTSTRAP_MAX=200` — max chars of the summary injected

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};

const DEFAULT_MAX: usize = 200;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BootstrapParts {
    pub runtime: Option<String>,
    pub pm: Option<String>,
    pub framework: Option<String>,
    pub entry: Option<String>,
    pub build: Option<String>,
    pub test: Option<String>,
    pub start: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapResult {
    pub summary: String,
    pub parts: BootstrapParts,
}

#[derive(Debug, Clone)]
pub struct BootstrapOptions {
    pub workdir: PathBuf,
    pub disable: bool,
    pub max_chars: usize,
}

impl BootstrapOptions {
    pub fn for_dir(workdir: PathBuf) -> Self {
        let s = crate::settings::get();
        let max_chars = if s.bootstrap_max_chars > 0 {
            s.bootstrap_max_chars
        } else {
            DEFAULT_MAX
        };
        Self { workdir, disable: !s.bootstrap, max_chars }
    }
}

pub struct BootstrapDetector {
    opts: BootstrapOptions,
    cache: Mutex<Option<Option<BootstrapResult>>>,
}

impl BootstrapDetector {
    pub fn new(opts: BootstrapOptions) -> Self {
        Self { opts, cache: Mutex::new(None) }
    }

    /// Run detection. Cached. Returns `None` when disabled or when no
    /// known runtime/marker is present.
    pub fn detect(&self) -> Option<BootstrapResult> {
        if self.opts.disable {
            return None;
        }
        {
            let cache = self.cache.lock();
            if let Some(cached) = cache.as_ref() {
                return cached.clone();
            }
        }
        let result = scan(&self.opts.workdir);
        *self.cache.lock() = Some(result.clone());
        result
    }

    /// Format for system prompt injection. Returns `""` when disabled or when
    /// the directory has neither a detected project manifest nor visible files.
    pub fn format_for_prompt(&self) -> String {
        if self.opts.disable {
            return String::new();
        }
        let proj = self.detect().map(|r| r.summary);
        let layout = scan_workspace_layout(&self.opts.workdir);
        if proj.is_none() && layout.is_none() {
            return String::new();
        }
        let mut out = String::new();
        if let Some(summary) = proj {
            let s = if summary.chars().count() > self.opts.max_chars {
                let mut t: String =
                    summary.chars().take(self.opts.max_chars.saturating_sub(1)).collect();
                t.push('…');
                t
            } else {
                summary
            };
            out.push_str(&format!("\n\nProject: {s}"));
        }
        if let Some(files) = layout {
            let prefix = if out.is_empty() { "\n\n" } else { "\n" };
            let remaining = self.opts.max_chars.saturating_sub(out.chars().count());
            if remaining > 24 {
                let capped = if files.chars().count() > remaining {
                    let mut t: String = files.chars().take(remaining.saturating_sub(1)).collect();
                    t.push('…');
                    t
                } else {
                    files
                };
                out.push_str(&format!("{prefix}Workspace: {capped}"));
            }
        }
        out
    }

    pub fn invalidate(&self) {
        *self.cache.lock() = None;
    }
}

/// Convenience entry-point used by `Session::start`. Generates the
/// "Project:" prefix for the first turn. Empty string on no-detection.
pub fn bootstrap_context(cwd: &Path) -> String {
    BootstrapDetector::new(BootstrapOptions::for_dir(cwd.to_path_buf())).format_for_prompt()
}

/// Static 1-line summary of key development runtimes/tools available on `$PATH`
/// (cached once per process for KV-cache stability, inspired by LangChain's
/// `LocalContextMiddleware`). Prevents small models in minimal containers from
/// burning 3–4 turns discovering that e.g. `python3` or `node` is not installed.
pub fn available_runtimes_context() -> String {
    static CACHED: Lazy<String> = Lazy::new(|| {
        const PROBES: &[&str] = &[
            "python3", "node", "rustc", "cargo", "go", "gcc", "g++", "make", "git", "perl", "awk",
            "jq", "rg", "curl",
        ];
        let found: Vec<&str> = PROBES
            .iter()
            .copied()
            .filter(|cmd| which::which(cmd).is_ok())
            .collect();
        if found.is_empty() {
            String::new()
        } else {
            format!("\nEnvironment tools on PATH: {}", found.join(", "))
        }
    });
    CACHED.clone()
}

// ── scanning ────────────────────────────────────────────────────────────────

fn exists(cwd: &Path, f: &str) -> bool {
    cwd.join(f).exists()
}
fn read(cwd: &Path, f: &str) -> String {
    fs::read_to_string(cwd.join(f)).unwrap_or_default()
}
fn read_json(cwd: &Path, f: &str) -> Option<serde_json::Value> {
    serde_json::from_str(&read(cwd, f)).ok()
}

fn scan(cwd: &Path) -> Option<BootstrapResult> {
    let mut parts = BootstrapParts::default();

    if exists(cwd, "package.json") {
        scan_node(cwd, &mut parts);
    } else if exists(cwd, "pyproject.toml")
        || exists(cwd, "setup.py")
        || exists(cwd, "setup.cfg")
        || exists(cwd, "requirements.txt")
    {
        scan_python(cwd, &mut parts);
    } else if exists(cwd, "Cargo.toml") {
        scan_rust(cwd, &mut parts);
    } else if exists(cwd, "go.mod") {
        scan_go(cwd, &mut parts);
    } else if exists(cwd, "global.json")
        || !glob_ext(cwd, "sln").is_empty()
        || !glob_ext(cwd, "csproj").is_empty()
    {
        parts.runtime = Some(".NET".into());
        parts.build = Some("dotnet build".into());
        parts.test = Some("dotnet test".into());
    } else if exists(cwd, "pom.xml") {
        parts.runtime = Some("Java (Maven)".into());
        parts.build = Some("mvn package -q".into());
        parts.test = Some("mvn test -q".into());
    } else if exists(cwd, "build.gradle") || exists(cwd, "build.gradle.kts") {
        parts.runtime = Some("Java (Gradle)".into());
        let gradlew = if exists(cwd, "gradlew") { "./gradlew" } else { "gradle" };
        parts.build = Some(format!("{gradlew} build"));
        parts.test = Some(format!("{gradlew} test"));
    } else if exists(cwd, "Gemfile") {
        scan_ruby(cwd, &mut parts);
    } else if exists(cwd, "CMakeLists.txt") {
        parts.runtime = Some("C/C++".into());
        parts.pm = Some("cmake".into());
        parts.build = Some("cmake --build build".into());
    } else if exists(cwd, "Makefile") || exists(cwd, "makefile") || exists(cwd, "GNUmakefile") {
        parts.runtime = Some("C/C++".into());
        parts.pm = Some("make".into());
        parts.build = Some("make".into());
    }

    parts.runtime.as_ref()?;
    let summary = compose(&parts);
    Some(BootstrapResult { summary, parts })
}

const SKIP_LAYOUT_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
];

/// Produce a compact static 1-line workspace file overview for `cwd` (similar
/// to LangChain's LocalContextMiddleware) so the model does not waste Turn 1
/// running `find` / `ls` just to see what files exist in the working directory.
/// Returns `None` for empty directories.
fn scan_workspace_layout(cwd: &Path) -> Option<String> {
    let Ok(rd) = fs::read_dir(cwd) else {
        return None;
    };
    let mut entries: Vec<(bool, String)> = Vec::new();
    for entry in rd.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || SKIP_LAYOUT_DIRS.contains(&name.as_str()) {
            continue;
        }
        let is_dir = entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
        entries.push((is_dir, name));
    }
    if entries.is_empty() {
        return None;
    }
    // Sort directories last or alphabetically by name for deterministic KV-cache prefix.
    entries.sort_by(|a, b| a.1.cmp(&b.1));
    let total = entries.len();
    let expand_shallow = total <= 6;
    const MAX_TOP: usize = 16;
    const MAX_LAYOUT_CHARS: usize = 260;

    let mut shown: Vec<String> = Vec::new();
    for (is_dir, name) in entries.into_iter().take(MAX_TOP) {
        if is_dir && expand_shallow {
            let mut kids: Vec<String> = fs::read_dir(cwd.join(&name))
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .filter_map(|e| {
                    let kn = e.file_name().to_string_lossy().into_owned();
                    if kn.starts_with('.') || SKIP_LAYOUT_DIRS.contains(&kn.as_str()) {
                        return None;
                    }
                    let kdir = e.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
                    Some(if kdir { format!("{kn}/") } else { kn })
                })
                .collect();
            kids.sort();
            if kids.is_empty() {
                shown.push(format!("{name}/"));
            } else {
                let extra = kids.len().saturating_sub(4);
                let head: Vec<String> = kids.into_iter().take(4).collect();
                if extra > 0 {
                    shown.push(format!("{name}/ ({}, +{extra})", head.join(", ")));
                } else {
                    shown.push(format!("{name}/ ({})", head.join(", ")));
                }
            }
        } else if is_dir {
            shown.push(format!("{name}/"));
        } else {
            shown.push(name);
        }
    }
    if total > MAX_TOP {
        shown.push(format!("+{} more", total - MAX_TOP));
    }
    let joined = shown.join(", ");
    if joined.chars().count() > MAX_LAYOUT_CHARS {
        let prefix: String = joined.chars().take(MAX_LAYOUT_CHARS - 1).collect();
        Some(format!("{prefix}…"))
    } else {
        Some(joined)
    }
}

fn scan_node(cwd: &Path, parts: &mut BootstrapParts) {
    let Some(pkg) = read_json(cwd, "package.json") else { return };

    let nvmrc = read(cwd, ".nvmrc");
    let node_version_file = read(cwd, ".node-version");
    let tool_versions = read(cwd, ".tool-versions");

    let from_file = trim_nonempty(&nvmrc)
        .or_else(|| trim_nonempty(&node_version_file))
        .or_else(|| parse_tool_versions(&tool_versions, "nodejs"))
        .or_else(|| parse_tool_versions(&tool_versions, "node"));

    let from_engines = pkg
        .get("engines")
        .and_then(|e| e.get("node"))
        .and_then(|v| v.as_str())
        .map(strip_version);

    let node_ver = from_file.or(from_engines);

    parts.runtime = Some(match node_ver.as_deref().and_then(major) {
        Some(major) => format!("Node {major}"),
        None => "Node".to_string(),
    });

    let pm: &str = if exists(cwd, "pnpm-lock.yaml") {
        "pnpm"
    } else if exists(cwd, "yarn.lock") {
        "yarn"
    } else {
        "npm"
    };
    parts.pm = Some(pm.into());

    if let Some(scripts) = pkg.get("scripts").and_then(|s| s.as_object()) {
        if scripts.contains_key("build") {
            parts.build = Some(format!("{pm} run build"));
        }
        if let Some(t) = scripts.get("test").and_then(|v| v.as_str()) {
            if !t.contains("no test specified") {
                parts.test = Some(format!("{pm} test"));
            }
        }
        if scripts.contains_key("start") {
            parts.start = Some(format!("{pm} start"));
        } else if scripts.contains_key("dev") {
            parts.start = Some(format!("{pm} run dev"));
        }
    }

    // Prefer first bin entry over main field.
    if let Some(bin) = pkg.get("bin") {
        let first = match bin {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Object(m) => {
                m.values().next().and_then(|v| v.as_str()).map(str::to_string)
            }
            _ => None,
        };
        if let Some(p) = first {
            parts.entry = Some(p);
        }
    }
    if parts.entry.is_none() {
        if let Some(main) = pkg.get("main").and_then(|v| v.as_str()) {
            parts.entry = Some(main.to_string());
        }
    }

    // Merge dependencies + devDependencies and pick first known framework.
    let mut deps: BTreeMap<String, ()> = BTreeMap::new();
    for key in ["dependencies", "devDependencies"] {
        if let Some(obj) = pkg.get(key).and_then(|v| v.as_object()) {
            for k in obj.keys() {
                deps.insert(k.clone(), ());
            }
        }
    }
    if let Some(fw) = node_framework(&deps) {
        parts.framework = Some(fw.to_string());
    }
}

fn scan_python(cwd: &Path, parts: &mut BootstrapParts) {
    let pyver_file = read(cwd, ".python-version");
    let pyver = trim_nonempty(&pyver_file)
        .or_else(|| parse_tool_versions(&read(cwd, ".tool-versions"), "python"));
    parts.runtime = Some(match pyver.as_deref() {
        Some(v) => {
            let parts_v: Vec<&str> = v.split('.').take(2).collect();
            format!("Python {}", parts_v.join("."))
        }
        None => "Python".to_string(),
    });
    parts.pm = Some(if exists(cwd, "poetry.lock") {
        "poetry".into()
    } else if exists(cwd, "Pipfile.lock") {
        "pipenv".into()
    } else {
        "pip".into()
    });

    let blob = format!("{}\n{}", read(cwd, "pyproject.toml"), read(cwd, "requirements.txt"));
    if let Some(fw) = python_framework(&blob) {
        parts.framework = Some(fw.into());
    }

    if exists(cwd, "manage.py") {
        parts.entry = Some("manage.py".into());
        if parts.framework.is_none() {
            parts.framework = Some("django".into());
        }
    } else if exists(cwd, "app.py") {
        parts.entry = Some("app.py".into());
    } else if exists(cwd, "main.py") {
        parts.entry = Some("main.py".into());
    }
}

fn scan_rust(cwd: &Path, parts: &mut BootstrapParts) {
    parts.runtime = Some("Rust".into());
    parts.build = Some("cargo build".into());
    parts.test = Some("cargo test".into());
    let cargo = read(cwd, "Cargo.toml");
    if let Ok(doc) = toml::from_str::<toml::Value>(&cargo) {
        if let Some(bins) = doc.get("bin").and_then(|v| v.as_array()) {
            for bin in bins {
                if let Some(path) = bin.get("path").and_then(|v| v.as_str()) {
                    if cwd.join(path).is_file() {
                        parts.entry = Some(path.to_string());
                        return;
                    }
                }
                if let Some(name) = bin.get("name").and_then(|v| v.as_str()) {
                    for candidate in [
                        format!("src/bin/{name}.rs"),
                        format!("src/bin/{name}/main.rs"),
                        "src/main.rs".to_string(),
                        format!("src/{name}.rs"),
                    ] {
                        if cwd.join(&candidate).is_file() {
                            parts.entry = Some(candidate);
                            return;
                        }
                    }
                }
            }
        }
    }
    if cwd.join("src/main.rs").is_file() {
        parts.entry = Some("src/main.rs".into());
    } else if cwd.join("src/lib.rs").is_file() {
        parts.entry = Some("src/lib.rs".into());
    }
}

fn scan_go(cwd: &Path, parts: &mut BootstrapParts) {
    let gomod = read(cwd, "go.mod");
    static GO_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?m)^go\s+(\d+\.\d+)").expect("valid regex literal"));
    let ver = GO_RE.captures(&gomod).map(|c| c[1].to_string());
    parts.runtime = Some(match ver {
        Some(v) => format!("Go {v}"),
        None => "Go".into(),
    });
    parts.build = Some("go build ./...".into());
    parts.test = Some("go test ./...".into());
    if exists(cwd, "main.go") {
        parts.entry = Some("main.go".into());
    } else if exists(cwd, "cmd") {
        parts.entry = Some("cmd/".into());
    }
}

fn scan_ruby(cwd: &Path, parts: &mut BootstrapParts) {
    let rbver = trim_nonempty(&read(cwd, ".ruby-version"))
        .or_else(|| parse_tool_versions(&read(cwd, ".tool-versions"), "ruby"));
    parts.runtime = Some(match rbver.as_deref() {
        Some(v) => {
            let parts_v: Vec<&str> = v.split('.').take(2).collect();
            format!("Ruby {}", parts_v.join("."))
        }
        None => "Ruby".into(),
    });
    parts.pm = Some("bundler".into());
    if exists(cwd, ".rspec") || exists(cwd, "spec") {
        parts.test = Some("bundle exec rspec".into());
    } else if exists(cwd, "Rakefile") {
        parts.test = Some("rake test".into());
    }
}

fn compose(p: &BootstrapParts) -> String {
    let mut segs: Vec<String> = Vec::new();
    let runtime = p.runtime.clone().unwrap_or_default();
    match &p.pm {
        Some(pm) => segs.push(format!("{runtime} ({pm})")),
        None => segs.push(runtime),
    }
    if let Some(fw) = &p.framework {
        segs.push(fw.clone());
    }
    if let Some(entry) = &p.entry {
        segs.push(format!("entry: {entry}"));
    }
    let mut cmds: Vec<String> = Vec::new();
    if let Some(b) = &p.build {
        cmds.push(format!("build: `{b}`"));
    }
    if let Some(t) = &p.test {
        cmds.push(format!("test: `{t}`"));
    }
    if let Some(s) = &p.start {
        cmds.push(format!("run: `{s}`"));
    }
    if !cmds.is_empty() {
        segs.push(cmds.join(", "));
    }
    segs.join(" — ")
}

// ── helpers ─────────────────────────────────────────────────────────────────

fn glob_ext(dir: &Path, ext: &str) -> Vec<String> {
    let Ok(read) = fs::read_dir(dir) else { return Vec::new() };
    read.filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if Path::new(&name).extension().map(|x| x == ext).unwrap_or(false) {
                Some(name)
            } else {
                None
            }
        })
        .collect()
}

fn parse_tool_versions(content: &str, tool: &str) -> Option<String> {
    if content.is_empty() {
        return None;
    }
    let pat = format!(r"(?im)^{tool}\s+([\d.]+)");
    Regex::new(&pat).ok().and_then(|re| re.captures(content)).map(|c| c[1].to_string())
}

fn trim_nonempty(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() { None } else { Some(t.to_string()) }
}

fn strip_version(v: &str) -> String {
    v.chars().filter(|c| c.is_ascii_digit() || *c == '.').collect()
}

fn major(v: &str) -> Option<String> {
    v.split('.').next().filter(|s| !s.is_empty()).map(str::to_string)
}

fn node_framework<K: AsRef<str>>(deps: &BTreeMap<K, ()>) -> Option<&'static str> {
    let has = |name: &str| deps.keys().any(|k| k.as_ref() == name);
    if has("next") {
        Some("Next.js")
    } else if has("nuxt") {
        Some("Nuxt.js")
    } else if has("@angular/core") {
        Some("Angular")
    } else if has("react") {
        Some("React")
    } else if has("vue") {
        Some("Vue")
    } else if has("svelte") {
        Some("Svelte")
    } else if has("express") {
        Some("Express")
    } else if has("fastify") {
        Some("Fastify")
    } else if has("koa") {
        Some("Koa")
    } else if has("nestjs") || has("@nestjs/core") {
        Some("NestJS")
    } else if has("electron") {
        Some("Electron")
    } else {
        None
    }
}

fn python_framework(content: &str) -> Option<&'static str> {
    let lc = content.to_lowercase();
    if lc.contains("fastapi") {
        Some("FastAPI")
    } else if lc.contains("django") {
        Some("Django")
    } else if lc.contains("flask") {
        Some("Flask")
    } else if lc.contains("starlette") {
        Some("Starlette")
    } else if lc.contains("aiohttp") {
        Some("aiohttp")
    } else if lc.contains("tornado") {
        Some("Tornado")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Pure helpers ───────────────────────────────────────────────────────

    #[test]
    fn strip_version_keeps_only_digits_and_dots() {
        assert_eq!(strip_version("v1.2.3"), "1.2.3");
        assert_eq!(strip_version("^1.0.0"), "1.0.0");
        assert_eq!(strip_version("~2.5.1"), "2.5.1");
        assert_eq!(strip_version(">=3.0.0-beta"), "3.0.0");
    }

    #[test]
    fn major_extracts_leading_segment() {
        assert_eq!(major("1.2.3"), Some("1".into()));
        assert_eq!(major("18.19.0"), Some("18".into()));
        assert!(major("").is_none());
    }

    #[test]
    fn trim_nonempty_filters_blanks() {
        assert_eq!(trim_nonempty("hello"), Some("hello".into()));
        assert_eq!(trim_nonempty("  hello  "), Some("hello".into()));
        assert!(trim_nonempty("").is_none());
        assert!(trim_nonempty("   ").is_none());
    }

    #[test]
    fn parse_tool_versions_extracts_pinned_version() {
        let content = "nodejs 18.19.0\npython 3.11.4\nrust 1.75.0";
        assert_eq!(parse_tool_versions(content, "nodejs"), Some("18.19.0".into()));
        assert_eq!(parse_tool_versions(content, "python"), Some("3.11.4".into()));
        assert_eq!(parse_tool_versions(content, "rust"), Some("1.75.0".into()));
        // Missing tool → None.
        assert!(parse_tool_versions(content, "ruby").is_none());
        // Empty → None.
        assert!(parse_tool_versions("", "nodejs").is_none());
    }

    // ── Python framework detection ─────────────────────────────────────────

    #[test]
    fn python_framework_matches_known_libs() {
        // Higher-priority frameworks come first in the cascade.
        assert_eq!(python_framework("dependencies: fastapi\n"), Some("FastAPI"));
        assert_eq!(python_framework("Django>=4.0"), Some("Django"));
        assert_eq!(python_framework("flask==2.3.0"), Some("Flask"));
        assert_eq!(python_framework("from starlette import"), Some("Starlette"));
        assert_eq!(python_framework("import aiohttp"), Some("aiohttp"));
        assert_eq!(python_framework("import tornado"), Some("Tornado"));
        assert!(python_framework("just plain old python").is_none());
    }

    /// FastAPI wins over Starlette even if both names appear — FastAPI is the
    /// higher-priority match. Anti-regression for ordering.
    #[test]
    fn python_framework_fastapi_wins_over_starlette() {
        // FastAPI depends on Starlette, so any FastAPI project also has Starlette.
        // Pin that the cascade picks the more specific framework first.
        let content = "fastapi==0.100\nstarlette==0.27";
        assert_eq!(python_framework(content), Some("FastAPI"));
    }

    // ── Node framework detection ───────────────────────────────────────────

    fn deps_with(names: &[&str]) -> BTreeMap<String, ()> {
        names.iter().map(|n| (n.to_string(), ())).collect()
    }

    #[test]
    fn node_framework_recognises_known_libraries() {
        assert_eq!(node_framework(&deps_with(&["next"])), Some("Next.js"));
        assert_eq!(node_framework(&deps_with(&["nuxt"])), Some("Nuxt.js"));
        assert_eq!(node_framework(&deps_with(&["@angular/core"])), Some("Angular"));
        assert_eq!(node_framework(&deps_with(&["react"])), Some("React"));
        assert_eq!(node_framework(&deps_with(&["vue"])), Some("Vue"));
        assert_eq!(node_framework(&deps_with(&["svelte"])), Some("Svelte"));
        assert_eq!(node_framework(&deps_with(&["express"])), Some("Express"));
        assert_eq!(node_framework(&deps_with(&["fastify"])), Some("Fastify"));
        assert_eq!(node_framework(&deps_with(&["nestjs"])), Some("NestJS"));
        assert_eq!(node_framework(&deps_with(&["@nestjs/core"])), Some("NestJS"));
        assert_eq!(node_framework(&deps_with(&["electron"])), Some("Electron"));
        assert!(node_framework(&deps_with(&["unknown-lib"])).is_none());
    }

    /// Next.js wins over React because both are typically present in a Next project.
    /// Anti-regression for the cascade order — Next is the more specific signal.
    #[test]
    fn node_framework_next_wins_over_react() {
        assert_eq!(node_framework(&deps_with(&["next", "react"])), Some("Next.js"));
    }

    // ── End-to-end scan via tempdirs ──────────────────────────────────────

    #[test]
    fn bootstrap_context_empty_dir_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = bootstrap_context(dir.path());
        assert!(ctx.is_empty(), "empty dir must produce empty context; got {ctx:?}");
    }

    #[test]
    fn bootstrap_context_detects_cargo_project() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"),
            "[package]\nname=\"x\"\nversion=\"0.1.0\"\nedition=\"2021\"\n").unwrap();
        let ctx = bootstrap_context(dir.path());
        assert!(ctx.contains("Project:"), "expected Project: prefix; got {ctx:?}");
        // The cargo metadata path should mention Rust somewhere.
        assert!(ctx.to_lowercase().contains("rust") || ctx.contains("Cargo"),
            "must reference Rust/Cargo; got {ctx:?}");
    }

    #[test]
    fn bootstrap_context_detects_node_project_with_framework() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("package.json"), r#"{
            "name":"x",
            "dependencies":{"react":"^18.0.0","next":"^14.0.0"},
            "scripts":{"test":"jest"}
        }"#).unwrap();
        let ctx = bootstrap_context(dir.path());
        assert!(ctx.contains("Project:"));
        // Next.js takes priority over React.
        assert!(ctx.contains("Next.js"), "must report Next.js framework; got {ctx:?}");
    }

    #[test]
    fn bootstrap_context_detects_python_with_django() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("requirements.txt"), "django>=4.2\npsycopg2==2.9.6\n").unwrap();
        std::fs::write(dir.path().join("setup.py"), "from setuptools import setup\nsetup()").unwrap();
        let ctx = bootstrap_context(dir.path());
        assert!(ctx.contains("Project:"));
        assert!(ctx.to_lowercase().contains("django"),
            "must report Django framework; got {ctx:?}");
    }

    #[test]
    fn scan_rust_respects_explicit_bin_path_and_never_hallucinates_missing_file() {
        // Explicit `path = "src/bin/mycli.rs"` must be used when present.
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src/bin")).unwrap();
        std::fs::write(dir.path().join("src/bin/mycli.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[[bin]]\nname = \"mycli\"\npath = \"src/bin/mycli.rs\"\n",
        )
        .unwrap();
        let res = scan(dir.path()).unwrap();
        assert_eq!(res.parts.entry.as_deref(), Some("src/bin/mycli.rs"));

        // When `[[bin]]` names a binary without an existing file, fall back to src/lib.rs
        // rather than inventing a nonexistent `src/<name>.rs`.
        let dir2 = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir2.path().join("src")).unwrap();
        std::fs::write(dir2.path().join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        std::fs::write(
            dir2.path().join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[[bin]]\nname = \"ghost\"\n",
        )
        .unwrap();
        let res2 = scan(dir2.path()).unwrap();
        assert_eq!(res2.parts.entry.as_deref(), Some("src/lib.rs"));
    }

    #[test]
    fn bootstrap_context_surfaces_workspace_files_even_without_manifest() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), "{}\n").unwrap();
        std::fs::write(dir.path().join("loader.py"), "x = 1\n").unwrap();
        std::fs::create_dir_all(dir.path().join("pkg")).unwrap();
        std::fs::write(dir.path().join("pkg/pricing.py"), "pass\n").unwrap();
        // Hidden/ignored dirs must never pollute the layout.
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::create_dir_all(dir.path().join("__pycache__")).unwrap();

        let ctx = bootstrap_context(dir.path());
        assert!(ctx.contains("Workspace:"), "expected Workspace layout; got {ctx:?}");
        assert!(ctx.contains("config.json"), "got {ctx:?}");
        assert!(ctx.contains("loader.py"), "got {ctx:?}");
        assert!(ctx.contains("pkg/ (pricing.py)"), "expected shallow dir expansion; got {ctx:?}");
        assert!(!ctx.contains(".git") && !ctx.contains("__pycache__"), "got {ctx:?}");
    }

    #[test]
    fn bootstrap_context_detects_makefile_project() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Makefile"), "test:\n\techo ok\n").unwrap();
        let ctx = bootstrap_context(dir.path());
        assert!(ctx.contains("Project: C/C++ (make)"), "got {ctx:?}");
        assert!(ctx.contains("Workspace: Makefile"), "got {ctx:?}");
    }

    #[test]
    fn available_runtimes_context_is_stable_and_concise() {
        let a = available_runtimes_context();
        let b = available_runtimes_context();
        assert_eq!(a, b, "runtime context must stay byte-identical for KV-cache reuse");
        if !a.is_empty() {
            assert!(a.starts_with("\nEnvironment tools on PATH: "), "got {a:?}");
            assert!(a.len() < 160, "runtime line should stay ultra-concise: {a:?}");
        }
    }
}
