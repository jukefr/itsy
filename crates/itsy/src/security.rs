//! Centralised redaction, ANSI stripping,
//! shell escaping, and path safety utilities.

use std::path::{Component, Path, PathBuf};

use once_cell::sync::Lazy;
use regex::Regex;

pub struct SecretPattern {
    pub name: &'static str,
    pub re: Regex,
}

pub static SECRET_PATTERNS: Lazy<Vec<SecretPattern>> = Lazy::new(|| {
    vec![
        SecretPattern { name: "openai_key", re: Regex::new(r"\bsk-(?:proj-|ant-|or-)?[A-Za-z0-9_-]{20,}\b").expect("valid regex literal") },
        SecretPattern { name: "anthropic_key", re: Regex::new(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b").expect("valid regex literal") },
        SecretPattern { name: "bearer", re: Regex::new(r"\b[Bb]earer\s+[A-Za-z0-9_\-.=:+/]{16,}").expect("valid regex literal") },
        SecretPattern { name: "github_pat", re: Regex::new(r"\bghp_[A-Za-z0-9]{30,}\b").expect("valid regex literal") },
        SecretPattern { name: "github_oauth", re: Regex::new(r"\bgho_[A-Za-z0-9]{30,}\b").expect("valid regex literal") },
        SecretPattern { name: "google_api", re: Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").expect("valid regex literal") },
        SecretPattern { name: "aws_key", re: Regex::new(r"\bAKIA[0-9A-Z]{16}\b").expect("valid regex literal") },
        SecretPattern { name: "jwt", re: Regex::new(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b").expect("valid regex literal") },
        SecretPattern { name: "slack", re: Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b").expect("valid regex literal") },
        SecretPattern {
            name: "env_api_key",
            re: Regex::new(r#"\b([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|API)[A-Z0-9_]*)\s*=\s*["']?([^\s"'\n]{8,})["']?"#).expect("valid regex literal"),
        },
        // Private key blocks are normally handled by an offline tool; the
        // multi-line form does not work with the regex crate's default DOTALL
        // semantics so we approximate with the (?s) flag.
        SecretPattern { name: "private_key", re: Regex::new(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----").expect("valid regex literal") },
    ]
});

pub static ALWAYS_REDACT_KEYS: &[&str] = &[
    "password", "passwd", "pwd", "secret", "token", "api_key", "apikey",
    "authorization", "auth", "bearer", "cookie", "session_token", "refresh_token",
    "access_token", "private_key", "client_secret", "webhook_secret",
    "openai_api_key", "anthropic_api_key", "deepseek_api_key",
];

fn is_already_redacted_or_template_placeholder(val: &str) -> bool {
    let inner = val
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(val);
    if inner.starts_with("[REDACTED:")
        && inner.ends_with(']')
        && !inner[10..inner.len() - 1].contains(']')
    {
        return true;
    }
    // Angle-bracket template placeholders such as `<your-aws-access-key-id>` or `<API_KEY>`.
    // Specific key formats (AWS `AKIA...`, OpenAI `sk-...`, GitHub `ghp_...`, etc.)
    // run before `env_api_key` and are still redacted even if wrapped in `<...>`.
    if val.len() >= 3
        && val.starts_with('<')
        && val.ends_with('>')
        && val[1..val.len() - 1]
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return true;
    }
    false
}

/// Redact secrets from a string, returning `(redacted_text, match_count)`.
pub fn redact_string_checked(input: &str) -> (String, usize) {
    if input.is_empty() {
        return (String::new(), 0);
    }
    let mut out = input.to_string();
    let mut count = 0usize;
    for sp in SECRET_PATTERNS.iter() {
        if !sp.re.is_match(&out) {
            continue;
        }
        if sp.name == "env_api_key" {
            let mut local_count = 0usize;
            let replaced = sp.re.replace_all(&out, |caps: &regex::Captures<'_>| {
                let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                let key = caps.get(1).map(|m| m.as_str()).unwrap_or("");
                let val = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                if is_already_redacted_or_template_placeholder(val) {
                    full.to_string()
                } else {
                    local_count += 1;
                    format!("{key}=[REDACTED:env_value]")
                }
            });
            if local_count > 0 {
                count += local_count;
                out = replaced.into_owned();
            }
        } else {
            let tag = format!("[REDACTED:{}]", sp.name);
            let mut local_count = 0usize;
            let replaced = sp.re.replace_all(&out, |_caps: &regex::Captures<'_>| {
                local_count += 1;
                tag.clone()
            });
            if local_count > 0 {
                count += local_count;
                out = replaced.into_owned();
            }
        }
    }
    (out, count)
}

/// Redact secrets from a string. Returns the string with sensitive
/// substrings replaced by `[REDACTED:<kind>]`.
pub fn redact_string(input: &str) -> String {
    redact_string_checked(input).0
}

/// Recursively redact a JSON-like value.
pub fn redact_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => serde_json::Value::String(redact_string(s)),
        serde_json::Value::Array(arr) => serde_json::Value::Array(arr.iter().map(redact_value).collect()),
        serde_json::Value::Object(obj) => {
            let mut out = serde_json::Map::with_capacity(obj.len());
            for (k, v) in obj {
                if ALWAYS_REDACT_KEYS.contains(&k.to_lowercase().as_str()) {
                    out.insert(k.clone(), serde_json::Value::String("[REDACTED]".into()));
                } else {
                    out.insert(k.clone(), redact_value(v));
                }
            }
            serde_json::Value::Object(out)
        }
        _ => value.clone(),
    }
}

static SENSITIVE_PATH_RES: Lazy<Vec<Regex>> = Lazy::new(|| {
    vec![
        Regex::new(r"(?i)[/\\]\.ssh(?:[/\\]|$)").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.aws[/\\](?:credentials|config)$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.gnupg(?:[/\\]|$)").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.netrc$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.npmrc$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.pypirc$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.git-credentials$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]etc[/\\](?:shadow|gshadow|sudoers(?:\.d[/\\].*)?)$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]proc[/\\][^/\\]+[/\\]environ$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.password-store(?:[/\\]|$)").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.docker[/\\]config\.json$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.kube[/\\]config$").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.config[/\\]gcloud(?:[/\\]|$)").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.azure(?:[/\\]|$)").expect("valid regex literal"),
        Regex::new(r"(?i)[/\\]\.config[/\\]itsy[/\\](?:config\.toml|\.env)$").expect("valid regex literal"),
    ]
});

/// Truncate `s` to at most `max_bytes` bytes without splitting a UTF-8 codepoint.
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Return the trailing slice of `s` of at most `max_bytes` bytes on a UTF-8 char boundary.
pub fn tail_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

#[derive(Debug)]
pub struct SafePath {
    pub full_path: PathBuf,
    pub display_path: String,
}

#[derive(Debug, Clone, Copy)]
pub struct PathOptions {
    pub allow_outside: bool,
    pub allow_home: bool,
}

impl Default for PathOptions {
    fn default() -> Self {
        // Many real-world tasks instruct the model to read or write files
        // outside the working directory (e.g. `/data/...`, `/tmp/...`,
        // `/etc/...`). Refusing them outright forces the model into
        // brittle workarounds (or fabricating the data, as IQ2-quant
        // models tend to do). Sensitive paths are still blocked by the
        // SENSITIVE_PATH_RES list further down.
        //
        // Default ON; set `[security].allow_outside_paths = false`
        // (or `--allow-outside-paths false`) to force the legacy
        // strict-confinement behavior.
        Self {
            allow_outside: crate::settings::get().allow_outside_paths,
            allow_home: false,
        }
    }
}

/// Resolve a user-supplied path safely against `cwd`. Mirrors
/// `safeResolvePath` semantics.
pub fn safe_resolve_path(req_path: &str, cwd: &Path, options: PathOptions) -> Result<SafePath, String> {
    if req_path.is_empty() {
        return Err("path must be a non-empty string".into());
    }
    if req_path.contains('\0') {
        return Err("path contains NUL byte".into());
    }

    let mut home_root: Option<PathBuf> = None;
    let mut candidate = req_path.to_string();
    if candidate == "~" || candidate.starts_with("~/") || candidate.starts_with("~\\") {
        if !options.allow_home {
            return Err("home-relative paths are blocked".into());
        }
        let home = dirs::home_dir().ok_or_else(|| "no home directory".to_string())?;
        home_root = Some(std::fs::canonicalize(&home).unwrap_or_else(|_| normalize(&home)));
        let rest = candidate
            .strip_prefix("~/")
            .or_else(|| candidate.strip_prefix("~\\"))
            .unwrap_or("")
            .trim_start_matches(['/', '\\']);
        candidate = if rest.is_empty() {
            home.to_string_lossy().into_owned()
        } else {
            home.join(rest).to_string_lossy().into_owned()
        };
    }
    if let Some(stripped) = candidate.strip_prefix("./") {
        candidate = stripped.to_string();
    } else if let Some(stripped) = candidate.strip_prefix(".\\") {
        candidate = stripped.to_string();
    }

    let cwd = std::fs::canonicalize(cwd).unwrap_or_else(|_| normalize(cwd));
    let candidate_path = Path::new(&candidate);
    let raw_full = if candidate_path.is_absolute() {
        candidate_path.to_path_buf()
    } else {
        cwd.join(candidate_path)
    };
    let lexical = normalize(&raw_full);
    // Resolve symlinks on the target or its deepest existing ancestor so a
    // symlink inside `cwd` pointing to `/etc/shadow` or outside `cwd` cannot
    // bypass either SENSITIVE_PATH_RES or `allow_outside == false`.
    let resolved = resolve_with_symlinks(&lexical)?;

    for check_path in [&lexical, &resolved] {
        let s = check_path.to_string_lossy();
        for re in SENSITIVE_PATH_RES.iter() {
            if re.is_match(&s) {
                return Err("path is sensitive (auth credentials)".into());
            }
        }
    }

    if !options.allow_outside {
        let in_cwd = resolved.starts_with(&cwd);
        let in_home = home_root
            .as_ref()
            .is_some_and(|home| resolved.starts_with(home));
        if !in_cwd && !in_home {
            return Err("path resolves outside project root".into());
        }
    }

    let full = resolved;
    let full_str = full.to_string_lossy();
    let display = pathdiff(&full, &cwd).unwrap_or_else(|| {
        full.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| full_str.to_string())
    });

    Ok(SafePath { full_path: full, display_path: display })
}

/// Maximum symlink hops followed before failing with a loop error
/// (matches Linux `SYMLOOP_MAX`).
const MAX_SYMLINK_DEPTH: u8 = 40;

/// Canonicalize `path` if it exists; otherwise walk up to resolve any
/// dangling symlink targets (bounded to prevent cycles) and canonicalize the
/// deepest existing ancestor, re-appending normalized remaining components.
/// Returns `Err` if symlink resolution exceeds [`MAX_SYMLINK_DEPTH`] or
/// cannot read a symlink target.
pub(crate) fn resolve_with_symlinks(path: &Path) -> Result<PathBuf, String> {
    resolve_with_symlinks_depth(path, 0)
}

fn resolve_with_symlinks_depth(path: &Path, depth: u8) -> Result<PathBuf, String> {
    if depth >= MAX_SYMLINK_DEPTH {
        return Err("too many levels of symbolic links".into());
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Ok(canon);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(meta) = std::fs::symlink_metadata(cur) {
            if meta.file_type().is_symlink() {
                let link_target = std::fs::read_link(cur)
                    .map_err(|e| format!("failed to read symlink: {e}"))?;
                let base = cur.parent().unwrap_or_else(|| Path::new("/"));
                let mut target = if link_target.is_absolute() {
                    link_target
                } else {
                    // Canonicalize `base` before joining a relative target so
                    // `../` inside a symlinked parent resolves against the real
                    // physical parent directory rather than collapsing lexically.
                    let canon_base = std::fs::canonicalize(base).unwrap_or_else(|_| normalize(base));
                    canon_base.join(link_target)
                };
                for part in tail.into_iter().rev() {
                    target.push(part);
                }
                let next = normalize(&target);
                return resolve_with_symlinks_depth(&next, depth + 1);
            }
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let mut out = canon_parent;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return Ok(normalize(&out));
        }
        cur = parent;
    }
    Ok(normalize(path))
}

fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn pathdiff(target: &Path, base: &Path) -> Option<String> {
    let target_comps: Vec<_> = target.components().collect();
    let base_comps: Vec<_> = base.components().collect();
    let mut i = 0;
    while i < target_comps.len() && i < base_comps.len() && target_comps[i] == base_comps[i] {
        i += 1;
    }
    let mut out = PathBuf::new();
    for _ in i..base_comps.len() {
        out.push("..");
    }
    for c in &target_comps[i..] {
        out.push(c.as_os_str());
    }
    Some(out.to_string_lossy().into_owned())
}

// ─── Shell escaping ─────────────────────────────────────────────────────────

pub fn escape_shell_arg(value: &str) -> String {
    // The JS version throws on NUL; we instead strip NUL bytes so a single
    // malformed input can't silently collapse an arg into "" and shift the
    // meaning of a command. NUL is never valid in a POSIX shell argument
    // anyway.
    let cleaned: String = value.chars().filter(|c| *c != '\0').collect();
    if cfg!(windows) {
        // CMD: wrap in double quotes, double internal double-quotes.
        format!("\"{}\"", cleaned.replace('"', "\"\""))
    } else {
        // POSIX: single-quote, escape any embedded single quote with '\\''
        format!("'{}'", cleaned.replace('\'', "'\\''"))
    }
}

/// Strict variant that mirrors the JS `escapeShellArg` semantics: returns an
/// `Err` if `value` contains a NUL byte. Useful where callers want to surface
/// the input error explicitly rather than rely on the lenient strip.
pub fn try_escape_shell_arg(value: &str) -> Result<String, &'static str> {
    if value.contains('\0') {
        return Err("shell argument contains NUL byte");
    }
    Ok(escape_shell_arg(value))
}

pub fn build_command(base: &str, trusted: &[&str], user_args: &[&str]) -> String {
    let mut parts: Vec<String> = vec![base.to_string()];
    for t in trusted {
        parts.push((*t).to_string());
    }
    for u in user_args {
        parts.push(escape_shell_arg(u));
    }
    parts.join(" ")
}

// ─── ANSI / control-char stripping ──────────────────────────────────────────

static ANSI_RES: Lazy<Vec<Regex>> = Lazy::new(|| {
    vec![
        Regex::new(r"\x1b\[[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]").expect("valid regex literal"),
        Regex::new(r"\x1b\][\x20-\x7e]*?(?:\x07|\x1b\\)").expect("valid regex literal"),
        Regex::new(r"\x1b[PX\^_][\x20-\x7e]*?\x1b\\").expect("valid regex literal"),
        Regex::new(r"\x1b[@-_]").expect("valid regex literal"),
        Regex::new(r"[\x80-\x9f]").expect("valid regex literal"),
    ]
});

static C0_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]").expect("valid regex literal"));

pub fn strip_ansi(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = input.to_string();
    for re in ANSI_RES.iter() {
        out = re.replace_all(&out, "").into_owned();
    }
    C0_RE.replace_all(&out, "").into_owned()
}

/// Strip ANSI/control sequences, redact secret-like values, normalize CRLF,
/// and return `(sanitized, redacted_match_count)`.
pub fn sanitize_tool_output_checked(input: &str) -> (String, usize) {
    let stripped = strip_ansi(input);
    let (redacted, count) = redact_string_checked(&stripped);
    (redacted.replace("\r\n", "\n"), count)
}

pub fn sanitize_tool_output(input: &str) -> String {
    sanitize_tool_output_checked(input).0
}

static PEM_BEGIN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"-----BEGIN [A-Z ]*PRIVATE KEY-----").expect("valid regex literal"));
static PEM_END_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"-----END [A-Z ]*PRIVATE KEY-----").expect("valid regex literal"));

/// Sanitize `all_lines[range]` while also redacting multi-line PEM private-key
/// blocks spanning `all_lines` (even when `range` slices into the middle of a
/// block) without shifting line numbers.
/// Returns `(sanitized_lines, one_indexed_redacted_line_numbers)`.
pub fn sanitize_lines_checked(
    all_lines: &[&str],
    range: std::ops::Range<usize>,
) -> (Vec<String>, Vec<usize>) {
    let mut pem_spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < all_lines.len() {
        let raw = all_lines[i];
        if raw.contains("BEGIN") || raw.contains('\x1b') {
            let stripped = strip_ansi(raw);
            if PEM_BEGIN_RE.is_match(&stripped) && !PEM_END_RE.is_match(&stripped) {
                if let Some(end_rel) = all_lines[i + 1..].iter().position(|l| {
                    (l.contains("END") || l.contains('\x1b')) && PEM_END_RE.is_match(&strip_ansi(l))
                }) {
                    let end_idx = i + 1 + end_rel;
                    pem_spans.push((i, end_idx));
                    i = end_idx + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    let in_pem_block = |line_idx: usize| -> bool {
        pem_spans.iter().any(|&(s, e)| line_idx >= s && line_idx <= e)
    };

    let start = range.start.min(all_lines.len());
    let end = range.end.min(all_lines.len()).max(start);
    let mut out = Vec::with_capacity(end - start);
    let mut redacted_lines = Vec::new();

    for (offset, &raw_line) in all_lines[start..end].iter().enumerate() {
        let idx = start + offset;
        if in_pem_block(idx) {
            let stripped = strip_ansi(raw_line).replace("\r\n", "\n");
            let line_out = if let Some(m) = PEM_BEGIN_RE.find(&stripped) {
                let (prefix_clean, _) = redact_string_checked(&stripped[..m.start()]);
                format!("{prefix_clean}[REDACTED:private_key]")
            } else if let Some(m) = PEM_END_RE.find(&stripped) {
                let (suffix_clean, _) = redact_string_checked(&stripped[m.end()..]);
                format!("[REDACTED:private_key]{suffix_clean}")
            } else {
                "[REDACTED:private_key]".to_string()
            };
            out.push(line_out);
            redacted_lines.push(idx + 1);
        } else {
            let (clean, red) = sanitize_tool_output_checked(raw_line);
            if red > 0 {
                redacted_lines.push(idx + 1);
            }
            out.push(clean);
        }
    }

    (out, redacted_lines)
}

/// Ambient environment variable names that must never leak into untrusted
/// subprocesses (MCP servers, plugins) unless explicitly opted in.
pub const SECRET_ENV_VARS: &[&str] = &[
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY",
    "OPENAI_COMPAT_API_KEY", "OPENROUTER_API_KEY",
    "GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN", "GH_TOKEN", "GITLAB_TOKEN",
    "NPM_TOKEN", "HF_TOKEN", "PYPI_TOKEN", "DATABASE_URL",
    "SSH_AUTH_SOCK", "ITSY_API_KEY",
];

/// Returns `true` if `name` looks like an environment variable holding a
/// secret, credential, API key, or session token.
pub fn is_secret_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if SECRET_ENV_VARS.iter().any(|k| *k == upper) {
        return true;
    }
    const SECRET_SUFFIXES: &[&str] = &[
        "_API_KEY",
        "_SECRET",
        "_SECRET_KEY",
        "_TOKEN",
        "_PASSWORD",
        "_PASSWD",
        "_PRIVATE_KEY",
        "_CREDENTIALS",
        "_AUTH_TOKEN",
    ];
    SECRET_SUFFIXES.iter().any(|suf| upper.ends_with(suf))
}

/// Snapshot the current process environment with all secret/credential
/// variables stripped out, suitable for passing to untrusted child processes
/// after `.env_clear()`.
pub fn sanitized_child_env() -> std::collections::HashMap<String, String> {
    std::env::vars()
        .filter(|(k, _)| !is_secret_env_name(k))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_paths_are_blocked_even_when_allow_outside_is_true() {
        let cwd = Path::new("/tmp");
        let opts = PathOptions { allow_outside: true, allow_home: false };
        for p in [
            "/home/alice/.ssh/id_rsa",
            "/home/alice/.ssh",
            "/home/alice/.aws/credentials",
            "/home/alice/.aws/config",
            "/home/alice/.gnupg/secring.gpg",
            "/home/alice/.netrc",
            "/home/alice/.npmrc",
            "/home/alice/.pypirc",
            "/home/alice/.git-credentials",
            "/etc/shadow",
            "/etc/gshadow",
            "/etc/sudoers",
            "/etc/sudoers.d/wheel",
            "/proc/self/environ",
            "/home/alice/.password-store/bank.gpg",
            "/home/alice/.docker/config.json",
            "/home/alice/.kube/config",
            "/home/alice/.config/gcloud/credentials.db",
            "/home/alice/.azure/accessTokens.json",
            "/home/alice/.config/itsy/config.toml",
            "/home/alice/.config/itsy/.env",
        ] {
            let res = safe_resolve_path(p, cwd, opts);
            assert!(res.is_err(), "expected sensitive path to be blocked: {p}");
        }
    }

    #[test]
    fn bare_tilde_does_not_panic_when_allow_home_is_true() {
        let cwd = Path::new("/tmp");
        let opts = PathOptions { allow_outside: true, allow_home: true };
        let res = safe_resolve_path("~", cwd, opts);
        assert!(res.is_ok(), "bare ~ should resolve cleanly: {:?}", res.err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_blocked_for_both_outside_and_sensitive() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("secret.txt");
        std::fs::write(&outside_file, "nope").unwrap();

        let link_outside = root.path().join("escape_link");
        std::os::unix::fs::symlink(&outside_file, &link_outside).unwrap();

        let strict = PathOptions { allow_outside: false, allow_home: false };
        assert!(
            safe_resolve_path("escape_link", root.path(), strict).is_err(),
            "symlink outside cwd must be blocked when allow_outside=false"
        );

        let link_shadow = root.path().join("shadow_link");
        std::os::unix::fs::symlink("/etc/shadow", &link_shadow).unwrap();
        let loose = PathOptions { allow_outside: true, allow_home: false };
        assert!(
            safe_resolve_path("shadow_link", root.path(), loose).is_err(),
            "symlink to /etc/shadow must be blocked even when allow_outside=true"
        );
    }

    #[test]
    fn truncate_and_tail_utf8_respect_char_boundaries() {
        let s = "hello — world 🚀!";
        for n in 0..=s.len() + 2 {
            let head = truncate_utf8(s, n);
            assert!(head.len() <= n);
            assert!(s.starts_with(head));
            let tail = tail_utf8(s, n);
            assert!(tail.len() <= n);
            assert!(s.ends_with(tail));
        }
    }

    #[test]
    fn secret_env_name_catches_known_and_pattern_secrets() {
        assert!(is_secret_env_name("OPENAI_API_KEY"));
        assert!(is_secret_env_name("CUSTOM_SERVICE_TOKEN"));
        assert!(is_secret_env_name("my_db_password"));
        assert!(is_secret_env_name("SSH_AUTH_SOCK"));
        assert!(!is_secret_env_name("PATH"));
        assert!(!is_secret_env_name("HOME"));
        assert!(!is_secret_env_name("RUST_LOG"));
    }

    #[test]
    fn double_dot_filename_inside_cwd_is_allowed_while_parent_traversal_is_blocked() {
        let dir = tempfile::tempdir().unwrap();
        let strict = PathOptions { allow_outside: false, allow_home: false };
        let inside = safe_resolve_path("..notes.txt", dir.path(), strict);
        assert!(
            inside.is_ok(),
            "a file literally named `..notes.txt` inside cwd must be allowed: {:?}",
            inside.err()
        );
        let escape = safe_resolve_path("../outside.txt", dir.path(), strict);
        assert!(escape.is_err(), "actual parent traversal `../outside.txt` must be blocked");
    }

    #[test]
    fn allow_home_contains_tilde_paths_to_home_without_allowing_escape() {
        let cwd = tempfile::tempdir().unwrap();
        let opts = PathOptions { allow_outside: false, allow_home: true };
        // A normal path under $HOME must succeed even when allow_outside=false.
        let inside_home = safe_resolve_path("~/nonexistent-itsy-test-file.txt", cwd.path(), opts);
        assert!(
            inside_home.is_ok(),
            "~/file under $HOME should be allowed when allow_home=true: {:?}",
            inside_home.err()
        );
        // Traversing out of $HOME via `~/../../...` must be blocked when allow_outside=false.
        let escaped_home = safe_resolve_path("~/../../../../etc/hosts", cwd.path(), opts);
        assert!(
            escaped_home.is_err(),
            "~/../../../../etc/hosts must be blocked when allow_outside=false"
        );
        // Absolute path outside both cwd and home must still be blocked.
        let abs_outside = safe_resolve_path("/etc/hosts", cwd.path(), opts);
        assert!(
            abs_outside.is_err(),
            "absolute path outside cwd must be blocked when allow_outside=false"
        );
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_escaping_cwd_is_blocked() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let nonexistent_outside = outside.path().join("will_be_created.txt");
        let dangling = root.path().join("dangling_escape");
        std::os::unix::fs::symlink(&nonexistent_outside, &dangling).unwrap();

        let strict = PathOptions { allow_outside: false, allow_home: false };
        assert!(
            safe_resolve_path("dangling_escape", root.path(), strict).is_err(),
            "dangling symlink pointing outside cwd must be blocked when allow_outside=false"
        );
    }

    #[cfg(unix)]
    #[test]
    fn deep_dangling_symlink_chain_and_symlink_loop_cannot_bypass_containment() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let strict = PathOptions { allow_outside: false, allow_home: false };

        // 20-hop dangling chain (>16 hops, well within Linux SYMLOOP_MAX=40)
        // ending outside `root`: must still resolve and be blocked.
        let mut target = outside.path().join("pwned.txt");
        for i in (0..20).rev() {
            let link = root.path().join(format!("hop_{i}"));
            std::os::unix::fs::symlink(&target, &link).unwrap();
            target = link;
        }
        assert!(
            safe_resolve_path("hop_0", root.path(), strict).is_err(),
            "20-hop dangling symlink escaping cwd must be rejected"
        );

        // Cyclic symlink loop inside cwd must return an error rather than
        // falling back to a lexical in-cwd path.
        let loop_a = root.path().join("loop_a");
        let loop_b = root.path().join("loop_b");
        std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
        std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
        let err = safe_resolve_path("loop_a", root.path(), strict).unwrap_err();
        assert!(
            err.contains("symbolic links"),
            "symlink loop must error with loop message; got: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn relative_dangling_symlink_inside_symlinked_dir_resolves_against_real_parent() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_sub = outside.path().join("sub");
        std::fs::create_dir(&outside_sub).unwrap();

        // root/linkdir -> outside/sub
        // outside/sub/dangling -> ../evil.txt (physical target: outside/evil.txt)
        std::os::unix::fs::symlink(&outside_sub, root.path().join("linkdir")).unwrap();
        std::os::unix::fs::symlink("../evil.txt", outside_sub.join("dangling")).unwrap();

        let strict = PathOptions { allow_outside: false, allow_home: false };
        assert!(
            safe_resolve_path("linkdir/dangling", root.path(), strict).is_err(),
            "relative dangling symlink inside symlinked dir must resolve to outside/evil.txt and be blocked"
        );

        let allow_out = PathOptions { allow_outside: true, allow_home: false };
        let resolved = safe_resolve_path("linkdir/dangling", root.path(), allow_out).unwrap();
        assert_eq!(
            resolved.full_path,
            std::fs::canonicalize(outside.path()).unwrap().join("evil.txt"),
            "must resolve relative to canonical outside/sub, not lexical root/linkdir"
        );
    }

    #[test]
    fn double_slash_after_tilde_stays_under_home() {
        let cwd = tempfile::tempdir().unwrap();
        let home = std::fs::canonicalize(dirs::home_dir().unwrap()).unwrap();
        let opts = PathOptions { allow_outside: true, allow_home: true };
        let res = safe_resolve_path("~//itsy-nonexistent-check.txt", cwd.path(), opts).unwrap();
        assert!(
            res.full_path.starts_with(&home),
            "~//file must resolve under $HOME, not root `/`; got {}",
            res.full_path.display()
        );
    }

    #[test]
    fn sanitize_tool_output_checked_reports_redaction_count() {
        let (clean, c0) = sanitize_tool_output_checked("normal output\nline 2");
        assert_eq!(c0, 0);
        assert_eq!(clean, "normal output\nline 2");

        let (red, c1) = sanitize_tool_output_checked(
            "export AWS_ACCESS_KEY_ID=AKIA1234567890123456\nexport TOKEN=ghp_abcdefghijklmnopqrstuvwxyz123456",
        );
        assert_eq!(c1, 2, "must not double-count aws_key/github_pat via env_api_key: {red:?}");
        assert!(!red.contains("AKIA1234567890123456"));
        assert!(!red.contains("ghp_abcdefghijklmnopqrstuvwxyz123456"));
        assert!(red.contains("[REDACTED:aws_key]"), "got {red:?}");
        assert!(red.contains("[REDACTED:github_pat]"), "got {red:?}");

        // Already-redacted literal text and `<placeholder>` templates must not
        // trigger false-positive redaction counts.
        let (already, c_already) = sanitize_tool_output_checked("API_KEY=[REDACTED:env_value]");
        assert_eq!(c_already, 0, "already-redacted token must report 0: {already:?}");
        assert_eq!(already, "API_KEY=[REDACTED:env_value]");

        let (placeholder, c_ph) =
            sanitize_tool_output_checked("export AWS_ACCESS_KEY_ID=<your-aws-access-key-id>");
        assert_eq!(c_ph, 0, "angle-bracket template placeholder must not be redacted: {placeholder:?}");
        assert_eq!(placeholder, "export AWS_ACCESS_KEY_ID=<your-aws-access-key-id>");

        // Real secrets wrapped in angle brackets must still be redacted.
        let (wrapped_real, c_real) =
            sanitize_tool_output_checked("export AWS_ACCESS_KEY_ID=<AKIA1234567890123456>");
        assert_eq!(c_real, 1, "real AWS key inside <> must still be redacted: {wrapped_real:?}");
        assert!(!wrapped_real.contains("AKIA1234567890123456"));

        // Attempting to bypass redaction by prefixing `[REDACTED:x]` before real secret text.
        let (bypass, c_bypass) =
            sanitize_tool_output_checked("API_KEY=[REDACTED:env_value]real_secret_suffix");
        assert_eq!(c_bypass, 1, "trailing secret after [REDACTED:] must still be redacted: {bypass:?}");
        assert!(!bypass.contains("real_secret_suffix"));
    }

    #[test]
    fn sanitize_lines_checked_redacts_multiline_pem_preserving_line_numbers() {
        let lines = vec![
            "header: ok",
            "-----BEGIN RSA PRIVATE KEY-----",
            "MIIEpAIBAAKCAQEAsecretbody1234567890",
            "-----END RSA PRIVATE KEY-----",
            "footer: ok",
        ];

        let (full, red_lines) = sanitize_lines_checked(&lines, 0..lines.len());
        assert_eq!(full.len(), 5, "line count must stay 1-to-1");
        assert_eq!(full[0], "header: ok");
        assert_eq!(full[1], "[REDACTED:private_key]");
        assert_eq!(full[2], "[REDACTED:private_key]");
        assert_eq!(full[3], "[REDACTED:private_key]");
        assert_eq!(full[4], "footer: ok");
        assert_eq!(red_lines, vec![2, 3, 4]);

        // Slicing directly into the middle of the PEM block must still redact it.
        let (mid, mid_red) = sanitize_lines_checked(&lines, 2..4);
        assert_eq!(mid, vec!["[REDACTED:private_key]", "[REDACTED:private_key]"]);
        assert_eq!(mid_red, vec![3, 4]);
    }
}
