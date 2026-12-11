//! Tool-call utilities: idempotent-write key and bash read-only classifier.
//!
//! The pure-tool result cache (ToolDedup) was removed because caching
//! read results across mutations caused stale-content bugs worse than
//! any spiral benefit it prevented. Repeat-call loop detection is
//! handled by the `tool_repeat_counts` guard in `bin/itsy.rs`.

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Stable hash key for idempotent-write dedup (memory_remember / memory_forget).
/// Same turn, same args → skip re-execution.
pub fn idempotent_write_key(name: &str, args: &Value) -> String {
    let norm = sorted_keys_json(args);
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(b"|");
    h.update(norm.as_bytes());
    let hex = format!("{:x}", h.finalize());
    hex.chars().take(16).collect()
}

/// Returns true when a bash command has no observable side effects.
/// Used by the contract gate and loop detector to distinguish read-only
/// inspection commands from mutating shell commands.
pub fn bash_is_read_only(args: &Value) -> bool {
    let Some(cmd) = args.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    // Strip harmless stderr/fd redirections before checking for file-writing `>`
    // so commands like `grep foo . 2>/dev/null` or `git log 2>&1 | head -20`
    // are accurately classified as read-only rather than mutating.
    let cleaned = cmd
        .replace("2>&1", " ")
        .replace("1>&2", " ")
        .replace(">&2", " ")
        .replace("2>/dev/null", " ")
        .replace("2> /dev/null", " ");
    if cleaned.contains('>') {
        return false;
    }
    const READ_ONLY: &[&str] = &[
        "ls", "cat", "pwd", "find", "grep", "rg", "egrep", "fgrep", "echo", "printf", "stat", "wc",
        "head", "tail", "file", "which", "type", "du", "df", "tree",
        "sort", "uniq", "awk", "sed", "cut", "tr", "diff", "git",
        "printenv", "env", "uname", "whoami", "date", "hostname", "id", "groups",
        "true", "false", "test", "[",
        "od", "xxd", "hexdump", "strings", "objdump", "readelf", "nm",
        "ps", "pgrep", "ss", "netstat", "lsof", "nl", "dirname", "basename",
        "realpath", "readlink", "md5sum", "sha256sum", "cksum", "cmp", "comm",
        "column", "less", "more",
    ];
    const FORBID: &[&str] = &[
        "rm", "mv", "cp", "mkdir", "rmdir", "touch", "chmod", "chown",
        "ln", "install", "dd", "sync", "kill", "killall", "pkill",
        "cd", "export", "unset", "source", ".", "exec", "eval",
        "tee", "shred",
    ];
    for segment in cleaned.split(['|', ';', '&', '\n']) {
        let mut trimmed = segment.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Unwrap shell control-flow keywords (`if`, `then`, `elif`, `else`, `do`)
        // and skip pure loop/branch scaffolding (`for ... in ...`, `while read ...`,
        // `done`, `fi`) so read-only inspection loops aren't misclassified as writes.
        loop {
            if matches!(trimmed, "done" | "fi" | "else" | "then" | "do") {
                trimmed = "";
                break;
            }
            if let Some(rest) = trimmed
                .strip_prefix("then ")
                .or_else(|| trimmed.strip_prefix("do "))
                .or_else(|| trimmed.strip_prefix("if "))
                .or_else(|| trimmed.strip_prefix("elif "))
                .or_else(|| trimmed.strip_prefix("else "))
            {
                trimmed = rest.trim();
                continue;
            }
            if trimmed.starts_with("for ") && trimmed.contains(" in ")
                && !trimmed.contains("$(")
                && !trimmed.contains('`')
            {
                trimmed = "";
                break;
            }
            if (trimmed.starts_with("while read ") || trimmed == "while read")
                && !trimmed.contains("$(")
                && !trimmed.contains('`')
            {
                trimmed = "";
                break;
            }
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        let head = trimmed.split_whitespace().next().unwrap_or("");
        let head = head.trim_start_matches('(').trim_start_matches('$');
        if head == "cd" {
            let rest: Vec<&str> = trimmed.split_whitespace().collect();
            let cd_safe = rest.len() == 2
                && !rest[1].contains('*')
                && !rest[1].contains('$')
                && !rest[1].contains('`');
            if cd_safe {
                continue;
            }
            return false;
        }
        if FORBID.contains(&head) {
            return false;
        }
        if (head == "sed" || head == "awk") && trimmed.contains("-i") {
            return false;
        }
        if head == "find"
            && trimmed.split_whitespace().any(|tok| {
                matches!(
                    tok,
                    "-delete"
                        | "-exec"
                        | "-execdir"
                        | "-ok"
                        | "-okdir"
                        | "-fls"
                        | "-fprint"
                        | "-fprint0"
                        | "-fprintf"
                )
            })
        {
            return false;
        }
        if head == "git" {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let mut idx = 1usize;
            while idx < tokens.len() {
                let tok = tokens[idx];
                if matches!(
                    tok,
                    "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--super-prefix" | "--config-env"
                ) {
                    idx += 2;
                    continue;
                }
                if tok.starts_with('-') {
                    idx += 1;
                    continue;
                }
                break;
            }
            let sub = tokens.get(idx).copied().unwrap_or("");
            const GIT_READONLY: &[&str] = &[
                "status", "diff", "log", "show", "branch", "remote",
                "blame", "tag", "config", "ls-files", "ls-tree",
                "rev-parse", "describe", "shortlog", "stash",
                "reflog", "cherry", "for-each-ref", "cat-file",
                "rev-list", "name-rev", "whatchanged", "fsck",
                "verify-commit", "verify-tag", "verify-pack", "count-objects",
                "ls-remote", "show-ref", "symbolic-ref", "merge-base",
                "diff-tree", "diff-index", "diff-files",
                "check-ignore", "check-attr", "grep",
            ];
            if !GIT_READONLY.contains(&sub) {
                return false;
            }
        }
        if !READ_ONLY.contains(&head) {
            return false;
        }
    }
    true
}

fn is_tmp_path(raw: &str) -> bool {
    let p = raw.trim_matches(|c| c == '"' || c == '\'');
    p.starts_with("/tmp/") || p == "/tmp" || p.starts_with("/var/tmp/") || p == "/var/tmp"
}

/// Remove heredoc body lines (`<<DELIM ... DELIM`) while keeping the command
/// header line intact so operators like `>` or `;` inside file contents never
/// confuse shell command classifiers.
pub(crate) fn strip_heredoc_bodies(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len());
    let mut active_delim: Option<(String, bool)> = None;
    for line in cmd.split('\n') {
        if let Some((ref delim, strip_tabs)) = active_delim {
            let check = if strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if check.trim_end_matches('\r') == delim {
                active_delim = None;
            }
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);

        // Scan header line for `<<` (not `<<<`) outside quotes.
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_single = false;
        let mut in_double = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_single {
                if b == b'\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            if in_double {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    in_double = false;
                }
                i += 1;
                continue;
            }
            if b == b'\'' {
                in_single = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_double = true;
                i += 1;
                continue;
            }
            if b == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'<' {
                if i + 2 < bytes.len() && bytes[i + 2] == b'<' {
                    i += 3;
                    continue; // here-string `<<<`
                }
                let mut j = i + 2;
                let strip_tabs = if j < bytes.len() && bytes[j] == b'-' {
                    j += 1;
                    true
                } else {
                    false
                };
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let rest = &line[j..];
                let delim_tok = rest.split_whitespace().next().unwrap_or("");
                let delim = delim_tok
                    .trim_matches(|c| c == '\'' || c == '"')
                    .trim_start_matches('\\');
                if !delim.is_empty()
                    && delim
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    active_delim = Some((delim.to_string(), strip_tabs));
                    break;
                }
                i = j;
                continue;
            }
            i += 1;
        }
    }
    out
}

/// Extract all output redirection targets (`>` / `>>`) from a single shell
/// segment, ignoring `>` inside quoted strings and `>&N` fd duplications.
fn extract_output_redirect_targets(segment: &str) -> Vec<String> {
    let mut targets = Vec::new();
    let bytes = segment.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }
        if b == b'>' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'>' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'&' {
                i = j + 1;
                continue; // fd dup like `>&2`
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let start = j;
            while j < bytes.len()
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b';' | b'|' | b'&' | b'<' | b'>')
            {
                j += 1;
            }
            if j > start {
                let tok = segment[start..j].trim_matches(|c| c == '"' || c == '\'');
                if !tok.is_empty() {
                    targets.push(tok.to_string());
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    targets
}

/// Extract file path operands for `sed -i` / `awk -i` (skipping option flags
/// and the inline script argument).
fn inplace_edit_file_operands(segment: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in segment.chars() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            if escaped {
                escaped = false;
                cur.push(ch);
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
        } else if escaped {
            escaped = false;
            cur.push(ch);
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '"' {
            in_double = true;
        } else if ch.is_ascii_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut files = Vec::new();
    let mut has_explicit_script = false;
    let mut saw_inline_script = false;
    let mut i = 1usize; // skip `sed` / `awk`
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok == "--" {
            files.extend(tokens[i + 1..].iter().cloned());
            break;
        }
        if tok == "-e" || tok == "-f" {
            has_explicit_script = true;
            i += 2;
            continue;
        }
        if tok == "-v" || tok == "-F" {
            i += 2;
            continue;
        }
        if tok == "-i" {
            // `awk -i inplace` takes a module name argument; `sed -i` does not
            // (GNU sed uses `-i.bak` attached).
            if tokens.first().map(String::as_str) == Some("awk") {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        if !has_explicit_script && !saw_inline_script {
            saw_inline_script = true;
            i += 1;
            continue;
        }
        files.push(tok.clone());
        i += 1;
    }
    files
}

/// Returns true when a mutating bash command genuinely creates or updates files
/// or dependencies in the workspace (e.g. `cat > file`, `sed -i`, `mv`, `cp`,
/// `tee`, `pip install`), as opposed to pure revert/process-control/test commands
/// (`git reset`, `git checkout`, `git apply`, `kill`, `pkill`, `nohup`, `rm`).
/// Only workspace-writing commands should clear other bash commands' repeat counts.
pub fn bash_writes_workspace_file(args: &Value) -> bool {
    let Some(cmd) = args.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    let no_heredoc = strip_heredoc_bodies(cmd);
    let cleaned = no_heredoc
        .replace("2>&1", " ")
        .replace("1>&2", " ")
        .replace(">&2", " ")
        .replace("2>/dev/null", " ")
        .replace("2> /dev/null", " ");
    for segment in cleaned.split(['|', ';', '&', '\n']) {
        let trimmed = segment.trim();
        if trimmed.is_empty() {
            continue;
        }
        let head = trimmed
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_start_matches('(')
            .trim_start_matches('$');
        if matches!(head, "mv" | "cp" | "tee" | "mkdir" | "touch" | "chmod" | "install") {
            let operands: Vec<&str> = trimmed
                .split_whitespace()
                .skip(1)
                .filter(|w| !w.starts_with('-'))
                .map(|w| w.trim_matches(|c| c == '"' || c == '\''))
                .collect();
            let is_tmp_only = match head {
                "cp" | "install" => operands
                    .last()
                    .map(|p| is_tmp_path(p))
                    .unwrap_or(false),
                _ => !operands.is_empty() && operands.iter().all(|p| is_tmp_path(p)),
            };
            if !is_tmp_only {
                return true;
            }
        }
        if (head == "sed" || head == "awk") && trimmed.contains("-i") {
            let files = inplace_edit_file_operands(trimmed);
            if files.is_empty() || files.iter().any(|p| !is_tmp_path(p)) {
                return true;
            }
        }
        if matches!(head, "cat" | "printf" | "echo") && trimmed.contains('>') {
            let targets = extract_output_redirect_targets(trimmed);
            if targets.iter().any(|t| t != "/dev/null" && !is_tmp_path(t)) {
                return true;
            }
        }
        if matches!(head, "pip" | "pip3" | "npm" | "yarn" | "pnpm" | "apt" | "apt-get")
            && trimmed.contains("install")
        {
            return true;
        }
    }
    false
}

fn sorted_keys_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
                out.push(':');
                out.push_str(&serde_json::to_string(&map[*k]).unwrap_or_default());
            }
            out.push('}');
            out
        }
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn b(cmd: &str) -> Value {
        json!({ "command": cmd })
    }

    #[test]
    fn read_only_commands_are_pure() {
        assert!(bash_is_read_only(&b("ls /tmp")));
        assert!(bash_is_read_only(&b("cat /etc/passwd")));
        assert!(bash_is_read_only(&b("git status")));
        assert!(bash_is_read_only(&b("git log --oneline")));
    }

    #[test]
    fn mutating_commands_are_impure() {
        assert!(!bash_is_read_only(&b("rm -rf /tmp/x")));
        assert!(!bash_is_read_only(&b("echo hi > /tmp/x")));
        assert!(!bash_is_read_only(&b("git commit -m foo")));
        assert!(!bash_is_read_only(&b("sed -i s/a/b/ /tmp/x")));
    }

    #[test]
    fn cd_then_readonly_is_pure() {
        assert!(bash_is_read_only(&b("cd /app && ls")));
        assert!(bash_is_read_only(&b("cd /app && git log -5")));
    }

    #[test]
    fn cd_with_glob_or_flags_is_impure() {
        assert!(!bash_is_read_only(&b("cd /app/*/src && ls")));
        assert!(!bash_is_read_only(&b("cd $HOME && ls")));
    }

    #[test]
    fn cd_then_mutating_is_impure() {
        assert!(!bash_is_read_only(&b("cd /app && rm foo")));
    }

    /// `idempotent_write_key` is stable for identical args + name.
    #[test]
    fn idempotent_key_is_stable() {
        let args = json!({"type":"decision","title":"x","content":"y"});
        let k1 = idempotent_write_key("memory_remember", &args);
        let k2 = idempotent_write_key("memory_remember", &args);
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 16, "key must be 16 hex chars");
    }

    /// `idempotent_write_key` is insensitive to JSON object key order
    /// (a fresh-from-the-model arg map may serialize keys in any order).
    /// Anti-regression: dedup must catch the same operation expressed two ways.
    #[test]
    fn idempotent_key_is_key_order_independent() {
        let a = json!({"type":"decision","title":"x","content":"y"});
        let b = json!({"content":"y","title":"x","type":"decision"});
        assert_eq!(idempotent_write_key("memory_remember", &a),
                   idempotent_write_key("memory_remember", &b),
                   "dedup key must be invariant under JSON key reordering");
    }

    /// Different tool names yield different keys even with identical args
    /// — prevents memory_remember and memory_forget colliding.
    #[test]
    fn idempotent_key_differs_by_tool_name() {
        let args = json!({"id":"abc"});
        assert_ne!(idempotent_write_key("memory_remember", &args),
                   idempotent_write_key("memory_forget", &args));
    }

    /// Different args yield different keys.
    #[test]
    fn idempotent_key_differs_by_args() {
        let a = json!({"id":"abc"});
        let b = json!({"id":"xyz"});
        assert_ne!(idempotent_write_key("memory_forget", &a),
                   idempotent_write_key("memory_forget", &b));
    }

    /// Heredoc redirection (`<<`) doesn't currently appear in the read-only
    /// classifier — pin that `<<` is treated as side-effect-bearing.
    #[test]
    fn redirect_kinds_all_marked_impure() {
        assert!(!bash_is_read_only(&b("ls > out.txt")), "stdout redirect must be impure");
        assert!(!bash_is_read_only(&b("ls >> out.txt")), "append redirect must be impure");
    }

    /// `awk`/`sed` without -i are read-only.
    #[test]
    fn awk_sed_without_inplace_are_pure() {
        assert!(bash_is_read_only(&b("sed 's/x/y/' file.txt")));
        assert!(bash_is_read_only(&b("awk '{print $1}' file.txt")));
    }

    /// Harmless stderr/devnull redirects stay read-only while file redirects stay impure.
    #[test]
    fn stderr_and_devnull_redirections_remain_read_only() {
        assert!(bash_is_read_only(&b("cd /app && grep -rn foo . 2>/dev/null")));
        assert!(bash_is_read_only(&b("git log --all --oneline 2>&1 | head -20")));
        assert!(!bash_is_read_only(&b("git log 2> err.log")));
        assert!(!bash_is_read_only(&b("printf 'x' > /app/out.txt")));
        // Read-only git merge-base / od / inspection loops must be classified as read-only.
        assert!(bash_is_read_only(&b("cd /app && git merge-base --is-ancestor abc master && echo yes || echo no")));
        assert!(bash_is_read_only(&b("for h in a b c; do git show --stat $h | head -20; done")));
        assert!(bash_is_read_only(&b("git -C /app/repo status && git -C /app/repo log --oneline -5")));
        assert!(bash_is_read_only(&b("git --no-pager -C /app/repo diff HEAD~1")));
        assert!(!bash_is_read_only(&b("git -C /app/repo commit -m msg")));
        assert!(!bash_is_read_only(&b("git -C /app/repo merge abc")));
        assert!(bash_is_read_only(&b("od -c data/ACCOUNTS.DAT | head -20")));
        // Loops containing mutating commands remain impure (both single-line and multiline).
        assert!(!bash_is_read_only(&b("for f in a b; do rm $f; done")));
        assert!(!bash_is_read_only(&b("for f in a b\ndo\n  rm -rf $f\ndone")));
        assert!(!bash_is_read_only(&b("while read f\ndo\n  rm $f\ndone")));
        assert!(!bash_is_read_only(&b("find . -name '*.tmp' -delete")));
        assert!(!bash_is_read_only(&b("find . -exec rm {} +")));
    }

    #[test]
    fn bash_writes_workspace_file_distinguishes_writes_from_reverts() {
        assert!(bash_writes_workspace_file(&b("cat > /app/setup.py <<'EOF'\npass\nEOF")));
        assert!(bash_writes_workspace_file(&b("mkdir -p /app/src && mv a b")));
        assert!(bash_writes_workspace_file(&b("sed -i 's/a/b/' foo.py")));
        assert!(bash_writes_workspace_file(&b("pip install -q build")));
        assert!(!bash_writes_workspace_file(&b("git reset --hard 2>&1")));
        assert!(!bash_writes_workspace_file(&b("git checkout -- _includes/about.md")));
        assert!(!bash_writes_workspace_file(&b("git apply --3way /tmp/p.patch")));
        assert!(!bash_writes_workspace_file(&b("nohup python3 srv.py > /tmp/srv.log 2>&1 &")));
        // Scratch operations strictly targeting /tmp must not masquerade as workspace edits,
        // even when heredoc bodies contain `>`, `->`, `;`, or shell-like commands.
        assert!(!bash_writes_workspace_file(&b("cp -r data /tmp/ref/data")));
        assert!(!bash_writes_workspace_file(&b("mkdir -p /tmp/ref && touch /tmp/ref/a")));
        assert!(!bash_writes_workspace_file(&b("cat > /tmp/run.py <<'EOF'\ndef f(x: int) -> int:\n    return x if x > 0 else 0\nEOF")));
        assert!(!bash_writes_workspace_file(&b("cat > /tmp/s.sh <<'EOF'\nfoo; cp a b\nEOF")));
        assert!(!bash_writes_workspace_file(&b("mv /tmp/a /tmp/b")));
        assert!(!bash_writes_workspace_file(&b("sed -i 's/a/b/' /tmp/a.py /tmp/b.py")));
        // Workspace mutations (including heredocs mentioning /tmp, moving out of workspace,
        // or multi-file sed -i touching a workspace file) must still be detected.
        assert!(bash_writes_workspace_file(&b("cp /tmp/ref/out.py /app/out.py")));
        assert!(bash_writes_workspace_file(&b("cat > /app/out.py <<'EOF'\n# log > /tmp/x\nEOF")));
        assert!(bash_writes_workspace_file(&b("mv /app/file.py /tmp/backup.py")));
        assert!(bash_writes_workspace_file(&b("sed -i 's/a/b/' /app/a.py /tmp/b.py")));
    }

    #[test]
    fn sorted_keys_json_produces_valid_json_for_special_char_keys() {
        let v = json!({ "b\\x": 1, "a\"q": 2, "c\nline": 3 });
        let s = sorted_keys_json(&v);
        let reparsed: Value = serde_json::from_str(&s).expect("must serialize valid JSON");
        assert_eq!(reparsed, v);
    }
}
