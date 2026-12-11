//! Project-native verification target discovery.
//!
//! The agent should prefer the repository's own tests / verifier scripts over
//! ad-hoc spot checks when certifying success. This module discovers a small,
//! high-confidence set of verification assets and commands from the working
//! tree.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationTargets {
    assets: Vec<String>,
    commands: Vec<VerificationCommand>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VerificationCommand {
    display: String,
    prefixes: Vec<String>,
}

impl VerificationTargets {
    pub fn has_authoritative_commands(&self) -> bool {
        !self.commands.is_empty()
    }

    pub fn recommended_commands(&self) -> Vec<String> {
        self.commands.iter().map(|c| c.display.clone()).collect()
    }

    /// Return recommended commands whose leading executable is installed on `$PATH`.
    /// Prevents pre-completion verification nudges from instructing the agent to
    /// run missing tools (for example `pytest` in a container without pytest).
    pub fn available_commands(&self) -> Vec<String> {
        self.commands
            .iter()
            .filter(|c| {
                c.display
                    .split_whitespace()
                    .next()
                    .is_some_and(|bin| which::which(bin).is_ok())
            })
            .map(|c| c.display.clone())
            .collect()
    }

    pub fn matches_command(&self, command: &str) -> bool {
        matches_any_command(self.commands.iter(), command)
    }

    pub fn prompt_block(&self) -> Option<String> {
        let available = self.available_commands();
        if self.assets.is_empty() && available.is_empty() {
            return None;
        }
        let mut parts = Vec::with_capacity(2);
        if !self.assets.is_empty() {
            parts.push(format!("verification assets: {}", self.assets.join(", ")));
        }
        if !available.is_empty() {
            parts.push(format!("preferred commands: {}", available.join(" | ")));
        }
        Some(format!(
            "Project-native verification detected — {}. Prefer these over ad-hoc spot checks before declaring the task complete.",
            parts.join("; ")
        ))
    }
}

pub fn discover(cwd: &Path) -> VerificationTargets {
    let mut out = Collector::default();
    collect_root(cwd, &mut out);
    out.finish()
}

#[derive(Default)]
struct Collector {
    assets: Vec<String>,
    commands: Vec<VerificationCommand>,
}

impl Collector {
    fn add_asset(&mut self, asset: String) {
        if !self.assets.iter().any(|existing| existing == &asset) {
            self.assets.push(asset);
        }
    }

    fn add_command<S: Into<String>>(&mut self, display: S, prefixes: Vec<String>) {
        let display = display.into();
        if self.commands.iter().any(|existing| existing.display == display) {
            return;
        }
        self.commands.push(VerificationCommand { display, prefixes });
    }

    fn finish(mut self) -> VerificationTargets {
        self.assets.sort();
        self.commands.sort_by(|a, b| a.display.cmp(&b.display));
        VerificationTargets {
            assets: self.assets,
            commands: self.commands,
        }
    }
}

fn collect_root(root: &Path, out: &mut Collector) {
    let root = normalize(root);

    if root.join("Cargo.toml").is_file() {
        out.add_asset(display_path(&root.join("Cargo.toml")));
        out.add_command("cargo test", vec![normalize_command("cargo test")]);
    }

    if root.join("go.mod").is_file() {
        out.add_asset(display_path(&root.join("go.mod")));
        out.add_command("go test ./...", vec![normalize_command("go test ./...")]);
    }

    if let Some(package_json) = read_json(&root.join("package.json")) {
        let test_script = package_json
            .get("scripts")
            .and_then(|v| v.as_object())
            .and_then(|scripts| scripts.get("test"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if test_script.is_some() {
            out.add_asset(display_path(&root.join("package.json")));
            let pm = detect_package_manager(&root);
            let prefixes = vec![normalize_command(&format!("{pm} test"))];
            out.add_command(format!("{pm} test"), prefixes);
        }
    }

    if let Some(makefile) = first_existing(&[
        root.join("Makefile"),
        root.join("makefile"),
        root.join("GNUmakefile"),
    ]) {
        if file_contains_target(&makefile, "test") {
            out.add_asset(display_path(&makefile));
            out.add_command("make test", vec![normalize_command("make test")]);
        } else if file_contains_target(&makefile, "check") {
            out.add_asset(display_path(&makefile));
            out.add_command("make check", vec![normalize_command("make check")]);
        }
    }

    if let Some(justfile) = first_existing(&[root.join("justfile"), root.join("Justfile")]) {
        if file_contains_recipe(&justfile, "test") {
            out.add_asset(display_path(&justfile));
            out.add_command("just test", vec![normalize_command("just test")]);
        }
    }

    let tests_dir = root.join("tests");
    let has_pytest = root.join("pytest.ini").is_file()
        || root.join("tox.ini").is_file()
        || pyproject_mentions_pytest(&root.join("pyproject.toml"))
        || directory_contains_py_tests(&tests_dir)
        || directory_contains_py_tests(&root);
    if has_pytest {
        if tests_dir.is_dir() {
            out.add_asset(display_path(&tests_dir));
        }
        if root.join("pytest.ini").is_file() {
            out.add_asset(display_path(&root.join("pytest.ini")));
        }
        out.add_command(
            "pytest -q",
            vec![
                normalize_command("pytest -q"),
                normalize_command("pytest"),
                normalize_command("python -m pytest"),
                normalize_command("python3 -m pytest"),
                normalize_command("uv run pytest"),
                normalize_command("python -m unittest"),
                normalize_command("python3 -m unittest"),
            ],
        );
        // If `pytest` is not installed on `$PATH`, also expose Python's stdlib
        // unittest runner so `available_commands()` and the pre-completion gate
        // still work cleanly in minimal Python environments.
        if which::which("pytest").is_err() {
            let py = if which::which("python3").is_ok() {
                "python3"
            } else {
                "python"
            };
            let display = if tests_dir.is_dir() {
                format!("{py} -m unittest discover -s tests")
            } else {
                format!("{py} -m unittest discover")
            };
            out.add_command(
                display,
                vec![
                    normalize_command("python3 -m unittest"),
                    normalize_command("python -m unittest"),
                ],
            );
        }
    }

    for rel in ["tests/test_outputs.py", "test_outputs.py"] {
        let file = root.join(rel);
        if file.is_file() {
            let shown = display_path(&file);
            out.add_asset(shown.clone());
            out.add_command(
                format!("python3 {shown}"),
                vec![
                    normalize_command(&format!("python {shown}")),
                    normalize_command(&format!("python3 {shown}")),
                    normalize_command(&format!("pytest {shown}")),
                    normalize_command(&format!("pytest -q {shown}")),
                ],
            );
        }
    }

    for rel in ["tests/filter.py", "filter.py"] {
        let file = root.join(rel);
        if file.is_file() {
            out.add_asset(display_path(&file));
        }
    }
}

fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|p| p.is_file()).cloned()
}

fn detect_package_manager(root: &Path) -> &'static str {
    if root.join("pnpm-lock.yaml").is_file() {
        "pnpm"
    } else if root.join("yarn.lock").is_file() {
        "yarn"
    } else if root.join("bun.lock").is_file() || root.join("bun.lockb").is_file() {
        "bun"
    } else {
        "npm"
    }
}

const SKIP_PY_SCAN_DIRS: &[&str] = &[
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

fn directory_contains_py_tests(dir: &Path) -> bool {
    directory_contains_py_tests_inner(dir, 0)
}

fn directory_contains_py_tests_inner(dir: &Path, depth: usize) -> bool {
    if depth > 3 {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        let Ok(ft) = entry.file_type() else {
            return false;
        };
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            return false;
        };
        if ft.is_dir() {
            if SKIP_PY_SCAN_DIRS.contains(&name) {
                return false;
            }
            return directory_contains_py_tests_inner(&entry.path(), depth + 1);
        }
        if !ft.is_file() {
            return false;
        }
        // Match pytest's standard `test_*.py` and `*_test.py` naming rules
        // rather than arbitrary files like `test.py` or `testing.py`.
        name.ends_with("_test.py") || (name.starts_with("test_") && name.ends_with(".py"))
    })
}

fn file_contains_target(path: &Path, target: &str) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    text.lines().any(|line| {
        if line.starts_with(char::is_whitespace) || line.starts_with('#') {
            return false;
        }
        let Some(rest) = line.strip_prefix(target) else {
            return false;
        };
        let rest = rest.trim_start_matches([' ', '\t']);
        let Some(after_colon) = rest.strip_prefix(':') else {
            return false;
        };
        // Reject Make variable assignments (`:=`, `::=`, `:::=`) while allowing
        // single-colon (`test: deps`) and double-colon (`test:: deps`) rules.
        let after = after_colon.strip_prefix(':').unwrap_or(after_colon);
        !after.starts_with('=') && !after.starts_with(":=")
    })
}

fn file_contains_recipe(path: &Path, recipe: &str) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    text.lines().any(|line| {
        if line.starts_with(char::is_whitespace) || line.starts_with('#') {
            return false;
        }
        let l = line.strip_prefix('@').unwrap_or(line);
        let Some(rest) = l.strip_prefix(recipe) else {
            return false;
        };
        if let Some(after_colon) = rest.strip_prefix(':') {
            // Reject justfile variable assignments (`test := ...`).
            return !after_colon.starts_with('=');
        }
        // Recipe with parameters (`test *args:` or `test target='all':`).
        if !rest.starts_with([' ', '\t']) {
            return false;
        }
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.starts_with(":=") {
            return false;
        }
        trimmed.contains(':') && !trimmed.contains(":=")
    })
}

fn pyproject_mentions_pytest(path: &Path) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    text.contains("[tool.pytest") || text.contains("pytest")
}

fn read_json(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn matches_single_segment(
    commands: &[&VerificationCommand],
    segment: &str,
) -> bool {
    let mut norm = normalize_command(segment);
    // Strip leading shell environment assignments (`RUST_BACKTRACE=1 cargo test`).
    loop {
        let Some(first) = norm.split_whitespace().next() else {
            return false;
        };
        let is_env_assign = first
            .split_once('=')
            .is_some_and(|(k, _)| {
                !k.is_empty()
                    && k.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !k.as_bytes()[0].is_ascii_digit()
            });
        if is_env_assign {
            norm = norm[first.len()..].trim_start().to_string();
        } else {
            break;
        }
    }
    commands.iter().any(|candidate| {
        candidate.prefixes.iter().any(|prefix| {
            norm == *prefix
                || norm
                    .strip_prefix(prefix)
                    .map(|rest| rest.starts_with(' '))
                    .unwrap_or(false)
        })
    })
}

fn matches_any_command<'a>(
    commands: impl Iterator<Item = &'a VerificationCommand>,
    command: &str,
) -> bool {
    let cmds: Vec<&'a VerificationCommand> = commands.collect();
    if matches_single_segment(&cmds, command) {
        return true;
    }
    // Also match compound shell commands such as `cd /app && pytest -q` or
    // `cd work; python3 -m unittest discover -s tests 2>&1 | tail -20`.
    for part in command.split([';', '\n']) {
        for clause in part.split("&&") {
            let head = clause.split('|').next().unwrap_or(clause).trim();
            if !head.is_empty() && matches_single_segment(&cmds, head) {
                return true;
            }
        }
    }
    false
}

/// Locate the `.git` directory for `cwd` (walking up parents and handling
/// gitdir pointer files for worktrees/submodules).
fn find_git_dir(cwd: &Path) -> Option<PathBuf> {
    let mut cur = Some(cwd);
    while let Some(dir) = cur {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file() {
            if let Ok(text) = fs::read_to_string(&dot_git) {
                if let Some(rest) = text.trim().strip_prefix("gitdir:") {
                    let p = PathBuf::from(rest.trim());
                    let resolved = if p.is_absolute() { p } else { dir.join(p) };
                    if resolved.is_dir() {
                        return Some(resolved);
                    }
                }
            }
        }
        cur = dir.parent();
    }
    None
}

/// Return the current `HEAD` commit hash if `cwd` is inside a git repository
/// with at least one commit. Runs in ~2ms and returns `None` outside git repos.
pub fn current_git_head(cwd: &Path) -> Option<String> {
    find_git_dir(cwd)?;
    let out = std::process::Command::new("git")
        .args(["-C", &cwd.to_string_lossy(), "rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.is_empty() { None } else { Some(sha) }
}

/// True when `line` is an unquoted column-0 git merge conflict marker line
/// (`<<<<<<< <ref>` or `>>>>>>> <ref>`), avoiding false positives on source
/// code string literals or test fixtures.
fn is_conflict_marker_line(line: &str) -> bool {
    let trimmed = line.trim_end_matches('\r');
    let rest = if let Some(r) = trimmed.strip_prefix("<<<<<<< ") {
        r
    } else if let Some(r) = trimmed.strip_prefix(">>>>>>> ") {
        r
    } else {
        return false;
    };
    let label = rest.trim();
    !label.is_empty()
        && label.len() <= 120
        && !label.contains(['"', '\'', '`', '\\', ';', '(', ')', '{', '}'])
}

/// Skip obvious test files when scanning for literal conflict markers so unit
/// tests that intentionally construct conflict-marker fixtures are never flagged.
fn is_likely_test_file(path: &Path) -> bool {
    for comp in path.components() {
        if let std::path::Component::Normal(name) = comp {
            let s = name.to_string_lossy();
            if matches!(s.as_ref(), "tests" | "test" | "__tests__" | "fixtures") {
                return true;
            }
        }
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if stem.starts_with("test_") || stem.ends_with("_test") || stem.ends_with(".test") {
            return true;
        }
    }
    false
}

/// Deterministic, zero-LLM workspace hygiene check run right before finishing
/// an action turn. Catches high-confidence mistakes without executing user code:
/// 1. Unfinished git merge / rebase / cherry-pick (`MERGE_HEAD` / `REBASE_HEAD`).
/// 2. Leftover git conflict markers (`<<<<<<< ` / `>>>>>>> `) in files touched
///    this turn (via edit tools, working-tree diff, or commits made since
///    `initial_git_head`).
/// 3. Syntax errors (`governor::verify_code_in`) in recently modified/created
///    `.py`/`.json`/`.toml`/`.sh` files (including files written via `bash`).
pub fn check_workspace_hygiene(
    cwd: &Path,
    initial_git_head: Option<&str>,
    edited_paths: &[PathBuf],
) -> Vec<String> {
    let mut issues: Vec<String> = Vec::new();
    let mut candidate_files: Vec<PathBuf> = Vec::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();

    let cwd_canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let mut push_candidate = |p: PathBuf| {
        if candidate_files.len() >= 12 || !p.is_file() {
            return;
        }
        let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(canon) {
            candidate_files.push(p);
        }
    };

    for p in edited_paths {
        push_candidate(p.clone());
    }

    if let Some(git_dir) = find_git_dir(cwd) {
        if git_dir.join("MERGE_HEAD").exists() {
            issues.push(
                "Git merge is still in progress (.git/MERGE_HEAD exists) — resolve conflicts and commit (or abort) before finishing.".to_string(),
            );
        } else if git_dir.join("REBASE_HEAD").exists()
            || git_dir.join("rebase-merge").exists()
            || git_dir.join("rebase-apply").exists()
        {
            issues.push(
                "Git rebase is still in progress — resolve conflicts and finish (or abort) the rebase before finishing.".to_string(),
            );
        } else if git_dir.join("CHERRY_PICK_HEAD").exists() {
            issues.push(
                "Git cherry-pick is still in progress (.git/CHERRY_PICK_HEAD exists) — complete or abort it before finishing.".to_string(),
            );
        }

        // Resolve the git repository root so repo-root-relative paths from
        // `git status` / `git diff` resolve accurately even when `cwd` is a
        // subdirectory of the repository, and scope git-discovered files to `cwd`.
        let git_root: PathBuf = std::process::Command::new("git")
            .args(["-C", &cwd.to_string_lossy(), "rev-parse", "--show-toplevel"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| git_dir.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| cwd.to_path_buf());
        let mut push_git_rel = |rel: &str| {
            let full = git_root.join(rel);
            let canon = fs::canonicalize(&full).unwrap_or_else(|_| full.clone());
            if canon.starts_with(&cwd_canon) || full.starts_with(cwd) {
                push_candidate(full);
            }
        };

        // Collect modified / unmerged / untracked files from working tree
        // (`-uall` expands new untracked directories; `core.quotepath=false`
        // prevents octal escaping on UTF-8 paths).
        if let Ok(out) = std::process::Command::new("git")
            .args([
                "-C",
                &cwd.to_string_lossy(),
                "-c",
                "core.quotepath=false",
                "status",
                "--porcelain",
                "-uall",
            ])
            .output()
        {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    if line.len() < 4 {
                        continue;
                    }
                    let status = &line[..2];
                    if status.contains('D') {
                        continue;
                    }
                    let rel = line[3..].trim();
                    let rel = rel.rsplit(" -> ").next().unwrap_or(rel).trim_matches('"');
                    if !rel.is_empty() {
                        push_git_rel(rel);
                    }
                }
            }
        }

        // Also inspect files committed during this turn (HEAD moved since turn start).
        if let Some(init_sha) = initial_git_head {
            if let Some(cur_sha) = current_git_head(cwd) {
                if cur_sha != init_sha {
                    if let Ok(out) = std::process::Command::new("git")
                        .args([
                            "-C",
                            &cwd.to_string_lossy(),
                            "-c",
                            "core.quotepath=false",
                            "diff",
                            "--name-only",
                            init_sha,
                            &cur_sha,
                        ])
                        .output()
                    {
                        if out.status.success() {
                            for rel in String::from_utf8_lossy(&out.stdout).lines() {
                                let rel = rel.trim().trim_matches('"');
                                if !rel.is_empty() {
                                    push_git_rel(rel);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut syntax_checked = 0usize;
    for path in &candidate_files {
        let Ok(meta) = fs::metadata(path) else {
            continue;
        };
        if meta.len() > 256 * 1024 {
            continue;
        }
        let rel_display = path
            .strip_prefix(cwd)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();

        if !is_likely_test_file(path) {
            if let Ok(text) = fs::read_to_string(path) {
                for (idx, line) in text.lines().enumerate() {
                    if is_conflict_marker_line(line) {
                        issues.push(format!(
                            "Leftover git conflict marker in {rel_display} at line {}: {}",
                            idx + 1,
                            line.trim_end_matches('\r')
                        ));
                        break;
                    }
                }
            }
        }

        if syntax_checked < 5 {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "py" | "json" | "toml" | "sh") {
                syntax_checked += 1;
                let res = crate::governor::verify_code_in(&rel_display, cwd);
                if !res.passed && !res.errors.is_empty() {
                    let first = res.errors[0].lines().next().unwrap_or(&res.errors[0]);
                    issues.push(format!("Syntax error in {rel_display}: {first}"));
                }
            }
        }
    }

    issues
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn detects_cargo_and_pytest_targets() {
        let dir = tmp_dir();
        let root = dir.path();
        fs::write(root.join("Cargo.toml"), "[package]\nname='x'\nversion='0.1.0'\n").unwrap();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(root.join("tests/test_outputs.py"), "print('ok')\n").unwrap();

        let targets = discover(root);
        assert!(targets.has_authoritative_commands());
        let commands = targets.recommended_commands();
        assert!(commands.iter().any(|c| c == "cargo test"));
        assert!(commands.iter().any(|c| c == &format!("python3 {}/tests/test_outputs.py", root.display())));
        assert!(targets.matches_command("cargo test -- --nocapture"));
        assert!(targets.matches_command(&format!("python3 {}/tests/test_outputs.py", root.display())));
    }

    #[test]
    fn detects_package_manager_test_command() {
        let dir = tmp_dir();
        let root = dir.path();
        fs::write(root.join("package.json"), "{\"scripts\":{\"test\":\"vitest\"}}\n").unwrap();
        fs::write(root.join("pnpm-lock.yaml"), "lockfileVersion: '9.0'\n").unwrap();

        let targets = discover(root);
        assert!(targets.recommended_commands().iter().any(|c| c == "pnpm test"));
        assert!(targets.matches_command("pnpm test -- --runInBand"));
        assert!(!targets.matches_command("vitest run"));
    }

    #[test]
    fn detects_nested_pytest_layout() {
        let dir = tmp_dir();
        let root = dir.path();
        fs::create_dir_all(root.join("tests/unit")).unwrap();
        fs::write(root.join("tests/unit/test_api.py"), "def test_ok():\n    assert True\n").unwrap();

        let targets = discover(root);
        assert!(targets.recommended_commands().iter().any(|c| c == "pytest -q"));
    }

    #[test]
    fn prompt_block_mentions_assets_and_commands() {
        let dir = tmp_dir();
        let root = dir.path();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(root.join("tests/test_outputs.py"), "print('ok')\n").unwrap();

        let block = discover(root).prompt_block().unwrap();
        assert!(block.contains("verification assets"));
        assert!(block.contains("preferred commands"));
    }

    /// Empty directory → no commands, no assets, no prompt block.
    /// Anti-regression: discover() must not hallucinate verifier commands
    /// for projects that don't have them.
    #[test]
    fn empty_directory_yields_no_targets() {
        let dir = tmp_dir();
        let targets = discover(dir.path());
        assert!(!targets.has_authoritative_commands(),
            "empty dir must have no commands, got: {:?}", targets.recommended_commands());
        assert!(targets.prompt_block().is_none(),
            "empty dir must not produce a prompt block");
    }

    /// Removed-feature regression: the previous implementation looked at
    /// `/tests` (root of the filesystem) for an external mount that
    /// terminal-bench tasks never use. The fix removed that probe. Pin
    /// that discover() does NOT pick up files outside the cwd it's given.
    #[test]
    fn discover_does_not_reach_outside_cwd() {
        let scope = tmp_dir();
        // A sibling dir containing test files — discover should NOT see these.
        let sibling = tmp_dir();
        fs::create_dir_all(sibling.path().join("tests")).unwrap();
        fs::write(sibling.path().join("tests/test_x.py"), "def test():\n    pass\n").unwrap();
        fs::write(sibling.path().join("Cargo.toml"), "[package]\nname='x'\n").unwrap();

        let targets = discover(scope.path());
        assert!(!targets.has_authoritative_commands(),
            "scope dir is empty — discover must not pick up sibling tempdir contents; got {:?}",
            targets.recommended_commands());
    }

    /// `go.mod` triggers `go test ./...`. Tests the Go branch wasn't broken
    /// by recent refactors.
    #[test]
    fn detects_go_module() {
        let dir = tmp_dir();
        fs::write(dir.path().join("go.mod"), "module example.com/x\n").unwrap();
        let targets = discover(dir.path());
        assert!(targets.recommended_commands().iter().any(|c| c == "go test ./..."),
            "go.mod must yield `go test ./...`, got {:?}", targets.recommended_commands());
        assert!(targets.matches_command("go test ./..."));
    }

    /// A Makefile with a `test:` target produces `make test`. A Makefile
    /// with only `check:` produces `make check`. A Makefile with neither
    /// produces nothing.
    #[test]
    fn detects_makefile_targets() {
        let dir = tmp_dir();
        fs::write(dir.path().join("Makefile"), "test:\n\techo ok\n").unwrap();
        let targets = discover(dir.path());
        assert!(targets.recommended_commands().iter().any(|c| c == "make test"));

        let dir2 = tmp_dir();
        fs::write(dir2.path().join("Makefile"), "check:\n\techo ok\n").unwrap();
        let targets2 = discover(dir2.path());
        assert!(targets2.recommended_commands().iter().any(|c| c == "make check"));

        let dir3 = tmp_dir();
        fs::write(dir3.path().join("Makefile"), "build:\n\techo ok\n").unwrap();
        let targets3 = discover(dir3.path());
        assert!(!targets3.has_authoritative_commands(),
            "Makefile with neither test nor check must yield nothing");
    }

    /// `package.json` with NO `test` script must NOT advertise a test command.
    /// Anti-regression for over-eager discovery on JS projects.
    #[test]
    fn package_json_without_test_script_yields_nothing() {
        let dir = tmp_dir();
        fs::write(dir.path().join("package.json"), "{\"name\":\"x\"}").unwrap();
        let targets = discover(dir.path());
        assert!(!targets.recommended_commands().iter().any(|c| c.ends_with(" test")),
            "package.json without test script must not advertise *test; got {:?}",
            targets.recommended_commands());
    }

    /// `matches_command` must not match an unrelated tool that happens to
    /// share a prefix. e.g. detecting `cargo test` should not match
    /// `cargo testify` or `cargo testbed`. Pins the word-boundary contract.
    #[test]
    fn matches_command_respects_word_boundary() {
        let dir = tmp_dir();
        fs::write(dir.path().join("Cargo.toml"), "[package]\nname='x'\n").unwrap();
        let targets = discover(dir.path());
        assert!(targets.matches_command("cargo test"));
        assert!(targets.matches_command("cargo test --release"));
        assert!(!targets.matches_command("cargo testify"),
            "cargo testify should NOT match cargo test (no word boundary)");
        assert!(!targets.matches_command("cargo testbed --foo"),
            "cargo testbed should NOT match cargo test");
        assert!(!targets.matches_command("cargo build"));
    }

    #[test]
    fn py_test_scan_skips_ignored_directories() {
        let dir = tmp_dir();
        for skipped in [".git", "node_modules", "target", ".venv", "venv", "__pycache__"] {
            let sub = dir.path().join(skipped);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("test_hidden.py"), "def test_x(): pass\n").unwrap();
        }
        let targets = discover(dir.path());
        assert!(
            !targets.recommended_commands().iter().any(|c| c.contains("pytest")),
            "py test scan must ignore build/vcs/venv directories; got {:?}",
            targets.recommended_commands()
        );
    }

    #[test]
    fn makefile_and_justfile_ignore_variable_assignments() {
        let dir = tmp_dir();
        fs::write(
            dir.path().join("Makefile"),
            "test := foo\ntest ::= bar\ntest :::= baz\nbuild:\n\ttest: echo hi\n",
        )
        .unwrap();
        let targets = discover(dir.path());
        assert!(
            !targets.has_authoritative_commands(),
            "Makefile variable assignments must not match as `make test`; got {:?}",
            targets.recommended_commands()
        );

        let dir_just = tmp_dir();
        fs::write(dir_just.path().join("justfile"), "test := \"cargo test\"\nbuild:\n  echo ok\n").unwrap();
        let targets_just = discover(dir_just.path());
        assert!(
            !targets_just.has_authoritative_commands(),
            "justfile variable assignment must not match as `just test`; got {:?}",
            targets_just.recommended_commands()
        );

        let dir_just_ok = tmp_dir();
        fs::write(dir_just_ok.path().join("justfile"), "@test *args:\n  cargo test {{args}}\n").unwrap();
        let targets_just_ok = discover(dir_just_ok.path());
        assert!(targets_just_ok.recommended_commands().iter().any(|c| c == "just test"));
    }

    #[test]
    fn py_test_scan_requires_standard_pytest_naming_and_available_commands_filters_missing() {
        let dir = tmp_dir();
        fs::create_dir_all(dir.path().join("biblib")).unwrap();
        fs::write(dir.path().join("biblib/test.py"), "import unittest\n").unwrap();
        fs::write(dir.path().join("testing.py"), "x = 1\n").unwrap();
        let targets = discover(dir.path());
        assert!(
            !targets.recommended_commands().iter().any(|c| c.contains("pytest")),
            "arbitrary `test.py` / `testing.py` must not falsely trigger `pytest -q`: {:?}",
            targets.recommended_commands()
        );

        let fake = VerificationTargets {
            assets: vec![],
            commands: vec![VerificationCommand {
                display: "nonexistent_test_runner_xyz_999 test".into(),
                prefixes: vec!["nonexistent_test_runner_xyz_999 test".into()],
            }],
        };
        assert!(
            fake.available_commands().is_empty(),
            "missing test runner binary must be excluded from available_commands()"
        );
        assert!(
            fake.prompt_block().is_none(),
            "unavailable commands must not be advertised in prompt_block()"
        );
    }

    #[test]
    fn matches_command_handles_cd_chains_pipes_env_vars_and_unittest() {
        let dir = tmp_dir();
        fs::write(dir.path().join("Cargo.toml"), "[package]\nname='x'\nversion='0.1.0'\n").unwrap();
        fs::create_dir_all(dir.path().join("tests")).unwrap();
        fs::write(dir.path().join("tests/test_math.py"), "import unittest\n").unwrap();
        let targets = discover(dir.path());
        assert!(targets.matches_command("cd /tmp/work && cargo test --quiet 2>&1 | tail -20"));
        assert!(targets.matches_command("RUST_BACKTRACE=1 cargo test"));
        assert!(targets.matches_command("cd /app && python3 -m unittest discover -s tests -v"));
        assert!(targets.matches_command("python -m pytest -q"));
        assert!(!targets.matches_command("cd /app && cargo testify"));
    }

    #[test]
    fn workspace_hygiene_catches_conflict_markers_unfinished_merge_and_syntax_errors() {
        let dir = tmp_dir();
        let root = dir.path();

        // Initialize a real git repo with one clean commit.
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(["-C", &root.to_string_lossy()])
                .args(args)
                .env("GIT_AUTHOR_NAME", "test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .expect("git must run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        fs::write(root.join("about.md"), "Clean bio.\n").unwrap();
        fs::write(root.join("app.py"), "x = 1\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        let init_head = current_git_head(root).expect("HEAD should exist");
        assert!(
            check_workspace_hygiene(root, Some(&init_head), &[]).is_empty(),
            "clean repo must have zero hygiene issues"
        );

        // 1. Leftover conflict marker committed into HEAD during this turn is caught.
        fs::write(root.join("about.md"), "New bio.\n>>>>>>> deadbeef\n").unwrap();
        run_git(&["add", "about.md"]);
        run_git(&["commit", "-q", "-m", "bad merge"]);
        let issues = check_workspace_hygiene(root, Some(&init_head), &[]);
        assert!(
            issues.iter().any(|i| i.contains("Leftover git conflict marker") && i.contains("about.md")),
            "must catch newly committed leftover conflict marker: {issues:?}"
        );

        // 2. Fixing conflict marker clears the issue; syntax-broken JSON written via bash is caught.
        fs::write(root.join("about.md"), "New bio.\n").unwrap();
        fs::write(root.join("cfg.json"), "{\"broken\": }\n").unwrap();
        let issues2 = check_workspace_hygiene(root, Some(&init_head), &[]);
        assert!(
            !issues2.iter().any(|i| i.contains("conflict marker")),
            "resolved file must clear conflict warning: {issues2:?}"
        );
        assert!(
            issues2.iter().any(|i| i.contains("Syntax error in cfg.json")),
            "must catch broken JSON written outside write_file: {issues2:?}"
        );

        // 3. Unfinished MERGE_HEAD is caught.
        fs::write(root.join(".git/MERGE_HEAD"), format!("{init_head}\n")).unwrap();
        let issues3 = check_workspace_hygiene(root, Some(&init_head), &[]);
        assert!(
            issues3.iter().any(|i| i.contains("Git merge is still in progress")),
            "must catch unfinished MERGE_HEAD: {issues3:?}"
        );
        let _ = fs::remove_file(root.join(".git/MERGE_HEAD"));
        let _ = fs::remove_file(root.join("cfg.json"));

        // 4. Quoted conflict marker inside a test file is NOT flagged.
        fs::create_dir_all(root.join("tests")).unwrap();
        let test_f = root.join("tests/test_merge.py");
        fs::write(&test_f, "s = '>>>>>>> branch'\n").unwrap();
        let issues4 = check_workspace_hygiene(root, Some(&init_head), &[test_f]);
        assert!(
            issues4.is_empty(),
            "test fixture must not trigger false conflict-marker hygiene warning: {issues4:?}"
        );

        // 5. Subdirectory cwd resolves git-root-relative paths accurately,
        // expands untracked nested directories (-uall), and ignores sibling dirs.
        let sub = root.join("subpkg");
        let sibling = root.join("otherpkg");
        fs::create_dir_all(sub.join("nested")).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::write(sub.join("doc.md"), "clean\n").unwrap();
        fs::write(sibling.join("other.json"), "{broken}\n").unwrap();
        run_git(&["add", "subpkg/doc.md"]);
        run_git(&["commit", "-q", "-m", "add subpkg"]);
        let sub_init = current_git_head(&sub).expect("HEAD in subdir");

        fs::write(sub.join("doc.md"), "broken\n<<<<<<< HEAD\n").unwrap();
        run_git(&["add", "subpkg/doc.md"]);
        run_git(&["commit", "-q", "-m", "bad subdir commit"]);
        fs::write(sub.join("nested/bad.json"), "{\"x\": }\n").unwrap();

        let sub_issues = check_workspace_hygiene(&sub, Some(&sub_init), &[]);
        assert!(
            sub_issues.iter().any(|i| i.contains("Leftover git conflict marker") && i.contains("doc.md")),
            "subdirectory hygiene check must catch committed conflict markers: {sub_issues:?}"
        );
        assert!(
            sub_issues.iter().any(|i| i.contains("Syntax error") && i.contains("nested/bad.json")),
            "subdirectory hygiene check must expand untracked nested dirs: {sub_issues:?}"
        );
        assert!(
            !sub_issues.iter().any(|i| i.contains("other.json")),
            "subdirectory hygiene check must ignore unrelated sibling packages: {sub_issues:?}"
        );
    }
}
