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
}
