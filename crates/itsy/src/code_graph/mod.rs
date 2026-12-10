//! Native Rust code graph subsystem.
//!
//! Replaces the external `budget-aware-mcp` Node.js server with an in-process
//! tree-sitter + SQLite (FTS5) implementation. Exposes a small public API
//! consumed by [`crate::executor`] (the `list_projects`, `graph_search`, and
//! `explain_symbol` tools).
//!
//! Module layout:
//!
//! * [`db`]       — schema bootstrapping + connection helper
//! * [`language`] — extension → grammar + node-kind tables
//! * [`indexer`]  — file walking, tree-sitter parsing, symbol + call extraction
//! * [`query`]    — repo listing, FTS search, symbol explanation

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::Result;
use parking_lot::Mutex;
use rusqlite::Connection;
use serde::Serialize;

mod db;
mod indexer;
mod language;
mod query;

pub use indexer::IndexStats;

/// Per-file size cap. Files larger than this are skipped to keep parse time
/// bounded.
pub const MAX_FILE_BYTES: u64 = 1_024 * 1_024; // 1 MB

/// Per-repo file cap. Once an index pass has visited this many parseable
/// files, the rest of the walk is skipped.
pub const MAX_FILES_PER_REPO: usize = 5_000;

/// Maximum directory entries walked per index pass. Prevents large non-code
/// trees (media, caches, archives) from stalling startup indefinitely.
pub const MAX_FILES_WALKED: usize = 25_000;

/// Maximum symbols extracted per repo pass. Keeps SQLite FTS5 + WAL size
/// bounded even on huge or minified codebases.
pub const MAX_SYMBOLS_PER_REPO: usize = 100_000;

/// Wall-clock time budget for automatic startup indexing.
pub const STARTUP_INDEX_TIMEOUT: Duration = Duration::from_secs(3);

/// Returns `false` for broad non-project directories (filesystem root, `$HOME`
/// and its ancestors, and top-level system/temp roots like `/tmp` or `/var`)
/// where automatic recursive tree-sitter indexing would stall startup and bloat
/// SQLite. Subdirectories inside them (such as `/tmp/my-app` or
/// `~/Projects/foo`) are still allowed.
pub fn should_auto_index_dir(path: &Path) -> bool {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if abs.parent().is_none() {
        return false;
    }

    if let Some(home) = dirs::home_dir() {
        let home_abs = std::fs::canonicalize(&home).unwrap_or(home);
        // Reject `$HOME` itself and any strict ancestor (e.g. `/home`, `/Users`).
        if abs == home_abs || home_abs.starts_with(&abs) {
            return false;
        }
    }

    const BROAD_ROOTS: &[&str] = &[
        "/tmp",
        "/private/tmp",
        "/var",
        "/var/tmp",
        "/private/var/tmp",
        "/etc",
        "/usr",
        "/opt",
        "/proc",
        "/sys",
        "/dev",
        "/run",
        "/root",
        "/mnt",
        "/media",
        "/srv",
    ];
    for root in BROAD_ROOTS {
        let r = Path::new(root);
        let r_abs = std::fs::canonicalize(r).unwrap_or_else(|_| r.to_path_buf());
        if abs == r_abs {
            return false;
        }
    }

    true
}


#[derive(Debug, Clone, Serialize)]
pub struct RepoSummary {
    pub name: String,
    pub path: String,
    pub file_count: u32,
    pub symbol_count: u32,
    pub languages: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolHit {
    pub name: String,
    pub kind: String,
    pub file: String,
    pub line: u32,
    pub signature: Option<String>,
    pub snippet: Option<String>,
    pub repo: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolExplanation {
    pub name: String,
    pub kind: String,
    pub file: String,
    pub line: u32,
    pub signature: Option<String>,
    pub callers: Vec<SymbolHit>,
    pub callees: Vec<SymbolHit>,
    pub snippet: Option<String>,
}

/// Native code graph backed by SQLite + FTS5.
///
/// One [`CodeGraph`] owns a single connection guarded by a `parking_lot`
/// mutex. The connection is opened in WAL mode; concurrent reads are cheap
/// and writes serialise on the mutex.
pub struct CodeGraph {
    conn: Mutex<Connection>,
    db_path: PathBuf,
}

impl CodeGraph {
    /// Open (or create) the codegraph DB for the project at `cwd`.
    ///
    /// The path comes from [`crate::paths::codegraph_db`] unless
    /// `[code_graph].db` overrides it explicitly.
    pub fn open(cwd: &Path) -> Result<Self> {
        let db_path = crate::settings::get()
            .codegraph_db
            .clone()
            .unwrap_or_else(|| crate::paths::codegraph_db(cwd));
        Self::open_at(&db_path)
    }

    /// Open a graph at an explicit DB path. Convenient for tests and tools
    /// that want isolated storage without juggling env vars.
    pub fn open_at(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let conn = Connection::open(db_path)?;
        db::init(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            db_path: db_path.to_path_buf(),
        })
    }

    /// Index a single repository rooted at `path`, naming it `name`.
    ///
    /// Returns a fresh summary. Existing rows for the same name are removed
    /// before re-indexing so callers can call this repeatedly.
    pub fn index_repo(&self, path: &Path, name: &str) -> Result<RepoSummary> {
        self.index_repo_with_deadline(path, name, None)
    }

    /// Index a repository with a soft wall-clock `budget`. Once the budget
    /// expires, the walk stops cleanly and commits everything indexed so far.
    pub fn index_repo_bounded(
        &self,
        path: &Path,
        name: &str,
        budget: Duration,
    ) -> Result<RepoSummary> {
        self.index_repo_with_deadline(path, name, Some(Instant::now() + budget))
    }

    fn index_repo_with_deadline(
        &self,
        path: &Path,
        name: &str,
        deadline: Option<Instant>,
    ) -> Result<RepoSummary> {
        if crate::settings::get().codegraph_disable {
            return Ok(RepoSummary {
                name: name.to_string(),
                path: path.display().to_string(),
                file_count: 0,
                symbol_count: 0,
                languages: vec![],
            });
        }
        let mut conn = self.conn.lock();
        indexer::index_repo_with_deadline(&mut conn, path, name, deadline)
    }

    pub fn list_repos(&self) -> Result<Vec<RepoSummary>> {
        let conn = self.conn.lock();
        query::list_repos(&conn)
    }

    pub fn search_graph(&self, query_str: &str, max_tokens: u32) -> Result<Vec<SymbolHit>> {
        let conn = self.conn.lock();
        query::search_graph(&conn, query_str, max_tokens)
    }

    pub fn explain_symbol(&self, symbol: &str) -> Result<Option<SymbolExplanation>> {
        let conn = self.conn.lock();
        query::explain_symbol(&conn, symbol)
    }

    /// Path of the underlying SQLite file. Mostly useful in tests.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }
}

// ─── Global singleton ───────────────────────────────────────────────────────

static GLOBAL: OnceLock<CodeGraph> = OnceLock::new();

/// Returns the process-wide [`CodeGraph`], initialising it on first call
/// from the current working directory.
///
/// If `[code_graph].disable` is set, or if opening fails, returns `None`.
pub fn try_get_code_graph() -> Option<&'static CodeGraph> {
    if crate::settings::get().codegraph_disable {
        return None;
    }
    if let Some(g) = GLOBAL.get() {
        return Some(g);
    }
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match CodeGraph::open(&root) {
        Ok(g) => {
            let _ = GLOBAL.set(g);
            GLOBAL.get()
        }
        Err(_) => None,
    }
}

/// Like [`try_get_code_graph`] but panics on failure. Prefer the fallible
/// variant in production code paths; this is convenient in tests.
pub fn get_code_graph() -> &'static CodeGraph {
    try_get_code_graph().expect("code_graph singleton unavailable")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn open_in_tempdir() -> (TempDir, CodeGraph) {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("codegraph.db");
        let graph = CodeGraph::open_at(&db_path).expect("open_at");
        (dir, graph)
    }

    #[test]
    fn indexes_rust_file() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("lib.rs"),
            "fn add(a: i32, b: i32) -> i32 {\n    helper(a);\n    a + b\n}\nfn helper(x: i32) {}\n",
        )
        .unwrap();

        let summary = graph.index_repo(&repo, "rust-tiny").unwrap();
        assert_eq!(summary.languages, vec!["rust".to_string()]);
        assert!(summary.symbol_count >= 2, "got {summary:?}");

        let repos = graph.list_repos().unwrap();
        assert_eq!(repos.len(), 1);
        assert_eq!(repos[0].name, "rust-tiny");

        let hits = graph.search_graph("add", 4000).unwrap();
        assert!(hits.iter().any(|h| h.name == "add"), "hits={hits:?}");

        let explained = graph.explain_symbol("add").unwrap().expect("add resolves");
        assert_eq!(explained.name, "add");
        // `add` calls `helper` which is itself a recorded symbol.
        assert!(
            explained.callees.iter().any(|c| c.name == "helper"),
            "callees={:?}",
            explained.callees
        );
    }

    #[test]
    fn indexes_typescript_file() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("ts-repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("api.ts"),
            "export function greet(name: string): string {\n  return `hi ${name}`;\n}\n\
             export class Service {\n  run() { greet(\"world\"); }\n}\n",
        )
        .unwrap();

        let summary = graph.index_repo(&repo, "ts-tiny").unwrap();
        assert!(summary.languages.contains(&"typescript".to_string()));
        assert!(summary.symbol_count >= 2);

        let hits = graph.search_graph("greet", 4000).unwrap();
        assert!(hits.iter().any(|h| h.name == "greet"));

        let explained = graph.explain_symbol("greet").unwrap().unwrap();
        assert_eq!(explained.name, "greet");
    }

    #[test]
    fn indexes_python_file() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("py-repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("mod.py"),
            "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\nclass Calc:\n    def go(self):\n        return fib(5)\n",
        )
        .unwrap();

        let summary = graph.index_repo(&repo, "py-tiny").unwrap();
        assert!(summary.languages.contains(&"python".to_string()));
        assert!(summary.symbol_count >= 2);

        let hits = graph.search_graph("fib", 4000).unwrap();
        assert!(hits.iter().any(|h| h.name == "fib"), "hits={hits:?}");

        let explained = graph.explain_symbol("fib").unwrap().unwrap();
        assert_eq!(explained.name, "fib");
    }

    #[test]
    fn short_fts_query_is_graceful() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("x.rs"), "fn foo() {}\n").unwrap();
        graph.index_repo(&repo, "x").unwrap();

        // 1-char query: should return an empty result, not panic / not error.
        let hits = graph.search_graph("a", 4000).unwrap();
        assert!(hits.is_empty());

        // empty query
        let hits = graph.search_graph("", 4000).unwrap();
        assert!(hits.is_empty());

        // pure punctuation
        let hits = graph.search_graph("()*", 4000).unwrap();
        assert!(hits.is_empty());
    }

    #[test]
    fn reindex_replaces_previous_rows() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("v1.rs"), "fn alpha() {}\n").unwrap();
        graph.index_repo(&repo, "same").unwrap();
        assert!(graph.explain_symbol("alpha").unwrap().is_some());

        // Replace contents and re-index under the same repo name.
        fs::remove_file(repo.join("v1.rs")).unwrap();
        fs::write(repo.join("v2.rs"), "fn beta() {}\n").unwrap();
        graph.index_repo(&repo, "same").unwrap();

        assert!(graph.explain_symbol("alpha").unwrap().is_none());
        assert!(graph.explain_symbol("beta").unwrap().is_some());
        assert!(
            graph.search_graph("alpha", 4000).unwrap().is_empty(),
            "stale symbol must not remain in FTS index after reindex"
        );
        graph
            .conn
            .lock()
            .execute(
                "INSERT INTO symbols_fts(symbols_fts) VALUES('integrity-check')",
                [],
            )
            .expect("symbols_fts integrity-check must pass after reindex");

        let repos = graph.list_repos().unwrap();
        assert_eq!(repos.len(), 1, "should not duplicate repo row");
    }

    #[test]
    fn empty_repo_indexes_to_zero_symbols() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("empty");
        fs::create_dir_all(&repo).unwrap();
        // A non-indexable file extension — should be walked but produce no
        // symbols.
        fs::write(repo.join("notes.txt"), "nothing to see\n").unwrap();
        let summary = graph.index_repo(&repo, "empty").unwrap();
        assert_eq!(summary.symbol_count, 0);
        assert_eq!(summary.file_count, 0);
    }

    #[test]
    fn skips_hidden_and_noisy_build_or_vendor_directories() {
        let (dir, graph) = open_in_tempdir();
        // Index directly at the dot-prefixed tempdir root (e.g. `.tmpXXXXXX`)
        // to ensure `depth == 0` is still walked while nested hidden/build dirs
        // are skipped.
        let repo = dir.path();
        fs::write(repo.join("app.rs"), "fn real_entry() {}\n").unwrap();
        for noisy in [".cache", ".git", ".venv", "node_modules", "target", "dist", "build"] {
            let sub = repo.join(noisy);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("noise.rs"), format!("fn noise_{}() {{}}\n", noisy.trim_start_matches('.'))).unwrap();
        }

        let summary = graph.index_repo(repo, "filtered").unwrap();
        assert_eq!(summary.file_count, 1, "only app.rs should be indexed: {summary:?}");
        assert!(graph.explain_symbol("real_entry").unwrap().is_some());
        assert!(graph.explain_symbol("noise_cache").unwrap().is_none());
        assert!(graph.explain_symbol("noise_node_modules").unwrap().is_none());
        assert!(graph.explain_symbol("noise_target").unwrap().is_none());
    }

    #[test]
    fn should_auto_index_dir_rejects_broad_roots_and_allows_project_subdirs() {
        assert!(!should_auto_index_dir(Path::new("/")));
        assert!(!should_auto_index_dir(Path::new("/tmp")));
        assert!(!should_auto_index_dir(Path::new("/var")));
        if let Some(home) = dirs::home_dir() {
            assert!(!should_auto_index_dir(&home), "must reject $HOME");
            if let Some(parent) = home.parent() {
                assert!(!should_auto_index_dir(parent), "must reject parent of $HOME");
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let proj = dir.path().join("my-project");
        fs::create_dir_all(&proj).unwrap();
        assert!(should_auto_index_dir(&proj));
    }

    #[test]
    fn index_repo_bounded_commits_cleanly_on_zero_deadline() {
        let (dir, graph) = open_in_tempdir();
        let repo = dir.path().join("bounded");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("a.rs"), "fn alpha() {}\n").unwrap();

        let summary = graph.index_repo_bounded(&repo, "bounded", Duration::ZERO).unwrap();
        assert_eq!(summary.name, "bounded");
        // Repo row must be committed so subsequent launches do not re-walk endlessly.
        let repos = graph.list_repos().unwrap();
        assert_eq!(repos.len(), 1);
    }
}
