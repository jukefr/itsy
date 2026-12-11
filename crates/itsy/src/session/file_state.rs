//! File State Tracker (Feature #16: diff-based context).
//!
//! Tracks the last-known content of files the model has read this session.
//! When the model reads a file it's already seen, we can return a compact diff
//! instead of the full content — saving significant context on multi-edit
//! sessions.
//!
//! Example: model reads `foo.py` (200 lines), edits it, reads it again.
//!   Without this: 200 lines sent twice = 400 lines of context.
//!   With this:    200 lines + 12-line diff = 212 lines of context.
//!
//! The diff is a (simplified) unified diff. We deliberately keep the diff
//! SMALL: only changed hunks with N lines of context. If the diff is larger
//! than `MAX_RATIO` of the full content we send the full content anyway.
//!
//! Configuration (env vars, mirroring the upstream JS implementation):
//!   `ITSY_DIFF_CONTEXT=true`       — enable diff mode (default: off, opt-in)
//!   `ITSY_DIFF_CONTEXT_LINES=3`    — lines of context around each hunk
//!   `ITSY_DIFF_MAX_RATIO=0.7`      — if diff > X% of full content, send full
//!   `ITSY_DIFF_TTL_MINUTES=30`     — forget fingerprints after N minutes
//!
//! The TTL is a Rust-side addition: agent sessions can be long-lived and a
//! stale fingerprint risks emitting a misleading "unchanged" against a file
//! that was edited out-of-band. After the TTL we drop the entry and behave as
//! if the file had never been seen.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use sha2::{Digest, Sha256};

const DEFAULT_CONTEXT_LINES: usize = 3;
const DEFAULT_MAX_RATIO: f64 = 0.7;
const DEFAULT_TTL_MINUTES: u64 = 30;

/// Guard: skip diff for very large files to avoid O(n*m) DP memory use.
const MAX_DIFF_LINES: usize = 2000;

/// Outcome of recording a read. Mirrors the JS `{ mode: ... }` payload.
pub enum RecordResult {
    /// File has not changed since last seen — caller can skip resending content.
    Unchanged,
    /// File changed: caller should emit `diff` instead of the full content.
    /// `full_length` is the total line count of the new content (for headers).
    Diff { diff: String, full_length: usize },
    /// Caller should send the full content (first read, diff too large, disabled, or TTL expired).
    Full,
}

#[derive(Clone)]
struct Entry {
    content: String,
    hash: String,
    read_count: u64,
    recorded_at: Instant,
}

pub struct FileStateTracker {
    known: Mutex<HashMap<PathBuf, Entry>>,
    /// Content at first read this session — never overwritten by writes.
    originals: Mutex<HashMap<PathBuf, String>>,
    disabled: bool,
    context_lines: usize,
    max_ratio: f64,
    ttl: Duration,
}

impl Default for FileStateTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FileStateTracker {
    pub fn new() -> Self {
        let s = crate::settings::get();
        Self {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: !s.diff_context,
            context_lines: if s.diff_context_lines > 0 {
                s.diff_context_lines
            } else {
                DEFAULT_CONTEXT_LINES
            },
            max_ratio: if s.diff_max_ratio > 0.0 {
                s.diff_max_ratio
            } else {
                DEFAULT_MAX_RATIO
            },
            ttl: Duration::from_secs(
                if s.diff_ttl_minutes > 0 { s.diff_ttl_minutes } else { DEFAULT_TTL_MINUTES } * 60,
            ),
        }
    }

    /// Record that the model has read a file. See [`RecordResult`].
    pub fn record(&self, path: &Path, content: &str) -> RecordResult {
        let hash = hash_content(content);
        let mut g = self.known.lock();

        if self.disabled {
            // Even with diff mode off, we still need to surface "unchanged"
            // on immediate repeat reads so the no-progress guard catches reread
            // loops. Never suppress content if the file has never actually been
            // returned by `read_file` yet (`prior_read_count == 0`, e.g. only
            // seeded by `write_file`/`read_and_patch`) or if the last read was
            // >60s ago when the model genuinely needs to re-inspect the file.
            let (prior_hash, prior_read_count, recent) = match g.get(path) {
                Some(e) => (
                    Some(e.hash.clone()),
                    e.read_count,
                    e.recorded_at.elapsed() <= Duration::from_secs(60),
                ),
                None => (None, 0, false),
            };
            self.originals.lock().entry(path.to_path_buf()).or_insert_with(|| content.to_string());
            let unchanged =
                prior_read_count > 0 && recent && prior_hash.as_deref() == Some(hash.as_str());
            g.insert(
                path.to_path_buf(),
                Entry {
                    content: content.to_string(),
                    hash,
                    read_count: prior_read_count + 1,
                    recorded_at: Instant::now(),
                },
            );
            return if unchanged { RecordResult::Unchanged } else { RecordResult::Full };
        }

        // Expire stale entries.
        let now = Instant::now();
        let expired = g
            .get(path)
            .map(|e| now.saturating_duration_since(e.recorded_at) > self.ttl)
            .unwrap_or(false);
        if expired {
            g.remove(path);
        }

        match g.get_mut(path) {
            None => {
                // First read (or expired) — full content. Record original.
                self.originals.lock().entry(path.to_path_buf()).or_insert_with(|| content.to_string());
                g.insert(
                    path.to_path_buf(),
                    Entry { content: content.to_string(), hash, read_count: 1, recorded_at: now },
                );
                RecordResult::Full
            }
            Some(prior) if prior.hash == hash => {
                prior.read_count += 1;
                prior.recorded_at = now;
                RecordResult::Unchanged
            }
            Some(prior) => {
                // Content changed — compute diff.
                let prior_line_count = prior.content.split('\n').count();
                let new_line_count = content.split('\n').count();
                let prior_read_count = prior.read_count;
                let prior_content = prior.content.clone();

                // Guard: skip O(n*m) diff when either side is very large.
                if prior_line_count > MAX_DIFF_LINES || new_line_count > MAX_DIFF_LINES {
                    g.insert(
                        path.to_path_buf(),
                        Entry {
                            content: content.to_string(),
                            hash,
                            read_count: prior_read_count + 1,
                            recorded_at: now,
                        },
                    );
                    return RecordResult::Full;
                }

                let diff = compute_unified_diff(&prior_content, content, path, self.context_lines);
                let ratio = if !content.is_empty() {
                    diff.len() as f64 / content.len() as f64
                } else {
                    1.0
                };

                g.insert(
                    path.to_path_buf(),
                    Entry {
                        content: content.to_string(),
                        hash,
                        read_count: prior_read_count + 1,
                        recorded_at: now,
                    },
                );

                if diff.is_empty() || ratio > self.max_ratio {
                    RecordResult::Full
                } else {
                    RecordResult::Diff { diff, full_length: new_line_count }
                }
            }
        }
    }

    /// Record a write so the tracker knows the new state.
    ///
    /// If this is the first time we're hearing about `path` and the file
    /// already exists on disk, snapshot the pre-write content into
    /// `originals` so `get_original` works even when the agent patches
    /// without first calling `read_file`. Falls through silently on any IO
    /// error — losing the baseline is the same as the prior behaviour, so
    /// this can never regress anything; it only adds coverage.
    pub fn record_write(&self, path: &Path, content: &str) {
        {
            let mut orig = self.originals.lock();
            if !orig.contains_key(path) {
                if let Ok(disk) = std::fs::read_to_string(path) {
                    orig.insert(path.to_path_buf(), disk);
                }
            }
        }
        let hash = hash_content(content);
        let mut g = self.known.lock();
        // When diff mode is disabled, reset `read_count` to 0 after any write
        // so the model's next `read_file` shows the updated content rather
        // than reporting "unchanged since last read". A second consecutive
        // `read_file` still reports `Unchanged`.
        let read_count =
            if self.disabled { 0 } else { g.get(path).map(|e| e.read_count).unwrap_or(0) };
        g.insert(
            path.to_path_buf(),
            Entry { content: content.to_string(), hash, read_count, recorded_at: Instant::now() },
        );
    }

    /// Record a write when the caller already read `original_before` prior to
    /// mutating the file on disk. Preserves the pre-write baseline in
    /// `originals` even if the file was never passed through `read_file`.
    pub fn record_write_with_original(
        &self,
        path: &Path,
        original_before: Option<&str>,
        content: &str,
    ) {
        if let Some(before) = original_before {
            let mut orig = self.originals.lock();
            orig.entry(path.to_path_buf()).or_insert_with(|| before.to_string());
        }
        let hash = hash_content(content);
        let mut g = self.known.lock();
        // When diff mode is disabled, reset `read_count` to 0 after any write
        // so the model's next `read_file` shows the updated content rather
        // than reporting "unchanged since last read". A second consecutive
        // `read_file` still reports `Unchanged`.
        let read_count =
            if self.disabled { 0 } else { g.get(path).map(|e| e.read_count).unwrap_or(0) };
        g.insert(
            path.to_path_buf(),
            Entry { content: content.to_string(), hash, read_count, recorded_at: Instant::now() },
        );
    }

    /// Record a file newly created from scratch on disk (did not exist prior to
    /// this write). Unconditionally resets `originals[path]` to `""` so a path
    /// that existed earlier, was deleted, and was then created via `write_file`
    /// is accurately recognized as created this session.
    pub fn record_created(&self, path: &Path, content: &str) {
        {
            let mut orig = self.originals.lock();
            orig.insert(path.to_path_buf(), String::new());
        }
        let hash = hash_content(content);
        let mut g = self.known.lock();
        let read_count =
            if self.disabled { 0 } else { g.get(path).map(|e| e.read_count).unwrap_or(0) };
        g.insert(
            path.to_path_buf(),
            Entry { content: content.to_string(), hash, read_count, recorded_at: Instant::now() },
        );
    }

    /// Drop tracked state for `path` (e.g. after deletion or patch mismatch).
    pub fn forget(&self, path: &Path) {
        self.known.lock().remove(path);
    }

    /// Clear only the read-dedup cache (`known`) while preserving `originals`
    /// (needed for `read_original` and session-created `write_file` checks).
    /// Call after mid-turn eviction or compaction so files whose earlier read
    /// output was dropped from model context can be re-read cleanly.
    pub fn clear_read_cache(&self) {
        self.known.lock().clear();
    }

    /// Return the content of `path` as it was when first read this session,
    /// before any writes. Returns `None` if the file was never read.
    pub fn get_original(&self, path: &Path) -> Option<String> {
        self.originals.lock().get(path).cloned()
    }

    /// Return every tracked path whose current ON-DISK content differs from
    /// its captured original. Used by the evaluator phase to surface "which
    /// files did the agent actually change?" without having to infer it from
    /// the task text.
    ///
    /// Reads from disk rather than comparing against the in-memory `known`
    /// map — this catches files modified outside our tracked tools (e.g.
    /// `sed -i input.tex` from a bash call), which would otherwise be
    /// silently invisible to the evaluator. The `known` map only updates
    /// on `read_file` / `record_write`; direct disk modifications bypass it.
    ///
    /// Skips paths whose on-disk read fails (file deleted, permission
    /// denied) — the caller can't meaningfully diff an unreadable file.
    pub fn edited_paths(&self) -> Vec<PathBuf> {
        let orig = self.originals.lock();
        let mut out: Vec<PathBuf> = orig.iter()
            .filter_map(|(p, original)| {
                let disk = std::fs::read_to_string(p).ok()?;
                if disk != *original { Some(p.clone()) } else { None }
            })
            .collect();
        out.sort();
        out
    }

    /// Clear all state — call between agent runs.
    pub fn reset(&self) {
        self.known.lock().clear();
        self.originals.lock().clear();
    }

    /// How many files are being tracked.
    pub fn size(&self) -> usize {
        self.known.lock().len()
    }
}

// ─── Hash ──────────────────────────────────────────────────────────────────

/// Short content fingerprint. JS uses md5[:8]; we use sha256[:16] — both are
/// only used for change detection (not security), and a longer prefix lowers
/// the collision rate at negligible cost.
fn hash_content(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let hex = format!("{:x}", h.finalize());
    hex[..16].to_string()
}

// ─── Unified diff ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Eq,
    Del,
    Ins,
}

struct EditOp<'a> {
    op: Op,
    old_idx: usize, // index into `a` for Eq/Del; current `i` for Ins
    new_idx: usize, // index into `b` for Eq/Ins; current `j` for Del
    text: &'a str,
}

struct Hunk {
    old_start: usize,
    old_len: usize,
    new_start: usize,
    new_len: usize,
    lines: Vec<String>,
}

/// Compute a simplified unified diff between two texts (line-level LCS).
/// Returns an empty string if no changes.
pub fn compute_unified_diff(old: &str, new: &str, path: &Path, context_lines: usize) -> String {
    let old_lines: Vec<&str> = old.split('\n').collect();
    let new_lines: Vec<&str> = new.split('\n').collect();
    if old_lines == new_lines {
        return String::new();
    }

    let ops = lcs_edit_script(&old_lines, &new_lines);
    let hunks = group_hunks(&ops, context_lines);
    if hunks.is_empty() {
        return String::new();
    }

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_else(|| path.to_str().unwrap_or(""));

    let mut out = String::new();
    out.push_str(&format!("--- {name} (before)\n"));
    out.push_str(&format!("+++ {name} (after)\n"));
    for h in &hunks {
        out.push_str(&format_hunk(h));
    }
    out
}

/// Standard O(n*m) LCS DP — adequate for file-size diffs.
fn lcs_edit_script<'a>(a: &[&'a str], b: &[&'a str]) -> Vec<EditOp<'a>> {
    let n = a.len();
    let m = b.len();
    // dp[i][j] = LCS length of a[i..] and b[j..]
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for x in (0..n).rev() {
        for y in (0..m).rev() {
            if a[x] == b[y] {
                dp[x][y] = dp[x + 1][y + 1] + 1;
            } else {
                dp[x][y] = dp[x + 1][y].max(dp[x][y + 1]);
            }
        }
    }

    let mut ops = Vec::with_capacity(n + m);
    let (mut i, mut j) = (0usize, 0usize);
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] {
            ops.push(EditOp { op: Op::Eq, old_idx: i, new_idx: j, text: a[i] });
            i += 1;
            j += 1;
        } else if j < m && (i >= n || dp[i][j + 1] >= dp[i + 1][j]) {
            ops.push(EditOp { op: Op::Ins, old_idx: i, new_idx: j, text: b[j] });
            j += 1;
        } else {
            ops.push(EditOp { op: Op::Del, old_idx: i, new_idx: j, text: a[i] });
            i += 1;
        }
    }
    ops
}

/// Group edit operations into hunks with `context_lines` of surrounding context.
fn group_hunks(ops: &[EditOp<'_>], context_lines: usize) -> Vec<Hunk> {
    let mut hunks = Vec::new();
    let mut i = 0usize;
    while i < ops.len() {
        if ops[i].op == Op::Eq {
            i += 1;
            continue;
        }
        // Found start of a change region. Expand `end` to include changes plus
        // context; merge adjacent changes within `context_lines * 2`.
        let start = i;
        let mut end = i;
        while end < ops.len() && (ops[end].op != Op::Eq || end - i < context_lines) {
            end += 1;
        }
        loop {
            // Find next change at or after `end`.
            let next_change = ops[end..].iter().position(|o| o.op != Op::Eq);
            match next_change {
                Some(d) if d <= context_lines * 2 => {
                    end += d + 1;
                    while end < ops.len() && (ops[end].op != Op::Eq || end - start < context_lines) {
                        end += 1;
                    }
                }
                _ => break,
            }
        }

        let lo = start.saturating_sub(context_lines);
        let hi = (end + context_lines).min(ops.len());
        if let Some(h) = build_hunk(&ops[lo..hi]) {
            hunks.push(h);
        }
        i = end + context_lines;
    }
    hunks
}

fn build_hunk(ops: &[EditOp<'_>]) -> Option<Hunk> {
    if ops.is_empty() {
        return None;
    }
    let mut old_start: Option<usize> = None;
    let mut new_start: Option<usize> = None;
    let mut old_len = 0usize;
    let mut new_len = 0usize;
    let mut lines = Vec::with_capacity(ops.len());

    for op in ops {
        match op.op {
            Op::Eq => {
                if old_start.is_none() {
                    old_start = Some(op.old_idx + 1);
                    new_start = Some(op.new_idx + 1);
                }
                lines.push(format!(" {}", op.text));
                old_len += 1;
                new_len += 1;
            }
            Op::Del => {
                if old_start.is_none() {
                    old_start = Some(op.old_idx + 1);
                    new_start = Some(op.new_idx + 1);
                }
                lines.push(format!("-{}", op.text));
                old_len += 1;
            }
            Op::Ins => {
                if old_start.is_none() {
                    old_start = Some(op.old_idx + 1);
                    new_start = Some(op.new_idx + 1);
                }
                lines.push(format!("+{}", op.text));
                new_len += 1;
            }
        }
    }

    Some(Hunk {
        old_start: old_start?,
        old_len,
        new_start: new_start?,
        new_len,
        lines,
    })
}

fn format_hunk(h: &Hunk) -> String {
    let mut s = format!(
        "@@ -{},{} +{},{} @@\n",
        h.old_start, h.old_len, h.new_start, h.new_len
    );
    s.push_str(&h.lines.join("\n"));
    s.push('\n');
    s
}

// ─── Singleton ─────────────────────────────────────────────────────────────

static INSTANCE: OnceLock<FileStateTracker> = OnceLock::new();

pub fn get_file_state_tracker() -> &'static FileStateTracker {
    INSTANCE.get_or_init(FileStateTracker::new)
}

/// Reset the singleton's in-memory state. Useful between agent runs in tests.
pub fn reset_file_state_tracker() {
    if let Some(t) = INSTANCE.get() {
        t.reset();
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker_enabled() -> FileStateTracker {
        FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: false,
            context_lines: DEFAULT_CONTEXT_LINES,
            max_ratio: DEFAULT_MAX_RATIO,
            ttl: Duration::from_secs(DEFAULT_TTL_MINUTES * 60),
        }
    }

    #[test]
    fn first_read_is_full() {
        let t = tracker_enabled();
        let p = PathBuf::from("/x/foo.txt");
        assert!(matches!(t.record(&p, "hello\nworld\n"), RecordResult::Full));
    }

    #[test]
    fn identical_read_is_unchanged() {
        let t = tracker_enabled();
        let p = PathBuf::from("/x/foo.txt");
        let _ = t.record(&p, "a\nb\nc\n");
        assert!(matches!(t.record(&p, "a\nb\nc\n"), RecordResult::Unchanged));
    }

    #[test]
    fn changed_read_produces_diff() {
        // Use a large enough body that the diff stays well under max_ratio (0.7).
        let mut old = String::new();
        let mut new = String::new();
        for i in 0..40 {
            let line = format!("line number {i:02} with some filler text to bulk up the file body\n");
            old.push_str(&line);
            new.push_str(&line);
        }
        // Mutate one line in the middle.
        let mutated_new = new.replace(
            "line number 20 with some filler text to bulk up the file body",
            "line number 20 WAS CHANGED here",
        );
        let t = tracker_enabled();
        let p = PathBuf::from("/x/foo.txt");
        let _ = t.record(&p, &old);
        match t.record(&p, &mutated_new) {
            RecordResult::Diff { diff, full_length } => {
                assert!(diff.contains("@@"), "missing hunk header: {diff}");
                assert!(diff.contains("-line number 20"), "missing deletion: {diff}");
                assert!(diff.contains("+line number 20 WAS CHANGED"), "missing insertion: {diff}");
                assert_eq!(full_length, mutated_new.split('\n').count());
            }
            _ => panic!("expected Diff variant"),
        }
    }

    #[test]
    fn record_write_updates_state() {
        let t = tracker_enabled();
        let p = PathBuf::from("/x/foo.txt");
        t.record_write(&p, "a\nb\n");
        assert!(matches!(t.record(&p, "a\nb\n"), RecordResult::Unchanged));
    }

    #[test]
    fn forget_drops_entry() {
        let t = tracker_enabled();
        let p = PathBuf::from("/x/foo.txt");
        let _ = t.record(&p, "a\n");
        t.forget(&p);
        assert!(matches!(t.record(&p, "a\n"), RecordResult::Full));
    }

    /// First-write-without-prior-read still captures the on-disk baseline.
    /// Anti-regression: previously, patch-then-write without `read_file`
    /// left `get_original` empty, breaking the evaluator's diff machinery.
    #[test]
    fn record_write_captures_original_from_disk_when_no_prior_read() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("foo.txt");
        std::fs::write(&p, "before\n").unwrap();
        let t = tracker_enabled();
        // Note: NO prior `record` / `read` call.
        t.record_write(&p, "after\n");
        assert_eq!(t.get_original(&p).as_deref(), Some("before\n"),
            "first-write must snapshot pre-existing disk content");
    }

    /// Writing a brand-new file (no disk content yet) doesn't fabricate
    /// an empty original — `get_original` stays `None`.
    #[test]
    fn record_write_does_not_capture_original_for_new_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("brand-new.txt");
        let t = tracker_enabled();
        t.record_write(&p, "created from nothing\n");
        assert!(t.get_original(&p).is_none(),
            "first-write to a non-existent file must not invent an original");
    }

    /// A subsequent write does NOT overwrite the first-captured original.
    /// The "original" is whatever existed before the first write of the session.
    #[test]
    fn second_write_preserves_first_captured_original() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("foo.txt");
        std::fs::write(&p, "v0\n").unwrap();
        let t = tracker_enabled();
        t.record_write(&p, "v1\n");
        // Simulate the on-disk content advancing past v0 (which is what a
        // real write does — record_write doesn't actually write disk).
        std::fs::write(&p, "v1\n").unwrap();
        t.record_write(&p, "v2\n");
        assert_eq!(t.get_original(&p).as_deref(), Some("v0\n"),
            "original must remain the pre-first-write content");
    }

    /// `edited_paths` compares on-disk content against the captured
    /// original, so files modified through tracked tools surface. Uses
    /// real tempfiles since the implementation reads from disk.
    #[test]
    fn edited_paths_returns_only_diverged_paths() {
        let t = tracker_enabled();
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        let c = dir.path().join("c.txt");
        std::fs::write(&a, "a-orig\n").unwrap();
        std::fs::write(&b, "b-orig\n").unwrap();
        std::fs::write(&c, "c-orig\n").unwrap();

        // a: read, then modified through record_write + matching disk write
        let _ = t.record(&a, "a-orig\n");
        std::fs::write(&a, "a-new\n").unwrap();
        t.record_write(&a, "a-new\n");
        // b: read, but content stayed the same on disk → not edited
        let _ = t.record(&b, "b-orig\n");
        // c: only read, never written → not edited
        let _ = t.record(&c, "c-orig\n");

        let edited = t.edited_paths();
        assert_eq!(edited, vec![a]);
    }

    /// `edited_paths` catches files modified OUTSIDE the tracked tools —
    /// e.g. `sed -i` from a bash call. Anti-regression for the gap that
    /// let illegal shell-mutation edits silently bypass the evaluator's
    /// "files edited this run" prompt section and the post-verdict
    /// "must compare originals" enforcement check.
    #[test]
    fn edited_paths_detects_disk_changes_outside_tracker() {
        let t = tracker_enabled();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("input.tex");
        std::fs::write(&p, "original line\n").unwrap();
        // Generator reads the file — original captured.
        let _ = t.record(&p, "original line\n");

        // Simulate `sed -i 's/original/modified/' input.tex` — disk
        // changes without record_write being called.
        std::fs::write(&p, "modified line\n").unwrap();

        let edited = t.edited_paths();
        assert_eq!(edited, vec![p],
            "shell-mutated file must appear in edited_paths");
    }

    /// Files deleted out from under us aren't crashes — just skipped.
    #[test]
    fn edited_paths_skips_unreadable_paths() {
        let t = tracker_enabled();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("gone.txt");
        std::fs::write(&p, "x\n").unwrap();
        let _ = t.record(&p, "x\n");
        std::fs::remove_file(&p).unwrap();

        let edited = t.edited_paths();
        assert!(edited.is_empty(), "missing file must not appear as edited");
    }

    #[test]
    fn unified_diff_no_changes_is_empty() {
        let s = compute_unified_diff("a\nb\n", "a\nb\n", Path::new("/x/foo"), 3);
        assert!(s.is_empty());
    }

    /// With diff mode disabled, an immediate reread of the SAME content
    /// must return `Unchanged` — otherwise the agent loop can't detect a
    /// reread loop and the no-progress nudge stays silent.
    ///
    /// Anti-regression for the overfull-hbox-Hg2DTnv failure where the
    /// model read input.tex five times in a row and `batch_had_fresh_read`
    /// reset on each call.
    #[test]
    fn record_unchanged_works_when_diff_disabled() {
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: true,
            context_lines: 3,
            max_ratio: 0.5,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/foo.txt");
        // First read is always Full.
        assert!(matches!(t.record(&p, "same content\n"), RecordResult::Full));
        // Re-read of identical content must be Unchanged, not Full.
        assert!(matches!(t.record(&p, "same content\n"), RecordResult::Unchanged),
            "disabled-mode reread of same content must be Unchanged");
        // A real change still reports Full (we don't compute diffs when disabled).
        assert!(matches!(t.record(&p, "different\n"), RecordResult::Full));
        // Re-read of the new content is again Unchanged.
        assert!(matches!(t.record(&p, "different\n"), RecordResult::Unchanged));
    }

    #[test]
    fn record_returns_full_after_write_when_never_read_and_diff_disabled() {
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: true,
            context_lines: 3,
            max_ratio: 0.5,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/new_server.py");
        // Model creates file via write_file (read_count stays 0).
        t.record_write_with_original(&p, Some(""), "print('hi')\n");
        // First explicit read_file must return Full so the model can inspect it.
        assert!(
            matches!(t.record(&p, "print('hi')\n"), RecordResult::Full),
            "first read_file after write_file must not be suppressed as Unchanged"
        );
        // Immediate back-to-back second read_file IS Unchanged.
        assert!(matches!(t.record(&p, "print('hi')\n"), RecordResult::Unchanged));
    }

    #[test]
    fn record_returns_full_after_edit_when_diff_disabled() {
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: true,
            context_lines: 3,
            max_ratio: 0.5,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/pyproject.toml");
        // Model reads file, edits it, then reads again to inspect the edited result.
        assert!(matches!(t.record(&p, "version = \"0.1.0\"\n"), RecordResult::Full));
        t.record_write(&p, "version = \"0.2.0\"\n");
        assert!(
            matches!(t.record(&p, "version = \"0.2.0\"\n"), RecordResult::Full),
            "read_file after an edit must return the updated file content, not Unchanged"
        );
        // Immediate repeat read with no edits in between is still Unchanged.
        assert!(matches!(t.record(&p, "version = \"0.2.0\"\n"), RecordResult::Unchanged));

        // Same invariant for `record_write_with_original`.
        t.record_write_with_original(&p, Some("version = \"0.1.0\"\n"), "version = \"0.3.0\"\n");
        assert!(matches!(t.record(&p, "version = \"0.3.0\"\n"), RecordResult::Full));
        assert!(matches!(t.record(&p, "version = \"0.3.0\"\n"), RecordResult::Unchanged));
    }

    #[test]
    fn diff_size_threshold_falls_back_to_full() {
        // Tracker with absurdly low max_ratio so any diff exceeds it.
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: false,
            context_lines: 3,
            max_ratio: 0.0001,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/foo.txt");
        let _ = t.record(&p, "a\nb\n");
        assert!(matches!(t.record(&p, "a\nZ\n"), RecordResult::Full));
    }

    #[test]
    fn shrinking_huge_file_skips_dp_diff_and_returns_full() {
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: false,
            context_lines: 3,
            max_ratio: 0.7,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/huge.txt");
        let huge = "line\n".repeat(MAX_DIFF_LINES + 500);
        assert!(matches!(t.record(&p, &huge), RecordResult::Full));
        let started = Instant::now();
        assert!(
            matches!(t.record(&p, "short\n"), RecordResult::Full),
            "shrinking a >MAX_DIFF_LINES file must bypass O(n*m) DP and return Full"
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn clear_read_cache_allows_reread_while_preserving_originals() {
        let t = FileStateTracker {
            known: Mutex::new(HashMap::new()),
            originals: Mutex::new(HashMap::new()),
            disabled: true,
            context_lines: 3,
            max_ratio: 0.7,
            ttl: Duration::from_secs(60),
        };
        let p = PathBuf::from("/x/app.py");
        assert!(matches!(t.record(&p, "v1\n"), RecordResult::Full));
        assert!(matches!(t.record(&p, "v1\n"), RecordResult::Unchanged));

        t.clear_read_cache();
        assert_eq!(t.get_original(&p).as_deref(), Some("v1\n"), "originals must survive cache clear");
        assert!(
            matches!(t.record(&p, "v1\n"), RecordResult::Full),
            "re-reading after clear_read_cache must return Full content"
        );
    }
}
