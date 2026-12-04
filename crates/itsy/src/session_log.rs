//! Always-on session log writer. Opens one file at startup; every mode
//! (bench, classic, fullscreen TUI) appends to it. Gives us a grep-able
//! record of every model call, tool dispatch, chat event, and error
//! regardless of how the binary was invoked.
//!
//! Path priority:
//!   1. `/logs/agent/itsy.log` if `/logs/agent` exists (bench / harbor)
//!   2. `<traces_dir>/itsy-<UTC-timestamp>.log` otherwise (local runs)
//!
//! Disable with `[traces].disable = true`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use parking_lot::Mutex;

static LOG_FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();

fn pick_path() -> Option<PathBuf> {
    let bench = PathBuf::from("/logs/agent");
    if bench.is_dir() {
        return Some(bench.join("itsy.log"));
    }
    let cwd = std::env::current_dir().ok()?;
    let dir = crate::paths::traces_dir(&cwd);
    std::fs::create_dir_all(&dir).ok()?;
    let ts = chrono::Utc::now().format("%Y%m%dT%H%M%S");
    Some(dir.join(format!("itsy-{ts}.log")))
}

fn open_log_file(path: &Path) -> Option<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).ok()
}

/// Initialise the session log. Idempotent — first caller wins; later
/// calls are no-ops. Best-effort: silent failure if the path can't be
/// opened.
pub fn init() {
    LOG_FILE.get_or_init(|| {
        if crate::settings::get().traces_disable {
            return None;
        }
        let path = pick_path()?;
        open_log_file(&path).map(Mutex::new)
    });
}

/// Append one timestamped line to the session log. Multi-line messages
/// get one timestamp per line. Failures are swallowed — logging must
/// never break the agent loop.
pub fn log(msg: &str) {
    let Some(Some(file)) = LOG_FILE.get() else { return };
    let mut guard = file.lock();
    let now = chrono::Utc::now().format("%Y-%m-%d %H:%M:%S%.3f");
    for line in msg.split_inclusive('\n') {
        let _ = write!(guard, "[{now}] {line}");
        if !line.ends_with('\n') {
            let _ = writeln!(guard);
        }
    }
    let _ = guard.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn open_log_file_creates_with_0600_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("itsy-test.log");
        let file = open_log_file(&path).expect("log file should open");
        drop(file);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "session log must be created with 0600 permissions; got {:o}", mode);
    }
}
