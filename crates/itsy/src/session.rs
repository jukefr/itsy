//! Session state — persistence, snapshots, token tracking, references,
//! file state, git context, bootstrap, sharing, images, and compaction.

pub mod persistence;
pub mod tokens;
pub mod snapshot;
pub mod references;
pub mod file_state;
pub mod git_context;
pub mod bootstrap;
pub mod share;
pub mod images;
pub mod clarify;
pub mod compaction;
