//! Generate a conventional-commit subject line from a task description and
//! the set of changed files. Falls back to a `chore:`-prefixed truncation of
//! the task when the model fails or returns a non-conventional shape.

use serde_json::json;

use super::prompts::call_prompt;

pub async fn generate_commit_message(task: &str, changed_files: &[String]) -> String {
    let fallback = format!(
        "itsy: {}",
        task.chars()
            .take(50)
            .collect::<String>()
            .replace(['\n', '\r', '"', '\'', '`', '$', '\\'], " ")
            .trim()
    );
    let files_joined = changed_files.iter().take(10).cloned().collect::<Vec<_>>().join(", ");
    let r = match call_prompt(
        "commit_message",
        json!({ "task": task, "changed_files": files_joined }),
    )
    .await
    {
        Ok(s) => s,
        Err(_) => return fallback,
    };
    format_commit_message(&r, &fallback)
}

fn format_commit_message(raw: &str, fallback: &str) -> String {
    static CV_RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(
            r"^(feat|fix|docs|refactor|test|chore|style|ci|perf|build|revert)(\(.+\))?:",
        )
        .expect("valid regex literal")
    });
    let trimmed = raw
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim_end_matches('.')
        .chars()
        .take(72)
        .collect::<String>();
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    if CV_RE.is_match(&trimmed) {
        trimmed
    } else {
        let short: String = trimmed.chars().take(65).collect();
        format!("chore: {short}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_commit_message_falls_back_on_empty_or_quoted_blank() {
        assert_eq!(format_commit_message("", "itsy: task"), "itsy: task");
        assert_eq!(format_commit_message("   \"\"  ", "itsy: task"), "itsy: task");
        assert_eq!(format_commit_message("\"fix: handle nil.\"", "itsy: task"), "fix: handle nil");
        assert_eq!(format_commit_message("update docs", "itsy: task"), "chore: update docs");
    }
}
