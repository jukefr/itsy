//! Repair a malformed tool call. First applies fast, deterministic, lossless
//! local JSON fixes (zero LLM call, zero KV-cache eviction) for common small-LLM
//! glitches; only falls back to the compiled `repair_tool_call` prompt when
//! local repair cannot parse a valid JSON object.

use serde_json::{json, Value};

use super::prompts::{call_prompt, strip_fences, truncate};

#[derive(Debug, Clone)]
pub struct RepairResult {
    pub ok: bool,
    pub repaired_call: Option<String>,
    pub error: Option<String>,
}

/// Deterministically repair common small-LLM JSON tool-argument glitches
/// without making an LLM call:
/// 1. Strip surrounding whitespace and markdown code fences (```` ```json ... ``` ````).
/// 2. Escape raw unescaped control characters (`\n`, `\r`, `\t`) inside JSON
///    string literals (common when emitting multiline code in `old_str`/`content`).
/// 3. Remove trailing commas before `}` or `]` outside strings.
/// 4. Strip stray extra trailing `}` (e.g. `{"command":"ls"}}`).
/// 5. Extract the outermost balanced `{ ... }` JSON object if wrapped in stray text.
///
/// Returns `Some(Value::Object(_))` only when repair succeeds losslessly.
pub fn try_repair_json_locally(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let parse_obj = |s: &str| -> Option<Value> {
        match serde_json::from_str::<Value>(s) {
            Ok(v @ Value::Object(_)) => Some(v),
            _ => None,
        }
    };

    if let Some(v) = parse_obj(trimmed) {
        return Some(v);
    }

    let mut candidate = strip_fences(trimmed);
    if let Some(v) = parse_obj(&candidate) {
        return Some(v);
    }

    // Apply lossless structural cleanup: escape raw control chars inside strings,
    // then strip trailing commas before `}` / `]` outside strings.
    candidate = escape_raw_controls_in_strings(&candidate);
    candidate = strip_trailing_commas(&candidate);
    if let Some(v) = parse_obj(&candidate) {
        return Some(v);
    }

    // Strip up to 2 stray extra trailing `}` (frequent llama.cpp/Qwen glitch).
    let mut trimmed_braces = candidate.trim_end().to_string();
    for _ in 0..2 {
        if let Some(shorter) = trimmed_braces.strip_suffix('}') {
            trimmed_braces = shorter.trim_end().to_string();
            if let Some(v) = parse_obj(&trimmed_braces) {
                return Some(v);
            }
        } else {
            break;
        }
    }

    // Extract outermost balanced `{ ... }` object if preceded/followed by prose.
    if let Some(extracted) = extract_balanced_object(&candidate) {
        let cleaned = strip_trailing_commas(extracted);
        if let Some(v) = parse_obj(&cleaned) {
            return Some(v);
        }
    }

    None
}

fn escape_raw_controls_in_strings(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let mut in_string = false;
    let mut escaped = false;
    for ch in input.chars() {
        if in_string {
            if escaped {
                out.push(ch);
                escaped = false;
                continue;
            }
            match ch {
                '\\' => {
                    out.push('\\');
                    escaped = true;
                }
                '"' => {
                    out.push('"');
                    in_string = false;
                }
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        } else {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
        }
    }
    out
}

fn strip_trailing_commas(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            i += ch_len;
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            i += ch_len;
            continue;
        }
        if ch == ',' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'}' || bytes[j] == b']') {
                // Skip this trailing comma.
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += ch_len;
    }
    out
}

fn extract_balanced_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (rel_idx, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&input[start..start + rel_idx + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

pub async fn repair_tool_call(original_call: &str, error: &str, tool_schema: &str) -> RepairResult {
    let result = call_prompt(
        "repair_tool_call",
        json!({
            "original_call": truncate(original_call, 2000),
            "error": truncate(error, 500),
            "tool_schema": truncate(tool_schema, 1000),
        }),
    )
    .await;
    match result {
        Ok(s) => RepairResult { ok: true, repaired_call: Some(strip_fences(&s)), error: None },
        Err(e) => RepairResult { ok: false, repaired_call: None, error: Some(e.to_string()) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_json_repair_handles_common_small_llm_glitches() {
        // 1. Raw unescaped newlines/tabs inside multiline code strings.
        let raw_nl = "{\"path\": \"a.py\", \"content\": \"def f():\n\treturn 1\n\"}";
        let v1 = try_repair_json_locally(raw_nl).expect("raw newline inside string must repair");
        assert_eq!(v1["path"], "a.py");
        assert_eq!(v1["content"], "def f():\n\treturn 1\n");

        // 2. Trailing comma + markdown fence.
        let fenced = "```json\n{\"command\": \"pytest -q\",}\n```";
        let v2 = try_repair_json_locally(fenced).expect("fenced trailing comma must repair");
        assert_eq!(v2["command"], "pytest -q");

        // 3. Stray extra closing brace.
        let extra_brace = "{\"command\": \"ls -la\"}}";
        let v3 = try_repair_json_locally(extra_brace).expect("extra trailing brace must repair");
        assert_eq!(v3["command"], "ls -la");

        // 4. Outermost object wrapped in stray commentary.
        let wrapped = "Here are the args: {\"path\": \"src/main.rs\",} thanks!";
        let v4 = try_repair_json_locally(wrapped).expect("wrapped object must extract cleanly");
        assert_eq!(v4["path"], "src/main.rs");

        // 5. Truly truncated / non-object input must return None (never corrupt).
        assert!(try_repair_json_locally("{\"path\": \"unterminated").is_none());
        assert!(try_repair_json_locally("[1, 2, 3]").is_none());
        assert!(try_repair_json_locally("").is_none());
    }
}
