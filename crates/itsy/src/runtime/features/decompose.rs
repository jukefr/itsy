//! Decompose a stuck task. When the agent has failed `N` attempts on the
//! same file, ask the compiled `decompose_task` prompt to pick a strategy
//! (split file, fix one error at a time, rewrite section, extract function).
//! When a distinct second-opinion model is configured, also ask it and
//! surface both perspectives if they disagree.

use serde_json::{json, Value};

use super::prompts::{call_prompt_with_endpoint_and_key, strip_fences, truncate};

#[derive(Debug, Clone)]
pub struct DecomposeStrategy {
    pub strategy: String,
    pub reason: String,
    pub instruction: String,
}

pub async fn decompose_task(
    task: &str,
    errors: &str,
    file_context: &str,
    config: &crate::config::Config,
) -> Option<DecomposeStrategy> {
    let r = call_prompt_with_endpoint_and_key(
        "decompose_task",
        json!({ "task": task, "errors": errors, "file_context": file_context }),
        &config.model.name,
        &config.model.base_url,
        config.model.api_key.as_deref(),
    )
    .await
    .ok()?;
    let cleaned = strip_fences(&r);
    let parsed: Value = serde_json::from_str(&cleaned).ok()?;
    let valid_strategies = ["split_file", "one_error_at_a_time", "rewrite_section", "extract_function"];
    let strategy = parsed
        .get("strategy")
        .and_then(|v| v.as_str())
        .filter(|s| valid_strategies.contains(s))
        .unwrap_or("rewrite_section")
        .to_string();
    let main_reason = truncate(parsed.get("reason").and_then(|v| v.as_str()).unwrap_or(""), 300);
    let main_instruction = truncate(parsed.get("instruction").and_then(|v| v.as_str()).unwrap_or(""), 600);

    // Second opinion: ask the second model for its diagnosis. If it disagrees on
    // strategy, surface both perspectives in the instruction so the model gets
    // a richer view of why it's stuck.
    let instruction = if config.second_opinion.model.is_none() && config.second_opinion.endpoint.is_none() {
        main_instruction
    } else {
        let second_model = config.second_opinion.resolved_model(config).to_string();
        let second_url = config.second_opinion.resolved_endpoint(config).to_string();
        let task_s: String = task.chars().take(300).collect();
        let errors_s: String = errors.chars().take(500).collect();
        let ctx_s: String = file_context.chars().take(1000).collect();
        let prompt = format!(
            "A coding task has failed after multiple attempts. Suggest a decomposition strategy.\n\n\
             Task: {task_s}\nErrors: {errors_s}\nFile context: {ctx_s}\n\n\
             Return JSON: {{\"strategy\":\"split_file|one_error_at_a_time|rewrite_section|extract_function\",\
             \"reason\":\"<why>\",\"instruction\":\"<2-3 sentence instruction for the model>\"}}"
        );
        match crate::runtime::providers::openai_compat::chat_oneshot_with_key(
            &second_url,
            &second_model,
            config.second_opinion.resolved_api_key(config),
            &prompt,
            None,
            120,
        )
        .await
        {
            Ok(raw) => {
                let v: Value = serde_json::from_str(&strip_fences(&raw)).unwrap_or(Value::Null);
                let second_instr = truncate(v.get("instruction").and_then(|v| v.as_str()).unwrap_or(""), 400);
                let second_strat = v.get("strategy").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !second_instr.is_empty() && second_strat != strategy {
                    format!("{main_instruction}\n[Second opinion — {second_strat}]: {second_instr}")
                } else if !second_instr.is_empty() {
                    format!("{main_instruction} {second_instr}")
                } else {
                    main_instruction
                }
            }
            Err(_) => main_instruction,
        }
    };

    Some(DecomposeStrategy { strategy, reason: main_reason, instruction })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn decompose_task_does_not_leak_primary_key_to_cross_origin_second_opinion() {
        let primary = MockServer::start().await;
        let second = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": r#"```JSON
{"strategy":"split_file","reason":"too big","instruction":"Split helper module."}
```"#
                    }
                }]
            })))
            .mount(&primary)
            .await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": r#"{"strategy":"extract_function","reason":"isolate","instruction":"Extract parser fn."}"#
                    }
                }]
            })))
            .mount(&second)
            .await;

        let mut cfg = crate::config::load_config(&crate::config::Flags::default());
        cfg.model.name = "primary-model".into();
        cfg.model.base_url = primary.uri();
        cfg.model.api_key = Some("sk-primary-only-secret".into());
        cfg.second_opinion.model = Some("second-model".into());
        cfg.second_opinion.endpoint = Some(second.uri());

        let strat = decompose_task("fix parser", "syntax err", "fn main() {}", &cfg)
            .await
            .expect("decompose_task should succeed");
        assert_eq!(strat.strategy, "split_file");
        assert!(strat.instruction.contains("Split helper module."));
        assert!(strat.instruction.contains("Extract parser fn."));

        let p_reqs = primary.received_requests().await.unwrap();
        assert_eq!(
            p_reqs[0].headers.get("authorization").and_then(|v| v.to_str().ok()),
            Some("Bearer sk-primary-only-secret"),
            "primary endpoint must receive primary api_key"
        );

        let s_reqs = second.received_requests().await.unwrap();
        let s_auth = s_reqs[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok());
        assert_ne!(
            s_auth,
            Some("Bearer sk-primary-only-secret"),
            "cross-origin second-opinion endpoint must NEVER receive primary api_key"
        );
    }
}
