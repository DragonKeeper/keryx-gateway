use crate::{RequestInput, content_guard};
use keryx_consensus_core::collateral::AI_REQUEST_MAX_TOKENS_CAP;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use zeroize::Zeroizing;

use super::{ApiError, prompt, web};

#[derive(Deserialize)]
pub(super) struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    stream: Option<bool>,
    n: Option<u32>,
    web_search_options: Option<Value>,
    #[serde(flatten)]
    options: BTreeMap<String, Value>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    System,
    Developer,
    User,
    Assistant,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: Role,
    content: Content,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<TextPart>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum TextPart {
    Text { text: String },
}

#[derive(Serialize)]
struct TranscriptMessage {
    role: Role,
    content: Zeroizing<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

impl ChatRequest {
    pub(super) fn into_input(
        self,
        max_cost: u64,
        web_mode: web::Mode,
    ) -> Result<(String, RequestInput, bool), ApiError> {
        if self.n.is_some_and(|count| count != 1) {
            return Err(ApiError::invalid("Only one response is supported."));
        }
        for (name, value) in self.options {
            if !compatible_option(&name, &value) {
                return Err(ApiError::unsupported(name));
            }
        }
        let tier = self
            .model
            .strip_prefix("keryx-t")
            .and_then(|suffix| match suffix.as_bytes() {
                [byte @ b'2'..=b'7'] => Some(byte - b'0'),
                _ => None,
            })
            .ok_or_else(ApiError::model_not_found)?;
        let tokens = match (self.max_tokens, self.max_completion_tokens) {
            (Some(old), Some(new)) if old != new => {
                return Err(ApiError::invalid(
                    "Use one value for the completion token limit.",
                ));
            }
            (old, new) => new.or(old).unwrap_or(256),
        };
        if !(1..=AI_REQUEST_MAX_TOKENS_CAP).contains(&tokens) {
            return Err(ApiError::invalid(
                "The completion token limit must be between 1 and 4096.",
            ));
        }
        let messages: Vec<_> = self
            .messages
            .into_iter()
            .map(|message| {
                let content = match message.content {
                    Content::Text(text) => text,
                    Content::Parts(parts) => {
                        let mut joined = String::new();
                        for TextPart::Text { text } in parts {
                            joined.push_str(&text);
                        }
                        joined
                    }
                };
                TranscriptMessage {
                    role: message.role,
                    content: Zeroizing::new(content),
                    name: message.name,
                }
            })
            .collect();
        if !messages
            .iter()
            .any(|message| matches!(message.role, Role::User) && !message.content.trim().is_empty())
        {
            return Err(ApiError::invalid(
                "Provide at least one non-empty user message.",
            ));
        }
        let (turns, setup): (Vec<_>, Vec<_>) = messages
            .iter()
            .partition(|message| matches!(message.role, Role::User | Role::Assistant));
        let last_user = turns
            .iter()
            .rposition(|message| matches!(message.role, Role::User))
            .unwrap_or_default();
        let context: Vec<&str> = setup
            .iter()
            .chain(&turns[last_user.saturating_sub(6)..last_user])
            .map(|message| message.content.as_str())
            .collect();
        let question = &turns[last_user].content;
        if content_guard::is_blocked(question, &context) {
            return Err(ApiError::content_policy());
        }
        let previous = turns[..last_user]
            .iter()
            .rfind(|message| matches!(message.role, Role::User))
            .map(|message| message.content.as_str());
        let searched = self
            .web_search_options
            .as_ref()
            .is_some_and(|v| !v.is_null())
            || match web_mode {
                web::Mode::Off => false,
                web::Mode::On => true,
                web::Mode::Auto => web::wants_web(question),
            };
        let augment = prompt::Augment {
            web_query: searched.then(|| web::search_query(question, previous)),
            question: question.clone(),
        };
        let prompt = if let [message] = messages.as_slice()
            && matches!(message.role, Role::User)
            && message.name.is_none()
        {
            message.content.clone()
        } else {
            let transcript =
                Zeroizing::new(serde_json::to_string(&messages).map_err(|_| ApiError::internal())?);
            Zeroizing::new(format!(
                "Continue this conversation as the assistant. Return only the next assistant message.\n{}",
                transcript.as_str()
            ))
        };
        if prompt.len() + prompt::DATE_RESERVE > crate::chat_prompt_limit(tier, tokens) {
            return Err(ApiError::invalid(
                "The formatted conversation exceeds the model context.",
            ));
        }
        Ok((
            self.model,
            RequestInput {
                tier,
                prompt,
                max_tokens: tokens,
                max_cost,
                decision: None,
                augment: Some(augment),
            },
            self.stream == Some(true),
        ))
    }
}

fn compatible_option(name: &str, value: &Value) -> bool {
    if value.is_null() {
        return true;
    }
    match name {
        // The miner selects the sampling settings. Accept the hints sent by OpenAI clients.
        "temperature" | "top_p" | "frequency_penalty" | "presence_penalty" | "seed" => {
            value.is_number()
        }
        "user" | "safety_identifier" => value.is_string(),
        "store" | "logprobs" => value.as_bool() == Some(false),
        // Tool calling is not served yet: a request that needs tools is refused, not answered in text.
        "tools" | "functions" => value.as_array().is_some_and(Vec::is_empty),
        "tool_choice" | "function_call" => matches!(value.as_str(), Some("none" | "auto")),
        "response_format" => value.get("type").and_then(Value::as_str) == Some("text"),
        // Other options (stop, stream_options, metadata, parallel_tool_calls…) are hints the miner
        // does not take; they are ignored so standard clients keep working.
        _ => true,
    }
}
