use std::collections::HashSet;

use super::review::Review;
use crate::{
    common::{image, thinking::ThinkingSupport},
    server::{
        chat_completions::{ChatCompletionRequest, append_system_content, build_reply_config, validate_sampling},
        chat_tool_calls::{
            OaiTool, OaiToolFunction, ToolParameterTypes, backfill_tool_result_names, choose_tools,
            insert_tools_message, tool_call_result_block, tool_parameter_types,
        },
        web_search::SearchRequest,
    },
};
use serde::Deserialize;
use serde_json::{Value, json};
use shoji::types::{
    basic::ToolCall,
    session::chat::{ChatMessage, ChatReplyConfig},
};

pub struct Input {
    pub session: Option<String>,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub config: ChatReplyConfig,
    pub types: ToolParameterTypes,
    pub tool_names: HashSet<String>,
    pub stream: bool,
    pub review: Option<Review>,
    pub search: Option<SearchRequest>,
}

#[derive(Deserialize)]
struct Request {
    model: String,
    #[serde(default)]
    system: Option<Content>,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Tool>,
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    safeguards: Vec<Review>,
    thinking: Option<Value>,
    output_config: Option<Value>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
}

#[derive(Deserialize)]
struct Tool {
    #[serde(rename = "type")]
    kind: Option<String>,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    input_schema: Value,
    #[serde(rename = "max_uses")]
    _max_uses: Option<std::num::NonZeroU32>,
    allowed_domains: Option<Vec<String>>,
    blocked_domains: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: Content,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    Thinking {
        thinking: String,
    },
    RedactedThinking,
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: Option<Content>,
        #[serde(default)]
        is_error: bool,
    },
    ToolReference {
        tool_name: String,
    },
}

#[derive(Deserialize)]
struct ImageSource {
    #[serde(rename = "type")]
    kind: String,
    media_type: String,
    data: String,
}

impl Content {
    fn blocks(self) -> Vec<Block> {
        match self {
            Self::Text(text) => vec![Block::Text {
                text,
            }],
            Self::Blocks(v) => v,
        }
    }

    fn text(self) -> Result<String, String> {
        self.blocks()
            .into_iter()
            .map(|part| match part {
                Block::Text {
                    text,
                } => Ok(text),
                Block::ToolReference {
                    tool_name,
                } => Ok(format!("Tool available: {tool_name}")),
                _ => Err("expected text content".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| parts.join("\n"))
    }
}

impl Request {
    // Claude Code issues a separate, single-query request after it approves WebSearch.
    // Never treat a client tool or a conversation transcript as a search query.
    fn take_search(&mut self) -> Result<Option<SearchRequest>, String> {
        if !self.tools.iter().any(|t| t.kind.as_deref() == Some("web_search_20250305")) {
            return Ok(None);
        }
        let ([tool], [message]) = (self.tools.as_slice(), self.messages.as_slice()) else {
            return Err("web_search requires one tool and one user message".into());
        };
        if tool.name != "web_search"
            || !tool.input_schema.is_null()
            || message.role != "user"
            || !self.safeguards.is_empty()
            || self.tool_choice.as_ref().is_some_and(|choice| match choice["type"].as_str() {
                Some("auto") => false,
                Some("tool") => choice["name"] != "web_search",
                _ => true,
            })
        {
            return Err("expected a standalone Claude Code web_search request".into());
        }
        let text = match &message.content {
            Content::Text(text) => text,
            Content::Blocks(blocks) => match blocks.as_slice() {
                [
                    Block::Text {
                        text,
                    },
                ] => text,
                _ => return Err("web_search requires one text block".into()),
            },
        };
        let query = text
            .strip_prefix("Perform a web search for the query: ")
            .ok_or("expected a Claude Code web_search query")?;
        let tool = self.tools.pop().unwrap();
        self.tool_choice = None;
        SearchRequest::new(query, tool.allowed_domains, tool.blocked_domains).map(Some)
    }
}

impl Input {
    pub fn parse(
        body: Value,
        support: ThinkingSupport,
        count: bool,
    ) -> Result<Self, String> {
        // Claude Code encodes device, account and session identity in metadata.user_id.
        let session = body
            .pointer("/metadata/user_id")
            .and_then(Value::as_str)
            .filter(|key| {
                key.len() <= 1024
                    && serde_json::from_str::<Value>(key)
                        .ok()
                        .and_then(|v| uuid::Uuid::parse_str(v["session_id"].as_str()?).ok())
                        .is_some_and(|id| !id.is_nil())
            })
            .map(str::to_owned);
        let mut req: Request = serde_json::from_value(body).map_err(|e| e.to_string())?;
        if req.model.trim().is_empty() || req.messages.is_empty() {
            return Err("model and messages are required".into());
        }
        if !count && req.max_tokens.unwrap_or_default() == 0 {
            return Err("max_tokens must be positive".into());
        }
        if !req.stop_sequences.is_empty() {
            return Err("custom stop_sequences are unsupported".into());
        }
        if req.safeguards.len() > 1 {
            return Err("specify at most one dangerous_tool_use safeguard".into());
        }
        let search = req.take_search()?;
        let mut messages = Vec::new();
        let mut system = ChatMessage::system();
        if let Some(content) = req.system {
            system = system.with_text(content.text()?);
        }
        if let Some(thinking) = req.thinking {
            use shoji::types::basic::ReasoningEffort;
            let effort = match thinking["type"].as_str() {
                Some("disabled") => ReasoningEffort::Disabled,
                Some("adaptive" | "enabled") => match req.output_config.as_ref().and_then(|c| c["effort"].as_str()) {
                    Some("low") => ReasoningEffort::Low,
                    Some("medium") => ReasoningEffort::Medium,
                    Some("high" | "xhigh" | "max") => ReasoningEffort::High,
                    _ => ReasoningEffort::Default,
                },
                _ => return Err("invalid thinking.type".into()),
            };
            // Claude Code requests adaptive thinking on every turn. Use the model default
            // when it cannot express the requested level.
            if let Ok(Some(level)) = support.fulfill_requested_effort(effort) {
                system = system.with_reasoning_effort(level);
            }
        }
        let mut pending = HashSet::new();
        let mut ids = HashSet::new();
        for msg in req.messages {
            let mut current = match msg.role.as_str() {
                "user" => ChatMessage::user(),
                "assistant" => ChatMessage::assistant(),
                "system" => ChatMessage::system(),
                _ => return Err("expected user, assistant, or system role".into()),
            };
            let user = msg.role == "user";
            let assistant = msg.role == "assistant";
            let mut results = false;
            if assistant && !pending.is_empty() {
                return Err("missing tool_result".into());
            }
            for block in msg.content.blocks() {
                match block {
                    Block::Text {
                        text,
                    } => current = current.with_text(text),
                    Block::Thinking {
                        thinking,
                    } if assistant => current = current.with_reasoning(thinking),
                    Block::RedactedThinking if assistant => {},
                    Block::Image {
                        source,
                    } if user && source.kind == "base64" && source.media_type.starts_with("image/") => {
                        current = current.with_block(shoji::types::session::chat::ChatContentBlock::Image {
                            bytes: image::decode_data_url(&format!(
                                "data:{};base64,{}",
                                source.media_type, source.data
                            ))?,
                        });
                    },
                    Block::ToolUse {
                        id,
                        name,
                        input,
                    } if assistant && input.is_object() && !id.is_empty() && !name.is_empty() => {
                        if !ids.insert(id.clone()) {
                            return Err("duplicate tool_use id".into());
                        }
                        pending.insert(id.clone());
                        current = current.with_tool_call(ToolCall {
                            identifier: Some(id),
                            name,
                            arguments: input.into(),
                        });
                    },
                    Block::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } if user && current.content.is_empty() => {
                        if !pending.remove(&tool_use_id) {
                            return Err("tool_result does not match a pending tool_use".into());
                        }
                        let mut text = content.map(Content::text).transpose()?.unwrap_or_default();
                        if is_error {
                            text.insert_str(0, "Tool error: ");
                        }
                        messages.push(ChatMessage::tool().with_block(tool_call_result_block(&tool_use_id, text)));
                        results = true;
                    },
                    _ => return Err("unsupported content block or invalid role for block".into()),
                }
            }
            if user && !pending.is_empty() {
                return Err("missing tool_result".into());
            }
            if current.content.is_empty() {
                if !results {
                    return Err("empty message".into());
                }
            } else if msg.role == "system" {
                // Claude Code sends inline reminders. Local templates require one leading system message.
                append_system_content(&mut system, current.content);
            } else {
                messages.push(current);
            }
        }
        if !pending.is_empty() {
            return Err("missing tool_result".into());
        }
        if messages.is_empty() {
            return Err("expected a user or assistant message".into());
        }
        if !system.content.is_empty() {
            messages.insert(0, system);
        }
        backfill_tool_result_names(&mut messages);

        let mut tools = Vec::new();
        let mut names = HashSet::new();
        for t in req.tools {
            if t.name.is_empty() || !names.insert(t.name.clone()) || !t.input_schema.is_object() {
                return Err("invalid or duplicate tool".into());
            }
            tools.push(OaiTool {
                function: OaiToolFunction {
                    name: t.name,
                    description: t.description,
                    parameters: Some(t.input_schema.into()),
                },
            });
        }
        let choice = match req.tool_choice {
            None => None,
            Some(v) => Some(match v["type"].as_str() {
                Some("auto" | "none") => v["type"].clone(),
                Some("tool") => json!({"type":"function","function":{"name":v["name"]}}),
                Some("any") if !tools.is_empty() => json!("required"),
                _ => return Err("unsupported tool_choice".into()),
            }),
        };
        let selected = choose_tools(Some(&tools), choice.as_ref())?;
        insert_tools_message(&mut messages, &selected);
        let format = req
            .output_config
            .as_ref()
            .and_then(|c| c.get("format"))
            .map(|f| json!({"type":"json_schema","json_schema":{"schema":f["schema"]}}));
        let options = ChatCompletionRequest {
            messages: vec![],
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            max_tokens: req.max_tokens,
            response_format: format,
            ..Default::default()
        };
        validate_sampling(&options).map_err(|(_, detail)| detail)?;
        let config = build_reply_config(&options).map_err(|e| e.message())?.with_tool_turn_limit(Some(0));
        Ok(Self {
            session,
            model: req.model,
            messages,
            config,
            types: tool_parameter_types(Some(&tools)),
            tool_names: selected.iter().map(|tool| tool.function.name.clone()).collect(),
            stream: req.stream,
            review: req.safeguards.into_iter().next(),
            search,
        })
    }
}
