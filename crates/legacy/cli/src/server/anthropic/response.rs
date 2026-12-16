use super::Input;
use crate::server::chat_tool_calls::coerce_tool_call;
use serde_json::{Value, json};
use shoji::types::session::chat::{ChatContentBlock, ChatReply, ChatReplyFinishReason};
use std::collections::HashSet;
use tokio::sync::mpsc::UnboundedSender;
use uuid::Uuid;
use uzu::session::chat::UNPARSED_ARGUMENTS_KEY;

fn envelope(
    id: &str,
    model: &str,
) -> Value {
    json!({"type":"message","id":id,"role":"assistant","model":model,"content":[],
        "usage":{"input_tokens":0,"output_tokens":0},"stop_reason":null,"stop_sequence":null})
}

pub(super) fn message(
    req: &Input,
    reply: &ChatReply,
    id: &str,
) -> Result<Value, String> {
    let mut msg = envelope(id, &req.model);
    let mut content = vec![];
    if let Some(text) = reply.message.text().filter(|t| !t.is_empty()) {
        content.push(json!({"type":"text","text":text}));
    }
    if reply.message.content.iter().any(|b| matches!(b, ChatContentBlock::ToolCallCandidate { .. })) {
        return Err("unfinished tool call".into());
    }
    let mut ids = HashSet::new();
    for call in reply.message.tool_calls() {
        let call = coerce_tool_call(&call, &req.types);
        let id =
            call.identifier.filter(|s| !s.is_empty()).unwrap_or_else(|| format!("toolu_{}", Uuid::new_v4().simple()));
        let input: Value = serde_json::from_str(&call.arguments.json).map_err(|e| e.to_string())?;
        if !ids.insert(id.clone())
            || !req.tool_names.contains(&call.name)
            || !input.is_object()
            || input.get(UNPARSED_ARGUMENTS_KEY).is_some()
        {
            return Err("invalid or undeclared tool call".into());
        }
        content.push(json!({"type":"tool_use","id":id,"name":call.name,"input":input}));
    }
    let reason = match reply.finish_reason {
        Some(ChatReplyFinishReason::Cancelled) => return Err("generation cancelled".into()),
        Some(ChatReplyFinishReason::Length | ChatReplyFinishReason::ContextLimitReached) => "max_tokens",
        Some(ChatReplyFinishReason::Rejected) => "refusal",
        _ if !ids.is_empty() => "tool_use",
        Some(ChatReplyFinishReason::ToolCalls) => return Err("missing tool call".into()),
        _ => "end_turn",
    };
    if reason != "tool_use" && !ids.is_empty() {
        return Err("incomplete tool turn".into());
    }
    msg["content"] = Value::Array(content);
    msg["stop_reason"] = json!(reason);
    msg["usage"] = json!({"input_tokens":reply.stats.tokens_count_input.unwrap_or_default(),
        "cache_read_input_tokens":reply.stats.tokens_count_input_cached.unwrap_or_default(),
        "cache_creation_input_tokens":0,"output_tokens":reply.stats.tokens_count_output.unwrap_or_default()});
    Ok(msg)
}

pub struct Output {
    pub sender: UnboundedSender<Vec<u8>>,
    pub stream: bool,
    pub id: String,
    pub emitted: usize,
}

impl Output {
    fn event(
        &self,
        mut event: Value,
        name: &str,
    ) {
        event["type"] = json!(name);
        let _ = self.sender.send(format!("event: {name}\ndata: {event}\n\n").into_bytes());
    }

    fn json(
        &self,
        value: &Value,
    ) {
        let _ = self.sender.send(value.to_string().into_bytes());
    }

    pub fn start(
        &self,
        model: &str,
    ) {
        if self.stream {
            self.event(json!({"message":envelope(&self.id,model)}), "message_start");
        }
    }

    pub fn error(
        &self,
        detail: &str,
    ) {
        let value = json!({"type":"error","error":{"type":"api_error","message":detail}});
        if self.stream {
            self.event(value, "error")
        } else {
            self.json(&value)
        }
    }

    pub fn text(
        &mut self,
        text: &str,
    ) {
        let Some(delta) = text.get(self.emitted..).filter(|s| !s.is_empty()) else {
            return;
        };
        if self.emitted == 0 {
            self.event(json!({"index":0,"content_block":{"type":"text","text":""}}), "content_block_start");
        }
        self.event(json!({"index":0,"delta":{"type":"text_delta","text":delta}}), "content_block_delta");
        self.emitted = text.len();
    }

    pub fn finish(
        &mut self,
        msg: &Value,
    ) {
        if !self.stream {
            return self.json(msg);
        }
        for (index, block) in msg["content"].as_array().unwrap().iter().enumerate() {
            if let Some(text) = block["text"].as_str() {
                self.text(text);
            } else {
                // Emit only finalized JSON. A partial tool must never be eligible for approval.
                let start = json!({"type":"tool_use","id":block["id"],"name":block["name"],"input":{}});
                self.event(json!({"index":index, "content_block":start}), "content_block_start");
                let delta = json!({"type":"input_json_delta","partial_json":block["input"].to_string()});
                self.event(json!({"index":index, "delta":delta}), "content_block_delta");
            }
            self.event(json!({"index":index}), "content_block_stop");
        }
        let mut delta = json!({"stop_reason":msg["stop_reason"],"stop_sequence":null});
        if let Some(results) = msg.get("safeguard_results") {
            delta["safeguard_results"] = results.clone();
        }
        self.event(json!({"delta":delta,"usage":msg["usage"]}), "message_delta");
        self.event(json!({}), "message_stop");
    }
}
