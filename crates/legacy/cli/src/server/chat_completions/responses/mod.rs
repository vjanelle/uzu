//! Stateless Responses API for clients that send the full history each turn.
mod input;
pub(super) use input::parse;
use serde_json::{Value, json};

use super::{
    ChatCompletionResponse, ChatCompletionUsage, Event, OaiErrorResponse, OaiToolCall, StreamDelta, WireDeltas, mpsc,
};

pub(super) struct Output {
    response: Value,
    tools: input::Tools,
    sequence: u64,
    sender: Option<mpsc::UnboundedSender<Event>>,
    text: String,
    calls: WireDeltas,
}

impl Output {
    pub(super) fn new(
        id: &str,
        model: &str,
        created: i64,
        tools: input::Tools,
    ) -> Self {
        Self {
            response: json!({"id":format!("resp_{id}"),"object":"response","created_at":created,"model":model,
                "status":"in_progress","output":[],"error":null,"incomplete_details":null,"usage":null,"store":false}),
            tools,
            sequence: 0,
            sender: None,
            text: String::new(),
            calls: WireDeltas::default(),
        }
    }

    fn event(
        &mut self,
        kind: &'static str,
        mut data: Value,
    ) {
        if let Some(sender) = &self.sender {
            data["type"] = json!(kind);
            data["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
            let _ = sender.send(Event::data(data.to_string()).event(kind));
        }
    }

    pub(super) fn start(
        &mut self,
        sender: &mpsc::UnboundedSender<Event>,
    ) {
        self.sender = Some(sender.clone());
        self.event("response.created", json!({"response":self.response}));
        self.event("response.in_progress", json!({"response":self.response}));
    }

    fn text_delta(
        &mut self,
        delta: &str,
    ) {
        if delta.is_empty() {
            return;
        }
        let id = format!("msg_{}", self.response["id"].as_str().unwrap());
        if self.text.is_empty() {
            let item = json!({"id":id,"type":"message","role":"assistant","status":"in_progress","content":[]});
            self.event("response.output_item.added", json!({"output_index":0,"item":item}));
            self.event(
                "response.content_part.added",
                json!({"output_index":0,"item_id":id,"content_index":0,
                "part":{"type":"output_text","text":"","annotations":[]}}),
            );
        }
        self.text.push_str(delta);
        self.event(
            "response.output_text.delta",
            json!({"output_index":0,"item_id":id,"content_index":0,"delta":delta}),
        );
    }

    fn done(
        &mut self,
        index: usize,
        item: Value,
    ) {
        self.event("response.output_item.done", json!({"output_index":index,"item":item}));
        self.response["output"].as_array_mut().unwrap().push(item);
    }

    fn finish_text(
        &mut self,
        status: &str,
    ) {
        if self.text.is_empty() {
            return;
        }
        let id = format!("msg_{}", self.response["id"].as_str().unwrap());
        let text = std::mem::take(&mut self.text);
        let part = json!({"type":"output_text","text":text,"annotations":[]});
        self.event("response.output_text.done", json!({"output_index":0,"item_id":id,"content_index":0,"text":text}));
        self.event("response.content_part.done", json!({"output_index":0,"item_id":id,"content_index":0,"part":part}));
        self.done(0, json!({"id":id,"type":"message","role":"assistant","status":status,"content":[part]}));
    }

    // Buffer calls until the engine confirms the whole batch. Never publish an
    // executable output_item.done for a partial or truncated tool call.
    fn call(
        &mut self,
        call: OaiToolCall,
    ) -> Result<(), String> {
        let index = self.response["output"].as_array().unwrap().len();
        let tool = self.tools.get(&call.function.name).ok_or("undeclared function")?;
        let id = format!("fc_{}_{index}", self.response["id"].as_str().unwrap());
        let mut item =
            json!({"type":"function_call","id":id,"call_id":call.id,"status":"in_progress","name":tool.name});
        if let Some(ns) = &tool.namespace {
            item["namespace"] = json!(ns);
        }
        let (key, delta, done, value) = if tool.custom {
            item["type"] = json!("custom_tool_call");
            let args: Value = serde_json::from_str(&call.function.arguments).map_err(|e| e.to_string())?;
            (
                "input",
                "response.custom_tool_call_input.delta",
                "response.custom_tool_call_input.done",
                args["input"].as_str().ok_or("missing custom tool input")?.to_owned(),
            )
        } else {
            (
                "arguments",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                call.function.arguments,
            )
        };
        item[key] = json!("");
        self.event("response.output_item.added", json!({"output_index":index,"item":item}));
        self.event(delta, json!({"output_index":index,"item_id":id,"delta":value}));
        self.event(done, json!({"output_index":index,"item_id":id,(key):value,"name":item["name"]}));
        item[key] = json!(value);
        item["status"] = json!("completed");
        self.done(index, item);
        Ok(())
    }

    fn fail(
        &mut self,
        code: &str,
        message: &str,
    ) {
        self.response["status"] = json!("failed");
        self.response["error"] = json!({"code":code,"message":message});
        self.event("response.failed", json!({"response":self.response}));
    }

    pub(super) fn failed(&self) -> bool {
        self.response["status"] == "failed"
    }

    pub(super) fn error(
        &mut self,
        sender: &mpsc::UnboundedSender<Event>,
        body: &OaiErrorResponse,
    ) {
        // Session preparation can fail before the first assistant delta.
        if self.sender.is_none() {
            self.start(sender);
        }
        self.fail(body.error.code.as_deref().unwrap_or("server_error"), &body.error.message);
    }

    fn finish(
        &mut self,
        reason: &str,
        usage: ChatCompletionUsage,
    ) {
        self.response["usage"] = json!({"input_tokens":usage.prompt_tokens,"output_tokens":usage.completion_tokens,
            "total_tokens":usage.total_tokens,"input_tokens_details":{"cached_tokens":usage.prompt_tokens_details.map_or(0,|v|v.cached_tokens)}});
        let incomplete = match reason {
            "length" => Some("max_output_tokens"),
            "content_filter" => Some("content_filter"),
            "stop" | "tool_calls" => None,
            _ => return self.fail("server_error", reason),
        };
        let status = if incomplete.is_some() {
            "incomplete"
        } else {
            "completed"
        };
        self.finish_text(status);
        if reason == "tool_calls" {
            for call in std::mem::take(&mut self.calls).into_calls() {
                if let Err(error) = self.call(call) {
                    return self.fail("invalid_tool_call", &error);
                }
            }
        }
        self.response["status"] = json!(status);
        if let Some(reason) = incomplete {
            self.response["incomplete_details"] = json!({"reason":reason});
            self.event("response.incomplete", json!({"response":self.response}));
        } else {
            self.event("response.completed", json!({"response":self.response}));
        }
    }

    pub(super) fn delta(
        &mut self,
        delta: StreamDelta,
        reason: Option<String>,
        usage: Option<ChatCompletionUsage>,
    ) {
        if let Some(text) = delta.content {
            self.text_delta(&text);
        }
        for call in delta.tool_calls.iter().flatten() {
            self.calls.push(call);
        }
        if let Some(reason) = reason {
            self.finish(&reason, usage.unwrap_or_default());
        }
    }

    pub(super) fn blocking(
        mut self,
        reply: &ChatCompletionResponse,
    ) -> Value {
        let choice = &reply.choices[0];
        if let Some(text) = &choice.message.content {
            self.text_delta(text);
        }
        for call in choice.message.tool_calls.iter().flatten() {
            self.calls.push(call);
        }
        self.finish(&choice.finish_reason, reply.usage.clone());
        self.response
    }
}
