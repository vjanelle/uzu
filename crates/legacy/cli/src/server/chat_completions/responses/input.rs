use std::collections::HashMap;

use serde::Deserialize;
use serde_json::{Value, json};

use super::super::{ChatCompletionRequest, OaiMessage};

#[derive(Deserialize)]
struct Request {
    model: String,
    input: Value,
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    stream: Option<bool>,
    max_output_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    reasoning: Option<Reasoning>,
    text: Option<Text>,
    previous_response_id: Option<String>,
    conversation: Option<Value>,
    store: Option<bool>,
    background: Option<bool>,
}

#[derive(Deserialize)]
struct Reasoning {
    effort: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    format: Option<Value>,
}

pub(in crate::server::chat_completions) struct Tool {
    pub name: String,
    pub namespace: Option<String>,
    pub custom: bool,
}

pub(in crate::server::chat_completions) type Tools = HashMap<String, Tool>;

fn string<'a>(
    item: &'a Value,
    key: &str,
) -> Result<&'a str, String> {
    item.get(key).and_then(Value::as_str).ok_or_else(|| format!("missing or invalid {key}"))
}

fn qualified(
    namespace: Option<&str>,
    name: &str,
) -> String {
    namespace.map_or_else(|| name.to_string(), |ns| format!("{ns}__{name}"))
}

// Uzu uses one flat function list. Keep the original names for the reply.
fn declare(
    tool: &Value,
    namespace: Option<&str>,
    names: &mut Tools,
    tools: &mut Vec<super::super::OaiTool>,
) -> Result<(), String> {
    let kind = string(tool, "type")?;
    let name = string(tool, "name")?;
    if name.is_empty() {
        return Err("empty tool name".into());
    }
    if kind == "namespace" && namespace.is_none() {
        for child in tool["tools"].as_array().ok_or("namespace requires tools")? {
            declare(child, Some(name), names, tools)?;
        }
        return Ok(());
    }
    let custom = match kind {
        "function" => false,
        "custom" => true,
        _ => return Err(format!("unsupported tool type {kind}")),
    };
    let key = qualified(namespace, name);
    if names
        .insert(
            key.clone(),
            Tool {
                name: name.to_owned(),
                namespace: namespace.map(str::to_owned),
                custom,
            },
        )
        .is_some()
    {
        return Err(format!("duplicate tool {key}"));
    }
    let parameters = if custom {
        json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"],"additionalProperties":false})
    } else {
        tool["parameters"].clone()
    };
    tools.push(
        serde_json::from_value(json!({"function":{
            "name":key,"description":tool["description"].as_str().unwrap_or_default(),"parameters":parameters
        }}))
        .map_err(|e| e.to_string())?,
    );
    Ok(())
}

fn content(
    value: &Value,
    tool_output: bool,
) -> Result<Value, String> {
    if value.is_string() {
        return Ok(value.clone());
    }
    let mut parts = Vec::new();
    for part in value.as_array().ok_or("expected text or content parts")? {
        parts.push(match string(part, "type")? {
            "input_text" | "output_text" => json!({"type":"text","text":string(part,"text")?}),
            "input_image" if !tool_output => json!({"type":"image_url","image_url":{"url":string(part,"image_url")?}}),
            kind => return Err(format!("unsupported content type {kind}")),
        });
    }
    Ok(Value::Array(parts))
}

fn messages(
    input: Value,
    instructions: Option<String>,
) -> Result<Vec<OaiMessage>, String> {
    let mut messages: Vec<OaiMessage> = Vec::new();
    let items = match input {
        Value::String(text) => vec![json!({"role":"user","content":text})],
        Value::Array(items) if !items.is_empty() => items,
        _ => return Err("input must be a string or a nonempty list of items".into()),
    };
    if let Some(text) = instructions.filter(|s| !s.is_empty()) {
        messages.push(serde_json::from_value(json!({"role":"system","content":text})).map_err(|e| e.to_string())?);
    }
    for item in items {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("message");
        let message = match kind {
            "message" => {
                let role = string(&item, "role")?;
                if !matches!(role, "user" | "assistant" | "developer" | "system") {
                    return Err(format!("unsupported role {role}"));
                }
                json!({"role":role,"content":content(&item["content"],false)?})
            },
            "function_call" | "custom_tool_call" => {
                let name = qualified(item["namespace"].as_str(), string(&item, "name")?);
                let arguments = if kind == "custom_tool_call" {
                    json!({"input":string(&item,"input")?}).to_string()
                } else {
                    string(&item, "arguments")?.to_owned()
                };
                let call=serde_json::from_value(json!({"id":string(&item,"call_id")?,"type":"function","function":{"name":name,"arguments":arguments}})).map_err(|e|e.to_string())?;
                // A single assistant response can contain text and multiple calls.
                if let Some(last) = messages.last_mut().filter(|m| m.role == "assistant") {
                    last.tool_calls.get_or_insert_default().push(call);
                    continue;
                }
                messages.push(OaiMessage {
                    role: "assistant".into(),
                    content: vec![],
                    reasoning_content: None,
                    tool_calls: Some(vec![call]),
                    tool_call_id: None,
                });
                continue;
            },
            // Codex sends the user's active objective separately from the
            // create_goal result. It has no invocation to pair with a tool.
            "function_call_output"
                if item["call_id"].is_null() && item["namespace"] == "agent" && item["name"] == "goal_objective" =>
            {
                json!({"role":"user","content":content(&item["output"],true)?})
            },
            "function_call_output" | "custom_tool_call_output" => {
                json!({"role":"tool","tool_call_id":string(&item,"call_id")?,"content":content(&item["output"],true)?})
            },
            // Provider reasoning items can be opaque. Never inject summaries as visible text.
            "reasoning" => continue,
            _ => return Err(format!("unsupported input item {kind}")),
        };
        messages.push(serde_json::from_value(message).map_err(|e| e.to_string())?);
    }
    let is_instruction = |m: &OaiMessage| matches!(m.role.as_str(), "system" | "developer");
    if messages.iter().all(is_instruction) {
        return Err("missing conversation input".into());
    }
    // Codex can interleave developer instructions with user items after compaction.
    // Hanashi requires a leading instruction block. A stable sort keeps both the
    // instruction order and the dialogue order intact before build_messages merges it.
    messages.sort_by_key(|m| !is_instruction(m));
    Ok(messages)
}

pub(in crate::server::chat_completions) fn parse(body: &str) -> Result<(ChatCompletionRequest, Tools), String> {
    let req: Request = serde_json::from_str(body).map_err(|e| e.to_string())?;
    if req.previous_response_id.is_some()
        || req.conversation.is_some()
        || req.store == Some(true)
        || req.background == Some(true)
    {
        return Err("Uzu supports stateless responses only. Send the full input with store=false.".into());
    }
    if req.model.trim().is_empty() {
        return Err("model is required".into());
    }
    if req.max_output_tokens == Some(0) {
        return Err("max_output_tokens must be positive".into());
    }
    let mut names = Tools::new();
    let mut tools = Vec::new();
    for tool in req.tools {
        declare(&tool, None, &mut names, &mut tools)?;
    }
    let tool_choice = match req.tool_choice {
        Some(choice) if choice.is_object() && matches!(choice["type"].as_str(), Some("function" | "custom")) => {
            let name = qualified(choice["namespace"].as_str(), string(&choice, "name")?);
            Some(json!({"type":"function","function":{"name":name}}))
        },
        other => other,
    };
    let response_format = req.text.and_then(|t| t.format).map(|format| {
        if format["type"] == "json_schema" {
            json!({"type":"json_schema","json_schema":format})
        } else {
            format
        }
    });
    Ok((
        ChatCompletionRequest {
            model: Some(req.model),
            messages: messages(req.input, req.instructions)?,
            stream: req.stream,
            max_completion_tokens: req.max_output_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            reasoning_effort: req.reasoning.and_then(|r| r.effort).map(|effort| match effort.as_str() {
                "none" => json!("disabled"),
                "minimal" => json!("low"),
                _ => Value::String(effort),
            }),
            response_format,
            tools: Some(tools),
            tool_choice,
            ..Default::default()
        },
        names,
    ))
}
