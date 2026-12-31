use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use uuid::Uuid;
pub use uzu::session::chat::tool_call::{ToolParameterTypes, coerce_tool_call, parse_parameter_text};
use uzu::{
    session::chat::{ChatSessionError, normalize_tool_call_arguments, tool_call::ToolCallArgumentStream},
    types::{
        basic::{ToolCall, ToolDescription, ToolFunction, ToolNamespace, Value},
        session::chat::{ChatContentBlock, ChatMessage, ChatRole},
    },
};

use super::dashboard::{Api, Dashboard};

#[derive(Serialize, Deserialize, Clone)]
pub struct OaiToolCall {
    // Present only in streaming deltas, per the OpenAI wire format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    // Empty after announcement; finish carries metadata only if no announcement occurred.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(rename = "type", default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    pub function: OaiFunctionCall,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct OaiFunctionCall {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub arguments: String,
}

#[derive(Deserialize)]
pub struct OaiTool {
    pub function: OaiToolFunction,
}

#[derive(Deserialize)]
pub struct OaiToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OaiToolChoice {
    Mode(String),
    Function {
        function: OaiToolChoiceFunction,
    },
}

#[derive(Deserialize)]
struct OaiToolChoiceFunction {
    name: String,
}

// Applies tool_choice to the declared tools: "none" hides all of them and a forced function
// exposes only the named one. Declarations are the only lever a local model has, so
// "required" cannot compel a call and keeps the full set like "auto".
pub fn choose_tools<'t>(
    tools: Option<&'t [OaiTool]>,
    tool_choice: Option<&serde_json::Value>,
) -> Result<Vec<&'t OaiTool>, String> {
    let tools: Vec<&OaiTool> = tools.unwrap_or_default().iter().collect();
    let Some(tool_choice) = tool_choice else {
        return Ok(tools);
    };
    let choice = serde_json::from_value::<OaiToolChoice>(tool_choice.clone())
        .map_err(|error| format!("tool_choice is not a recognized value: {error}"))?;
    match choice {
        OaiToolChoice::Mode(mode) => match mode.as_str() {
            "none" => Ok(vec![]),
            "auto" | "required" => Ok(tools),
            other => {
                Err(format!("tool_choice must be \"none\", \"auto\", \"required\" or a function object, got {other:?}"))
            },
        },
        OaiToolChoice::Function {
            function,
        } => {
            let selected: Vec<&OaiTool> =
                tools.into_iter().filter(|tool| tool.function.name == function.name).collect();
            if selected.is_empty() {
                return Err(format!("tool_choice names function {:?} but tools does not declare it", function.name));
            }
            Ok(selected)
        },
    }
}

pub fn tool_parameter_types(tools: Option<&[OaiTool]>) -> ToolParameterTypes {
    ToolParameterTypes::from_parameters(tools.unwrap_or_default().iter().filter_map(|tool| {
        tool.function.parameters.as_ref().map(|parameters| (tool.function.name.as_str(), parameters))
    }))
}

pub fn to_tool_call(tool_call: &OaiToolCall) -> ToolCall {
    // Templates render arguments as key/value pairs; normalization guarantees
    // an object no matter what the client echoes back.
    let arguments = &tool_call.function.arguments;
    let json = if arguments.trim().is_empty() {
        "{}".to_string()
    } else {
        normalize_tool_call_arguments(Value {
            json: arguments.clone(),
        })
        .json
    };
    ToolCall {
        identifier: Some(tool_call.id.clone()),
        name: tool_call.function.name.clone(),
        arguments: Value {
            json,
        },
    }
}

pub fn tool_call_result_block(
    identifier: &str,
    content: String,
) -> ChatContentBlock {
    let value = serde_json::Value::String(content);
    ChatContentBlock::ToolCallResult {
        identifier: Some(identifier.to_string()),
        name: None,
        value: value.into(),
    }
}

fn tools_message(tools: &[&OaiTool]) -> ChatMessage {
    let descriptions = tools
        .iter()
        .map(|tool| ToolDescription::Function {
            tool_function: ToolFunction {
                name: tool.function.name.clone(),
                description: tool.function.description.clone(),
                parameters: tool.function.parameters.clone(),
                return_definition: None,
            },
        })
        .collect();
    ChatMessage::developer().with_tool_namespaces(vec![ToolNamespace {
        name: "functions".to_string(),
        description: None,
        tools: descriptions,
    }])
}

// OpenAI tool messages carry only tool_call_id, but some chat templates render tool
// results as {name, response} pairs, so the name is recovered from the matching call.
pub fn backfill_tool_result_names(messages: &mut [ChatMessage]) {
    let names: HashMap<String, String> = messages
        .iter()
        .flat_map(|message| message.tool_calls())
        .filter_map(|tool_call| Some((tool_call.identifier?, tool_call.name)))
        .collect();
    for message in messages.iter_mut() {
        for block in message.content.iter_mut() {
            if let ChatContentBlock::ToolCallResult {
                identifier: Some(identifier),
                name,
                ..
            } = block
                && name.is_none()
            {
                *name = names.get(identifier.as_str()).cloned();
            }
        }
    }
}

const TOOL_LOOP_LIMIT: usize = 5;

// Both APIs emit one tool message per result. Pair by ID within a turn, then
// compare in call order so parallel results may arrive in any order.
fn previous_tool_turn<'a>(
    history: &mut std::slice::Iter<'a, ChatMessage>
) -> Option<Vec<(&'a str, serde_json::Value, &'a Value)>> {
    let mut results = HashMap::new();
    for message in history.by_ref().rev() {
        match message.role {
            ChatRole::Tool {} => {
                let [
                    ChatContentBlock::ToolCallResult {
                        identifier: Some(id),
                        value,
                        ..
                    },
                ] = message.content.as_slice()
                else {
                    return None;
                };
                if id.is_empty() || results.insert(id, value).is_some() {
                    return None;
                }
            },
            ChatRole::Assistant {} if !results.is_empty() => {
                let mut turn = Vec::new();
                for block in &message.content {
                    let ChatContentBlock::ToolCall {
                        value: call,
                    } = block
                    else {
                        continue;
                    };
                    let result = results.remove(call.identifier.as_ref()?)?;
                    turn.push((call.name.as_str(), parsed_arguments(&call.arguments.json)?, result));
                }
                return results.is_empty().then_some(turn);
            },
            _ => return None,
        }
    }
    None
}

// Only inspect the current transcript suffix. A new user message breaks the
// sequence, and unrelated clients cannot contribute to another chat's limit.
fn has_tool_loop(messages: &[ChatMessage]) -> bool {
    if messages.len() < 2 * TOOL_LOOP_LIMIT {
        return false;
    }
    let mut history = messages.iter();
    let Some(latest) = previous_tool_turn(&mut history) else {
        return false;
    };
    (1..TOOL_LOOP_LIMIT).all(|_| previous_tool_turn(&mut history).as_ref() == Some(&latest))
}

pub(super) fn check_tool_loop(
    messages: &[ChatMessage],
    api: Api,
    dashboard: &Dashboard,
) -> Result<(), String> {
    if !has_tool_loop(messages) {
        return Ok(());
    }
    let reason = format!(
        "Tool loop stopped after {TOOL_LOOP_LIMIT} consecutive turns with identical tool names, arguments and results. Send a new user instruction to continue."
    );
    tracing::warn!("rejected: {reason}");
    dashboard.record_tool_loop(api, reason.clone());
    Err(reason)
}

pub fn insert_tools_message(
    messages: &mut Vec<ChatMessage>,
    tools: &[&OaiTool],
) {
    if tools.is_empty() {
        return;
    }
    let position = messages.iter().position(|message| message.role != (ChatRole::System {})).unwrap_or(messages.len());
    messages.insert(position, tools_message(tools));
}

pub fn oai_tool_call(
    index: Option<usize>,
    tool_call: &ToolCall,
) -> OaiToolCall {
    OaiToolCall {
        index,
        id: tool_call.identifier.clone().unwrap_or_default(),
        kind: "function".to_string(),
        function: OaiFunctionCall {
            name: tool_call.name.clone(),
            arguments: tool_call.arguments.json.clone(),
        },
    }
}

// Authorization follows tool_choice for this request. Historical tool calls and
// the schemas used for type coercion cannot grant access to a tool.
pub(super) struct ReplyTools {
    pub names: HashSet<String>,
    pub types: ToolParameterTypes,
}

impl ReplyTools {
    fn check_name(
        &self,
        name: &str,
    ) -> Result<(), ChatSessionError> {
        if name.is_empty() || !self.names.contains(name) {
            return Err(ChatSessionError::backend("Model requested an unavailable tool"));
        }
        Ok(())
    }

    fn checked_call(
        &self,
        call: &ToolCall,
        ids: &mut HashSet<String>,
    ) -> Result<ToolCall, ChatSessionError> {
        self.check_name(&call.name)?;
        let id = call.identifier.as_deref().unwrap_or_default();
        if id.is_empty() || !ids.insert(id.to_owned()) || parsed_arguments(&call.arguments.json).is_none() {
            return Err(ChatSessionError::backend("Model returned an invalid tool call"));
        }
        Ok(coerce_tool_call(call, &self.types))
    }

    pub fn reply_tool_calls(
        &self,
        message: &ChatMessage,
    ) -> Result<Option<Vec<OaiToolCall>>, ChatSessionError> {
        let calls = message.tool_calls();
        if calls.is_empty() {
            return Ok(None);
        }
        let mut ids = HashSet::new();
        calls
            .iter()
            .map(|call| self.checked_call(call, &mut ids).map(|call| oai_tool_call(None, &call)))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }
}

fn parsed_arguments(json: &str) -> Option<serde_json::Value> {
    serde_json::from_str::<serde_json::Value>(json)
        .ok()
        .filter(|args| args.is_object() && args.get(uzu::session::chat::UNPARSED_ARGUMENTS_KEY).is_none())
}

#[derive(Default)]
pub(super) struct StreamedToolCalls {
    pending: HashMap<usize, ToolCallStreamer>,
    completed: Vec<ToolCall>,
    ids: HashSet<String>,
}

impl StreamedToolCalls {
    pub fn update(
        &mut self,
        message: &ChatMessage,
        tools: &ReplyTools,
    ) -> Result<Vec<OaiToolCall>, ChatSessionError> {
        let calls = message.tool_calls();
        if !calls.starts_with(&self.completed) {
            return Err(ChatSessionError::backend("Model revised a completed tool call"));
        }
        let mut deltas = Vec::new();
        for (index, call) in calls.iter().enumerate().skip(self.completed.len()) {
            let call = tools.checked_call(call, &mut self.ids)?;
            deltas.push(match self.pending.remove(&index) {
                Some(mut stream) => stream.finish(index, &call)?,
                None => oai_tool_call(Some(index), &call),
            });
        }
        self.completed = calls;
        let candidates = message.content.iter().filter_map(|block| match block {
            ChatContentBlock::ToolCallCandidate {
                value,
                ..
            } => Some(value),
            _ => None,
        });
        for (offset, value) in candidates.enumerate() {
            let index = self.completed.len() + offset;
            // Candidates carry partial markup as a JSON string document or a JSON object.
            let raw = serde_json::from_str::<String>(&value.json).unwrap_or_else(|_| value.json.clone());
            let stream = self.pending.entry(index).or_insert_with(ToolCallStreamer::new);
            for delta in stream.update(index, &raw, &tools.types)? {
                // The stream announces a complete name before any argument delta.
                if !delta.function.name.is_empty() {
                    tools.check_name(&delta.function.name)?;
                }
                deltas.push(delta);
            }
        }
        Ok(deltas)
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn has_completed(&self) -> bool {
        !self.completed.is_empty()
    }
}

// Bare-JSON formats (e.g. llama-3) stream a tool call as ordinary text and only rewrite
// it into a ToolCall block when the turn finishes, so JSON-looking text must be withheld
// from delta.content until then; whatever survives in the final message is flushed at the end.
pub fn withhold_stream_text(
    has_tools: bool,
    text: &str,
) -> bool {
    let trimmed = text.trim_start();
    has_tools && (trimmed.is_empty() || trimmed.starts_with('{'))
}

// Assemble exactly the deltas sent for each OpenAI call. A model call can
// have a different identifier and different JSON types.
#[derive(Default)]
pub(super) struct WireDeltas(std::collections::BTreeMap<usize, OaiToolCall>);

impl WireDeltas {
    pub(super) fn into_calls(self) -> impl Iterator<Item = OaiToolCall> {
        self.0.into_values()
    }

    pub fn push(
        &mut self,
        delta: &OaiToolCall,
    ) {
        let index = delta.index.unwrap_or(self.0.len());
        self.0
            .entry(index)
            .and_modify(|call| {
                call.id.push_str(&delta.id);
                call.function.name.push_str(&delta.function.name);
                call.function.arguments.push_str(&delta.function.arguments);
            })
            .or_insert_with(|| delta.clone());
    }

    pub fn finish(self) -> Option<Vec<ToolCall>> {
        self.0
            .into_iter()
            .enumerate()
            .map(|(expected, (index, call))| {
                let arguments = parsed_arguments(&call.function.arguments)?;
                if index != expected || call.id.is_empty() || call.function.name.is_empty() {
                    return None;
                }
                Some(ToolCall {
                    identifier: Some(call.id),
                    name: call.function.name,
                    arguments: arguments.into(),
                })
            })
            .collect()
    }
}

pub struct ToolCallStreamer {
    id: String,
    announced: bool,
    arguments: Option<ToolCallArgumentStream>,
}

impl ToolCallStreamer {
    pub fn new() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            announced: false,
            arguments: None,
        }
    }

    pub fn update(
        &mut self,
        index: usize,
        raw: &str,
        types: &ToolParameterTypes,
    ) -> Result<Vec<OaiToolCall>, ChatSessionError> {
        let stream = self.arguments.get_or_insert_with(|| ToolCallArgumentStream::new(types.clone()));
        let delta = stream.update(raw.to_string())?;
        if delta.name.is_empty() {
            return Ok(Vec::new());
        }
        let mut deltas = Vec::new();
        if !self.announced {
            self.announced = true;
            deltas.push(OaiToolCall {
                index: Some(index),
                id: self.id.clone(),
                kind: "function".into(),
                function: OaiFunctionCall {
                    name: delta.name,
                    arguments: String::new(),
                },
            });
        }
        if !delta.arguments.is_empty() {
            deltas.push(OaiToolCall {
                index: Some(index),
                id: String::new(),
                kind: String::new(),
                function: OaiFunctionCall {
                    name: String::new(),
                    arguments: delta.arguments,
                },
            });
        }
        Ok(deltas)
    }

    pub fn finish(
        &mut self,
        index: usize,
        call: &ToolCall,
    ) -> Result<OaiToolCall, ChatSessionError> {
        let stream = self.arguments.get_or_insert_with(|| ToolCallArgumentStream::new(ToolParameterTypes::default()));
        let delta = stream.finish(call.clone())?;
        Ok(OaiToolCall {
            index: Some(index),
            id: if self.announced {
                String::new()
            } else {
                self.id.clone()
            },
            kind: if self.announced {
                String::new()
            } else {
                "function".into()
            },
            function: OaiFunctionCall {
                name: if self.announced {
                    String::new()
                } else {
                    delta.name
                },
                arguments: delta.arguments,
            },
        })
    }
}

#[cfg(test)]
#[path = "../../unit/server/chat_tool_calls_test.rs"]
mod tests;
