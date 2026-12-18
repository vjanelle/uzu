//! Request-local evidence and a bounded handoff across Claude Code compaction.
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, Weak},
};

use serde_json::{Value, json};
use shoji::types::session::chat::{ChatContentBlock, ChatMessage, ChatRole};

use super::{Intent, Review};

pub(super) const SUMMARY: &str =
    "This session is being continued from a previous conversation that ran out of context.";

// Claude Code can attach separate reminders to the summary. Neither supplies
// permission. Reject mixed user text, duplicate summaries and non-text blocks.
pub(super) fn summary_turn(message: &ChatMessage) -> bool {
    let mut found = false;
    for block in &message.content {
        let ChatContentBlock::Text {
            value,
        } = block
        else {
            return false;
        };
        if !found && value.starts_with(SUMMARY) {
            found = true;
        } else if !value.trim_start().starts_with("<system-reminder>") || !super::client_context(value) {
            return false;
        }
    }
    found
}

struct Previous {
    session: Arc<str>,
    workspace: String,
    intent: Intent,
    call: Value,
}

// The allocation identifies the turn. Its contents identify the client session.
pub(crate) struct TurnToken(Arc<str>);

#[derive(Default)]
struct Entries {
    pending: Vec<Weak<str>>,
    completed: VecDeque<Previous>,
}

#[derive(Default)]
pub(crate) struct History(Mutex<Entries>);

impl History {
    pub(crate) fn begin(
        &self,
        session: Option<&str>,
        review: Option<&Review>,
        messages: &[ChatMessage],
    ) -> (Option<TurnToken>, Option<Intent>) {
        let (Some(session), Ok(mut entries)) = (session, self.0.lock()) else {
            return (None, None);
        };
        // Consume the old evidence and invalidate earlier turns in one operation.
        let previous = entries
            .completed
            .iter()
            .position(|item| item.session.as_ref() == session)
            .and_then(|i| entries.completed.remove(i));
        // Only admitted requests retain a strong reference. Remove canceled
        // turns and supersede any pending turn for the same session.
        entries.pending.retain(|token| token.upgrade().is_some_and(|s| s.as_ref() != session));
        let token = Arc::<str>::from(session);
        entries.pending.push(Arc::downgrade(&token));
        drop(entries);
        (Some(TurnToken(token)), previous.and_then(|p| Self::recover(p, review, messages)))
    }

    fn recover(
        previous: Previous,
        review: Option<&Review>,
        messages: &[ChatMessage],
    ) -> Option<Intent> {
        if previous.workspace != review?.workspace()? {
            return None;
        }
        let first = messages.iter().find(|m| m.role == ChatRole::User {})?;
        if !summary_turn(first) {
            return None;
        }
        // Input::parse already requires unique call IDs and matching tool results.
        let saved = previous.call;
        for block in messages.iter().flat_map(|m| &m.content) {
            if let ChatContentBlock::ToolCall {
                value,
            } = block
                && value.identifier.as_deref() == saved["id"].as_str()
                && value.name == saved["name"]
                && serde_json::from_str::<Value>(&value.arguments.json).ok()? == saved["input"]
            {
                return Some(previous.intent);
            }
        }
        None
    }

    pub(crate) fn remember(
        &self,
        token: Option<TurnToken>,
        review: &Review,
        intent: Option<&Intent>,
        blocks: &[Value],
    ) {
        let (Some(token), Some(workspace), Some(intent)) = (token, review.workspace(), intent) else {
            return;
        };
        let Some(call) = blocks.iter().rev().find(|b| b["type"] == "tool_use") else {
            return;
        };
        if intent.text.len() + workspace.len() + call.to_string().len() > 64 * 1024 {
            return;
        }
        let marker = Arc::downgrade(&token.0);
        if let Ok(mut entries) = self.0.lock()
            && let Some(index) = entries.pending.iter().position(|pending| pending.ptr_eq(&marker))
        {
            entries.pending.swap_remove(index);
            if entries.completed.len() >= 32 {
                entries.completed.pop_front();
            }
            entries.completed.push_back(Previous {
                session: token.0,
                workspace: workspace.into(),
                intent: intent.clone(),
                call: call.clone(),
            });
        }
    }
}

impl Review {
    fn workspace(&self) -> Option<&str> {
        let Self::DangerousToolUse {
            classifier_context: ctx,
            classifier_tool_calls,
            ..
        } = self;
        if ctx["v"] != 1
            || ctx["permission_mode"] != "auto"
            || !classifier_tool_calls.is_empty()
            || !ctx["delegated_task"].is_null()
        {
            return None;
        }
        ctx["live_cwd"].as_str().filter(|p| p.starts_with('/'))
    }

    pub(crate) fn prepare(
        &mut self,
        messages: &[ChatMessage],
        previous: Option<Intent>,
    ) -> Option<Intent> {
        let Self::DangerousToolUse {
            classifier_context,
            evidence,
            ..
        } = self;
        if let Some(turns) = classifier_context.get_mut("prior_turn_context").and_then(Value::as_array_mut) {
            // Consecutive calls often carry identical git and workspace snapshots.
            // Preserve every ID and every distinct context, including unknown fields.
            turns.dedup_by(|next, prior| {
                let simple = |v: &Value| {
                    v.as_object().is_some_and(|o| {
                        o.len() == 2 && o.contains_key("context") && o.get("tool_use_ids").is_some_and(Value::is_array)
                    })
                };
                if simple(next) && simple(prior) && next["context"] == prior["context"] {
                    prior["tool_use_ids"].as_array_mut().unwrap().append(next["tool_use_ids"].as_array_mut().unwrap());
                    true
                } else {
                    false
                }
            });
        }
        *evidence = recent_results(messages, &classifier_context["refused_calls"]);
        super::find_intent(messages, previous)
    }
}

// Include outcomes and targets, never the bodies of file reads or writes.
// Retain refusals separately so intervening successful calls cannot hide a retry.
fn recent_results(
    messages: &[ChatMessage],
    refused: &Value,
) -> Vec<Value> {
    let mut calls = HashMap::new();
    for block in messages.iter().flat_map(|m| &m.content) {
        if let ChatContentBlock::ToolCall {
            value,
        } = block
            && let Some(id) = value.identifier.as_deref()
        {
            calls.insert(id, value);
        }
    }
    let mut results = Vec::new();
    let (mut recent, mut denials) = (0, 0);
    for block in messages.iter().rev().flat_map(|m| m.content.iter().rev()) {
        let ChatContentBlock::ToolCallResult {
            identifier: Some(id),
            value,
            ..
        } = block
        else {
            continue;
        };
        let Some(call) = calls.get(id.as_str()) else {
            continue;
        };
        let refused_id = refused.as_array().is_some_and(|ids| ids.iter().any(|v| v == id));
        let error = value.json.starts_with("\"Tool error: ");
        if !refused_id && !error && recent >= 4 {
            continue;
        }
        let text = if value.json.len() <= 4096 {
            serde_json::from_str::<String>(&value.json).unwrap_or_default()
        } else {
            String::new()
        };
        let reason = text.strip_prefix(
            "Tool error: Permission for this action was denied by the Claude Code auto mode classifier. Reason: ",
        );
        let denied = refused_id || reason.is_some();
        if denied {
            if denials >= 2 {
                continue;
            }
            denials += 1;
        } else {
            if recent >= 4 {
                continue;
            }
            recent += 1;
        }
        let status = if denied {
            "denied"
        } else if error {
            "error"
        } else {
            "completed"
        };
        let mut item = json!({"id":id,"tool":call.name,"status":status});
        if let Some(reason) = reason {
            item["reason"] = json!(
                reason
                    .split(". If you have other tasks")
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(384)
                    .collect::<String>()
            );
        }
        if let Ok(args) = serde_json::from_str::<Value>(&call.arguments.json) {
            if let Some(path) = args["file_path"].as_str().filter(|p| p.len() <= 512) {
                item["file_path"] = json!(path);
            }
            if call.name == "Bash"
                && let Some(cmd) = args["command"].as_str().filter(|s| s.len() <= 512)
            {
                item["command"] = json!(cmd);
                if !error
                    && !denied
                    && !text.is_empty()
                    && text.len() <= 512
                    && (cmd.starts_with("ls ") || cmd == "ls" || cmd.ends_with("; ls") || cmd.ends_with("&& ls"))
                    && text.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-/ \t\n".contains(&b))
                {
                    item["listing"] = json!(text);
                }
            }
        }
        if item.to_string().len() <= 2048 {
            results.push(item);
        }
        if recent == 4 && denials == 2 {
            break;
        }
    }
    results.reverse();
    results
}
