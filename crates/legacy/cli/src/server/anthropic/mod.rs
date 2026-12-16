pub(super) mod bash;
mod github;
mod input;
mod momonga;
mod refusals;
mod response;
mod review;
mod risk;

use rocket::{
    State,
    data::{ByteUnit, Data},
    http::{ContentType, Status},
    post,
    response::{status::Custom, stream::ByteStream},
    serde::json::Json,
};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::{Mutex, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;
use uzu::session::chat::{ChatSession, ChatSessionStreamChunk};

use super::{
    ChatState,
    chat_completions::{cancel_and_drain, prepare_input},
    chat_tool_calls::withhold_stream_text,
    dashboard::{Api, Dashboard, Turn},
    request_info::RequestInfo,
};
use input::Input;
use response::Output;
pub(crate) use review::GuardCheck;
pub use review::{Authorizer, Reviewer};
pub(crate) use risk::Scores;

type Error = Custom<Json<Value>>;

fn invalid(detail: String) -> Error {
    Custom(Status::BadRequest, Json(json!({"type":"error","error":{"type":"invalid_request_error","message":detail}})))
}

async fn parse(
    body: Data<'_>,
    chat: &ChatState,
    count: bool,
) -> Result<Input, Error> {
    let bytes = body.open(ByteUnit::Mebibyte(64)).into_bytes().await.map_err(|e| invalid(e.to_string()))?;
    if !bytes.is_complete() {
        return Err(Custom(
            Status::PayloadTooLarge,
            Json(json!({"type":"error","error":{"type":"request_too_large","message":"request exceeds 64 MiB"}})),
        ));
    }
    let value = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
    let mut input = Input::parse(value, chat.thinking_support, count).map_err(invalid)?;
    if !count
        && let Some(review::Review::DangerousToolUse {
            request_json,
            ..
        }) = &mut input.review
        && refusals::capture_enabled()
    {
        // Preserve unknown client fields and the exact order and spelling of the JSON.
        *request_json = Some(String::from_utf8(bytes.into_inner()).map_err(|e| invalid(e.to_string()))?);
    }
    Ok(input)
}

#[post("/messages/count_tokens", format = "json", data = "<body>")]
pub async fn count_tokens(
    body: Data<'_>,
    chat: &State<ChatState>,
    _info: &RequestInfo,
) -> Result<Json<Value>, Error> {
    let input = parse(body, chat, true).await?;
    let count =
        chat.session.lock().await.count_input_tokens(&input.messages).await.map_err(|e| invalid(e.to_string()))?;
    Ok(Json(json!({"input_tokens":count})))
}

#[post("/messages", format = "json", data = "<body>")]
pub async fn messages(
    body: Data<'_>,
    chat: &State<ChatState>,
    info: &RequestInfo,
    reviewer: &State<Option<Reviewer>>,
    dashboard: &State<Dashboard>,
) -> Result<(ContentType, ByteStream<UnboundedReceiverStream<Vec<u8>>>), Error> {
    let input = parse(body, chat, false).await?;
    let (sender, rx) = mpsc::unbounded_channel();
    let content_type = if input.stream {
        ContentType::EventStream
    } else {
        ContentType::JSON
    };
    let mut output = Output {
        sender,
        stream: input.stream,
        id: format!("msg_{}", info.id),
        emitted: 0,
    };
    let reviewer = reviewer.inner().clone();
    let turn = dashboard.queue(Api::Anthropic);
    let session = Arc::clone(&chat.session);
    let prefix_cache = chat.prefix_cache;
    tokio::spawn(async move {
        if let Err(error) = generate(session, prefix_cache, input, reviewer, turn, &mut output).await {
            output.error(&error);
        }
    });
    Ok((content_type, ByteStream::from(UnboundedReceiverStream::new(rx))))
}

async fn generate(
    session: Arc<Mutex<ChatSession>>,
    prefix_cache: bool,
    mut input: Input,
    reviewer: Option<Reviewer>,
    mut turn: Turn,
    out: &mut Output,
) -> Result<(), String> {
    let session = tokio::select! {
        guard = session.lock() => guard,
        () = out.sender.closed() => return Ok(()),
    };
    turn.activate();
    let tools = !input.tool_names.is_empty();
    let intent = input.review.as_ref().and_then(|_| review::user_request(&input.messages));
    let messages =
        prepare_input(&session, std::mem::take(&mut input.messages), prefix_cache).await.map_err(|e| e.to_string())?;
    out.start(&input.model);
    let stream = session.reply_with_stream(messages, input.config.clone()).await;
    let mut last = None;
    loop {
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            () = out.sender.closed() => {
                cancel_and_drain(&stream).await;
                return Ok(());
            },
        };
        match chunk {
            None => break,
            Some(ChatSessionStreamChunk::Replies {
                mut replies,
            }) => {
                let Some(reply) = replies.pop() else {
                    continue;
                };
                if input.stream
                    && let Some(text) = reply.message.text()
                    && !withhold_stream_text(tools, &text)
                {
                    out.text(&text);
                }
                turn.progress(&reply.stats);
                last = Some(reply);
            },
            Some(ChatSessionStreamChunk::ToolResults {
                ..
            }) => {},
            Some(ChatSessionStreamChunk::Error {
                error,
            }) => return Err(error.to_string()),
        }
    }
    drop(session);
    let reply = last.ok_or("No reply generated")?;
    let mut msg = response::message(&input, &reply, &out.id)?;
    if let Some(review) = input.review {
        msg["safeguard_results"] =
            review.evaluate(&turn, reviewer.as_ref(), intent.as_ref(), msg["content"].as_array().unwrap()).await;
    }
    turn.finish(Some(&reply.stats));
    out.finish(&msg);
    Ok(())
}

#[cfg(test)]
#[path = "../../../unit/server/anthropic_test.rs"]
mod tests;
