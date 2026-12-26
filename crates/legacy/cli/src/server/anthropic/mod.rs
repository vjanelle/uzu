pub(super) mod bash;
mod github;
mod input;
mod momonga;
mod refusals;
mod response;
mod review;
mod risk;

use futures_util::{FutureExt, Stream};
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
use tokio::sync::mpsc;
use uzu::session::chat::{ChatSessionError, ChatSessionStreamChunk};

use super::{
    ChatState, ServerState,
    chat_completions::cancel_and_drain,
    chat_tool_calls::{check_tool_loop, withhold_stream_text},
    dashboard::{Api, Dashboard, Turn},
    pool::Admission,
    request_info::RequestInfo,
    state::{Adapter, ChatSlot, response_bytes},
    web_search::{SearchProvider, SearchRequest},
};
use input::Input;
pub(super) use refusals::RefusalDb;
use response::Output;
pub(crate) use review::GuardCheck;
pub use review::{Authorizer, Reviewer};
pub(crate) use risk::Scores;

type Error = Custom<Json<Value>>;

fn overloaded() -> Error {
    Custom(
        Status::TooManyRequests,
        Json(json!({
            "type":"error","error":{"type":"rate_limit_error","message":"The chat queue is full. Retry later."}
        })),
    )
}

fn invalid(detail: String) -> Error {
    Custom(Status::BadRequest, Json(json!({"type":"error","error":{"type":"invalid_request_error","message":detail}})))
}

async fn parse(
    body: Data<'_>,
    chat: &ChatState,
    models: &ServerState,
    count: bool,
) -> Result<(Input, Option<Arc<Adapter>>), Error> {
    let bytes = body.open(ByteUnit::Mebibyte(64)).into_bytes().await.map_err(|e| invalid(e.to_string()))?;
    if !bytes.is_complete() {
        return Err(Custom(
            Status::PayloadTooLarge,
            Json(json!({"type":"error","error":{"type":"request_too_large","message":"request exceeds 64 MiB"}})),
        ));
    }
    let value = serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
    let mut input = Input::parse(value, chat.thinking_support, count).map_err(invalid)?;
    let adapter = models.resolve(&input.model).map_err(invalid)?;
    chat.apply_tool_output_policy(&mut input.messages);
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
    Ok((input, adapter))
}

#[post("/messages/count_tokens", format = "json", data = "<body>")]
pub async fn count_tokens(
    body: Data<'_>,
    models: &State<ServerState>,
    chat: &State<ChatState>,
    _info: &RequestInfo,
) -> Result<(ContentType, ByteStream<impl Stream<Item = Vec<u8>> + Send>), Error> {
    let (input, adapter) = parse(body, chat, models, true).await?;
    let mut reservation = chat.pool.admit().ok_or_else(overloaded)?;
    // Reject unsupported models before a queued response commits HTTP 200.
    if !chat.supports_token_count {
        return Err(invalid(ChatSessionError::UnsupportedModel {}.to_string()));
    }
    let (sender, rx) = mpsc::unbounded_channel();
    let count = async move |admission: Admission<ChatSlot>| {
        let slot = admission.any_chat(adapter.as_deref());
        let count = slot.session().await?.count_input_tokens(&input.messages).await?;
        Ok::<_, ChatSessionError>(json!({"input_tokens":count}))
    };
    if let Some(admission) = reservation.as_mut().now_or_never() {
        // Preserve the HTTP error status when the result is available before streaming.
        let value = count(admission).await.map_err(|e| invalid(e.to_string()))?;
        let _ = sender.send(value.to_string().into_bytes());
    } else {
        tokio::spawn(async move {
            let admission = tokio::select! {
                biased;
                () = sender.closed() => return,
                admission = reservation => admission,
            };
            let value = count(admission).await.unwrap_or_else(|e| invalid(e.to_string()).1.into_inner());
            let _ = sender.send(value.to_string().into_bytes());
        });
    }
    Ok((ContentType::JSON, ByteStream::from(response_bytes(rx, false))))
}

#[post("/messages", format = "json", data = "<body>")]
pub async fn messages(
    body: Data<'_>,
    models: &State<ServerState>,
    chat: &State<ChatState>,
    info: &RequestInfo,
    reviewer: &State<Option<Reviewer>>,
    search_provider: &State<Option<Arc<dyn SearchProvider>>>,
    dashboard: &State<Dashboard>,
) -> Result<(ContentType, ByteStream<impl Stream<Item = Vec<u8>> + Send>), Error> {
    let (mut input, adapter) = parse(body, chat, models, false).await?;
    check_tool_loop(&input.messages, Api::Anthropic, dashboard).map_err(invalid)?;
    let search = match input.search.take() {
        Some(search) => {
            let provider = search_provider
                .inner()
                .clone()
                .ok_or_else(|| invalid("web search is disabled on this server".into()))?;
            Some((provider, search))
        },
        None => None,
    };
    let reservation = chat.pool.admit().ok_or_else(overloaded)?;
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
    let stream = input.stream;
    let mut reviewer = reviewer.inner().clone();
    let turn = dashboard.queue_at(Api::Anthropic, info.arrived).with_shared(chat.shared.clone());
    let prefix_cache = chat.prefix_cache;
    let routing = chat.routing.clone();
    // Establish the branch before spawning. Task scheduling can reorder turns.
    let history = reviewer
        .as_ref()
        .filter(|_| search.is_none())
        .map(|r| {
            // An adapter must never inherit permission evidence from a different model.
            let scoped = input.session.as_ref().zip(adapter.as_ref()).map(|(session, a)| format!("{}:{session}", a.id));
            r.history.begin(scoped.as_deref().or(input.session.as_deref()), input.review.as_ref(), &input.messages)
        })
        .unwrap_or_default();
    tokio::spawn(async move {
        let admission = tokio::select! {
            biased;
            () = output.sender.closed() => return,
            admission = reservation => admission,
        };
        if let Some((provider, search)) = search {
            let _permit = admission;
            run_search(provider, search, input.model, turn, output).await;
            return;
        }
        let (mut slot, cache) = admission.route(
            &input.messages,
            input.session.as_deref(),
            prefix_cache,
            Api::Anthropic,
            routing.as_deref(),
            adapter.as_deref(),
        );
        let mut turn = turn;
        turn.cache = Some(cache);
        turn.activate();
        tokio::select! {
            biased;
            () = output.sender.closed() => return,
            () = turn.restore(&mut slot, &input.messages, input.session.as_deref()) => (),
        }
        let slot = Arc::new(slot);
        if let Some(reviewer) = &mut reviewer {
            reviewer.slot = Some(slot.clone());
        }
        if let Err(error) = generate(&slot, prefix_cache, input, reviewer, history, turn, &mut output).await {
            output.error(&error);
        }
    });
    Ok((content_type, ByteStream::from(response_bytes(rx, stream))))
}

async fn run_search(
    provider: Arc<dyn SearchProvider>,
    search: SearchRequest,
    model: String,
    mut turn: Turn,
    mut output: Output,
) {
    turn.activate();
    output.start(&model);
    let results = tokio::select! {
        biased;
        () = output.sender.closed() => return,
        results = provider.search(&search) => results,
    };
    output.finish(&response::search_message(&output.id, &model, &search, results));
    turn.finish(None);
}

async fn generate(
    slot: &ChatSlot,
    prefix_cache: bool,
    mut input: Input,
    reviewer: Option<Reviewer>,
    history: (Option<review::TurnToken>, Option<review::Intent>),
    mut turn: Turn,
    out: &mut Output,
) -> Result<(), String> {
    let tools = !input.tool_names.is_empty();
    let (token, previous) = history;
    let intent = input.review.as_mut().and_then(|review| review.prepare(&input.messages, previous));
    let (session, messages) = slot
        .prepare_chat(std::mem::take(&mut input.messages), input.session.as_deref(), prefix_cache)
        .await
        .map_err(|e| e.to_string())?;
    if out.sender.is_closed() {
        return Ok(());
    }
    out.start(&input.model);
    turn.share_prompt(session, slot.digest());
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
            }) => {
                cancel_and_drain(&stream).await;
                return Err(error.to_string());
            },
        }
    }
    let reply = last.ok_or("No reply generated")?;
    let mut msg = response::message(&input, &reply, &out.id)?;
    if let Some(review) = &mut input.review {
        let content = msg["content"].as_array().unwrap();
        let results = review.evaluate(&turn, reviewer.as_ref(), intent.as_ref(), content, Some(&out.sender)).await;
        if out.sender.is_closed() {
            return Ok(());
        }
        if let Some(reviewer) = reviewer {
            reviewer.history.remember(token, review, intent.as_ref(), content);
        }
        msg["safeguard_results"] = results;
    }
    turn.finish(Some(&reply.stats));
    out.finish(&msg);
    if !out.sender.is_closed() && slot.capturing() {
        slot.complete(reply.finish_reason.as_ref(), response::wire_calls(&msg));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../unit/server/anthropic_test.rs"]
mod tests;
