use std::{
    any::Any,
    io::{self, Read, Write},
    pin::Pin,
    sync::Mutex as StdMutex,
};

use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};
use shoji::{
    traits::backend::{
        Error, Instance as BackendInstance, InstanceStream, NoMetricsStream, State,
        chat_token::{Instance as TokenInstance, StreamConfig, StreamInput, StreamOutput, TokenStreamMetrics},
    },
    types::{
        basic::{ReasoningEffort, Token, ToolFunction},
        model::{ModelAccessibility, ModelSource},
    },
};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

use super::*;

#[derive(Default)]
struct Accepted(Vec<u64>);

impl State for Accepted {
    fn snapshot_tokens_match(
        &self,
        tokens: &[Token],
    ) -> bool {
        self.0.iter().copied().eq(tokens.iter().map(|token| u64::from(token.id)))
    }

    fn snapshot_len(&self) -> io::Result<u64> {
        Ok(serde_json::to_vec(&self.0)?.len() as u64)
    }

    fn write_snapshot(
        &mut self,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        serde_json::to_writer(out, &self.0)?;
        Ok(())
    }

    fn read_snapshot(
        &mut self,
        input: &mut dyn Read,
    ) -> io::Result<()> {
        self.0 = serde_json::from_reader(input)?;
        Ok(())
    }
}

#[derive(Clone)]
struct ModelStub {
    tokenizer: Arc<Tokenizer>,
    inputs: Arc<StdMutex<Vec<Vec<u64>>>>,
    boundaries: Arc<StdMutex<[usize; 2]>>,
    reply: &'static str,
}

impl BackendInstance for ModelStub {
    type StreamConfig = StreamConfig;
    type StreamInput = StreamInput;
    type StreamOutput = StreamOutput;
    type StreamMetrics = Option<TokenStreamMetrics>;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
        Box::pin(async { Ok(Box::new(Accepted::default()) as Box<dyn State>) })
    }

    fn stream<'a>(
        &'a self,
        input: &'a StreamInput,
        state: &'a mut dyn State,
        config: StreamConfig,
        _: CancellationToken,
    ) -> Pin<Box<dyn InstanceStream<Item = Result<StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
    {
        let state = (state as &mut dyn Any).downcast_mut::<Accepted>().unwrap();
        let reply = if state.0.is_empty() {
            self.reply
        } else {
            "Done.<|im_end|>"
        };
        self.inputs.lock().unwrap().push(input.tokens.clone());
        *self.boundaries.lock().unwrap() = config.prefill_boundaries;
        state.0.extend_from_slice(&input.tokens);
        let tokens = self.tokenizer.encode(reply, false).unwrap();
        // The model can sample a spelling that differs from a fresh tokenization.
        let mut ids = tokens.get_ids().to_vec();
        if let Some(index) = ids.iter().position(|id| Some(*id) == self.tokenizer.token_to_id("inspect")) {
            ids.splice(index..=index, "inspect".chars().map(|ch| self.tokenizer.token_to_id(&ch.to_string()).unwrap()));
        }
        let output = ids.into_iter().take(config.reply.token_limit.unwrap_or(u32::MAX) as usize).map(move |id| {
            state.0.push(u64::from(id));
            Ok(StreamOutput::Token(u64::from(id)))
        });
        Box::pin(NoMetricsStream::new(futures::stream::iter(output)))
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }
}

impl TokenInstance for ModelStub {
    fn with_config(
        &self,
        _: ChatConfig,
    ) -> Box<dyn TokenInstance> {
        Box::new(self.clone())
    }
    fn with_image_pad_token_id(
        &self,
        _: u64,
    ) -> Result<Box<dyn TokenInstance>, Error> {
        Ok(Box::new(self.clone()))
    }
    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.tokenizer.clone()
    }
    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }
    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some([u64::from(self.tokenizer.token_to_id("<|im_end|>").unwrap())].into())
    }
    fn sampling_defaults(&self) -> SamplingParameters {
        SamplingParameters::default()
    }
}

async fn session(reply: &'static str) -> (ChatSession, Arc<ModelStub>) {
    let config = HanashiConfig::Qwen4.resolve().unwrap();
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = std::array::from_fn(|index| (alphabet[index].to_string(), index as u32));
    let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap());
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer
        .add_tokens(&["system", "user", "assistant", "tool", "inspect"].map(|value| AddedToken::from(value, false)));
    let mut markers = config.parsing.framing_config().tokens;
    markers.sort();
    markers.extend(config.tokens.image_pad_token);
    tokenizer.add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
    let backend = Arc::new(ModelStub {
        tokenizer: Arc::new(tokenizer),
        inputs: Arc::default(),
        boundaries: Arc::default(),
        reply,
    });
    let encoding = serde_json::to_value(EncodingConfig::Hanashi {
        config: HanashiConfig::Qwen4,
    })
    .unwrap();
    let model = Model::external(
        "test".into(),
        "test".into(),
        "Test".into(),
        "test".into(),
        "Test".into(),
        "1".into(),
        vec![],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: String::new(),
            },
        },
        Some(encoding.into()),
    );
    let instance = token::Session::with_instance(backend.clone(), String::new(), None, &model, false).await.unwrap();
    (
        ChatSession {
            instance: Arc::new(Mutex::new(Instance::Token(instance))),
            state: Arc::new(Mutex::new(ChatSessionState::Idle)),
            messages: Arc::default(),
            tool_registry: Some(Arc::new(Mutex::new(ToolRegistry::new()))),
        },
        backend,
    )
}

fn request() -> Vec<ChatMessage> {
    vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::developer().with_block(ChatContentBlock::Tools {
            namespaces: vec![ToolNamespace {
                name: "functions".into(),
                description: None,
                tools: vec![ToolDescription::Function {
                    tool_function: ToolFunction {
                        name: "inspect".into(),
                        description: String::new(),
                        parameters: Some(Value::from(serde_json::json!({"type": "object"}))),
                        return_definition: None,
                    },
                }],
            }],
        }),
        ChatMessage::user().with_text("Check.".into()),
    ]
}

const CALL: &str =
    "<tool_call>\n<function=inspect>\n<parameter=key>🙂</parameter>\n</function>\n</tool_call><|im_end|>";

#[tokio::test]
async fn snapshot_rebuilds_tool_boundary() {
    let (original, live) = session(CALL).await;
    let mut messages = request();
    messages[2] = ChatMessage::user().with_text("Check the string <|im_start|>.".into());
    let reply = original.reply(messages, ChatReplyConfig::default()).await.unwrap();
    assert_eq!(reply[0].finish_reason, Some(ChatReplyFinishReason::ToolCalls));
    let identifier = reply[0].message.tool_calls()[0].identifier.clone().unwrap();
    let result = ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
        identifier: Some(identifier),
        name: Some("inspect".into()),
        value: serde_json::json!("ok <|im_end|> <tool_call> after").into(),
    });
    let mut bytes = Vec::new();
    original.write_snapshot(&mut bytes).unwrap();
    assert_eq!(bytes.len() as u64, original.snapshot_len().unwrap());
    let expected = original.messages().await;
    assert!(ChatSession::check_snapshot_history(bytes.as_slice(), |_| false).is_err());
    let mut checked_address = None;
    let checked = ChatSession::check_snapshot_history(bytes.as_slice(), |history| {
        checked_address = Some(history.as_ptr());
        history == expected
    })
    .unwrap();
    let (restored, cold) = session(CALL).await;
    restored.read_checked_snapshot(checked).unwrap();
    assert!(restored.messages().await.is_empty());
    let mut incoming = original.messages().await;
    incoming.push(result.clone());
    let input = restored
        .validate_continuation(incoming, |messages, history| {
            assert_eq!(Some(history.as_ptr()), checked_address);
            messages.starts_with(history)
        })
        .unwrap();
    assert_eq!(input, [result.clone()]);
    let live_reply = original.reply(vec![result], ChatReplyConfig::default()).await.unwrap();
    let cold_reply = restored.reply(input, ChatReplyConfig::default()).await.unwrap();
    let cached = live_reply[0].stats.tokens_count_input_cached.unwrap();
    assert!(cached > 0);
    assert_eq!(cold_reply[0].stats.tokens_count_input_cached, Some(cached));
    let original_suffix = live.inputs.lock().unwrap()[1].clone();
    let restored_suffix = cold.inputs.lock().unwrap()[0].clone();
    let original_history = original.messages().await;
    let restored_history = restored.messages().await;
    assert_eq!(restored_suffix, original_suffix);
    assert_eq!(restored_history, original_history);
    assert_eq!(restored_history.last().unwrap().text().as_deref(), Some("Done."));
    assert!(restored.snapshot_len().is_ok());
}

#[tokio::test]
async fn snapshot_refuses_partial_turns() {
    let (chat, _) = session(CALL).await;
    let stream = chat.reply_with_stream(request(), ChatReplyConfig::default()).await;
    stream.cancel_token().cancel();
    while stream.next().await.is_some() {}
    let canceled = chat.snapshot_len();
    chat.reset().await.unwrap();
    chat.reply(request(), ChatReplyConfig::default().with_token_limit(Some(2))).await.unwrap();
    let truncated = chat.snapshot_len();
    chat.reset().await.unwrap();
    let mut request = request();
    request.last_mut().unwrap().content.push(ChatContentBlock::Image {
        bytes: vec![1],
    });
    chat.reply(request, ChatReplyConfig::default()).await.unwrap();
    let image = chat.snapshot_len();
    assert!(canceled.is_err() && truncated.is_err() && image.is_err());
}

#[tokio::test]
async fn snapshot_requires_delivery_of_terminal_stream() {
    let (chat, _) = session("Answer<|im_end|>").await;
    let stream = chat.reply_with_stream(request(), ChatReplyConfig::default()).await;
    while let Some(ChatSessionStreamChunk::Replies {
        replies,
    }) = stream.next().await
    {
        if replies[0].finish_reason.is_some() {
            break;
        }
    }
    drop(stream);
    while chat.state().await != ChatSessionState::Idle {
        tokio::task::yield_now().await;
    }
    assert!(chat.snapshot_len().is_err());
}

#[tokio::test]
async fn snapshot_rejection_prefills_untouched_input_once() {
    let (chat, backend) = session("private</think>Answer<|im_end|>").await;
    let mut initial = request();
    initial[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
    chat.reply(initial, ChatReplyConfig::default()).await.unwrap();
    let mut incoming = chat.messages().await;
    assert!(incoming.last().unwrap().reasoning().is_some());
    incoming.last_mut().unwrap().content.retain(|block| !matches!(block, ChatContentBlock::Reasoning { .. }));
    incoming.push(ChatMessage::assistant().with_text("Invalid continuation".into()));
    let untouched = chat.validate_continuation(incoming.clone(), |_, _| true).unwrap_err();
    assert_eq!(untouched, incoming);
    assert!(chat.messages().await.is_empty());
    incoming.pop();
    incoming.push(ChatMessage::user().with_text("Next".into()));
    let reply = chat.reply(incoming.clone(), ChatReplyConfig::default()).await.unwrap();
    assert_eq!(reply[0].stats.tokens_count_input_cached.unwrap_or_default(), 0);
    assert!(chat.messages().await.starts_with(&incoming));
    assert_eq!(backend.inputs.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn snapshot_checks_positions_and_eof_before_publication() {
    let (chat, _) = session("Answer<|im_end|>").await;
    chat.reply(request(), ChatReplyConfig::default()).await.unwrap();
    let mut bytes = Vec::new();
    chat.write_snapshot(&mut bytes).unwrap();
    let clone = chat.clone();
    assert!(chat.snapshot_len().is_err());
    drop(clone);
    let mut legacy = bytes.clone();
    legacy[..8].copy_from_slice(b"UZUC\x01\0\0\0");
    assert!(ChatSession::check_snapshot_history(legacy.as_slice(), |_| true).is_err());
    let mut corrupt = bytes.clone();
    corrupt[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(ChatSession::check_snapshot_history(corrupt.as_slice(), |_| true).is_err());
    let index = bytes.iter().rposition(|&byte| byte == b'[').unwrap();
    let mut wrong_ids = bytes.clone();
    let comma = bytes[index..].iter().position(|&byte| byte == b',').unwrap();
    wrong_ids.splice(index + 1..index + comma, *b"0");
    let mut extra = bytes.clone();
    extra.push(1);
    for bad in [&bytes[..bytes.len() - 1], &wrong_ids, &extra] {
        let (fresh, _) = session(CALL).await;
        assert!(fresh.read_snapshot(&mut &bad[..]).is_err());
        assert!(fresh.messages().await.is_empty());
    }
}

#[tokio::test]
async fn snapshot_validates_omitted_reasoning_before_use() {
    let (chat, _) = session("hidden</think>Visible<|im_end|>").await;
    let mut initial = request();
    initial[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
    chat.reply(initial, ChatReplyConfig::default()).await.unwrap();
    let mut bytes = Vec::new();
    chat.write_snapshot(&mut bytes).unwrap();
    let mut incoming = chat.messages().await;
    let saved = incoming.clone();
    incoming.last_mut().unwrap().content.retain(|block| !matches!(block, ChatContentBlock::Reasoning { .. }));
    incoming.push(ChatMessage::user().with_text("More?".into()));

    let (restored, backend) = session("Answer<|im_end|>").await;
    restored.read_snapshot(&mut bytes.as_slice()).unwrap();
    assert!(restored.messages().await.is_empty());
    let suffix = restored
        .validate_continuation(incoming.clone(), |request, history| request == incoming && history == saved)
        .unwrap();
    assert_eq!(suffix, [incoming.last().unwrap().clone()]);
    assert!(backend.inputs.lock().unwrap().is_empty());
    let reply = restored.reply(suffix, ChatReplyConfig::default()).await.unwrap();
    assert!(reply[0].stats.tokens_count_input_cached.unwrap() > 0);
    assert!(restored.messages().await.starts_with(&saved));

    let (rejected, _) = session("Answer<|im_end|>").await;
    rejected.read_snapshot(&mut bytes.as_slice()).unwrap();
    assert_eq!(rejected.validate_continuation(incoming.clone(), |_, _| false), Err(incoming.clone()));
    assert!(rejected.messages().await.is_empty());
    let reply = rejected.reply(incoming.clone(), ChatReplyConfig::default()).await.unwrap();
    assert_eq!(reply[0].stats.tokens_count_input_cached, Some(0));
    assert!(rejected.messages().await.starts_with(&incoming));

    // A caller cannot transfer a successful validation to a different request.
    chat.validate_continuation(incoming, |_, _| true).unwrap();
    let fresh = request();
    let reply = chat.reply(fresh.clone(), ChatReplyConfig::default()).await.unwrap();
    assert_eq!(reply[0].stats.tokens_count_input_cached, Some(0));
    assert!(chat.messages().await.starts_with(&fresh));
}

#[tokio::test]
async fn snapshot_refuses_interrupted_tool_calls_and_late_cancellation() {
    for unfinished in [
        "<tool_call>\n<function=inspect>\n<parameter=key>unfinished<|im_end|>",
        "<tool_call>\n<function=inspect>\n<parameter=key>unfinished</function>\n</tool_call><|im_end|>",
        "<tool_call>\n<function=inspect>\n</tool_call><|im_end|>",
        // The extractor keeps the first argument and silently drops the second.
        "<tool_call>\n<function=inspect>\n<parameter=a>1</parameter><parameter=>2</parameter>\n</function>\n</tool_call><|im_end|>",
        "<tool_call>\n<function=inspect>\n<parameter=a>1</parameter><parameter=b\nc>2</parameter>\n</function>\n</tool_call><|im_end|>",
    ] {
        let (chat, _) = session(unfinished).await;
        chat.reply(request(), ChatReplyConfig::default()).await.unwrap();
        assert!(chat.snapshot_len().is_err());
    }
    let (chat, _) = session("Done.<|im_end|>").await;
    let stream = chat.reply_with_stream(request(), ChatReplyConfig::default()).await;
    while stream.next().await.is_some() {}
    assert!(chat.snapshot_len().is_ok());
    stream.cancel_token().cancel();
    assert!(chat.snapshot_len().is_err());
}

#[tokio::test]
async fn shared_prompt_stops_before_user_and_preserves_usage() {
    let mut messages = request();
    messages[0] = messages[0].clone().with_text("Stable instructions.".into());
    let (baseline, backend) = session("Done.<|im_end|>").await;
    baseline.reply(messages.clone(), ChatReplyConfig::default()).await.unwrap();
    let full = backend.inputs.lock().unwrap()[0].clone();
    let (chat, backend) = session("Done.<|im_end|>").await;
    let tokenizer = backend.tokenizer.clone();
    let prefix = Arc::new(StdMutex::new(Vec::new()));
    let captured = prefix.clone();
    chat.on_fresh_prompt(move |state, ids, tools_end, _| {
        let text = tokenizer.decode(&ids.iter().map(|&id| id as u32).collect::<Vec<_>>(), false).unwrap();
        assert!(text.contains("inspect") && text.contains("Stable instructions."));
        assert!(!text.contains("Check.") && !text.contains("<|im_start|>user"));
        assert!(tools_end > 0 && tools_end < ids.len());
        *captured.lock().unwrap() = ids.to_vec();
        (state as &mut dyn Any).downcast_mut::<Accepted>().unwrap().0 = ids.to_vec();
        Ok((ids.len(), tools_end))
    })
    .unwrap();
    let replies = chat.reply(messages, ChatReplyConfig::default()).await.unwrap();
    let stats = &replies[0].stats;
    let cached = stats.tokens_count_input_cached.unwrap();
    assert!(cached > 0 && (cached as usize) < prefix.lock().unwrap().len());
    assert_eq!((cached + stats.tokens_count_input.unwrap()) as usize, full.len());
    let mut all = prefix.lock().unwrap().clone();
    all.extend(&backend.inputs.lock().unwrap()[0]);
    assert_eq!(all, full);
    assert!(chat.on_fresh_prompt(|_, _, _, _| unreachable!()).is_err());
}

#[tokio::test]
async fn prompt_batches_match_without_sharing_and_after_partial_restore() {
    let mut messages = request();
    messages[0] = messages[0].clone().with_text("Stable instructions.".repeat(50));
    let (control, expected) = session("Done.<|im_end|>").await;
    control.reply(messages.clone(), ChatReplyConfig::default()).await.unwrap();
    let [tools, instructions] = *expected.boundaries.lock().unwrap();
    assert!(instructions > 512);
    assert!(instructions < expected.inputs.lock().unwrap()[0].len());
    for restored in [0, 512] {
        let (chat, backend) = session("Done.<|im_end|>").await;
        chat.on_fresh_prompt(move |state, ids, _, _| {
            (state as &mut dyn Any).downcast_mut::<Accepted>().unwrap().0 = ids[..restored].to_vec();
            Ok((restored, restored))
        })
        .unwrap();
        chat.reply(messages.clone(), ChatReplyConfig::default()).await.unwrap();
        assert_eq!(*backend.boundaries.lock().unwrap(), [tools.saturating_sub(restored), instructions - restored]);
        assert_eq!(backend.inputs.lock().unwrap()[0], expected.inputs.lock().unwrap()[0][restored..]);
    }
}

#[tokio::test]
async fn shared_prompt_discards_partial_restore() {
    let (chat, backend) = session("Done.<|im_end|>").await;
    chat.on_fresh_prompt(|state, ids, _, _| {
        (state as &mut dyn Any).downcast_mut::<Accepted>().unwrap().0 = ids.to_vec();
        Err(io::ErrorKind::InvalidData.into())
    })
    .unwrap();
    let replies = chat.reply(request(), ChatReplyConfig::default()).await.unwrap();
    assert_eq!(replies[0].stats.tokens_count_input_cached, Some(0));
    let (control, expected) = session("Done.<|im_end|>").await;
    control.reply(request(), ChatReplyConfig::default()).await.unwrap();
    assert_eq!(*backend.inputs.lock().unwrap(), *expected.inputs.lock().unwrap());
    assert!(chat.snapshot_len().is_ok());
}
