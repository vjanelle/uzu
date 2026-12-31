use std::{
    any::Any,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures::{Stream, StreamExt, stream};
use shoji::{
    traits::{
        State,
        backend::{
            Error as ShojiBackendError, Instance as BackendInstance, InstanceStream, NoMetricsStream,
            chat_token::{
                Instance as ChatTokenBackendInstance, StreamConfig as ChatTokenStreamConfig,
                StreamInput as ChatTokenStreamInput, StreamMetrics as ChatTokenStreamMetrics,
                StreamOutput as ChatTokenStreamOutput, TokenStreamMetrics, TokenStreamOutput,
            },
        },
    },
    types::{
        basic::{BackendError, SamplingParameters, SamplingSeed},
        session::chat::ChatConfig,
    },
};
use tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;
use uzu_engine::{
    backends::Backend,
    engine::{
        Engine,
        language_model::{
            LanguageModel, LoRA, Qwen4Loop,
            stream::{LanguageModelInput, LanguageModelStream},
        },
    },
};

use crate::engine::bridge::{
    chat_token_state::UzuChatTokenBackendInstanceState,
    helpers::{
        decode_images, error_to_stream_output, get_grammar, get_max_context_length, get_sampling_method,
        grammar_trigger_token_sequence, grammar_trigger_token_sequence_for_prompt, stream_error_to_backend_error,
    },
    qwen4_tools::Qwen4ToolGrammars,
};

#[derive(Clone)]
pub struct UzuChatTokenBackendInstance<B: Backend> {
    engine: Arc<Engine<B>>,
    model: Arc<LanguageModel<B>>,
    lora: Option<Arc<LoRA<B>>>,
    loop_adapter: Option<Arc<Qwen4Loop<B>>>,
    config: ChatConfig,
    stop_token_ids: Vec<i32>,
    image_pad_token_id: Option<u64>,
    max_context_length: Option<u32>,
    sampling_defaults: SamplingParameters,
    tool_grammars: Arc<Qwen4ToolGrammars>,
}

impl<B: Backend> UzuChatTokenBackendInstance<B> {
    pub async fn new(
        model_path: String,
        config: ChatConfig,
    ) -> Result<Self, ShojiBackendError> {
        let engine = Engine::<B>::new().await.map_err(|err| err.to_string())?;
        let model_path = PathBuf::from(model_path);
        let model = engine.load_language_model(&model_path).await.map_err(|err| err.to_string())?;

        let generation_config = model.generation_config();
        let stop_token_ids = generation_config.stop_token_ids.iter().map(|id| *id as i32).collect();
        let sampling_defaults = SamplingParameters {
            temperature: generation_config.temperature.map(|value| value as f64),
            top_k: generation_config.top_k.map(|value| value as i64),
            top_p: generation_config.top_p.map(|value| value as f64),
            min_p: generation_config.min_p.map(|value| value as f64),
            repetition_penalty: generation_config.repetition_penalty.map(|value| value as f64),
            suffix_repetition_length: generation_config.suffix_repetition_length.map(|value| value as i64),
        };
        let max_context_length = get_max_context_length(&model, config.context_length.clone());

        Ok(Self {
            engine,
            model: Arc::new(model),
            lora: None,
            loop_adapter: None,
            config,
            stop_token_ids,
            image_pad_token_id: None,
            max_context_length,
            sampling_defaults,
            tool_grammars: Arc::default(),
        })
    }
}

impl<B: Backend> BackendInstance for UzuChatTokenBackendInstance<B> {
    type StreamConfig = ChatTokenStreamConfig;
    type StreamInput = ChatTokenStreamInput;
    type StreamOutput = ChatTokenStreamOutput;
    type StreamMetrics = ChatTokenStreamMetrics;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, ShojiBackendError>> + Send + '_>> {
        Box::pin(async move {
            let sampling_seed = match &self.config.sampling_seed {
                SamplingSeed::Default {} => rand::random(),
                SamplingSeed::Custom {
                    seed,
                } => *seed as u64,
            };
            match &self.loop_adapter {
                Some(adapter) => {
                    self.model.create_empty_state_with_loop(self.max_context_length, sampling_seed, adapter.clone())
                },
                None => self.model.create_empty_state_with_lora(
                    self.max_context_length,
                    sampling_seed,
                    self.lora.as_deref(),
                ),
            }
            .map_err(|err| ShojiBackendError::from(err.to_string()))
            .map(|state| {
                Box::new(UzuChatTokenBackendInstanceState::new(self.model.clone(), state, sampling_seed))
                    as Box<dyn State>
            })
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        state: &'a mut dyn State,
        config: Self::StreamConfig,
        cancel_token: CancellationToken,
    ) -> Pin<
        Box<
            dyn InstanceStream<Item = Result<Self::StreamOutput, ShojiBackendError>, Metrics = Self::StreamMetrics>
                + Send
                + 'a,
        >,
    > {
        let state = (state as &mut dyn Any).downcast_mut::<UzuChatTokenBackendInstanceState<B>>().unwrap();

        if state.value.get_mut().adapter_digest() != self.adapter_digest() {
            return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(
                "The session and the chat instance use different adapters",
            ))));
        }

        let ChatTokenStreamConfig {
            priority,
            prefill_boundaries,
            reply: config,
            grammar_trigger,
            qwen4_tools,
        } = config;
        let token_limit = config.token_limit.map(|count| count as usize);

        let grammar = if let Some(grammar_config) = config.grammar {
            let trigger_token_sequence =
                grammar_trigger_token_sequence(grammar_trigger.as_deref(), self.model.tokenizer());
            let trigger_token_sequence = grammar_trigger_token_sequence_for_prompt(
                trigger_token_sequence.as_deref(),
                &input.tokens,
                self.model.tokenizer(),
            );
            get_grammar(grammar_config, self.model.tokenizer(), &self.stop_token_ids, trigger_token_sequence)
                .map(Some)
                .map_err(|err| err.to_string())
        } else {
            self.tool_grammars.for_request(self.model.tokenizer(), &self.stop_token_ids, &qwen4_tools)
        };
        let grammar = match grammar {
            Ok(grammar) => grammar,
            Err(message) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::Grammar {
                    message,
                })));
            },
        };

        let model_state = state.value.get_mut();
        model_state.set_sampling_seed(match config.sampling_seed {
            SamplingSeed::Default {} => state.sampling_seed,
            SamplingSeed::Custom {
                seed,
            } => seed as u64,
        });

        let sampling_method = match get_sampling_method::<B>(&self.model, &config.sampling_policy) {
            Ok(sampling_method) => sampling_method,
            Err(err) => {
                return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(err))));
            },
        };

        let mut options = self.model.default_stream_options();
        options.sampling_method = sampling_method;
        options.grammar = grammar;
        options.priority = priority;

        let images = match decode_images(&self.model, &input.images) {
            Ok(images) => images,
            Err(err) => return Box::pin(NoMetricsStream::new(error_to_stream_output(err))),
        };
        if !images.is_empty() && self.image_pad_token_id.is_none() {
            return Box::pin(NoMetricsStream::new(error_to_stream_output(BackendError::other(
                "input has images but the chat config has no image pad token",
            ))));
        }
        let inner = stream::once(async move {
            let mut model_input = Vec::<LanguageModelInput>::new();
            if images.is_empty() {
                let mut start = 0;
                for end in prefill_boundaries {
                    if start < end && end < input.tokens.len() {
                        model_input.push(LanguageModelInput::Tokens(&input.tokens[start..end]));
                        start = end;
                    }
                }
                model_input.push(LanguageModelInput::Tokens(&input.tokens[start..]));
            } else {
                let pad_token_id = self.image_pad_token_id.unwrap();
                let mut chunks = input.tokens.split(|&token| token == pad_token_id);
                for image in &images {
                    if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
                        model_input.push(LanguageModelInput::Tokens(tokens));
                    }
                    model_input.push(LanguageModelInput::Image {
                        image,
                        pad_token_id,
                    });
                }
                if let Some(tokens) = chunks.next().filter(|tokens| !tokens.is_empty()) {
                    model_input.push(LanguageModelInput::Tokens(tokens));
                }
            }

            let stream = LanguageModelStream::new_scheduled(&self.model, &model_input, model_state, options, || {
                cancel_token.is_cancelled()
            })
            .await;
            (stream, cancel_token.child_token())
        })
        .flat_map(move |(stream, cancel_token)| {
            stream::unfold((stream, 0, cancel_token), move |(stream, mut tokens_generated, cancel_token)| async move {
                let mut stream = match stream {
                    Ok(stream) => stream?,
                    Err(error) => {
                        return Some((
                            (Err(stream_error_to_backend_error(error).into()), TokenStreamMetrics::default()),
                            (Ok(None), tokens_generated, cancel_token),
                        ));
                    },
                };
                let (mut output, finished) = if cancel_token.is_cancelled() {
                    (None, true)
                } else if token_limit.is_some_and(|token_limit| tokens_generated >= token_limit) {
                    (Some(Ok(TokenStreamOutput::LimitReached)), true)
                } else {
                    match stream
                        .generate()
                        .await
                        .map_err(|error| ShojiBackendError::from(stream_error_to_backend_error(error)))
                    {
                        Ok(Some(token)) => {
                            tokens_generated += 1;
                            (Some(Ok(TokenStreamOutput::Token(token))), self.stop_token_ids.contains(&(token as i32)))
                        },
                        Ok(None) => (None, true),
                        Err(error) => (Some(Err(error)), true),
                    }
                };
                if finished {
                    cancel_token.cancel();
                    if let Err(error) = stream.close().await
                        && !matches!(&output, Some(Err(_)))
                    {
                        output = Some(Err(stream_error_to_backend_error(error).into()));
                    }
                }
                let metrics = stream.metrics().clone();
                output.map(|output| {
                    ((output, metrics), (Ok((!finished).then_some(stream)), tokens_generated, cancel_token))
                })
            })
        });

        Box::pin(UzuChatTokenStream {
            inner: Box::pin(inner),
            metrics: TokenStreamMetrics::default(),
        })
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        self.engine.peak_memory_usage()
    }
}

impl<B: Backend> ChatTokenBackendInstance for UzuChatTokenBackendInstance<B> {
    fn snapshot_layout(&self) -> Option<Vec<u8>> {
        let base = (self.model.snapshot_layout()?, &self.config, self.max_context_length?);
        match self.adapter_digest() {
            Some(digest) => serde_json::to_vec(&(base, digest)).ok(),
            None => serde_json::to_vec(&base).ok(),
        }
    }

    fn with_lora(
        &self,
        path: &Path,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, ShojiBackendError> {
        let lora = self.model.load_lora(path).map_err(|error| ShojiBackendError::from(error.to_string()))?;
        Ok(Box::new(Self {
            lora: Some(lora),
            loop_adapter: None,
            ..self.clone()
        }))
    }

    fn with_qwen4_loop(
        &self,
        path: &Path,
        fixed_passes: Option<usize>,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, ShojiBackendError> {
        let adapter = self.model.load_qwen4_loop(path, fixed_passes).map_err(ShojiBackendError::from)?;
        Ok(Box::new(Self {
            lora: None,
            loop_adapter: Some(adapter),
            ..self.clone()
        }))
    }

    fn adapter_digest(&self) -> Option<[u8; 32]> {
        self.loop_adapter.as_ref().map(|a| *a.digest()).or_else(|| self.lora_digest())
    }

    fn lora_digest(&self) -> Option<[u8; 32]> {
        self.lora.as_ref().map(|lora| *lora.digest())
    }

    fn with_config(
        &self,
        config: ChatConfig,
    ) -> Box<dyn ChatTokenBackendInstance> {
        Box::new(Self {
            max_context_length: get_max_context_length(&self.model, config.context_length.clone()),
            config,
            ..self.clone()
        })
    }

    fn with_image_pad_token_id(
        &self,
        image_pad_token_id: u64,
    ) -> Result<Box<dyn ChatTokenBackendInstance>, ShojiBackendError> {
        Ok(Box::new(Self {
            image_pad_token_id: Some(image_pad_token_id),
            ..self.clone()
        }))
    }

    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.model.tokenizer().clone()
    }

    fn max_context_length(&self) -> Option<usize> {
        self.max_context_length.map(|max_context_length| max_context_length as usize)
    }

    fn stop_token_ids(&self) -> Option<Box<[u64]>> {
        Some(self.stop_token_ids.iter().map(|id| *id as u64).collect())
    }

    fn sampling_defaults(&self) -> SamplingParameters {
        self.sampling_defaults
    }
}

struct UzuChatTokenStream<S> {
    inner: Pin<Box<S>>,
    metrics: TokenStreamMetrics,
}

impl<S> Stream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
{
    type Item = Result<TokenStreamOutput, ShojiBackendError>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<TokenStreamOutput, ShojiBackendError>>> {
        let self_mut = self.get_mut();
        self_mut.inner.as_mut().poll_next(cx).map(|item| {
            item.map(|(output, metrics)| {
                self_mut.metrics = metrics;
                output
            })
        })
    }
}

impl<S> InstanceStream for UzuChatTokenStream<S>
where
    S: Stream<Item = (Result<TokenStreamOutput, ShojiBackendError>, TokenStreamMetrics)>,
{
    type Metrics = ChatTokenStreamMetrics;

    fn metrics(&self) -> Self::Metrics {
        Some(self.metrics.clone())
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn lora_chat_reset_preserves_selection() {
    use crate::engine::bridge::UzuLlmBackend;
    use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};
    use nagare::chat::{ChatInstance, ChatInstanceKind, ChatSession};
    use shoji::types::{
        basic::{ContextLength, ReasoningEffort, SamplingMethod},
        model::{Checkpoint, Model, ModelAccessibility, ModelSource, ModelSpecialization},
        session::chat::{ChatMessage, ChatReplyConfig},
    };

    let cache = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu");
    let path = cache.join("models/trymirai/Qwen4-35B-A3B-M");
    let encoding = serde_json::to_value(EncodingConfig::Hanashi {
        config: HanashiConfig::Qwen4,
    })
    .unwrap();
    let model = Model::external(
        "qwen4".into(),
        "test".into(),
        "Test".into(),
        "uzu".into(),
        "Uzu".into(),
        "1".into(),
        vec![ModelSpecialization::Chat {
            supports_vision: false,
        }],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: path.display().to_string(),
            },
        },
        Some(encoding.into()),
    );
    let config = ChatConfig::default().with_context_length(ContextLength::Custom {
        length: 512,
    });
    let base = ChatInstance::new(Arc::new(UzuLlmBackend::new()), config, model, Some(Checkpoint::unmanaged(path)))
        .await
        .unwrap();
    let pi = base.with_lora(&cache.join("adapters/qwen4-pi")).unwrap();
    let hermes = base.with_lora(&cache.join("adapters/qwen4-hermes")).unwrap();
    assert_eq!(base.lora_digest(), None);
    assert_ne!(pi.lora_digest().unwrap(), hermes.lora_digest().unwrap());
    let layout = |instance: &ChatInstance| {
        let ChatInstanceKind::Token(token) = instance.kind() else {
            panic!()
        };
        assert_eq!(token.with_config(ChatConfig::default()).lora_digest(), instance.lora_digest());
        token.snapshot_layout().unwrap()
    };
    assert_ne!(layout(&base), layout(&pi));
    assert_ne!(layout(&pi), layout(&hermes));

    let session = ChatSession::with_instance_and_energy(&pi, false).await.unwrap();
    let messages = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Reply with OK.".into()),
    ];
    let reply = ChatReplyConfig::default().with_token_limit(Some(64)).with_sampling_method(SamplingMethod::Greedy {});
    session.reply(messages, reply).await.unwrap();
    let mut bytes = Vec::new();
    session.write_snapshot(&mut bytes).unwrap();
    session.reset().await.unwrap();
    session.read_snapshot(&mut bytes.as_slice()).unwrap();
    for other in [&base, &hermes] {
        let fresh = ChatSession::with_instance_and_energy(other, false).await.unwrap();
        assert!(fresh.read_snapshot(&mut bytes.as_slice()).is_err());
    }
}
