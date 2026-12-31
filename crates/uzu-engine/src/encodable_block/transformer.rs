use std::{any::Any, cmp::Reverse, io, range::Range, sync::Arc};

mod qwen4_loop;
use derive_more::Debug;
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::encodable_block::embedding_table_disk::PendingLookup;
use crate::{
    backends::common::{Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding},
    config::{residual::AnyResidualConfig, transformer::TransformerConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::InputRhtParameters,
        mixer::attention::AttentionState,
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::{GatedResidualStream, ResidualEncodeError, ResidualHead, ResidualNewError, ResidualStream},
        transformer_layer::{LayerState, StreamOpStates, TransformerLayer, TransformerLayerError},
    },
    engine::language_model::LoRA,
    safetensors::ParameterTree,
    utils::maybe_mut::MaybeMut,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LayerId(u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateId(u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheStep {
    layer: LayerId,
    state: StepState,
    loop_action: Option<LoopAction>,
    captures_hidden: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopAction {
    /// A step will restart into this step.
    Start,
    Restart,
}

/// A step that does *not* write anything into cache
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadoutStep {
    layer: LayerId,
    state: StateId,
    captures_hidden: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepState {
    Owned(StateId),
    Shared(StateId),
}

#[derive(Debug, Clone)]
struct LayerSchedule {
    cache_steps: Box<[CacheStep]>,
    readout_steps: Box<[ReadoutStep]>,
    owned_cache_count: u32,
    hidden_capture_count: u32,
    /// whether any of the readout steps have hidden layers that need to be captured
    has_readout_hiddens: bool,
    /// The most block attention sources (closed blocks plus the running sum) held at once during a pass.
    block_source_capacity: u32,
    first_ngram_step: Option<usize>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ScheduleError {
    #[error("Transformer has no steps to run")]
    NoSteps,
    #[error("Hidden layer capture {0} is out of order")]
    HiddenIndicesOutOfOrder(u32),
    #[error("Layer {0}'s state points to layer {1}, which does not own state")]
    SharedNotIntoOwned(u32, u32),
    #[error("Layer {0} has a shared KV cache, which is incompatible with looping architectures")]
    LoopingAndSharedKVCache(u32),
    #[error("Tried to reference layer index {index} out of {len} layers")]
    LayerIndexOutOfBounds {
        index: u32,
        len: usize,
    },
    #[error("Looped layer indices skip layer {0}")]
    SkippedLayerIndex(u32),
    #[error("Loop entry layer {0} doesn't start an attention residual block")]
    LoopEntryMidBlock(u32),
    #[error("Hidden layer capture {0} is followed by a loop restart")]
    HiddenCaptureBeforeLoopRestart(u32),
}

impl LayerSchedule {
    fn new(
        transformer_config: &TransformerConfig,
        hidden_feature_layer_indices: Option<&[u32]>,
    ) -> Result<Self, ScheduleError> {
        let layers = &transformer_config.layer_configs;
        let layer_order = transformer_config.layer_order.as_deref();

        if layer_order.map_or(layers.is_empty(), <[u32]>::is_empty) {
            return Err(ScheduleError::NoSteps);
        }

        let mut cache_steps = Vec::with_capacity(layer_order.map_or(layers.len(), <[u32]>::len));
        let mut hidden_capture_count = 0;

        let mut hidden_targets = hidden_feature_layer_indices.into_iter().flatten();
        let mut hidden_target = hidden_targets.next();
        let mut captures_hidden = |step_index: usize| {
            if hidden_target != Some(&(step_index as u32)) {
                return false;
            }

            hidden_capture_count += 1;
            hidden_target = hidden_targets.next();

            true
        };

        let owned_cache_count = if let Some(indices) = layer_order {
            for (i, &layer_index) in indices.iter().enumerate() {
                let layer = layers.get(layer_index as usize).ok_or(ScheduleError::LayerIndexOutOfBounds {
                    index: layer_index,
                    len: layers.len(),
                })?;

                if layer.kv_source_layer_index.is_some() {
                    return Err(ScheduleError::LoopingAndSharedKVCache(layer_index));
                }

                let step = CacheStep {
                    layer: LayerId(layer_index),
                    state: StepState::Owned(StateId(i as u32)),
                    loop_action: None,
                    captures_hidden: captures_hidden(i),
                };

                cache_steps.push(step);
            }

            indices.len() as u32
        } else {
            let mut state_index = 0;
            let mut layer_to_state_id = vec![None; layers.len()];
            for (layer_index, layer) in layers.iter().enumerate() {
                let step = CacheStep {
                    layer: LayerId(layer_index as u32),
                    state: match layer.kv_source_layer_index {
                        Some(source_layer_index) => StepState::Shared(StateId(
                            layer_to_state_id
                                .get(source_layer_index as usize)
                                .ok_or(ScheduleError::LayerIndexOutOfBounds {
                                    index: source_layer_index,
                                    len: layers.len(),
                                })?
                                .ok_or(ScheduleError::SharedNotIntoOwned(layer_index as u32, source_layer_index))?,
                        )),
                        None => {
                            let id = StateId(state_index);
                            debug_assert!(layer_to_state_id[layer_index].is_none());
                            layer_to_state_id[layer_index] = Some(state_index);
                            state_index += 1;
                            StepState::Owned(id)
                        },
                    },
                    loop_action: None,
                    captures_hidden: captures_hidden(layer_index),
                };

                cache_steps.push(step);
            }

            state_index
        };

        if let Some(target) = hidden_target {
            return Err(ScheduleError::HiddenIndicesOutOfOrder(*target));
        }

        // No need to check for looping and other invariants unless we have custom order
        if layer_order.is_some() {
            let mut max_so_far = cache_steps[0].layer;
            if max_so_far != LayerId(0) {
                return Err(ScheduleError::SkippedLayerIndex(0));
            }
            let mut starts = Vec::new();
            for step in 1..cache_steps.len() {
                let ([.., prev], [next, ..]) = cache_steps.split_at_mut(step) else {
                    unreachable!()
                };

                if next.layer > max_so_far {
                    if next.layer.0 != max_so_far.0 + 1 {
                        return Err(ScheduleError::SkippedLayerIndex(max_so_far.0 + 1));
                    }
                    max_so_far = next.layer;
                }

                if next.layer <= prev.layer {
                    next.loop_action = Some(LoopAction::Restart);
                    starts.push(next.layer);
                }
            }

            if max_so_far.0 != layers.len() as u32 - 1 {
                return Err(ScheduleError::SkippedLayerIndex(max_so_far.0 + 1));
            }

            starts.sort_unstable_by_key(|&x| Reverse(x));
            starts.dedup();
            let mut steps = cache_steps.iter_mut();
            while let Some(start_target) = starts.pop() {
                loop {
                    let step = steps.next().unwrap();
                    if step.layer == start_target {
                        step.loop_action = Some(LoopAction::Start);
                        break;
                    }
                }
            }
        }

        if let Some(step) = cache_steps
            .windows(2)
            .position(|pair| pair[0].captures_hidden && pair[1].loop_action == Some(LoopAction::Restart))
        {
            return Err(ScheduleError::HiddenCaptureBeforeLoopRestart(step as u32));
        }

        let mut entry_blocks_len = vec![0; layers.len()];
        let mut blocks_len = 0;
        let mut max_blocks_len = 0;
        for step in &cache_steps {
            let layer = step.layer.0 as usize;
            let starts_block = layers[layer].starts_attention_block();
            match step.loop_action {
                Some(LoopAction::Start) if !starts_block => {
                    return Err(ScheduleError::LoopEntryMidBlock(step.layer.0));
                },
                Some(LoopAction::Start) => entry_blocks_len[layer] = blocks_len,
                Some(LoopAction::Restart) => blocks_len = entry_blocks_len[layer],
                None => {},
            }
            if starts_block {
                blocks_len += 1;
                max_blocks_len = u32::max(max_blocks_len, blocks_len);
            }
        }

        let last_stateful = cache_steps
            .iter()
            .rposition(|step| {
                matches!(step.state, StepState::Owned(_)) || layers[step.layer.0 as usize].has_ngram_embeddings()
            })
            .unwrap();
        let readout_steps = cache_steps
            .split_off(last_stateful + 1)
            .into_iter()
            .map(|step| ReadoutStep {
                layer: step.layer,
                state: match step.state {
                    StepState::Shared(id) => id,
                    StepState::Owned(_) => unreachable!(),
                },
                captures_hidden: step.captures_hidden,
            })
            .collect::<Box<[_]>>();

        let has_readout_hiddens = readout_steps.iter().any(|step| step.captures_hidden);
        let first_ngram_step = cache_steps.iter().position(|step| layers[step.layer.0 as usize].has_ngram_embeddings());

        Ok(LayerSchedule {
            cache_steps: cache_steps.into_boxed_slice(),
            readout_steps,
            owned_cache_count,
            hidden_capture_count,
            has_readout_hiddens,
            block_source_capacity: max_blocks_len + 1,
            first_ngram_step,
        })
    }
}

pub struct TransformerState<B: Backend> {
    /// referenced by [`StateId`]s.
    states: Box<[LayerState<B>]>,
    /// referenced by [`LayerId`]s.
    stream_ops: Box<[StreamOpStates<B>]>,
    context_length: u32,
}

pub struct TransformerEncodeOutput<B: Backend> {
    pub output: Option<B::ScratchBuffer>,
    pub hidden_features: Box<[B::ScratchBuffer]>,
}

/// See [`Transformer::begin`].
pub struct TransformerPass<B: Backend> {
    stream: Box<dyn ResidualStream<B>>,
    pub(super) capture_hidden: bool,
    hidden_features: Vec<B::ScratchBuffer>,
    output_range: Option<Range<u32>>,
    next_step: usize,
}

impl<B: Backend> TransformerPass<B> {
    pub fn output_range(&self) -> Option<Range<u32>> {
        self.output_range
    }
}

/// Pack complete rows. Additive and gated residuals both store rows contiguously.
pub(super) fn pack_rows<'a, B: Backend>(
    buffers: impl Iterator<Item = &'a B::ScratchBuffer> + Clone,
    command_buffer: &mut B::Encoder,
) -> Result<B::ScratchBuffer, B::Error> {
    let mut packed = command_buffer.allocate_scratch(buffers.clone().map(Buffer::size).sum())?;
    let mut offset = 0;
    for buffer in buffers {
        let end = offset + buffer.size();
        command_buffer.encode_copy(buffer, (&mut packed).subrange_mut(offset..end));
        offset = end;
    }
    Ok(packed)
}

pub(super) fn split_rows<B: Backend>(
    packed: &B::ScratchBuffer,
    rows: u32,
    sizes: impl Iterator<Item = u32>,
    command_buffer: &mut B::Encoder,
) -> Result<Vec<B::ScratchBuffer>, B::Error> {
    let stride = packed.size() / rows as usize;
    let mut offset = 0;
    let mut outputs = Vec::new();
    for size in sizes {
        let end = offset + size as usize * stride;
        let mut output = command_buffer.allocate_scratch(end - offset)?;
        command_buffer.encode_copy(packed.subrange(offset..end), &mut output);
        outputs.push(output);
        offset = end;
    }
    debug_assert_eq!(offset, packed.size());
    Ok(outputs)
}

impl<B: Backend> TransformerState<B> {
    pub(crate) fn bind_lora(
        &mut self,
        adapter: &LoRA<B>,
    ) -> Option<()> {
        // The loader excludes looped layers. Require one owned state per layer.
        if self.states.len() != self.stream_ops.len() {
            return None;
        }
        for (index, state) in self.states.iter_mut().enumerate() {
            if let Some(layer) = adapter.layer(index) {
                let attention = (state.mixer.as_mut() as &mut dyn Any).downcast_mut::<AttentionState<B>>()?;
                attention.lora = Some(layer.clone());
            }
        }
        Some(())
    }

    pub(crate) fn snapshot(
        mut state: MaybeMut<'_, Self>,
        snapshot: &mut crate::engine::language_model::snapshot::Snapshot<'_, B>,
        tokens: &[u64],
    ) -> std::io::Result<()> {
        use crate::engine::language_model::snapshot::{check, field};

        let count = tokens.len() as u32;
        check(!state.states.is_empty() && !state.stream_ops.is_empty())?;
        snapshot.section(b"TRFM", &[count.into(), state.states.len() as u64, state.stream_ops.len() as u64])?;
        for index in 0..state.states.len() {
            snapshot.section(b"MIXR", &[index as u64])?;
            LayerState::snapshot(field!(state, states[index]), snapshot, count)?;
        }
        for index in 0..state.stream_ops.len() {
            StreamOpStates::snapshot(field!(state, stream_ops[index]), snapshot, tokens)?;
        }
        if let MaybeMut::Mut(s) = &mut state {
            s.context_length = count;
        }
        check(state.context_length == count)
    }

    pub(crate) fn cache_bytes(&self) -> usize {
        self.states.iter().map(LayerState::cache_bytes).sum::<usize>()
            + self.stream_ops.iter().map(StreamOpStates::cache_bytes).sum::<usize>()
    }

    /// Transfer the session to a synchronous decode batch until encoding ends.
    pub(crate) fn take_for_batch(&mut self) -> Self {
        Self {
            states: std::mem::take(&mut self.states),
            stream_ops: std::mem::take(&mut self.stream_ops),
            context_length: self.context_length,
        }
    }

    pub fn context_length(&self) -> u32 {
        self.context_length
    }

    pub fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), B::Error> {
        for state in &mut self.states {
            state.mixer.prepare(context_length, suffix_length)?;
        }

        Ok(())
    }

    pub fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        {
            let command_buffer = &mut *command_buffer.debug_group("transformer accept");

            for state in &mut self.states {
                state.encode_accept(batch_dim, accepted_indices, command_buffer)?;
            }

            for stream_ops in &mut self.stream_ops {
                stream_ops.encode_accept(accepted_indices, command_buffer)?;
            }

            self.context_length += accepted_indices.len() as u32;
        }

        command_buffer.debug_point(&format!("accepted {} tokens", accepted_indices.len()));

        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum TransformerNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Layer {layer_index} error: {source}")]
    Layer {
        layer_index: u32,
        source: TransformerLayerError<B>,
    },
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Residual error: {0}")]
    Residual(#[from] ResidualNewError<B>),
    #[error("Readout expects RHT-rotated input but there is no output norm to apply it")]
    UnappliedReadoutRht,
    #[error("Layer schedule error: {0}")]
    Schedule(#[from] ScheduleError),
    #[error("Block attention residuals support only one loop")]
    MultipleLoops,
}

#[derive(Debug, Error)]
pub enum TransformerEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Layer error: {0}")]
    Layer(#[from] TransformerLayerError<B>),
    #[error("Residual encoding error: {0}")]
    Residual(#[from] ResidualEncodeError<B>),
}

pub struct Transformer<B: Backend> {
    /// referenced by [`LayerId`]s.
    layers: Box<[TransformerLayer<B>]>,
    schedule: LayerSchedule,
    output_norm: Option<Normalization<B>>,
    model_dim: u32,
    residual_head: Box<dyn ResidualHead<B>>,
    captures_output: bool,
}

impl<B: Backend> Transformer<B> {
    pub async fn new(
        input_data_type: DataType,
        output_data_type: DataType,
        output_norm_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        transformer_config: &TransformerConfig,
        hidden_feature_layer_indices: Option<&[u32]>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, TransformerNewError<B>> {
        let residual_config = transformer_config.residual_config.clone();

        let step_count =
            transformer_config.layer_order.as_deref().map_or(transformer_config.layer_configs.len(), <[u32]>::len)
                as u32;
        let (hidden_feature_layer_indices, captures_output) = match hidden_feature_layer_indices {
            Some([layers @ .., last])
                if *last == step_count - 1 && matches!(residual_config, AnyResidualConfig::BlockAttnResConfig(_)) =>
            {
                (Some(layers), true)
            },
            indices => (indices, false),
        };

        let num_layers = transformer_config.layer_configs.len() as u32;
        let mut layers = Vec::with_capacity(num_layers as usize);
        for (layer_config, layer_index) in transformer_config.layer_configs.iter().zip(0u32..) {
            let layer_loader = parameter_tree.subtree(&format!("layers.{}", layer_index));

            let layer = TransformerLayer::new(
                transformer_config.model_dim,
                transformer_config.hidden_dim,
                num_layers,
                layer_index,
                input_data_type,
                layer_config,
                &residual_config,
                &layer_loader,
                context,
            )
            .await
            .map_err(|source| TransformerNewError::Layer {
                layer_index,
                source,
            })?;

            layers.push(layer);
        }

        let output_norm = match (&transformer_config.output_norm_config, output_norm_hadamard_factors) {
            (Some(output_norm_config), hadamard_factors) => Some(
                Normalization::new(
                    transformer_config.model_dim,
                    input_data_type,
                    output_data_type,
                    hadamard_factors.map(InputRhtParameters::h32),
                    ShortcutMode::None,
                    output_norm_config,
                    &parameter_tree.subtree("output_norm"),
                    context,
                )
                .await?,
            ),
            (None, Some(_)) => return Err(TransformerNewError::UnappliedReadoutRht),
            (None, None) => None,
        };

        let schedule = LayerSchedule::new(transformer_config, hidden_feature_layer_indices)?;

        if schedule.cache_steps.iter().filter(|step| step.loop_action == Some(LoopAction::Start)).count() > 1 {
            return Err(TransformerNewError::MultipleLoops);
        }

        let residual_head = <dyn ResidualHead<B>>::new(
            &residual_config,
            schedule.block_source_capacity,
            transformer_config.model_dim,
            input_data_type,
            &parameter_tree.subtree("residual_head"),
            context,
        )
        .await?;

        Ok(Self {
            layers: layers.into_boxed_slice(),
            schedule,
            output_norm,
            model_dim: transformer_config.model_dim,
            residual_head,
            captures_output,
        })
    }

    pub fn model_dim(&self) -> u32 {
        self.model_dim
    }

    fn layer(
        &self,
        id: LayerId,
    ) -> &TransformerLayer<B> {
        &self.layers[id.0 as usize]
    }

    pub fn max_context_length(&self) -> Option<u32> {
        self.layers
            .iter()
            .map(|layer| layer.mixer.max_context_length())
            .fold(None, |a, b| a.and_then(|a| Some(a.min(b?))).or(a).or(b))
    }

    pub fn prefill_cache_skips_trailing_layers(&self) -> bool {
        !self.schedule.readout_steps.is_empty()
    }

    pub fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<TransformerState<B>, B::Error> {
        let mut states = Vec::with_capacity(self.schedule.owned_cache_count as usize);
        for step in &self.schedule.cache_steps {
            let StepState::Owned(id) = step.state else {
                continue;
            };

            assert_eq!(id.0 as usize, states.len());
            let layer = self.layer(step.layer);
            states.push(layer.create_empty_state(max_context_length, context)?);
        }

        let stream_ops =
            self.layers.iter().map(|layer| layer.create_stream_op_states(context)).collect::<Result<_, _>>()?;

        Ok(TransformerState {
            states: states.into_boxed_slice(),
            stream_ops,
            context_length: 0,
        })
    }

    /// Encodes a full pass. Needs `state` to have been populated by [`Self::prepare_ngram_rows`].
    pub fn encode(
        &self,
        input: B::ScratchBuffer,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        batch_dim: &BatchTopology<B>,
        output_range: Option<Range<u32>>,
        state: Option<&mut TransformerState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerEncodeOutput<B>, TransformerEncodeError<B>> {
        let pass = self.begin(input, batch_dim, output_range, command_buffer)?;
        self.finish(pass, per_layer_inputs, batch_dim, state, command_buffer)
    }

    /// Starts a pass. See [`Self::encode_pre_ngram`] and [`Self::finish`].
    pub fn begin(
        &self,
        input: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        output_range: Option<Range<u32>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerPass<B>, TransformerEncodeError<B>> {
        let stream = self
            .residual_head
            .expand(input, batch_dim.size(), command_buffer)
            .map_err(TransformerEncodeError::Backend)?;

        Ok(TransformerPass {
            stream,
            capture_hidden: true,
            hidden_features: Vec::with_capacity(self.schedule.hidden_capture_count as usize),
            output_range,
            next_step: 0,
        })
    }

    pub fn has_ngram_embeddings(&self) -> bool {
        self.schedule.first_ngram_step.is_some()
    }

    pub fn has_pre_ngram_steps(&self) -> bool {
        self.schedule.first_ngram_step.is_some_and(|step| step > 0)
    }

    /// Encodes layers that don't need [`Self::prepare_ngram_rows`].
    pub fn encode_pre_ngram(
        &self,
        pass: TransformerPass<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        batch_dim: &BatchTopology<B>,
        state: Option<&mut TransformerState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerPass<B>, TransformerEncodeError<B>> {
        let until = self.schedule.first_ngram_step.unwrap_or(0);
        self.encode_steps(pass, until, per_layer_inputs, batch_dim, state, command_buffer)
    }

    #[cfg(backend = "metal")]
    pub(crate) fn cache_step_count(&self) -> usize {
        self.schedule.cache_steps.len()
    }

    pub(super) fn encode_steps(
        &self,
        pass: TransformerPass<B>,
        until: usize,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        batch_dim: &BatchTopology<B>,
        mut state: Option<&mut TransformerState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerPass<B>, TransformerEncodeError<B>> {
        let TransformerPass {
            mut stream,
            capture_hidden,
            mut hidden_features,
            output_range,
            next_step,
        } = pass;
        let readout_step_count = if self.schedule.has_readout_hiddens || self.captures_output || output_range.is_some()
        {
            self.schedule.readout_steps.len()
        } else {
            0
        };
        let until = usize::min(until, self.schedule.cache_steps.len() + readout_step_count);
        assert!(until >= next_step, "transformer steps {until}..{next_step} were already encoded");

        let cache_step_count = self.schedule.cache_steps.len();
        for step_index in next_step..usize::min(until, cache_step_count) {
            let step = &self.schedule.cache_steps[step_index];
            let command_buffer =
                &mut *command_buffer.debug_group(&format!("step {step_index} (layer {})", step.layer.0));

            match step.loop_action {
                None => (),
                Some(LoopAction::Start) => self.residual_head.start_loop(stream.as_mut()),
                Some(LoopAction::Restart) => self
                    .residual_head
                    .restart_loop(stream.as_mut(), command_buffer)
                    .map_err(TransformerEncodeError::Backend)?,
            }

            let layer = &self.layers[step.layer.0 as usize];
            if !capture_hidden
                && output_range.is_none()
                && step_index + 1 == cache_step_count
                && self.schedule.readout_steps.is_empty()
                && batch_dim.is_flat()
                && let StepState::Owned(id) = step.state
                && let Some(state) = state.as_deref_mut()
                && layer.try_encode_cache_only(
                    stream.as_mut(),
                    batch_dim,
                    &mut state.states[id.0 as usize],
                    command_buffer,
                )?
            {
                continue;
            }

            let layer_state = state.as_deref_mut().map(|state| {
                let step_state = match step.state {
                    StepState::Owned(state_id) => MaybeMut::Mut(&mut state.states[state_id.0 as usize]),
                    StepState::Shared(state_id) => MaybeMut::Const(&state.states[state_id.0 as usize]),
                };
                (step_state, Some(&mut state.stream_ops[step.layer.0 as usize]))
            });

            stream = layer.encode(stream, per_layer_inputs, batch_dim, layer_state, command_buffer)?;

            if capture_hidden && step.captures_hidden {
                let feature = self
                    .residual_head
                    .capture_hidden_feature(stream.as_mut(), batch_dim.size(), command_buffer)
                    .map_err(TransformerEncodeError::Backend)?;
                hidden_features.push(feature);
            }
        }

        for readout_step_index in next_step.saturating_sub(cache_step_count)..until.saturating_sub(cache_step_count) {
            let step = &self.schedule.readout_steps[readout_step_index];
            let command_buffer = &mut *command_buffer
                .debug_group(&format!("readout step {readout_step_index} (layer {})", step.layer.0));
            let layer_state = state.as_deref_mut().map(|state| {
                (
                    MaybeMut::Const(&state.states[step.state.0 as usize]),
                    Some(&mut state.stream_ops[step.layer.0 as usize]),
                )
            });

            let layer = &self.layers[step.layer.0 as usize];
            stream = layer.encode(stream, per_layer_inputs, batch_dim, layer_state, command_buffer)?;

            if capture_hidden && step.captures_hidden {
                let feature = self
                    .residual_head
                    .capture_hidden_feature(stream.as_mut(), batch_dim.size(), command_buffer)
                    .map_err(TransformerEncodeError::Backend)?;
                hidden_features.push(feature);
            }
        }

        Ok(TransformerPass {
            stream,
            capture_hidden,
            hidden_features,
            output_range,
            next_step: until,
        })
    }

    fn batch_start(&self) -> usize {
        self.schedule
            .cache_steps
            .iter()
            .rposition(|step| !self.layer(step.layer).supports_decode_batch())
            .map_or(0, |step| step + 1)
    }

    pub(super) fn supports_decode_batch(&self) -> bool {
        self.residual_head.batch().is_some()
            && self.schedule.readout_steps.is_empty()
            && self.batch_start() < self.schedule.cache_steps.len()
    }

    pub(super) fn encode_batch_prefix(
        &self,
        pass: TransformerPass<B>,
        topology: &BatchTopology<B>,
        state: &mut TransformerState<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerPass<B>, TransformerEncodeError<B>> {
        // Loop adapters have already run the prelude and the repeated layers.
        let first = self.batch_start().max(pass.next_step);
        self.encode_steps(pass, first, None::<&B::ScratchBuffer>, topology, Some(state), command_buffer)
    }

    /// Only the feed-forward sublayer sees rows from other sessions. Each
    /// mixer uses its own cache, sequence positions and speculative tree.
    pub(super) fn finish_batch(
        &self,
        lanes: Vec<(TransformerPass<B>, &BatchTopology<B>, &mut TransformerState<B>)>,
        rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Vec<TransformerEncodeOutput<B>>, TransformerEncodeError<B>> {
        debug_assert!(self.supports_decode_batch());
        let batch = self.residual_head.batch().expect("residual supports decode batching");
        let first = lanes[0].0.next_step;
        let capture_hidden = lanes[0].0.capture_hidden;
        debug_assert!(first >= self.batch_start());
        let (mut streams, mut lanes): (Vec<_>, Vec<_>) = lanes
            .into_iter()
            .map(|(pass, topology, state)| {
                debug_assert_eq!(pass.next_step, first);
                debug_assert_eq!(pass.capture_hidden, capture_hidden);
                (pass.stream, (topology, state, pass.hidden_features))
            })
            .unzip();

        let packed_topology = BatchTopology::flat(rows);
        let mut mixed = Vec::with_capacity(lanes.len());
        let mut packed: Option<B::ScratchBuffer> = None;
        let steps = &self.schedule.cache_steps[first..];
        for (index, step) in steps.iter().enumerate() {
            let layer = self.layer(step.layer);
            let mut offset = 0;
            let in_place = packed.is_some();
            let mut separate = streams.drain(..);
            for (topology, state, _) in &mut lanes {
                // Gated mixers update their residual in place. Move ownership
                // through the lanes and flush each write before the shared MLP.
                let stream = if let Some(buffer) = packed.take() {
                    let end = offset + buffer.size() / rows as usize * topology.size() as usize;
                    let bytes = (offset..end).into();
                    offset = end;
                    Box::new(GatedResidualStream::<B>::lane(buffer, bytes)) as Box<dyn ResidualStream<B>>
                } else {
                    separate.next().unwrap()
                };
                let mixer = match step.state {
                    StepState::Owned(id) => MaybeMut::Mut(state.states[id.0 as usize].mixer.as_mut()),
                    StepState::Shared(id) => MaybeMut::Const(state.states[id.0 as usize].mixer.as_ref()),
                };
                let stream = layer.encode_mixer(stream, topology, Some(mixer), None, command_buffer)?;
                let buffer = batch.batch_rows(stream, topology.size(), command_buffer);
                if in_place {
                    packed = Some(buffer);
                } else {
                    mixed.push(buffer);
                }
            }
            drop(separate);
            let input = match packed.take() {
                Some(buffer) => {
                    debug_assert_eq!(offset, buffer.size());
                    buffer
                },
                None => pack_rows::<B>(mixed.iter(), command_buffer).map_err(TransformerEncodeError::Backend)?,
            };
            mixed.clear();
            let output = layer.encode_mlp(batch.batch_stream(input), &packed_topology, None, command_buffer)?;
            let keep_packed = (output.as_ref() as &dyn std::any::Any).is::<GatedResidualStream<B>>()
                && !(capture_hidden && step.captures_hidden)
                && index + 1 < steps.len();
            let output = batch.batch_rows(output, rows, command_buffer);
            if keep_packed {
                packed = Some(output);
                continue;
            }
            let parts =
                split_rows::<B>(&output, rows, lanes.iter().map(|(topology, _, _)| topology.size()), command_buffer)
                    .map_err(TransformerEncodeError::Backend)?;
            for (part, (topology, _, features)) in parts.into_iter().zip(&mut lanes) {
                let mut stream = batch.batch_stream(part);
                if capture_hidden && step.captures_hidden {
                    features.push(
                        self.residual_head
                            .capture_hidden_feature(stream.as_mut(), topology.size(), command_buffer)
                            .map_err(TransformerEncodeError::Backend)?,
                    );
                }
                streams.push(stream);
            }
        }
        streams
            .into_iter()
            .zip(lanes)
            .map(|(stream, (topology, state, hidden_features))| {
                let pass = TransformerPass {
                    stream,
                    hidden_features,
                    capture_hidden,
                    next_step: self.schedule.cache_steps.len(),
                    output_range: Some((0..topology.size()).into()),
                };
                self.finish(pass, None::<&B::ScratchBuffer>, topology, Some(state), command_buffer)
            })
            .collect()
    }

    /// Encodes all remaining layers, see [`Self::encode_pre_ngram`].
    pub fn finish(
        &self,
        pass: TransformerPass<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        batch_dim: &BatchTopology<B>,
        state: Option<&mut TransformerState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TransformerEncodeOutput<B>, TransformerEncodeError<B>> {
        let TransformerPass {
            stream,
            capture_hidden,
            mut hidden_features,
            output_range,
            ..
        } = self.encode_steps(pass, usize::MAX, per_layer_inputs, batch_dim, state, command_buffer)?;

        debug_assert_eq!(
            hidden_features.len(),
            if capture_hidden {
                self.schedule.hidden_capture_count as usize
            } else {
                0
            }
        );
        let output = match (capture_hidden && self.captures_output, output_range) {
            (false, None) => None,
            (false, Some(output_range)) => Some(self.encode_output(stream, output_range, batch_dim, command_buffer)?),
            (true, output_range) => {
                let all_rows = self.encode_output(stream, (0..batch_dim.size()).into(), batch_dim, command_buffer)?;
                let output = output_range
                    .map(|output_range| Self::copy_rows(&all_rows, output_range, batch_dim, command_buffer))
                    .transpose()?;
                hidden_features.push(all_rows);
                output
            },
        };

        Ok(TransformerEncodeOutput {
            output,
            hidden_features: hidden_features.into_boxed_slice(),
        })
    }

    fn encode_output(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        output_range: Range<u32>,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, TransformerEncodeError<B>> {
        let output_row_count = output_range.end - output_range.start;
        let (hidden, row_offset) =
            self.residual_head.readout(stream, output_range.start, output_row_count, command_buffer)?;
        match &self.output_norm {
            Some(output_norm) => output_norm
                .encode(&hidden, row_offset, output_row_count, None, None, command_buffer)
                .map_err(TransformerEncodeError::Backend),
            None if row_offset == 0 => Ok(hidden),
            None => {
                Self::copy_rows(&hidden, (row_offset..row_offset + output_row_count).into(), batch_dim, command_buffer)
            },
        }
    }

    fn copy_rows(
        hidden: &B::ScratchBuffer,
        rows: Range<u32>,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, TransformerEncodeError<B>> {
        let row_size = hidden.size() / batch_dim.size() as usize;
        let bytes = rows.start as usize * row_size..rows.end as usize * row_size;
        let mut output =
            command_buffer.allocate_scratch(bytes.end - bytes.start).map_err(TransformerEncodeError::Backend)?;
        command_buffer.encode_copy(hidden.subrange(bytes), &mut output);
        Ok(output)
    }

    pub fn start_ngram_read(
        &self,
        state: &mut TransformerState<B>,
        token_ids: &[u32],
        parents: Option<&[i32]>,
        ahead: Option<NGramRead>,
    ) -> NGramRead {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut ahead = ahead.into_iter().flat_map(|ahead| ahead.lookups);
            let mut lookups = Vec::new();
            for (layer, stream_ops) in self.layers.iter().zip(&mut state.stream_ops) {
                for (op, op_state) in layer.ngram_injections(stream_ops) {
                    lookups.push(op.start_read(op_state, token_ids, parents, ahead.next()));
                }
            }
            debug_assert!(ahead.next().is_none());
            NGramRead {
                lookups,
                token_ids: token_ids.into(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (state, token_ids, parents, ahead);
            unreachable!("n-gram embeddings are not supported on wasm32")
        }
    }

    pub fn finish_ngram_read(
        &self,
        state: &mut TransformerState<B>,
        read: NGramRead,
    ) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let injections = self
                .layers
                .iter()
                .zip(&mut state.stream_ops)
                .flat_map(|(layer, stream_ops)| layer.ngram_injections(stream_ops));
            for ((op, op_state), lookup) in injections.zip(read.lookups) {
                op.fill_rows(op_state, &read.token_ids, lookup.finish()?);
            }
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (state, read);
            unreachable!("n-gram embeddings are not supported on wasm32")
        }
    }

    pub fn prepare_ngram_rows(
        &self,
        state: &mut TransformerState<B>,
        token_ids: &[u32],
        parents: Option<&[i32]>,
    ) -> io::Result<()> {
        let read = self.start_ngram_read(state, token_ids, parents, None);
        self.finish_ngram_read(state, read)
    }
}

pub struct NGramRead {
    #[cfg(not(target_arch = "wasm32"))]
    lookups: Vec<PendingLookup>,
    #[cfg(not(target_arch = "wasm32"))]
    token_ids: Box<[u32]>,
}

#[cfg(test)]
#[path = "../../unit/encodable_block/layer_schedule_test.rs"]
mod tests;
