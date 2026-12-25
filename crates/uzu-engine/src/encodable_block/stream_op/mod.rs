use std::any::Any;

use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::encodable_block::stream_op::ngram_injection::NGramInjection;
use crate::{
    backends::common::Backend,
    config::{residual::AnyResidualConfig, stream_op::AnyStreamOpConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{LinearBlockError, LinearEncodeError},
        normalization::NormalizationNewError,
        residual::ResidualStream,
        stream_op::{per_layer_embedding_injection::PerLayerEmbeddingInjection, residual_scale::ResidualScale},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_mut::MaybeMut,
};

#[cfg(not(target_arch = "wasm32"))]
pub mod ngram_injection;
pub mod per_layer_embedding_injection;
pub mod residual_scale;

#[derive(Debug, Error)]
pub enum StreamOpNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("N-gram injection requires a gated residual")]
    NGramInjectionRequiresGatedResidual,
    #[error("{0} requires an additive residual")]
    RequiresAdditiveResidual(&'static str),
    #[error("Unsupported configuration: {0}")]
    UnsupportedConfiguration(String),
}

#[derive(Debug, Error)]
pub enum StreamOpEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
    #[error("Per-layer embedding injection requires per-layer inputs")]
    MissingPerLayerInputs,
    #[error("Stateful stream op requires state")]
    MissingState,
}

pub trait StreamOpState<B: Backend>: Any + Send {
    fn cache_bytes(&self) -> usize;

    fn encode_accept(
        &mut self,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}

pub(crate) fn snapshot<B: Backend>(
    state: MaybeMut<'_, Option<Box<dyn StreamOpState<B>>>>,
    snapshot: &mut crate::engine::language_model::snapshot::Snapshot<'_, B>,
    tokens: &[u64],
) -> std::io::Result<()> {
    use crate::engine::language_model::snapshot::invalid;

    match state {
        MaybeMut::Const(None) | MaybeMut::Mut(None) => snapshot.section(b"NONE", &[]),
        #[cfg(not(target_arch = "wasm32"))]
        MaybeMut::Const(Some(s)) => {
            let ngram = (s.as_ref() as &dyn Any).downcast_ref().ok_or_else(invalid)?;
            ngram_injection::NGramInjectionState::snapshot(MaybeMut::Const(ngram), snapshot, tokens)
        },
        #[cfg(not(target_arch = "wasm32"))]
        MaybeMut::Mut(Some(s)) => {
            let ngram = (s.as_mut() as &mut dyn Any).downcast_mut().ok_or_else(invalid)?;
            ngram_injection::NGramInjectionState::snapshot(MaybeMut::Mut(ngram), snapshot, tokens)
        },
        #[cfg(target_arch = "wasm32")]
        _ => {
            let _ = tokens;
            Err(invalid())
        },
    }
}

pub trait StreamOp<B: Backend>: Any + Send + Sync {
    fn create_empty_state(
        &self,
        _context: &B::Context,
    ) -> Result<Option<Box<dyn StreamOpState<B>>>, B::Error> {
        Ok(None)
    }

    fn encode(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        state: Option<&mut dyn StreamOpState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>>;
}

impl<B: Backend> dyn StreamOp<B> {
    pub async fn new(
        model_dim: u32,
        layer_index: u32,
        num_layers: u32,
        data_type: DataType,
        config: &AnyStreamOpConfig,
        residual_config: &AnyResidualConfig,
        parameter_tree: ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Box<dyn StreamOp<B>>, StreamOpNewError<B>> {
        match config {
            #[cfg(not(target_arch = "wasm32"))]
            AnyStreamOpConfig::NGramInjectionConfig(config) => {
                let AnyResidualConfig::GatedResidualConfig(residual_config) = residual_config else {
                    return Err(StreamOpNewError::NGramInjectionRequiresGatedResidual);
                };
                Ok(Box::new(
                    NGramInjection::new(model_dim, data_type, config, residual_config, &parameter_tree, context)
                        .await?,
                ))
            },
            #[cfg(target_arch = "wasm32")]
            AnyStreamOpConfig::NGramInjectionConfig(_) => {
                Err(StreamOpNewError::UnsupportedConfiguration("n-gram injection is not supported on wasm32".into()))
            },
            AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(_) | AnyStreamOpConfig::ResidualScaleConfig(_)
                if !matches!(residual_config, AnyResidualConfig::AdditiveResidualConfig(_)) =>
            {
                Err(StreamOpNewError::RequiresAdditiveResidual(match config {
                    AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(_) => "Per-layer embedding injection",
                    _ => "Residual scale",
                }))
            },
            AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(config) => Ok(Box::new(
                PerLayerEmbeddingInjection::new(
                    model_dim,
                    layer_index,
                    num_layers,
                    data_type,
                    config,
                    &parameter_tree,
                    context,
                )
                .await?,
            )),
            AnyStreamOpConfig::ResidualScaleConfig(_) => {
                Ok(Box::new(ResidualScale::new(model_dim, data_type, &parameter_tree, context).await?))
            },
        }
    }
}
