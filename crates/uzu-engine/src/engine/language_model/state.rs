use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    encodable_block::{draft::common::DraftState, sampling::PRng, transformer::TransformerState},
    engine::language_model::{LanguageModel, LoRA, Qwen4Loop},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Acceptance {
    Fresh,
    Pending,
    Closed,
}

pub struct LanguageModelState<B: Backend> {
    pub(super) acceptance: Acceptance,
    // Each loaded model owns a distinct tokenizer. Reject a live state from
    // another model before issuing a transfer on this model's device.
    pub(super) owner: std::sync::Weak<tokenizers::Tokenizer>,
    pub(super) lora_digest: Option<[u8; 32]>,
    pub(super) loop_adapter: Option<std::sync::Arc<Qwen4Loop<B>>>,
    pub(super) loop_counts: [u64; 3],
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DraftState<B>>,
    pub(super) max_context_length: Option<u32>,
}

impl<B: Backend> LanguageModelState<B> {
    pub fn cache_bytes(&self) -> usize {
        self.tokens.capacity() * size_of::<u64>()
            + self.transformer_state.cache_bytes()
            + self.speculator_state.as_ref().map_or(0, DraftState::cache_bytes)
    }

    pub fn lora_digest(&self) -> Option<[u8; 32]> {
        self.lora_digest
    }

    pub fn adapter_digest(&self) -> Option<[u8; 32]> {
        self.loop_adapter.as_ref().map(|a| *a.digest()).or(self.lora_digest)
    }

    /// Input rows that exited after each pass, including prefill. Snapshots omit these counters.
    pub fn loop_counts(&self) -> [u64; 3] {
        self.loop_counts
    }

    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn sampling_seed(&self) -> u64 {
        self.prng.seed()
    }

    pub fn set_sampling_seed(
        &mut self,
        sampling_seed: u64,
    ) {
        self.prng = PRng::new(sampling_seed);
    }
}

#[derive(Debug, Error)]
pub enum LanguageModelCreateEmptyStateError<B: Backend> {
    #[error("The adapter belongs to another model")]
    WrongModel,
    #[error("The transformer state does not support this LoRA adapter")]
    IncompatibleLoRA,
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Requested context length {requested} exceeds the model limit of {limit}")]
    ContextLengthExceeded {
        requested: u32,
        limit: u32,
    },
}

impl<B: Backend> LanguageModel<B> {
    pub fn create_empty_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        self.create_empty_state_with_lora(requested_context_length, sampling_seed, None)
    }

    pub fn create_empty_state_with_lora(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
        adapter: Option<&LoRA<B>>,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        self.create_state(requested_context_length, sampling_seed, adapter, None)
    }

    pub fn create_empty_state_with_loop(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
        adapter: std::sync::Arc<Qwen4Loop<B>>,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        self.create_state(requested_context_length, sampling_seed, None, Some(adapter))
    }

    fn create_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
        adapter: Option<&LoRA<B>>,
        loop_adapter: Option<std::sync::Arc<Qwen4Loop<B>>>,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        let owner = std::sync::Arc::downgrade(&self.tokenizer);
        if adapter.is_some_and(|lora| !lora.owner.ptr_eq(&owner))
            || loop_adapter.as_ref().is_some_and(|a| !a.owner.ptr_eq(&owner))
        {
            return Err(LanguageModelCreateEmptyStateError::WrongModel);
        }
        let model_limit = self.max_context_length();
        if let (Some(requested), Some(limit)) = (requested_context_length, model_limit)
            && requested > limit
        {
            return Err(LanguageModelCreateEmptyStateError::ContextLengthExceeded {
                requested,
                limit,
            });
        }

        let max_context_length = if self.speculator.is_some() {
            requested_context_length.or(model_limit)
        } else {
            requested_context_length
        };
        let tokens = Vec::new();

        let prng = PRng::new(sampling_seed);

        let mut transformer_state = self
            .decoder
            .create_empty_state(max_context_length, &self.engine.context)
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        if let Some(adapter) = adapter {
            transformer_state.bind_lora(adapter).ok_or(LanguageModelCreateEmptyStateError::IncompatibleLoRA)?;
        }

        if let Some(a) = &loop_adapter {
            self.decoder
                .transformer()
                .extend_loop_state(&mut transformer_state, a, max_context_length, &self.engine.context)
                .map_err(LanguageModelCreateEmptyStateError::Backend)?;
        }
        let speculator_state = self
            .speculator
            .as_ref()
            .filter(|_| loop_adapter.is_none())
            .zip(max_context_length)
            .map(|(speculator, capacity)| speculator.empty_state(capacity))
            .transpose()
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        Ok(LanguageModelState {
            acceptance: Acceptance::Fresh,
            owner,
            loop_adapter,
            loop_counts: [0; 3],
            lora_digest: adapter.map(|lora| *lora.digest()),
            tokens,
            prng,
            transformer_state,
            speculator_state,
            max_context_length,
        })
    }
}
