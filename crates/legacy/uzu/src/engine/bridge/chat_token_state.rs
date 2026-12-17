use std::{
    io::{self, Read, Write},
    sync::Arc,
};

use parking_lot::Mutex;
use shoji::traits::State as LlmInstanceState;
use uzu_engine::{
    backends::Backend,
    engine::language_model::{LanguageModel, state::LanguageModelState},
};

pub struct UzuChatTokenBackendInstanceState<B: Backend> {
    model: Arc<LanguageModel<B>>,
    pub value: Mutex<LanguageModelState<B>>,
    pub sampling_seed: u64,
}

impl<B: Backend> UzuChatTokenBackendInstanceState<B> {
    pub fn new(
        model: Arc<LanguageModel<B>>,
        value: LanguageModelState<B>,
        sampling_seed: u64,
    ) -> Self {
        Self {
            model,
            value: Mutex::new(value),
            sampling_seed,
        }
    }
}

impl<B: Backend> LlmInstanceState for UzuChatTokenBackendInstanceState<B> {
    fn cache_bytes(&self) -> Option<usize> {
        Some(self.value.lock().cache_bytes())
    }

    fn snapshot_seeds(&self) -> Option<(u64, u64)> {
        Some((self.sampling_seed, self.value.lock().sampling_seed()))
    }

    fn snapshot_tokens_match(
        &self,
        tokens: &[shoji::types::basic::Token],
    ) -> bool {
        self.value.lock().tokens().iter().copied().eq(tokens.iter().map(|token| u64::from(token.id)))
    }

    fn prefill_checkpoint(
        &mut self,
        tokens: &[u64],
        reserve: &mut dyn FnMut(usize) -> bool,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> io::Result<Option<Vec<u8>>> {
        use uzu_engine::engine::language_model::stream::{LanguageModelInput, LanguageModelStream};

        let state = self.value.get_mut();
        // The real reply installs its own seed and sampling policy. No session
        // seed, sampled token or chat metadata belongs in a shared checkpoint.
        state.set_sampling_seed(0);
        let model = &self.model;
        tokio::runtime::Handle::current().block_on(async {
            let Some(mut stream) = LanguageModelStream::new_scheduled(
                model,
                &[LanguageModelInput::Tokens(tokens)],
                state,
                model.default_stream_options(),
                cancelled,
            )
            .await
            .map_err(|_| io::ErrorKind::InvalidData)?
            else {
                return Err(io::ErrorKind::ConnectionAborted);
            };
            // Closing before generate drains prefill and discards the first prediction.
            stream.close().await.map_err(|_| io::ErrorKind::InvalidData)
        })?;
        let length = usize::try_from(model.snapshot_len(state)?).map_err(|_| io::ErrorKind::InvalidData)?;
        if cancelled() || !reserve(length) {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(length);
        model.write_snapshot(state, &mut bytes)?;
        Ok(Some(bytes))
    }

    fn restore_checkpoint(
        &mut self,
        tokens: &[u64],
        mut bytes: &[u8],
    ) -> io::Result<()> {
        let state = self.value.get_mut();
        self.model.read_snapshot(state, &mut bytes)?;
        if state.tokens() != tokens {
            return Err(io::ErrorKind::InvalidData.into());
        }
        state.set_sampling_seed(self.sampling_seed);
        Ok(())
    }

    fn snapshot_len(&self) -> io::Result<u64> {
        // The engine checks successful close and saves the effective reply seed.
        self.model.snapshot_len(&self.value.lock())?.checked_add(8).ok_or_else(|| io::ErrorKind::InvalidData.into())
    }

    fn write_snapshot(
        &mut self,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        self.snapshot_len()?;
        out.write_all(&self.sampling_seed.to_le_bytes())?;
        self.model.write_snapshot(self.value.get_mut(), out)
    }

    fn read_snapshot(
        &mut self,
        input: &mut dyn Read,
    ) -> io::Result<()> {
        let mut seed = [0; 8];
        input.read_exact(&mut seed)?;
        self.model.read_snapshot(self.value.get_mut(), input)?;
        self.sampling_seed = u64::from_le_bytes(seed);
        Ok(())
    }
}
