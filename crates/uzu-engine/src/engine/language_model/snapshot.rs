//! Versioned accepted state for Metal. The caller authenticates the stream and
//! binds it to the model artifacts. All three operations run on a blocking worker.
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

use super::{
    LanguageModel,
    state::{Acceptance, LanguageModelState},
};
use crate::{
    backends::common::Backend,
    encodable_block::{draft::common::DraftState, transformer::TransformerState},
    utils::maybe_mut::MaybeMut,
};

pub(crate) mod tiles;
pub(crate) mod transfer;

// Project a field without losing the distinction between an immutable size/export
// traversal and a mutable restore traversal.
macro_rules! field {
    ($state:ident, $($field:tt)+) => {
        match &mut $state {
            $crate::utils::maybe_mut::MaybeMut::Const(s) => $crate::utils::maybe_mut::MaybeMut::Const(&s.$($field)+),
            $crate::utils::maybe_mut::MaybeMut::Mut(s) => $crate::utils::maybe_mut::MaybeMut::Mut(&mut s.$($field)+),
        }
    };
}
pub(crate) use field;

pub(crate) fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid model snapshot or incomplete state")
}

pub(crate) fn check(condition: bool) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid())
    }
}

enum Stream<'a> {
    Size,
    Export(&'a mut dyn Write),
    Import(&'a mut dyn Read),
}

pub(crate) struct Snapshot<'a, B: Backend> {
    stream: Stream<'a>,
    length: u64,
    context: &'a B::Context,
    staging: Option<B::GlobalGpuBuffer>,
    encoder: Option<B::Encoder>,
    used: usize,
}

impl<'a, B: Backend> Snapshot<'a, B> {
    fn new(
        context: &'a B::Context,
        stream: Stream<'a>,
    ) -> Self {
        Self {
            stream,
            length: 0,
            context,
            staging: None,
            encoder: None,
            used: 0,
        }
    }

    fn count(
        &mut self,
        amount: usize,
    ) -> io::Result<()> {
        self.length = self.length.checked_add(amount as u64).ok_or_else(invalid)?;
        Ok(())
    }

    fn value<const N: usize>(
        &mut self,
        mut bytes: [u8; N],
    ) -> io::Result<[u8; N]> {
        self.count(N)?;
        match &mut self.stream {
            Stream::Size => (),
            Stream::Export(_) => self.export_metadata(&bytes)?,
            Stream::Import(input) => input.read_exact(&mut bytes)?,
        }
        Ok(bytes)
    }

    // Compare layout fields directly against the destination. No on-disk
    // offsets, lengths or counts control iteration over GPU storage.
    pub(crate) fn section(
        &mut self,
        tag: &[u8; 4],
        fields: &[u64],
    ) -> io::Result<()> {
        check(self.value(*tag)? == *tag)?;
        for field in fields {
            check(self.value(field.to_le_bytes())? == field.to_le_bytes())?;
        }
        Ok(())
    }

    fn visit(
        &mut self,
        model: &LanguageModel<B>,
        mut state: MaybeMut<'_, LanguageModelState<B>>,
    ) -> io::Result<()> {
        check(B::NAME == "metal" && cfg!(target_endian = "little") && model.speculator.is_some())?;
        check(state.owner.ptr_eq(&Arc::downgrade(model.tokenizer())))?;
        let capacity = state.max_context_length.ok_or_else(invalid)?;
        // Keep base snapshots byte-compatible. Reject a different selection before restoring any payload.
        let version = if state.loop_adapter.is_some() {
            3
        } else if state.lora_digest.is_some() {
            2
        } else {
            1
        };
        self.section(b"UZUM", &[version, capacity.into(), model.vocab_size as u64])?;
        if let Some(digest) = state.adapter_digest() {
            check(self.value(digest)? == digest)?;
        }
        let count = u32::from_le_bytes(self.value(state.transformer_state.context_length().to_le_bytes())?);
        let seed = u64::from_le_bytes(self.value(state.prng.seed().to_le_bytes())?);
        check(count > 0 && count <= capacity)?;
        let bytes = (count as usize).checked_mul(size_of::<u64>()).ok_or_else(invalid)?;
        self.section(b"TOKN", &[bytes as u64])?;
        self.count(bytes)?;
        match &mut state {
            MaybeMut::Mut(state) => {
                let Stream::Import(input) = &mut self.stream else {
                    return Err(invalid());
                };
                state.set_sampling_seed(seed);
                state.tokens.resize(count as usize, 0);
                input.read_exact(bytemuck::cast_slice_mut(&mut state.tokens))?;
            },
            MaybeMut::Const(state) => {
                check(state.acceptance == Acceptance::Closed && state.tokens.len() == count as usize)?;
                if let Stream::Export(out) = &mut self.stream {
                    out.write_all(bytemuck::cast_slice(&state.tokens))?;
                }
            },
        }
        check(state.tokens.iter().all(|&token| token < model.vocab_size as u64))?;
        match &mut state {
            MaybeMut::Mut(s) => TransformerState::snapshot(MaybeMut::Mut(&mut s.transformer_state), self, &s.tokens)?,
            MaybeMut::Const(s) => TransformerState::snapshot(MaybeMut::Const(&s.transformer_state), self, &s.tokens)?,
        }
        if state.loop_adapter.is_none() {
            let draft = match &mut state {
                MaybeMut::Mut(s) => MaybeMut::Mut(s.speculator_state.as_mut().ok_or_else(invalid)?),
                MaybeMut::Const(s) => MaybeMut::Const(s.speculator_state.as_ref().ok_or_else(invalid)?),
            };
            DraftState::snapshot(draft, self, count, capacity)?;
        }
        self.flush_transfers()?;
        self.section(b"DONE", &[self.length])?;
        if let Stream::Import(input) = &mut self.stream {
            check(input.read(&mut [0])? == 0)?;
        }
        Ok(())
    }
}

impl<B: Backend> LanguageModel<B> {
    /// Include the selected device and resolved draft shape, including overrides.
    pub fn snapshot_layout(&self) -> Option<Vec<u8>> {
        use crate::backends::common::Context;
        if B::NAME != "metal" || !cfg!(all(target_os = "macos", target_endian = "little")) {
            return None;
        }
        let context = self.engine.context.as_ref();
        serde_json::to_vec(&(
            "UZUM-1",
            // Older checkpoints contain unordered MoE sums and different prefill batches.
            "ordered-moe-2",
            shoji::traits::backend::chat_token::PREFILL_BLOCK,
            super::stream::FAST_PREFILL_BLOCK,
            B::NAME,
            context.device_name()?,
            context.device_capabilities().bits(),
            self.speculator.as_ref()?.make_shape(None)?,
        ))
        .ok()
    }

    fn snapshot<'a>(
        &'a self,
        stream: Stream<'a>,
    ) -> Snapshot<'a, B> {
        Snapshot::new(self.engine.context.as_ref(), stream)
    }

    /// Exact encoded size. Rejects a session with pending accepts without issuing GPU work.
    pub fn snapshot_len(
        &self,
        state: &LanguageModelState<B>,
    ) -> io::Result<u64> {
        let mut snapshot = self.snapshot(Stream::Size);
        snapshot.visit(self, MaybeMut::Const(state))?;
        Ok(snapshot.length)
    }

    /// Export a closed text session. Call on a blocking worker.
    pub fn write_snapshot(
        &self,
        state: &mut LanguageModelState<B>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        self.snapshot_len(state)?;
        self.snapshot(Stream::Export(out)).visit(self, MaybeMut::Const(state))
    }

    /// Restore from an authenticated, length-limited stream on a blocking worker.
    /// Discard the destination on any failure.
    pub fn read_snapshot(
        &self,
        state: &mut LanguageModelState<B>,
        input: &mut dyn Read,
    ) -> io::Result<()> {
        check(state.acceptance == Acceptance::Fresh && state.tokens.is_empty())?;
        state.acceptance = Acceptance::Pending;
        self.snapshot(Stream::Import(input)).visit(self, MaybeMut::Mut(state))?;
        state.acceptance = Acceptance::Closed;
        Ok(())
    }
}

#[cfg(all(test, backend = "metal"))]
#[path = "../../../unit/engine/language_model/snapshot_test.rs"]
mod tests;
