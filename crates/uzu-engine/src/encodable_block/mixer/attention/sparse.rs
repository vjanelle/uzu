use super::{Attention, AttentionEncodeError, AttentionState, Indexer};
use crate::{
    backends::common::{Backend, BufferRef, kernel::attention::KeyBlocks},
    encodable_block::batch_topology::BatchTopology,
};

impl<B: Backend> Attention<B> {
    // Both paths update the indexer cache. Only full attention needs ranked blocks.
    pub(super) fn encode_indexer(
        &self,
        indexer: &Indexer<B>,
        qkvg: impl BufferRef<B>,
        batch_dim: &BatchTopology<B>,
        state: &mut AttentionState<B>,
        rank_queries: bool,
        command_buffer: &mut B::Encoder,
    ) -> Result<Option<KeyBlocks<B::ScratchBuffer>>, AttentionEncodeError<B>> {
        let cache = state.cache();
        let indexer_offset = ((self.num_q_heads + 2 * self.num_groups) * self.head_dim) as usize;
        indexer
            .encode(
                state.indexer.as_mut().expect("missing indexer state"),
                qkvg.subrange(indexer_offset * self.data_type.size_in_bytes()..),
                self.projection_dim,
                self.rope.as_ref().unwrap(),
                batch_dim,
                cache,
                rank_queries,
                command_buffer,
            )
            .map_err(AttentionEncodeError::Backend)
    }

    /// Keep both caches current. The caller accepts these rows with the other layers.
    pub(crate) fn encode_sparse_cache(
        &self,
        hidden: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        state: &mut AttentionState<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), AttentionEncodeError<B>> {
        assert!(self.stacked.is_none() && self.num_kv_heads.is_some() && batch_dim.is_flat());
        let qkvg = self.encode_qkvg(state.lora.as_deref(), hidden, batch_dim.size(), command_buffer)?;
        self.encode_indexer(self.indexer.as_ref().unwrap(), &qkvg, batch_dim, state, false, command_buffer)?;
        let key_offset = (self.num_q_heads * self.head_dim) as usize * self.data_type.size_in_bytes();
        self.prepare_projected_kv(
            (&qkvg).subrange(key_offset..),
            self.projection_dim,
            batch_dim,
            None,
            state,
            command_buffer,
        );
        Ok(())
    }
}
