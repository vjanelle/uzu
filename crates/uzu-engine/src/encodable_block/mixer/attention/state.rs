use std::{any::Any, sync::Arc};

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, DeviceCapabilities, GpuBuffer, Kernels, SparseBuffer,
        gpu_types::{kv_cache_update::Copy, ring::RingParams},
        kernel::{AttentionKernel, KVCacheUpdateKernel, kv_layout::KVLayout},
    },
    encodable_block::{
        batch_topology::BatchTopology,
        convolution::CausalConvState,
        mixer::{
            Mixer, MixerState,
            attention::{Attention, LoRALayer, indexer::IndexerCache},
        },
    },
    utils::maybe_mut::MaybeMut,
};

pub const ATTENTION_SUFFIX_CAPACITY: u32 = 4096; // TODO: remove hardcoded suffix capacity

#[derive(Clone, Copy)]
pub struct KVCacheState {
    context_length: u32,
    ring_capacity: Option<u32>,
    rope_position: u32,
}

impl KVCacheState {
    pub fn new(
        context_length: u32,
        ring_capacity: Option<u32>,
    ) -> Self {
        assert!(ring_capacity != Some(0), "zero ring capacity");
        Self {
            context_length,
            ring_capacity,
            rope_position: context_length,
        }
    }

    pub fn context_length(self) -> u32 {
        self.context_length
    }

    pub fn rope_position(self) -> u32 {
        self.rope_position
    }

    pub fn prefix_len(self) -> u32 {
        self.required_prefix_len(self.context_length)
    }

    pub fn ring_params(self) -> Option<RingParams> {
        let ring_length = self.prefix_len();
        // Rows are written round-robin, so once the ring is full the oldest one is the next to be overwritten.
        self.ring_capacity.map(|capacity| RingParams {
            ring_offset: (self.context_length - ring_length) % capacity,
            ring_length,
        })
    }

    fn required_prefix_len(
        self,
        context_length: u32,
    ) -> u32 {
        self.ring_capacity.map_or(context_length, |capacity| context_length.min(capacity))
    }

    fn accept(
        &mut self,
        accepted_indices: &[u32],
        rope_advance: u32,
    ) -> Vec<Copy> {
        assert!(accepted_indices.is_sorted_by(|a, b| a < b), "unsorted accept");
        let suffix_base = self.prefix_len();
        let count = accepted_indices.len() as u32;

        let mut copies = Vec::with_capacity(accepted_indices.len());
        for (index, accepted_index) in accepted_indices.iter().copied().enumerate() {
            let source = suffix_base + accepted_index;
            let destination = self.ring_capacity.map_or(self.context_length, |capacity| self.context_length % capacity);
            // A copy is dead when a later accept in the same batch overwrites its
            // destination; emitting it would alias in a single kernel dispatch.
            let is_dead = self.ring_capacity.is_some_and(|capacity| index as u32 + capacity < count);
            if !is_dead && source != destination {
                copies.push(Copy {
                    source,
                    destination,
                });
            }
            self.context_length += 1;
        }

        self.rope_position += rope_advance;
        copies
    }
}

pub struct KVCache<B: Backend> {
    pub layout: KVLayout,
    pub k_codes: Box<dyn GpuBuffer<B>>,
    pub v_codes: Box<dyn GpuBuffer<B>>,
    pub k_scales: Box<dyn GpuBuffer<B>>,
    pub v_scales: Box<dyn GpuBuffer<B>>,
}

impl<B: Backend> KVCache<B> {
    pub fn allocate_scratch(
        layout: KVLayout,
        max_elements: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            k_codes: Box::new(command_buffer.allocate_scratch(layout.code_bytes(max_elements))?),
            v_codes: Box::new(command_buffer.allocate_scratch(layout.code_bytes(max_elements))?),
            k_scales: Box::new(command_buffer.allocate_scratch(layout.scale_bytes(max_elements))?),
            v_scales: Box::new(command_buffer.allocate_scratch(layout.scale_bytes(max_elements))?),
            layout,
        })
    }
}

pub(super) fn allocate_sparse_or_dense<B: Backend>(
    context: &B::Context,
    bytes: usize,
) -> Result<Box<dyn GpuBuffer<B>>, B::Error> {
    Ok(if context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
        Box::new(context.create_sparse_buffer(bytes)?)
    } else {
        Box::new(context.create_buffer_gpu(bytes)?)
    })
}

pub(super) fn map_sparse<B: Backend>(
    buffer: &mut dyn GpuBuffer<B>,
    bytes: usize,
) -> Result<(), B::Error> {
    match (buffer as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
        Some(sparse) => sparse.map(bytes),
        None => Ok(()),
    }
}

pub struct AttentionState<B: Backend> {
    pub(crate) lora: Option<Arc<LoRALayer<B>>>,
    pub indexer: Option<IndexerCache<B>>,
    cache: KVCacheState,
    pub kv: KVCache<B>,
    pub conv: Option<[CausalConvState<B>; 2]>,
    kv_cache_update: <B::Kernels as Kernels<B>>::KVCacheUpdateKernel,
}

impl<B: Backend> AttentionState<B> {
    pub(crate) fn snapshot(
        mut state: MaybeMut<'_, Self>,
        snapshot: &mut crate::engine::language_model::snapshot::Snapshot<'_, B>,
        count: u32,
    ) -> std::io::Result<()> {
        use crate::engine::language_model::snapshot::{
            check, field, invalid,
            tiles::{Plane, live_ranges},
            transfer::transfer_error,
        };

        // For text the RoPE position advances once per accepted token, even
        // across draft rows skipped outside the final ring window.
        let cache = KVCacheState::new(count, state.cache.ring_capacity);
        let layout = state.kv.layout;
        let rows = cache.prefix_len();
        let indexed = state.indexer.is_some();
        let offset = cache.ring_params().map_or(0, |ring| ring.ring_offset);
        snapshot.section(
            b"ATTN",
            &[
                count.into(),
                cache.rope_position().into(),
                cache.ring_capacity.unwrap_or(0).into(),
                rows.into(),
                offset.into(),
                layout.head_dim.into(),
                layout.num_kv_heads.into(),
                layout.key_alignment.into(),
                layout.backend_opaque_layout.into(),
                indexed as u64,
            ],
        )?;
        let keys = live_ranges(layout, rows, Plane::Key)?;
        let values = live_ranges(layout, rows, Plane::Value)?;
        let scales = live_ranges(layout, rows, Plane::Scale)?;
        if let MaybeMut::Mut(s) = &mut state {
            s.prepare(count, 0).map_err(transfer_error)?;
            s.cache = cache;
        }
        check(state.cache.context_length() == count && state.cache.rope_position() == count)?;
        snapshot.kv(b"KEYS", field!(state, kv.k_codes), &keys)?;
        snapshot.kv(b"VALS", field!(state, kv.v_codes), &values)?;
        snapshot.kv(b"KSCL", field!(state, kv.k_scales), &scales)?;
        snapshot.kv(b"VSCL", field!(state, kv.v_scales), &scales)?;
        if indexed {
            check(cache.ring_capacity.is_none())?;
            let indexer = match &mut state {
                MaybeMut::Const(s) => MaybeMut::Const(s.indexer.as_ref().ok_or_else(invalid)?),
                MaybeMut::Mut(s) => MaybeMut::Mut(s.indexer.as_mut().ok_or_else(invalid)?),
            };
            IndexerCache::snapshot(indexer, snapshot, count)?;
        }
        let tails = match field!(state, conv) {
            MaybeMut::Const(Some([key, value])) => [MaybeMut::Const(key), MaybeMut::Const(value)],
            MaybeMut::Mut(Some([key, value])) => [MaybeMut::Mut(key), MaybeMut::Mut(value)],
            MaybeMut::Const(None) | MaybeMut::Mut(None) => return Ok(()),
        };
        snapshot.section(b"KVCN", &[])?;
        for tail in tails {
            CausalConvState::snapshot(tail, snapshot)?;
        }
        Ok(())
    }

    // Preserve only tiles touched by the new rows. The accepted prefix stays in place.
    pub(crate) fn visit_loop_suffix(
        &mut self,
        rows: u32,
        mut visit: impl FnMut(&mut dyn GpuBuffer<B>, std::ops::Range<usize>) -> Result<(), B::Error>,
    ) -> Result<(), B::Error> {
        let layout = self.kv.layout;
        let prefix = self.cache.prefix_len();
        let start = prefix - prefix % layout.key_alignment;
        let codes = layout.code_bytes(start)..layout.code_bytes(prefix + rows);
        let scales = layout.scale_bytes(start)..layout.scale_bytes(prefix + rows);
        visit(self.kv.k_codes.as_mut(), codes.clone())?;
        visit(self.kv.v_codes.as_mut(), codes)?;
        visit(self.kv.k_scales.as_mut(), scales.clone())?;
        visit(self.kv.v_scales.as_mut(), scales)?;
        self.indexer.as_mut().unwrap().visit_draft(rows as usize, &mut visit)
    }

    pub fn cache(&self) -> KVCacheState {
        self.cache
    }

    /// Advances past `length` positions that are never read, leaving their keys and values unwritten.
    pub fn skip(
        &mut self,
        length: u32,
    ) {
        self.cache.context_length += length;
        self.cache.rope_position += length;
    }

    pub fn create_empty(
        attention: &Attention<B>,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let max_rope_length = attention.max_context_length();
        if let Some(max_context_length) = max_context_length {
            assert!(
                max_rope_length.is_none_or(|max_rope_length| max_context_length <= max_rope_length),
                "context exceeds RoPE length"
            );
        }

        let max_prefix_elements = attention.ring_capacity.unwrap_or_else(|| {
            max_context_length
                .or(max_rope_length)
                .expect("Cannot create full attention state with unlimited length for with no RoPE")
        });

        let cache = KVCacheState::new(0, attention.ring_capacity);

        let num_kv_heads = attention.num_kv_heads.unwrap();
        let head_dim = attention.head_dim;
        let layout = attention.kernel.kv_layout();
        let max_elements = max_prefix_elements + ATTENTION_SUFFIX_CAPACITY;
        let code_bytes = layout.code_bytes(max_elements);
        let scale_bytes = layout.scale_bytes(max_elements);
        let kv = KVCache {
            k_codes: allocate_sparse_or_dense(context, code_bytes)?,
            v_codes: allocate_sparse_or_dense(context, code_bytes)?,
            k_scales: allocate_sparse_or_dense(context, scale_bytes)?,
            v_scales: allocate_sparse_or_dense(context, scale_bytes)?,
            layout,
        };
        let kv_cache_update = <B::Kernels as Kernels<B>>::KVCacheUpdateKernel::new(
            context,
            head_dim,
            num_kv_heads,
            layout.backend_opaque_layout,
            false,
        )?;

        let conv = attention
            .stacked
            .as_ref()
            .map(|stacked| -> Result<_, B::Error> {
                let [key_conv, value_conv] = &stacked.convs;
                Ok([key_conv.create_state(context)?, value_conv.create_state(context)?])
            })
            .transpose()?;

        Ok(Self {
            lora: None,
            indexer: if let Some(indexer) = &attention.indexer {
                Some(IndexerCache::new(
                    &indexer.config,
                    attention.rope.as_ref().expect("sparse attention requires RoPE").kind(),
                    max_prefix_elements,
                    context,
                )?)
            } else {
                None
            },
            cache,
            kv,
            conv,
            kv_cache_update,
        })
    }
}

impl<B: Backend> MixerState<B> for AttentionState<B> {
    fn cache_bytes(&self) -> usize {
        let kv = &self.kv;
        kv.k_codes.allocated_bytes()
            + kv.v_codes.allocated_bytes()
            + kv.k_scales.allocated_bytes()
            + kv.v_scales.allocated_bytes()
            + self.indexer.as_ref().map_or(0, IndexerCache::cache_bytes)
            + self.conv.iter().flatten().map(CausalConvState::cache_bytes).sum::<usize>()
    }

    fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), B::Error> {
        assert!(suffix_length <= ATTENTION_SUFFIX_CAPACITY, "suffix exceeds capacity");

        let prefix_length = self.cache.required_prefix_len(context_length);
        let elements_required = prefix_length + suffix_length;
        let code_bytes = self.kv.layout.code_bytes(elements_required);
        let scale_bytes = self.kv.layout.scale_bytes(elements_required);
        map_sparse(self.kv.k_codes.as_mut(), code_bytes)?;
        map_sparse(self.kv.v_codes.as_mut(), code_bytes)?;
        map_sparse(self.kv.k_scales.as_mut(), scale_bytes)?;
        map_sparse(self.kv.v_scales.as_mut(), scale_bytes)?;
        if let Some(indexer) = &mut self.indexer {
            indexer.prepare(prefix_length, suffix_length)?;
        }
        Ok(())
    }

    fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        if let Some(indexer) = &mut self.indexer {
            indexer.encode_accept(self.cache.prefix_len(), accepted_indices, command_buffer);
        }
        let rope_advance = batch_dim.position_advance(accepted_indices.len() as u32);
        let copies = self.cache.accept(accepted_indices, rope_advance);
        assert!(
            copies
                .iter()
                .try_fold(0, |written, copy| (copy.source >= written).then(|| written.max(copy.destination + 1)))
                .is_some(),
            "copy reads a row an earlier copy wrote"
        );

        if !copies.is_empty() {
            // New rows are written after the ring, no overlap in copy.
            let copies_per_group = if self.cache.ring_capacity.is_some_and(|capacity| copies[0].source >= capacity) {
                4 // tuned on M5 Max
            } else {
                copies.len() as u32
            };
            self.kv_cache_update.encode(
                self.kv.k_codes.as_mut(),
                Some(self.kv.v_codes.as_mut()),
                self.kv.k_scales.as_mut(),
                Some(self.kv.v_scales.as_mut()),
                &copies,
                copies.len() as u32,
                copies_per_group,
                command_buffer,
            );
        }

        for tail in self.conv.iter_mut().flatten() {
            tail.encode_accept(batch_dim, accepted_indices, command_buffer);
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/kv_cache_state_test.rs"]
mod tests;
