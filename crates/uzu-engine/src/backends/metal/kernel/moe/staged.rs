use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer,
            gpu_types::moe::{MoeExpertFormat, MoeWeights},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::matmul::MetalMatmul,
            kernel::{
                MoeDownMetalKernel, MoeGateUpMetalKernel, MoeGroupExpertsMetalKernel, MoeOutputMetalKernel,
                MoePrepareInputMetalKernel, MoeRouterLogitsMetalKernel, MoeSelectExpertsMetalKernel,
                MoeSelectTreeSetMetalKernel, MoeSharedOutputMetalKernel,
                moe::{GlobalGpuBuffer, MoeIntermediates, MoeShape, ScratchBuffer},
            },
        },
    },
    data_type::DataType,
};

struct Projections {
    gate_up: MoeGateUpMetalKernel,
    down: MoeDownMetalKernel,
}

impl Projections {
    fn encode(
        &self,
        input: &ScratchBuffer,
        input_scales: Option<&ScratchBuffer>,
        weights: MoeWeights<'_, Metal>,
        tail_biting: Option<&(GlobalGpuBuffer, GlobalGpuBuffer)>,
        routes: impl BufferRef<Metal>,
        chunks: Option<&ScratchBuffer>,
        mut sync: impl BufferMut<Metal>,
        hidden_output: &mut ScratchBuffer,
        mut hidden_scales: Option<&mut ScratchBuffer>,
        expert_scores: &ScratchBuffer,
        accum: &mut ScratchBuffer,
        batch: u32,
        cb: &mut MetalCommandBufferEncoding,
    ) {
        self.gate_up.encode(
            input,
            weights,
            tail_biting.map(|(up, _)| up),
            routes,
            chunks,
            sync.reborrow(),
            input_scales,
            &mut *hidden_output,
            hidden_scales.as_deref_mut(),
            batch,
            cb,
        );
        self.down.encode(
            &*hidden_output,
            weights,
            tail_biting.map(|(_, down)| down),
            routes,
            chunks,
            sync.reborrow(),
            expert_scores,
            hidden_scales.as_deref(),
            accum,
            batch,
            cb,
        );
    }
}

pub(super) struct MoeStaged {
    chunk_size: u32,
    int8_mxu: bool,
    logits: MoeRouterLogitsMetalKernel,
    select_direct: Option<MoeSelectExpertsMetalKernel>,
    select_grouped: MoeSelectExpertsMetalKernel,
    select_tree_set: Option<MoeSelectTreeSetMetalKernel>,
    group: MoeGroupExpertsMetalKernel,
    prepare_in: Option<MoePrepareInputMetalKernel>,
    direct: Option<Projections>,
    grouped: Projections,
    finish: MoeOutputMetalKernel,
    shared_output: Option<MoeSharedOutputMetalKernel>,
}

impl MoeStaged {
    pub(super) fn new(
        context: &MetalContext,
        shape: &MoeShape,
        needs_direct: bool,
    ) -> Result<Self, MetalError> {
        let model = shape.model_dim;
        let hidden = shape.hidden_dim;
        let shared = shape.num_shared_experts;
        let routed = shape.num_routed_total_experts;
        let top_k = shape.num_routed_active_experts;
        let active = shape.num_active_experts();
        let format = shape.expert_format;
        let activation = shape.activation;
        let (gate_min, gate_max) = activation.gate_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let (up_min, up_max) = activation.up_clipping.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let matmul = MetalMatmul::best_for(context);
        let int8_mxu = matmul.is_mxu()
            && match format {
                MoeExpertFormat::MiraiM => model.is_multiple_of(64) && hidden.is_multiple_of(64),
                MoeExpertFormat::MiraiS => true,
                MoeExpertFormat::Nvfp4 => false,
            };
        let chunk_size = if matmul.is_mxu() {
            32
        } else {
            16
        };
        let fuse_shared =
            int8_mxu && format == MoeExpertFormat::MiraiM && shared == 1 && top_k > 0 && shape.mass_floor.is_none();
        let projections = |grouped| -> Result<Projections, MetalError> {
            Ok(Projections {
                gate_up: MoeGateUpMetalKernel::new(
                    context,
                    matmul,
                    model,
                    hidden,
                    shared,
                    active,
                    format,
                    int8_mxu,
                    grouped,
                    activation.act_type,
                    activation.alpha,
                    gate_min,
                    gate_max,
                    up_min,
                    up_max,
                    activation.gate_soft_cap.is_some(),
                    activation.gate_soft_cap.unwrap_or_default(),
                    activation.up_soft_cap.is_some(),
                    activation.up_soft_cap.unwrap_or_default(),
                )?,
                down: MoeDownMetalKernel::new(
                    context,
                    matmul,
                    model,
                    hidden,
                    shared,
                    active,
                    format,
                    int8_mxu,
                    grouped,
                    grouped && fuse_shared,
                )?,
            })
        };
        let needs_prepare = format == MoeExpertFormat::MiraiS || int8_mxu;
        let prepare_in =
            needs_prepare.then(|| MoePrepareInputMetalKernel::new(context, model, format, int8_mxu)).transpose()?;
        let select = |record_routes| {
            MoeSelectExpertsMetalKernel::new(
                context,
                model,
                shared,
                routed,
                top_k,
                shape.has_shared_gate,
                shape.routing_mode,
                shape.weight_scale,
                record_routes,
            )
        };
        Ok(Self {
            chunk_size,
            int8_mxu,
            logits: MoeRouterLogitsMetalKernel::new(context, matmul, model, routed, shape.has_router_bias)?,
            select_direct: needs_direct.then(|| select(false)).transpose()?,
            select_grouped: select(true)?,
            select_tree_set: shape
                .mass_floor
                .map(|mass_floor| {
                    MoeSelectTreeSetMetalKernel::new(
                        context,
                        model,
                        shared,
                        routed,
                        shape.num_routed_active_experts,
                        shape.has_shared_gate,
                        shape.weight_scale,
                        mass_floor,
                    )
                })
                .transpose()?,
            group: MoeGroupExpertsMetalKernel::new(context, shared, routed, chunk_size)?,
            prepare_in,
            direct: needs_direct.then(|| projections(false)).transpose()?,
            grouped: projections(true)?,
            finish: MoeOutputMetalKernel::new(context, model, format)?,
            shared_output: fuse_shared
                .then(|| MoeSharedOutputMetalKernel::new(context, matmul, model, hidden, active))
                .transpose()?,
        })
    }

    pub(super) fn encode(
        &self,
        shape: &MoeShape,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        tail_biting: Option<&(GlobalGpuBuffer, GlobalGpuBuffer)>,
        output: &mut ScratchBuffer,
        batch: u32,
        trie: Option<&GlobalGpuBuffer>,
        mut intermediates: MoeIntermediates<impl BufferMut<Metal>>,
        cb: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routed = shape.num_routed_total_experts;
        let active = shape.num_active_experts();
        let use_tree_set = shape.mass_floor.is_some() && trie.is_some();
        let grouped = use_tree_set
            || self.direct.is_none()
            || (batch > 1 && batch * active >= 2 * (routed + shape.num_shared_experts));

        let mut logits = cb.allocate_scratch_for_shape(&[batch, routed], DataType::F32)?;
        self.logits.encode(input, weights.router_weights, weights.router_bias, &mut logits, batch, cb);

        // StagedSync (three 64-byte cache lines: chunk_count, gate_up_queue, down_queue) + per-expert counts.
        let sync_words = 3 * 16
            + if grouped {
                routed as usize
            } else {
                0
            };
        let mut sync = cb.allocate_constant(sync_words * size_of::<u32>())?;
        sync.as_slice_mut::<u32>().fill(0);

        let mut routes = grouped.then(|| cb.allocate_scratch_for_shape(&[routed, batch], DataType::U32)).transpose()?;
        if use_tree_set {
            let scratch_floats = batch as usize * (routed + shape.num_routed_active_experts + 3) as usize;
            let mut tree_scratch = cb.allocate_scratch(scratch_floats * size_of::<f32>())?;
            self.select_tree_set.as_ref().unwrap().encode(
                input,
                weights,
                &logits,
                trie.unwrap(),
                &mut tree_scratch,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                routes.as_mut().unwrap(),
                &mut sync,
                batch,
                cb,
            );
        } else if grouped {
            self.select_grouped.encode(
                input,
                weights,
                &mut logits,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                routes.as_mut(),
                Some(&mut sync),
                batch,
                cb,
            );
        } else {
            self.select_direct.as_ref().unwrap().encode(
                input,
                weights,
                &mut logits,
                intermediates.expert_ids.reborrow(),
                &mut intermediates.expert_scores,
                None::<&mut ScratchBuffer>,
                None::<&mut ScratchBuffer>,
                batch,
                cb,
            );
        }

        // In grouped Mirai-M prefill, slot zero stays in threadgroup memory.
        let shared_output = self.shared_output.as_ref().filter(|_| grouped);
        let accum_rows = active - u32::from(shared_output.is_some());
        let mut accum = cb.allocate_scratch_for_shape(&[batch, accum_rows, shape.model_dim], DataType::F32)?;
        // Tree routing can select fewer experts than the number of slots in the ordered sum.
        if use_tree_set {
            cb.encode_fill(&mut accum, 0);
        }

        let (mut prepared, mut input_scales, mut hidden_scales);
        let (input, input_scales, mut hidden_scales) = if let Some(prepare) = &self.prepare_in {
            let group_size = if shape.expert_format == MoeExpertFormat::MiraiS {
                128
            } else {
                64
            };
            let (in_dtype, scales_pair) = if self.int8_mxu {
                input_scales =
                    cb.allocate_scratch_for_shape(&[batch, (shape.model_dim / group_size) * 2], DataType::F32)?;
                hidden_scales = cb
                    .allocate_scratch_for_shape(&[batch, active, (shape.hidden_dim / group_size) * 2], DataType::F32)?;
                (DataType::I8, Some((&mut input_scales, &mut hidden_scales)))
            } else {
                (DataType::BF16, None)
            };
            prepared = cb.allocate_scratch_for_shape(&[batch, shape.model_dim], in_dtype)?;
            let (mut in_sc, hid_sc) = match scales_pair {
                Some((i, h)) => (Some(i), Some(h)),
                None => (None, None),
            };
            prepare.encode(input, weights.up_input_signs, &mut prepared, in_sc.as_deref_mut(), batch, cb);
            (&prepared, in_sc.map(|s| &*s), hid_sc)
        } else {
            (input, None, None)
        };

        if grouped {
            let pairs = batch as usize * shape.num_routed_active_experts as usize;
            let nonempty = (routed as usize).min(pairs);
            let max_chunks = nonempty + (pairs - nonempty) / self.chunk_size as usize;
            let mut chunks = cb.allocate_scratch(max_chunks.max(1) * 3 * size_of::<u32>())?;
            self.group.encode(&mut chunks, &mut sync, batch, cb);
            self.grouped.encode(
                input,
                input_scales,
                weights,
                tail_biting,
                routes.as_ref().unwrap(),
                Some(&chunks),
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales.as_deref_mut(),
                &intermediates.expert_scores,
                &mut accum,
                batch,
                cb,
            );
        } else {
            self.direct.as_ref().unwrap().encode(
                input,
                input_scales,
                weights,
                tail_biting,
                intermediates.expert_ids.as_ref(),
                None,
                &mut sync,
                &mut intermediates.hidden_output,
                hidden_scales.as_deref_mut(),
                &intermediates.expert_scores,
                &mut accum,
                batch,
                cb,
            );
        }
        if let Some(finish) = shared_output {
            finish.encode(
                &intermediates.hidden_output,
                weights,
                hidden_scales.as_deref().unwrap(),
                &intermediates.expert_scores,
                &accum,
                output,
                batch,
                cb,
            );
        } else {
            self.finish.encode(&accum, weights, output, batch, active, cb);
        }
        Ok(())
    }
}
