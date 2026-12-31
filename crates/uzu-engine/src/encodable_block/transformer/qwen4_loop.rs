use std::{any::Any, mem, sync::Arc};

use super::{AttentionState, Transformer, TransformerEncodeError, TransformerPass, TransformerState};
use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
        Context,
    },
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::delta_net::DeltaNetState,
        residual::{GatedResidualStream, ResidualEncodeError},
    },
    engine::language_model::qwen4_loop::{END, MIXERS, Qwen4Loop, START, WIDTH},
    utils::{
        maybe_mut::MaybeMut,
        timestamps::{TimestampSender, record, wait},
    },
};

impl<B: Backend> Transformer<B> {
    pub(crate) fn extend_loop_state(
        &self,
        state: &mut TransformerState<B>,
        adapter: &Qwen4Loop<B>,
        capacity: Option<u32>,
        context: &B::Context,
    ) -> Result<(), B::Error> {
        if adapter.thresholds.is_none() {
            let mut states = mem::take(&mut state.states).into_vec();
            for _ in 1..adapter.passes {
                for layer in &self.layers[START..END] {
                    states.push(layer.create_empty_state(capacity, context)?);
                }
            }
            state.states = states.into_boxed_slice();
        }
        Ok(())
    }

    /// Run the prelude and core. The caller resumes the ordinary schedule at layer 28.
    pub(crate) async fn encode_loop(
        &self,
        mut pass: TransformerPass<B>,
        topology: &BatchTopology<B>,
        state: &mut TransformerState<B>,
        adapter: &Qwen4Loop<B>,
        counts: &mut [u64; 3],
        pool: &Arc<B::AllocationPool>,
        timestamps: Option<&TimestampSender>,
        cmd: &mut B::Encoder,
    ) -> Result<TransformerPass<B>, TransformerEncodeError<B>> {
        let backend = TransformerEncodeError::Backend;
        let rows = topology.size();
        pass.capture_hidden = false;
        pass = self.encode_steps(pass, START, None, topology, Some(state), cmd)?;
        let stream = pass.stream.downcast_mut::<GatedResidualStream<B>>();
        adapter.flush(stream, rows, cmd);
        let mut anchor = cmd.allocate_scratch(stream.stream.size()).map_err(backend)?;
        cmd.encode_copy(&stream.stream, &mut anchor);

        // The adaptive adapter commits only the first pass. Copy recurrent inputs
        // before the first update. Attention writes only unaccepted suffix rows.
        let mut inputs: Vec<_> = (START..END).map(|_| None).collect();
        if adapter.thresholds.is_some() {
            for (input, layer) in inputs.iter_mut().zip(&state.states[START..END]) {
                if let Some(delta) = (layer.mixer.as_ref() as &dyn Any).downcast_ref::<DeltaNetState<B>>() {
                    *input = Some(delta.loop_input(cmd).map_err(backend)?);
                }
            }
        }
        pass = self.encode_steps(pass, END, None, topology, Some(state), cmd)?;
        let mut active = vec![true; rows as usize];
        let mut remaining = rows as u64;
        for p in 1..adapter.passes {
            let stream = pass.stream.downcast_mut::<GatedResidualStream<B>>();
            adapter.flush(stream, rows, cmd);
            if let Some(thresholds) = adapter.thresholds {
                let scores = adapter.scores(&stream.stream, rows, cmd).map_err(backend)?;
                let next =
                    cmd.context().create_command_buffer(Some("Qwen4 loop"), Some(pool.clone())).map_err(backend)?;
                let pending = mem::replace(cmd, record(next, timestamps)).end_encoding().submit();
                // Follow the stream scheduler: yield during prefill, but keep the
                // low-latency Metal completion path for each decode decision.
                let pending = if rows > 1 {
                    pending.yield_while_waiting()
                } else {
                    pending
                };
                wait(pending, timestamps).await.map_err(backend)?;
                let values = cmd.context().copyout::<f32>(&scores).await.map_err(backend)?;
                for (enabled, value) in active.iter_mut().zip(values) {
                    *enabled &= value > thresholds[p - 1];
                }
                let continuing = active.iter().filter(|&&v| v).count() as u64;
                counts[p - 1] += remaining - continuing;
                remaining = continuing;
                if remaining == 0 {
                    break;
                }
            }
            let next = adapter
                .project(None, p, &stream.stream, &anchor, rows, cmd)
                .map_err(ResidualEncodeError::LinearEncode)?;
            let previous = mem::replace(&mut stream.stream, next);
            for lid in START..END {
                if let Ok(i) = MIXERS.binary_search(&lid) {
                    let stream = pass.stream.downcast_mut::<GatedResidualStream<B>>();
                    adapter.flush(stream, rows, cmd);
                    stream.stream = adapter
                        .project(Some(i), p, &previous, &stream.stream, rows, cmd)
                        .map_err(ResidualEncodeError::LinearEncode)?;
                }
                let index = if adapter.thresholds.is_some() {
                    lid
                } else {
                    self.layers.len() + (p - 1) * WIDTH + lid - START
                };
                let layer = &mut state.states[index];
                let mut saved = Vec::new();
                if adapter.thresholds.is_some() {
                    let mixer = layer.mixer.as_mut() as &mut dyn Any;
                    if let Some(delta) = mixer.downcast_mut::<DeltaNetState<B>>() {
                        let input = &mut inputs[lid - START];
                        let scratch = if p + 1 == adapter.passes {
                            input.take().unwrap()
                        } else {
                            let mut copy = |src: &B::ScratchBuffer| {
                                let mut dst = cmd.allocate_scratch(src.size()).map_err(backend)?;
                                cmd.encode_copy(src, &mut dst);
                                Ok::<_, TransformerEncodeError<B>>(dst)
                            };
                            let [conv, ssm] = input.as_ref().unwrap();
                            [copy(conv)?, copy(ssm)?]
                        };
                        delta.set_loop_input(scratch);
                    } else {
                        let attention = mixer.downcast_mut::<AttentionState<B>>().unwrap();
                        attention
                            .visit_loop_suffix(rows, |buf, range| {
                                let mut data = cmd.allocate_scratch(range.len())?;
                                cmd.encode_copy((&*buf).subrange(range), &mut data);
                                saved.push(data);
                                Ok(())
                            })
                            .map_err(backend)?;
                    }
                }
                pass.stream =
                    self.layers[lid].encode(pass.stream, None, topology, Some((MaybeMut::Mut(layer), None)), cmd)?;
                if !saved.is_empty() {
                    let attention = (layer.mixer.as_mut() as &mut dyn Any).downcast_mut::<AttentionState<B>>().unwrap();
                    let mut data = saved.iter();
                    attention
                        .visit_loop_suffix(rows, |buf, range| {
                            cmd.encode_copy(data.next().unwrap(), buf.subrange_mut(range));
                            Ok(())
                        })
                        .map_err(backend)?;
                }
            }
            // A row which has stopped must keep its selected exit, even when
            // other rows in this prefill chunk require another pass.
            if remaining < rows as u64 {
                let stream = pass.stream.downcast_mut::<GatedResidualStream<B>>();
                adapter.flush(stream, rows, cmd);
                let stopped: Vec<_> = (0..rows).filter(|&i| !active[i as usize]).collect();
                adapter.kernels.restore(&previous, &stopped, &mut stream.stream, cmd).map_err(backend)?;
            }
        }
        counts[adapter.passes - 1] += remaining;
        Ok(pass)
    }
}
