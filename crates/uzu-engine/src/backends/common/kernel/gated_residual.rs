use crate::backends::common::{
    Backend, BufferMut, BufferRef,
    gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
};

pub struct GatedResidualPendingWrite<G, U> {
    pub write_gates: G,
    pub update: U,
}

pub trait GatedResidualReadKernel<B: Backend>: Sized + Send + Sync {
    fn new(
        context: &B::Context,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, B::Error>;

    fn prepare_weights(
        &self,
        _down_weights: &mut B::GlobalGpuBuffer,
        _up_weights: &mut B::GlobalGpuBuffer,
        _context: &B::Context,
    ) -> impl Future<Output = Result<(), B::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        stream: impl BufferMut<B>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<B>, impl BufferRef<B>>>,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, B>,
        output: &mut B::ScratchBuffer,
        write_gates: Option<&mut B::ScratchBuffer>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}

pub trait Qwen4LoopKernels<B: Backend>: Send + Sync {
    fn syndrome(
        &self,
        stream: &B::ScratchBuffer,
        result: &mut B::GlobalGpuBuffer,
        rows: u32,
        cmd: &mut B::Encoder,
    );
    fn restore(
        &self,
        previous: &B::ScratchBuffer,
        stopped: &[u32],
        stream: &mut B::ScratchBuffer,
        cmd: &mut B::Encoder,
    ) -> Result<(), B::Error>;
    fn project_f32(
        &self,
        input: &B::ScratchBuffer,
        weights: &B::GlobalGpuBuffer,
        output: &mut B::ScratchBuffer,
        rows: u32,
        k: u32,
        n: u32,
        cmd: &mut B::Encoder,
    );
    fn normalize(
        &self,
        previous: &B::ScratchBuffer,
        anchor: Option<&B::ScratchBuffer>,
        scales: &B::GlobalGpuBuffer,
        output: &mut B::ScratchBuffer,
        rows: u32,
        adaptive: bool,
        cmd: &mut B::Encoder,
    );
    fn blend(
        &self,
        reference: &B::ScratchBuffer,
        previous: Option<&B::ScratchBuffer>,
        delta: &B::ScratchBuffer,
        scales: &B::GlobalGpuBuffer,
        gates: &B::GlobalGpuBuffer,
        output: &mut B::ScratchBuffer,
        rows: u32,
        adaptive: bool,
        cmd: &mut B::Encoder,
    );
}
