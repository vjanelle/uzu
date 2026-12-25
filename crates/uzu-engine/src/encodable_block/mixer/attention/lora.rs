use half::bf16;

use super::Attention;
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        kernel::{
            ActivationTransform, TensorAddScaleKernel,
            matmul::{MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput},
        },
    },
    data_type::DataType,
    encodable_block::linear::{Linear, LinearEncodeError},
};

pub(crate) struct LoRALayer<B: Backend> {
    pub(crate) qkvg: Projection<B>,
    pub(crate) out: Projection<B>,
}

pub(crate) struct Projection<B: Backend> {
    a: B::GlobalGpuBuffer,
    b: B::GlobalGpuBuffer,
    input: u32,
    rank: u32,
    output: u32,
    inverse: ActivationTransform<B>,
    matmul: <B::Kernels as Kernels<B>>::MatmulKernel,
    add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
}

impl<B: Backend> LoRALayer<B> {
    pub(crate) fn new(
        context: &B::Context,
        [[qa, qb], [ka, kb], [va, vb], [oa, ob]]: [[&[f32]; 2]; 4],
    ) -> Result<Self, LinearEncodeError<B>> {
        // Stack the three A matrices. Each output row uses one 32-column block of B.
        // PEFT interleaves Q and gate within each 256-channel head. The indexer has zero correction.
        let a = [qa, ka, va].concat();
        let mut b = vec![0.0; 9856 * 96];
        for (row, src) in qb.chunks_exact(32).enumerate() {
            let head = row / 512;
            let offset = if row % 512 < 256 {
                0
            } else {
                5760
            };
            let start = (offset + head * 256 + row % 256) * 96;
            b[start..start + 32].copy_from_slice(src);
        }
        for (matrix, offset, col) in [(kb, 4096, 32), (vb, 4608, 64)] {
            for (row, src) in matrix.chunks_exact(32).enumerate() {
                let start = (offset + row) * 96 + col;
                b[start..start + 32].copy_from_slice(src);
            }
        }
        Ok(Self {
            qkvg: Projection::new(context, &a, &b, 2048, 96, 9856)?,
            out: Projection::new(context, oa, ob, 4096, 32, 2048)?,
        })
    }
}

impl<B: Backend> Projection<B> {
    fn new(
        context: &B::Context,
        a: &[f32],
        b: &[f32],
        input: u32,
        rank: u32,
        output: u32,
    ) -> Result<Self, LinearEncodeError<B>> {
        // Metal GEMM uses BF16 operands. Fold alpha/rank (64/32) into B once.
        let upload = |values: &[f32], scale: f32| {
            let data: Vec<_> = values.iter().map(|x| bf16::from_f32(x * scale)).collect();
            if data.iter().any(|x| !x.is_finite()) {
                return Err(LinearEncodeError::UnsupportedInput("LoRA weights exceed BF16 range"));
            }
            let mut buffer =
                context.create_buffer_cpu_gpu(size_of_val(data.as_slice())).map_err(LinearEncodeError::Backend)?;
            buffer.copyin(&data);
            buffer.handoff().map_err(LinearEncodeError::Backend)
        };
        Ok(Self {
            a: upload(a, 1.0)?,
            b: upload(b, 2.0)?,
            input,
            rank,
            output,
            inverse: ActivationTransform::output_rht(context, DataType::BF16, None, 32, false)
                .map_err(LinearEncodeError::Backend)?,
            matmul: <B::Kernels as Kernels<B>>::MatmulKernel::new(
                context,
                DataType::BF16,
                DataType::BF16,
                DataType::BF16,
            )
            .map_err(LinearEncodeError::Matmul)?,
            add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, DataType::BF16, true, true)
                .map_err(LinearEncodeError::Backend)?,
        })
    }

    fn multiply(
        &self,
        x: &B::ScratchBuffer,
        weights: &B::GlobalGpuBuffer,
        m: u32,
        k: u32,
        n: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let mut output = cmd.allocate_scratch_for_shape(&[m, n], DataType::BF16).map_err(LinearEncodeError::Backend)?;
        self.matmul
            .encode(
                MatmulArguments {
                    a: MatmulA::full_precision(x),
                    b: MatmulB::full_precision(weights),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput::new(&mut output, MatmulDOps::none()),
                    gather: None::<MatmulGather<&B::ScratchBuffer>>,
                    m,
                    k,
                    n,
                },
                cmd,
            )
            .map_err(LinearEncodeError::Matmul)?;
        Ok(output)
    }

    pub(crate) fn encode(
        &self,
        base: &dyn Linear<B>,
        input: B::ScratchBuffer,
        rows: u32,
        signs: Option<&B::GlobalGpuBuffer>,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        // The gated residual can supply H32(Dx). Recover D H32(H32(Dx)) on a separate buffer.
        let original = if let Some(signs) = signs {
            let mut restored = cmd
                .allocate_scratch_for_shape(&[rows, self.input], DataType::BF16)
                .map_err(LinearEncodeError::Backend)?;
            self.inverse.encode_fp(&input, &mut restored, Some(signs), rows, self.input, cmd);
            Some(restored)
        } else {
            None
        };
        let ax = self.multiply(original.as_ref().unwrap_or(&input), &self.a, rows, self.input, self.rank, cmd)?;
        drop(original);
        let correction = self.multiply(&ax, &self.b, rows, self.rank, self.output, cmd)?;
        drop(ax);
        // The base projection can rotate its input in place. Its output is in the original basis.
        let mut result = base.encode(input, rows, cmd)?;
        let count = rows * self.output;
        self.add.encode(None::<&B::ScratchBuffer>, Some(&correction), &mut result, count, count, 1.0, cmd);
        Ok(result)
    }
}

impl<B: Backend> Attention<B> {
    pub(super) fn encode_qkvg(
        &self,
        layer: Option<&LoRALayer<B>>,
        input: B::ScratchBuffer,
        rows: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        match layer {
            Some(layer) => {
                layer.qkvg.encode(self.projection.as_ref(), input, rows, self.input_rht_signs.as_deref(), cmd)
            },
            None => self.projection.encode(input, rows, cmd),
        }
    }

    pub(super) fn encode_out(
        &self,
        layer: Option<&LoRALayer<B>>,
        input: B::ScratchBuffer,
        rows: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        match layer {
            Some(layer) => layer.out.encode(self.out_projection.as_ref(), input, rows, None, cmd),
            None => self.out_projection.encode(input, rows, cmd),
        }
    }
}
