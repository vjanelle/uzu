//! Qwen4-35B-A3B Open-Channel adapters. The base decoder owns all 40 layers.
//! Fixed passes own independent caches. Adaptive passes commit only the first pass.
use std::{
    path::Path,
    sync::{Arc, Weak},
};

use half::bf16;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    LanguageModel,
    adapter_file::{AdapterTensors, object, read_file},
};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        kernel::{
            GatedResidualWriteKernel,
            gated_residual::Qwen4LoopKernels,
            matmul::{MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput},
        },
    },
    data_type::DataType,
    encodable_block::{linear::LinearEncodeError, residual::GatedResidualStream},
};

pub(crate) const START: usize = 12;
pub(crate) const END: usize = 28;
pub(crate) const WIDTH: usize = END - START;
pub(crate) const MIXERS: [usize; 4] = [15, 19, 23, 27];
const CHANNELS: usize = 4 * 2048;
const RANK: usize = 128;

struct Projection<B: Backend> {
    scales: B::GlobalGpuBuffer,
    down: B::GlobalGpuBuffer,
    up: B::GlobalGpuBuffer,
    gates: Vec<B::GlobalGpuBuffer>,
}

pub struct Qwen4Loop<B: Backend> {
    pub(super) owner: Weak<tokenizers::Tokenizer>,
    digest: [u8; 32],
    pub(crate) passes: usize,
    pub(crate) thresholds: Option<[f32; 2]>,
    entry: Projection<B>,
    mixers: Vec<Projection<B>>,
    write: <B::Kernels as Kernels<B>>::GatedResidualWriteKernel,
    pub(crate) kernels: Box<dyn Qwen4LoopKernels<B>>,
    matmul: <B::Kernels as Kernels<B>>::MatmulKernel,
}

fn check_config(
    bytes: &[u8],
    passes: usize,
    adaptive: bool,
    weights: &[u8],
) -> Result<Option<[f32; 2]>, String> {
    if !matches!(passes, 2 | 3) {
        return Err("A Qwen4 loop requires two or three passes".into());
    }
    let config = object(bytes, false)?;
    let expected = json!({
        "format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": passes,
        "core_start": START, "core_end": END, "hc_count": 4, "hidden_size": 2048,
        "mixer_layers": MIXERS, "mixer_source": "core_exit", "s_hat_mode": "rms_match",
        "delta_rms_match": true, "loop_cd_omega": 0.0, "dtype": "bfloat16"
    });
    let specific = if adaptive {
        json!({"tensor_count": 36, "cache_policy": "commit_p1", "lora_b_param_count": 0})
    } else {
        json!({
            "sushi_compat": false, "coda_lora_layers": 0, "gate_lora_rank": 0, "coda_gate_lora_rank": 0,
            "has_dflash_bridges": false, "tensor_count": 16 + 19 * (passes - 1),
            "sha256": format!("{:x}", Sha256::digest(weights))
        })
    };
    for (key, value) in expected.as_object().unwrap().iter().chain(specific.as_object().unwrap()) {
        if config.get(key) != Some(value) {
            return Err(format!("Invalid loop adapter field {key}. Expected {value}"));
        }
    }
    if adaptive {
        let gate = config.get("syndrome_early_exit").ok_or("Missing adaptive thresholds")?;
        if gate["enabled"] != true || gate["formula"] != "4stream_hc_pairwise_unit_residual_L27" || passes != 3 {
            return Err("Unsupported adaptive exit rule".into());
        }
        let tau = |key: &str| {
            gate[key]
                .as_f64()
                .filter(|t| (0.0..=4.0).contains(t))
                .map(|t| t as f32)
                .ok_or_else(|| format!("Invalid {key}"))
        };
        Ok(Some([tau("tau_p1")?, tau("tau_p2")?]))
    } else if config.contains_key("syndrome_early_exit") || config.contains_key("cache_policy") {
        Err("Expected a fixed-pass adapter".into())
    } else {
        Ok(None)
    }
}

impl<B: Backend> LanguageModel<B> {
    /// Load a Rapid-MLX adaptive bundle (None) or a fixed bundle (Some(2) or Some(3)).
    /// A fixed bundle can also be under mlx/default_tN or default_tN.
    pub fn load_qwen4_loop(
        &self,
        root: &Path,
        fixed_passes: Option<usize>,
    ) -> Result<Arc<Qwen4Loop<B>>, String> {
        self.qwen4_compatibility.clone()?;
        if !self.loop_compatible {
            return Err("Expected a Qwen4 decoder without extra core state".into());
        }
        let adaptive = fixed_passes.is_none();
        let passes = fixed_passes.unwrap_or(3);
        let context = self.engine.context.as_ref();
        let kernels =
            B::Kernels::qwen4_loop(context).map_err(|e| e.to_string())?.ok_or("Looped Qwen4 requires Metal")?;
        let name = format!("default_t{passes}");
        let path = if adaptive || root.join("loop_adapter_mlx.json").is_file() {
            root.to_owned()
        } else {
            [root.join(&name), root.join("mlx").join(name)]
                .into_iter()
                .find(|p| p.join("loop_adapter_mlx.json").is_file())
                .ok_or_else(|| format!("Missing T{passes} loop adapter in {}", root.display()))?
        };
        let config = read_file(&path.join("loop_adapter_mlx.json"), 64 * 1024)?;
        let data = read_file(&path.join("loop_adapter_mlx.safetensors"), 26 * 1024 * 1024)?;
        let thresholds = check_config(&config, passes, adaptive, &data)?;
        let mut tensors = AdapterTensors::new(&data)?;
        let entry = Projection::<B>::load(context, &mut tensors, passes, adaptive, None)?;
        let mixers = MIXERS
            .into_iter()
            .map(|layer| Projection::<B>::load(context, &mut tensors, passes, adaptive, Some(layer)))
            .collect::<Result<_, _>>()?;
        tensors.finish()?;
        let mut hash = blake3::Hasher::new();
        hash.update(b"uzu-qwen4-loop-v1");
        hash.update(&config);
        hash.update(&data);
        Ok(Arc::new(Qwen4Loop {
            owner: Arc::downgrade(&self.tokenizer),
            digest: *hash.finalize().as_bytes(),
            passes,
            thresholds,
            entry,
            mixers,
            kernels,
            write: <B::Kernels as Kernels<B>>::GatedResidualWriteKernel::new(context, 2048, 4)
                .map_err(|e| e.to_string())?,
            matmul: <B::Kernels as Kernels<B>>::MatmulKernel::new(
                context,
                DataType::BF16,
                DataType::BF16,
                DataType::BF16,
            )
            .map_err(|e| e.to_string())?,
        }))
    }
}

impl<B: Backend> Projection<B> {
    fn load(
        context: &B::Context,
        tensors: &mut AdapterTensors<'_>,
        passes: usize,
        adaptive: bool,
        mixer: Option<usize>,
    ) -> Result<Self, String> {
        let upload = |bytes: &[u8]| {
            let mut gpu = context.create_buffer_cpu_gpu(bytes.len()).map_err(|e| e.to_string())?;
            gpu.copyin(bytes);
            gpu.handoff().map_err(|e| e.to_string())
        };
        let (prefix, stem, input) = match mixer {
            Some(lid) => (format!("mixer.{lid}"), "mix", CHANNELS),
            None => ("workspace_entry".to_owned(), "entry", 2 * CHANNELS),
        };
        let mut vector = |name: &str| {
            let bytes = tensors.take(name, [4, 2048], "F32")?;
            if bytes.as_chunks::<4>().0.iter().any(|v| !f32::from_le_bytes(*v).is_finite()) {
                return Err(format!("Nonfinite value in {name}"));
            }
            Ok(bytes)
        };
        let scales = if mixer.is_some() {
            upload(vector(&format!("{prefix}.norm.weight"))?)?
        } else {
            upload(&[vector("workspace_entry.norm_s.weight")?, vector("workspace_entry.norm_a.weight")?].concat())?
        };
        let mut gates = Vec::new();
        for p in 1..passes {
            let key = format!("pass.{p}.{prefix}");
            // The MLX export stores both the raw and folded gate values. Use the folded pair.
            let first = if mixer.is_some() {
                if !adaptive {
                    vector(&format!("{key}.one_plus_dkappa"))?;
                }
                vector(&format!("{key}.one_plus_dkappa_tanh"))?
            } else {
                vector(&format!("{key}.gs_tanh"))?
            };
            let gate = if mixer.is_some() {
                "gamma"
            } else {
                "gm"
            };
            if !adaptive {
                vector(&format!("{key}.{gate}"))?;
            }
            let second = vector(&format!("{key}.{gate}_tanh"))?;
            gates.push(upload(&[first, second].concat())?);
        }
        // Transpose once at load time for the Metal GEMV and GEMM paths.
        let mut matrix = |suffix: &str, rows: usize, cols: usize| {
            let name = format!("{prefix}.{stem}_{suffix}_t");
            let bytes = tensors.take(&name, [rows, cols], "BF16")?;
            let mut transposed = vec![bf16::ZERO; rows * cols];
            for (i, v) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let x = bf16::from_le_bytes(*v);
                if !x.is_finite() {
                    return Err(format!("Nonfinite value in {name}"));
                }
                transposed[i % cols * rows + i / cols] = x;
            }
            upload(bytemuck::cast_slice(&transposed))
        };
        Ok(Self {
            scales,
            gates,
            down: matrix("a", input, RANK)?,
            up: matrix("b", RANK, CHANNELS)?,
        })
    }
}

impl<B: Backend> Qwen4Loop<B> {
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    fn multiply(
        &self,
        x: &B::ScratchBuffer,
        weights: &B::GlobalGpuBuffer,
        rows: u32,
        k: u32,
        n: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let mut output =
            cmd.allocate_scratch_for_shape(&[rows, n], self.projection_type()).map_err(LinearEncodeError::Backend)?;
        if self.thresholds.is_some() {
            self.kernels.project_f32(x, weights, &mut output, rows, k, n, cmd);
            return Ok(output);
        }
        self.matmul
            .encode(
                MatmulArguments {
                    a: MatmulA::full_precision(x),
                    b: MatmulB::full_precision(weights),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput::new(&mut output, MatmulDOps::none()),
                    gather: None::<MatmulGather<&B::ScratchBuffer>>,
                    m: rows,
                    k,
                    n,
                },
                cmd,
            )
            .map_err(LinearEncodeError::Matmul)?;
        Ok(output)
    }

    fn projection_type(&self) -> DataType {
        if self.thresholds.is_some() {
            DataType::F32
        } else {
            DataType::BF16
        }
    }

    pub(crate) fn flush(
        &self,
        stream: &mut GatedResidualStream<B>,
        rows: u32,
        cmd: &mut B::Encoder,
    ) {
        stream.flush(&self.write, rows, cmd);
    }

    pub(crate) fn scores(
        &self,
        stream: &B::ScratchBuffer,
        rows: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::GlobalGpuBuffer, B::Error> {
        let mut scores = cmd.context().create_buffer_gpu(rows as usize * 4)?;
        self.kernels.syndrome(stream, &mut scores, rows, cmd);
        Ok(scores)
    }

    pub(crate) fn project(
        &self,
        mixer: Option<usize>,
        pass: usize,
        previous: &B::ScratchBuffer,
        reference: &B::ScratchBuffer,
        rows: u32,
        cmd: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let entry = mixer.is_none();
        let projection = mixer.map_or(&self.entry, |i| &self.mixers[i]);
        let width = if entry {
            2 * CHANNELS
        } else {
            CHANNELS
        } as u32;
        let mut input = cmd
            .allocate_scratch_for_shape(&[rows, width], self.projection_type())
            .map_err(LinearEncodeError::Backend)?;
        self.kernels.normalize(
            previous,
            entry.then_some(reference),
            &projection.scales,
            &mut input,
            rows,
            self.thresholds.is_some(),
            cmd,
        );
        let low = self.multiply(&input, &projection.down, rows, width, RANK as u32, cmd)?;
        drop(input);
        let delta = self.multiply(&low, &projection.up, rows, RANK as u32, CHANNELS as u32, cmd)?;
        let mut output = cmd
            .allocate_scratch_for_shape(&[rows, CHANNELS as u32], DataType::BF16)
            .map_err(LinearEncodeError::Backend)?;
        self.kernels.blend(
            reference,
            entry.then_some(previous),
            &delta,
            &projection.scales,
            &projection.gates[pass - 1],
            &mut output,
            rows,
            self.thresholds.is_some(),
            cmd,
        );
        Ok(output)
    }
}

#[cfg(test)]
#[path = "../../../unit/engine/language_model/qwen4_loop_test.rs"]
mod tests;
