use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::{read_tensors, validate_config};

#[uzu_test]
fn lora_rejects_unsupported_metadata() {
    let valid = json!({
        "peft_type":"LORA", "task_type":"CAUSAL_LM", "base_model_name_or_path":"Qwen/Qwen4-35B-A3B",
        "r":32, "lora_alpha":64, "bias":"none", "target_modules":["k_proj","v_proj","o_proj","q_proj"]
    });
    validate_config(valid.to_string().as_bytes()).unwrap();
    for (field, value) in [
        ("peft_type", json!("LOHA")),
        ("base_model_name_or_path", json!("Qwen/Other")),
        ("r", json!(16)),
        ("lora_alpha", json!(32)),
        ("use_rslora", json!(true)),
        ("use_dora", json!(true)),
        ("fan_in_fan_out", json!(true)),
        ("rank_pattern", json!({"q_proj":16})),
        ("target_modules", json!(["q_proj", "q_proj", "k_proj", "o_proj"])),
        ("modules_to_save", json!(["lm_head"])),
        ("lora_bias", json!(true)),
        ("future_variant", json!(true)),
    ] {
        let mut invalid = valid.clone();
        invalid[field] = value;
        let error = validate_config(invalid.to_string().as_bytes()).unwrap_err();
        assert!(error.contains(field), "{error}");
    }
}

fn file(
    header: serde_json::Value,
    data: &[u8],
) -> Vec<u8> {
    raw_file(&header.to_string(), data)
}

fn raw_file(
    header: &str,
    data: &[u8],
) -> Vec<u8> {
    [(header.len() as u64).to_le_bytes().as_slice(), header.as_bytes(), data].concat()
}

fn check_invalid_descriptor(descriptor: &str) {
    let key = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight";
    let header = format!(r#"{{"{key}":{descriptor}}}"#);
    let error = read_tensors(&raw_file(&header, &vec![0; 32 * 2048 * 4])).unwrap_err();
    assert!(error.contains(key), "{error}");
}

#[uzu_test]
fn lora_rejects_duplicate_descriptor_fields() {
    check_invalid_descriptor(r#"{"dtype":"F16","dtype":"F32","shape":[32,2048],"data_offsets":[0,262144]}"#);
}

#[uzu_test]
fn lora_rejects_array_descriptor() {
    check_invalid_descriptor(r#"[[32,2048],"F32",[0,262144]]"#);
}

#[uzu_test]
fn lora_names_the_tensor_that_overflows_bf16_after_scaling() {
    let a = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight";
    let b = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight";
    let start = 32 * 2048 * 4;
    let mut data = vec![0; start + 8192 * 32 * 4];
    let header = json!({
        (a):{"dtype":"F32","shape":[32,2048],"data_offsets":[0,start]},
        (b):{"dtype":"F32","shape":[8192,32],"data_offsets":[start,data.len()]}
    });
    // The scaled value fits in FP32, but rounds to infinity in BF16.
    data[start..start + 4].copy_from_slice(&(f32::MAX / 2.0).to_le_bytes());
    let error = read_tensors(&file(header, &data)).unwrap_err();
    assert!(error.contains(b) && error.contains("BF16"), "{error}");
}

#[uzu_test]
fn lora_rejects_incomplete_and_invalid_tensors() {
    let key = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight";
    let data = vec![0; 32 * 2048 * 4];
    let header = json!({(key):{"dtype":"F32","shape":[32,2048],"data_offsets":[0,data.len()]}});
    let error = |header, data: &[u8]| read_tensors(&file(header, data)).err().unwrap();
    assert!(error(header.clone(), &data).contains("q_proj.lora_B"));
    for (field, value) in [("shape", json!([2048, 32])), ("dtype", json!("BF16")), ("data_offsets", json!([1, 4]))] {
        let mut invalid = header.clone();
        invalid[key][field] = value;
        assert!(error(invalid, &data).contains(key));
    }
    let mut data = data;
    data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(error(header.clone(), &data).contains(key));
    assert!(error(header, &[]).contains(key));
    assert!(read_tensors(&u64::MAX.to_le_bytes()).is_err());
}

#[cfg(backend = "metal")]
mod metal {
    use std::path::PathBuf;

    use futures::executor::block_on;
    use half::bf16;
    use uzu_engine_macros::uzu_test;

    use crate::{
        backends::{
            common::{
                Backend, BufferRef, CommandBufferEncoding, Context,
                kernel::{ActivationTransform, matmul::MatmulA},
            },
            metal::Metal,
        },
        data_type::DataType,
        encodable_block::{
            linear::{Linear, LinearEncodeError, LinearInput},
            mixer::attention::LoRALayer,
        },
        engine::Engine,
        tests::helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, create_sign_buffer,
            submit_command_buffer,
        },
    };

    // The base projection can transform its input in place. Make any late read fail.
    struct DestructiveBase(<Metal as Backend>::GlobalGpuBuffer);

    impl Linear<Metal> for DestructiveBase {
        fn encode_input(
            &self,
            input: LinearInput<Metal>,
            _: u32,
            cmd: &mut <<Metal as Backend>::CommandBuffer as crate::backends::common::CommandBuffer<Metal>>::Encoding,
        ) -> Result<<Metal as Backend>::ScratchBuffer, LinearEncodeError<Metal>> {
            let MatmulA::FullPrecision {
                mut values,
                ..
            } = input
            else {
                unreachable!()
            };
            cmd.encode_fill(&mut values, 0);
            let mut result = cmd.allocate_scratch((&self.0).size()).unwrap();
            cmd.encode_copy(&self.0, &mut result);
            Ok(result)
        }
    }

    fn samples(
        count: usize,
        mut seed: u32,
    ) -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 2147483648.0
            })
            .collect()
    }

    fn reference(
        pair: &[Vec<f32>; 2],
        x: &[bf16],
    ) -> Vec<f32> {
        let ax: Vec<f32> =
            pair[0].chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(w, x)| w * x.to_f32()).sum()).collect();
        pair[1].chunks_exact(32).map(|row| 2.0 * row.iter().zip(&ax).map(|(w, x)| w * x).sum::<f32>()).collect()
    }

    #[uzu_test]
    fn lora_matches_fp32_reference_with_and_without_rotation() {
        let ctx = create_context::<Metal>();
        let weights = [(2048, 8192, 1), (2048, 512, 3), (2048, 512, 5), (4096, 2048, 7)]
            .map(|(k, n, seed)| [samples(k * 32, seed), samples(n * 32, seed + 1)]);
        let converted = weights.each_ref().map(|[a, b]| {
            [super::super::bf16_weights(a.iter().copied(), "A"), super::super::bf16_weights(b.iter().copied(), "B")]
        });
        let layer =
            LoRALayer::<Metal>::new(&ctx, converted.each_ref().map(|p| p.each_ref().map(Vec::as_slice))).unwrap();
        let signs = create_sign_buffer::<Metal>(
            &ctx,
            &(0..2048)
                .map(|i| {
                    if i % 3 == 1 {
                        -1
                    } else {
                        1
                    }
                })
                .collect::<Vec<_>>(),
        );
        let rotate = ActivationTransform::<Metal>::input_rht(&ctx, DataType::BF16, 32, true).unwrap();
        for rows in [1usize, 9] {
            for (projection, k, n, rotated) in
                [(&layer.qkvg, 2048, 9856, false), (&layer.qkvg, 2048, 9856, true), (&layer.out, 4096, 2048, false)]
            {
                let input: Vec<_> = samples(rows * k, 11).into_iter().map(bf16::from_f32).collect();
                let baseline: Vec<_> = samples(rows * n, 12).into_iter().map(|x| bf16::from_f32(x * 64.0)).collect();
                let base = DestructiveBase(create_buffer_with_data::<Metal, _>(&ctx, &baseline));
                let mut cmd = ctx.create_command_buffer(None, None).unwrap();
                let source = create_buffer_with_data::<Metal, _>(&ctx, &input);
                let mut scratch = cmd.allocate_scratch(input.len() * 2).unwrap();
                cmd.encode_copy(&source, &mut scratch);
                if rotated {
                    rotate.encode_fp_in_place(&mut scratch, Some(&signs), None, rows as u32, k as u32, &mut cmd);
                }
                let output =
                    projection.encode(&base, scratch, rows as u32, rotated.then_some(&signs), &mut cmd).unwrap();
                let mut result = create_buffer::<Metal, bf16>(&ctx, rows * n);
                cmd.encode_copy((&output).subrange(..rows * n * 2), &mut result);
                submit_command_buffer(cmd);
                let result = buffer_to_vec::<Metal, bf16>(&ctx, &result);
                let mut worst = 0.0f32;
                for ((x, base), output) in
                    input.chunks_exact(k).zip(baseline.chunks_exact(n)).zip(result.chunks_exact(n))
                {
                    let correction = if k == 2048 {
                        assert_eq!(&output[5120..5760], &base[5120..5760]);
                        let query = reference(&weights[0], x);
                        let mut expected = Vec::new();
                        for head in query.chunks_exact(512) {
                            expected.extend_from_slice(&head[..256]);
                        }
                        expected.extend(reference(&weights[1], x));
                        expected.extend(reference(&weights[2], x));
                        expected.resize(5760, 0.);
                        for head in query.chunks_exact(512) {
                            expected.extend_from_slice(&head[256..]);
                        }
                        expected
                    } else {
                        reference(&weights[3], x)
                    };
                    let segments: &[(usize, usize)] = if k == 2048 {
                        &[(0, 4096), (4096, 4608), (4608, 5120), (5760, 9856)]
                    } else {
                        &[(0, 2048)]
                    };
                    for &(start, end) in segments {
                        let mut error = 0.0;
                        let mut norm = 0.0;
                        for i in start..end {
                            error += (output[i].to_f32() - base[i].to_f32() - correction[i]).powi(2);
                            norm += correction[i].powi(2);
                        }
                        let relative = (error / norm).sqrt();
                        assert!(relative < 0.015, "rows={rows}, n={n}, rotated={rotated}, relative={relative}");
                        worst = worst.max(relative);
                    }
                }
                println!("rows={rows}, n={n}, rotated={rotated}, worst relative L2={worst:.6}");
            }
        }
    }

    #[uzu_test]
    #[ignore]
    fn lora_loads_both_harness_adapters() {
        let engine = block_on(Engine::<Metal>::new()).unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let cache = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu");
        let model_dir = cache.join("models/trymirai/Qwen4-35B-A3B-M");
        let mut config: crate::config::model::language_model::LanguageModelConfig =
            serde_json::from_slice(&std::fs::read(model_dir.join("config.json")).unwrap()).unwrap();
        let decoder = &mut config.decoder_config;
        super::super::check_model(decoder).unwrap();
        decoder.transformer_config.layer_configs.swap(38, 39);
        assert!(super::super::check_model(decoder).is_err());
        let model = runtime.block_on(engine.load_language_model(&model_dir)).unwrap();
        let pi = model.load_lora(&cache.join("adapters/qwen4-pi")).unwrap();
        let hermes = model.load_lora(&cache.join("adapters/qwen4-hermes")).unwrap();
        assert_ne!(pi.digest(), hermes.digest());
        for index in 0..40 {
            for adapter in [&pi, &hermes] {
                assert_eq!(adapter.layer(index).is_some(), index % 4 == 3);
            }
        }
    }
}
