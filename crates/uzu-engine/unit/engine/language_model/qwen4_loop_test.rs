use uzu_engine_macros::uzu_test;

use super::*;

#[uzu_test]
fn qwen4_loop_requires_compatible_passes_and_cache_policy() {
    let mut config = json!({
        "format":"mlx_serve_looped_qwen4_exp_v1", "num_passes":3, "core_start":12, "core_end":28,
        "hc_count":4, "hidden_size":2048, "mixer_layers":[15,19,23,27], "mixer_source":"core_exit",
        "s_hat_mode":"rms_match", "delta_rms_match":true, "loop_cd_omega":0.0, "dtype":"bfloat16",
        "tensor_count":36, "cache_policy":"commit_p1", "lora_b_param_count":0,
        "syndrome_early_exit":{"enabled":true, "formula":"4stream_hc_pairwise_unit_residual_L27",
            "tau_p1":2.536153,"tau_p2":2.607781}
    });
    let validate =
        |cfg: &serde_json::Value, passes, adaptive| check_config(cfg.to_string().as_bytes(), passes, adaptive, b"");
    assert_eq!(validate(&config, 3, true).unwrap(), Some([2.536153, 2.607781]));
    assert!(validate(&config, 3, false).is_err());
    assert!(validate(&config, 2, true).is_err());
    for (key, value) in
        [("core_start", json!(11)), ("cache_policy", json!("multi_pass")), ("loop_cd_omega", json!(0.2))]
    {
        let mut bad = config.clone();
        bad[key] = value;
        assert!(validate(&bad, 3, true).unwrap_err().contains(key));
    }
    config["syndrome_early_exit"]["tau_p1"] = json!(4.1);
    assert!(validate(&config, 3, true).unwrap_err().contains("tau_p1"));
}

#[cfg(backend = "metal")]
#[uzu_test]
fn qwen4_loop_scores_and_scale_conventions() {
    use crate::{
        backends::metal::Metal,
        tests::helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer,
        },
    };
    let ctx = create_context::<Metal>();
    let kernels = <<Metal as Backend>::Kernels as Kernels<Metal>>::qwen4_loop(&ctx).unwrap().unwrap();
    // Equal, orthogonal and cancelling directions, each with different stream magnitudes.
    let mut input = vec![bf16::ZERO; 3 * CHANNELS];
    for s in 0..4 {
        let magnitude = (s + 1) as f32;
        input[s * 2048] = bf16::from_f32(magnitude);
        input[CHANNELS + s * 2048 + s] = bf16::from_f32(magnitude);
        input[2 * CHANNELS + s * 2048] = bf16::from_f32(if s < 2 {
            magnitude
        } else {
            -magnitude
        });
    }
    let gpu = create_buffer_with_data::<Metal, _>(&ctx, &input);
    let mut cmd = ctx.create_command_buffer(None, None).unwrap();
    let mut stream = cmd.allocate_scratch(input.len() * 2).unwrap();
    cmd.encode_copy(&gpu, &mut stream);
    let mut scores = create_buffer::<Metal, f32>(&ctx, 3);
    kernels.syndrome(&stream, &mut scores, 3, &mut cmd);
    let scales = create_buffer_with_data::<Metal, _>(&ctx, &vec![1f32; CHANNELS]);
    let mut norm = cmd.allocate_scratch(input.len() * 4).unwrap();
    kernels.normalize(&stream, None, &scales, &mut norm, 3, true, &mut cmd);
    let mut out = create_buffer::<Metal, f32>(&ctx, input.len());
    cmd.encode_copy(&norm, &mut out);
    let mut fixed = cmd.allocate_scratch(input.len() * 2).unwrap();
    kernels.normalize(&stream, None, &scales, &mut fixed, 3, false, &mut cmd);
    let mut fixed_out = create_buffer::<Metal, bf16>(&ctx, input.len());
    cmd.encode_copy(&fixed, &mut fixed_out);
    submit_command_buffer(cmd);
    for (score, expected) in buffer_to_vec::<Metal, f32>(&ctx, &scores).iter().zip([0., 3., 4.]) {
        assert!((score - expected).abs() < 1e-5, "{score} vs {expected}");
    }
    let expected = (1.0f32 / 2048. + 1e-6).sqrt().recip();
    assert!((buffer_to_vec::<Metal, f32>(&ctx, &out)[0] - expected).abs() < 1e-4);
    assert_eq!(buffer_to_vec::<Metal, bf16>(&ctx, &fixed_out)[0], bf16::from_f32(2. * expected));
}

#[cfg(backend = "metal")]
#[uzu_test]
fn qwen4_loop_projection_and_gates() {
    use crate::{
        backends::metal::Metal,
        tests::helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer,
        },
    };
    let ctx = create_context::<Metal>();
    let kernels = <<Metal as Backend>::Kernels as Kernels<Metal>>::qwen4_loop(&ctx).unwrap().unwrap();
    let mut cmd = ctx.create_command_buffer(None, None).unwrap();
    let x = create_buffer_with_data::<Metal, _>(&ctx, &[vec![1f32; RANK], vec![-2f32; RANK]].concat());
    let mut input = cmd.allocate_scratch(2 * RANK * 4).unwrap();
    cmd.encode_copy(&x, &mut input);
    let len = 2 * CHANNELS;
    let mut weights = vec![bf16::ZERO; CHANNELS * RANK];
    for (i, column) in weights.chunks_mut(RANK).enumerate() {
        column[i % RANK] = bf16::from_f32(if i % 2 == 0 {
            1.
        } else {
            -1.
        });
    }
    let w = create_buffer_with_data::<Metal, _>(&ctx, &weights);
    let mut delta = cmd.allocate_scratch(len * 4).unwrap();
    kernels.project_f32(&input, &w, &mut delta, 2, RANK as u32, CHANNELS as u32, &mut cmd);
    let mut projection = create_buffer::<Metal, f32>(&ctx, len);
    cmd.encode_copy(&delta, &mut projection);

    let reference = create_buffer_with_data::<Metal, _>(&ctx, &vec![bf16::from_f32(2.); len]);
    let mut stream = cmd.allocate_scratch(len * 2).unwrap();
    cmd.encode_copy(&reference, &mut stream);
    let scales = create_buffer_with_data::<Metal, _>(&ctx, &vec![1.5f32; CHANNELS]);
    let gates = create_buffer_with_data::<Metal, _>(&ctx, &[vec![0.5f32; CHANNELS], vec![0.25; CHANNELS]].concat());
    let mut blend = |entry: bool| {
        let mut output = cmd.allocate_scratch(len * 2).unwrap();
        kernels.blend(&stream, entry.then_some(&stream), &delta, &scales, &gates, &mut output, 2, true, &mut cmd);
        let mut result = create_buffer::<Metal, bf16>(&ctx, len);
        cmd.encode_copy(&output, &mut result);
        result
    };
    let entry = blend(true);
    let mixer = blend(false);
    submit_command_buffer(cmd);

    let entry = buffer_to_vec::<Metal, bf16>(&ctx, &entry);
    let mixer = buffer_to_vec::<Metal, bf16>(&ctx, &mixer);
    for (i, &actual) in buffer_to_vec::<Metal, f32>(&ctx, &projection).iter().enumerate() {
        let expected = [1f32, -2.][i / CHANNELS] * [1., -1.][i % 2];
        assert_eq!(actual, expected);
        // Both branches match the delta to the reference RMS of 2.
        let adjustment = 0.5 * expected.signum();
        assert_eq!(entry[i].to_f32(), 2.5 + adjustment);
        assert_eq!(mixer[i].to_f32(), 1. + adjustment);
    }
}

#[cfg(backend = "metal")]
#[uzu_test]
fn qwen4_loop_prefill_tiles_and_stopped_rows() {
    use crate::{
        backends::metal::Metal,
        tests::helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer,
        },
    };
    let ctx = create_context::<Metal>();
    let kernels = <<Metal as Backend>::Kernels as Kernels<Metal>>::qwen4_loop(&ctx).unwrap().unwrap();
    let mut cmd = ctx.create_command_buffer(None, None).unwrap();
    // Include a partial tile. Dyadic values keep the CPU and GPU sums exact.
    const M: usize = 35;
    const K: usize = 256;
    const N: usize = 128;
    let x: Vec<f32> = (0..M * K).map(|i| ((i % 23) as f32 - 11.) / 16.).collect();
    let w: Vec<bf16> = (0..N * K).map(|i| bf16::from_f32(((i % 31) as f32 - 15.) / 16.)).collect();
    let input = create_buffer_with_data::<Metal, _>(&ctx, &x);
    let weights = create_buffer_with_data::<Metal, _>(&ctx, &w);
    let mut scratch = cmd.allocate_scratch(M * K * 4).unwrap();
    cmd.encode_copy(&input, &mut scratch);
    let mut product = cmd.allocate_scratch(M * N * 4).unwrap();
    kernels.project_f32(&scratch, &weights, &mut product, M as u32, K as u32, N as u32, &mut cmd);
    let mut result = create_buffer::<Metal, f32>(&ctx, M * N);
    cmd.encode_copy(&product, &mut result);

    let stopped = [0, 12, 15, 16, 34];
    let data: Vec<_> = (0..M * CHANNELS).map(|i| bf16::from_f32((i / CHANNELS + 1) as f32)).collect();
    let gpu = create_buffer_with_data::<Metal, _>(&ctx, &data);
    let mut previous = cmd.allocate_scratch(data.len() * 2).unwrap();
    cmd.encode_copy(&gpu, &mut previous);
    let mut current = cmd.allocate_scratch(data.len() * 2).unwrap();
    cmd.encode_fill(&mut current, 0);
    kernels.restore(&previous, &stopped, &mut current, &mut cmd).unwrap();
    let mut restored = create_buffer::<Metal, bf16>(&ctx, data.len());
    cmd.encode_copy(&current, &mut restored);
    submit_command_buffer(cmd);

    let output = buffer_to_vec::<Metal, f32>(&ctx, &result);
    for (i, row) in x.chunks_exact(K).enumerate() {
        for (j, col) in w.chunks_exact(K).enumerate() {
            let dot = row.iter().zip(col).map(|(a, b)| a * b.to_f32()).sum::<f32>();
            assert_eq!(output[i * N + j], dot, "row {i}, column {j}");
        }
    }
    for (i, row) in buffer_to_vec::<Metal, bf16>(&ctx, &restored).chunks_exact(CHANNELS).enumerate() {
        let expected = if stopped.contains(&(i as u32)) {
            data[i * CHANNELS]
        } else {
            bf16::ZERO
        };
        assert!(row.iter().all(|&v| v == expected), "row {i}");
    }
}
