use super::{
    Snapshot, Stream,
    tiles::{Plane, live_ranges},
};
use crate::{
    backends::{
        common::{BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        metal::Metal,
    },
    encodable_block::batch_topology::BatchTopology,
    engine::{
        Engine,
        language_model::{
            LanguageModel,
            state::LanguageModelState,
            stream::{LanguageModelInput, LanguageModelStream, SamplingMethod},
            tests::kl_divergence,
        },
    },
    tests::path::get_test_model_path,
};
use futures::executor::block_on;
use half::bf16;
use tokio::runtime::Runtime;
use uzu_engine_macros::uzu_test;

fn turn(
    runtime: &Runtime,
    model: &LanguageModel<Metal>,
    state: &mut LanguageModelState<Metal>,
    prompt: &[u64],
) -> Vec<u64> {
    let mut options = model.default_stream_options();
    options.sampling_method = SamplingMethod::Greedy;
    runtime.block_on(async {
        let mut stream =
            LanguageModelStream::new_scheduled(model, &[LanguageModelInput::Tokens(prompt)], state, options, || false)
                .await
                .unwrap()
                .unwrap();
        let mut ids = Vec::new();
        for _ in 0..4 {
            ids.push(stream.generate().await.unwrap().unwrap());
        }
        stream.close().await.unwrap();
        ids
    })
}

// Leave a real unaccepted batch behind for the pending-accept test.
fn next_logits(
    model: &LanguageModel<Metal>,
    state: &mut LanguageModelState<Metal>,
) -> Vec<bf16> {
    let context = &model.engine.context;
    let mut commands = context.create_command_buffer(None, None).unwrap();
    let continuation = model.tokenizer().encode("The quick brown", false).unwrap();
    let tokens = continuation.get_ids();
    assert_eq!(tokens.len(), 3);
    let dim = BatchTopology::flat(3);
    let transformer = &mut state.transformer_state;
    transformer.prepare(transformer.context_length(), 3).unwrap();
    model.decoder.prepare_ngram_rows(transformer, tokens, None).unwrap();
    let ids = commands.allocate_constant_from_slice(tokens).unwrap();
    let pass = model.decoder.begin(&ids, &dim, Some((0..3).into()), &mut commands).unwrap();
    let output = model.decoder.finish(pass, &dim, transformer, &mut commands).unwrap();
    let size = model.vocab_size * 3 * size_of::<bf16>();
    let mut readback = context.create_buffer_gpu(size).unwrap();
    commands.encode_copy((&output.logits.unwrap()).subrange(..size), &mut readback);
    drop(ids);
    block_on(commands.end_encoding().submit().wait_until_completed()).unwrap();
    block_on(context.copyout(&readback)).unwrap()
}

#[uzu_test]
#[ignore]
fn snapshot_restores_accepted_state() {
    check_accepted_state(4099, 6144);
}

#[uzu_test]
#[ignore]
fn snapshot_restores_84k_accepted_state() {
    check_accepted_state(84_003, 86_016);
}

fn check_accepted_state(
    prompt_len: usize,
    capacity: u32,
) {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let mut original = model.create_empty_state(Some(capacity), 42).unwrap();
    // Scheduled batches skip early draft rows, wrap the 2048-row ring and leave a three-key index tail.
    let encode = |text: &str| {
        model.tokenizer().encode(text, false).unwrap().get_ids().iter().map(|&t| u64::from(t)).collect::<Vec<_>>()
    };
    let line = encode("The quick brown fox jumps over the lazy dog.\n");
    let prompt = line.iter().copied().cycle().take(prompt_len).collect::<Vec<_>>();
    turn(&runtime, &model, &mut original, &prompt);
    let mut restored = model.create_empty_state(Some(capacity), 0).unwrap();
    let predicted = model.snapshot_len(&original).unwrap();
    let mut data = Vec::with_capacity(predicted as usize);
    model.write_snapshot(&mut original, &mut data).unwrap();
    let written = data.len() as u64;
    assert_eq!(written, predicted);
    model.read_snapshot(&mut restored, &mut data.as_slice()).unwrap();
    assert_eq!(restored.tokens(), original.tokens());
    assert_eq!(restored.prng.seed(), 42);
    let mut second = Vec::with_capacity(data.len());
    model.write_snapshot(&mut restored, &mut second).unwrap();
    assert!(second == data, "Restored model state differs from accepted state");
    drop(second);
    drop(data);
    for input in [encode("\nThe quick brown"), encode("\nThe quick brown fox")] {
        let greedy_after_ram = turn(&runtime, &model, &mut original, &input);
        let greedy_after_restore = turn(&runtime, &model, &mut restored, &input);
        assert_eq!(greedy_after_restore, greedy_after_ram);
    }
    drop(restored);
    // Compare the next-token distributions from exactly the same accepted turn.
    // Independent MoE runs can diverge internally even with the same greedy IDs.
    let mut resumed = model.create_empty_state(Some(capacity), 0).unwrap();
    let mut data = Vec::with_capacity(model.snapshot_len(&original).unwrap() as usize);
    model.write_snapshot(&mut original, &mut data).unwrap();
    model.read_snapshot(&mut resumed, &mut data.as_slice()).unwrap();
    let reference = next_logits(&model, &mut original);
    let actual = next_logits(&model, &mut resumed);
    let divergences = reference
        .chunks_exact(model.vocab_size)
        .zip(actual.chunks_exact(model.vocab_size))
        .map(|(left, right)| kl_divergence(left, right))
        .collect::<Vec<_>>();
    let mean_kl = divergences.iter().sum::<f64>() / divergences.len() as f64;
    let max_kl = divergences.iter().copied().fold(0.0, f64::max);
    println!("{prompt_len} prompt tokens, KL mean {mean_kl:.6}, max {max_kl:.6}");
    assert!(mean_kl < 0.005 && max_kl < 0.025);
}

#[uzu_test]
#[ignore]
fn snapshot_rejects_invalid_layout() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let fresh = |capacity| model.create_empty_state(Some(capacity), 42).unwrap();
    let mut state = fresh(512);
    turn(&runtime, &model, &mut state, &[101, 102, 103]);
    let mut data = Vec::new();
    model.write_snapshot(&mut state, &mut data).unwrap();
    assert!(model.read_snapshot(&mut state, &mut data.as_slice()).is_err());
    let bad_layout = model.read_snapshot(&mut fresh(513), &mut data.as_slice());
    let truncated = model.read_snapshot(&mut fresh(512), &mut &data[..data.len() - 1]);
    data.push(0);
    assert!(model.read_snapshot(&mut fresh(512), &mut data.as_slice()).is_err());
    next_logits(&model, &mut state);
    let pending_accept = model.snapshot_len(&state);
    assert!(bad_layout.is_err() && truncated.is_err() && pending_accept.is_err());
}

impl<'a> Snapshot<'a, Metal> {
    pub(crate) fn test_export(
        context: &'a <Metal as crate::backends::common::Backend>::Context,
        out: &'a mut Vec<u8>,
    ) -> Self {
        Self::new(context, Stream::Export(out))
    }
}

#[uzu_test]
fn snapshot_batches_fields_across_staging_boundary() {
    use crate::{
        backends::cpu::Cpu,
        tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context},
        utils::maybe_mut::MaybeMut,
    };

    let context = create_context::<Cpu>();
    let bytes = vec![0x5au8; super::transfer::STAGING + 5];
    let payload = create_buffer_with_data::<Cpu, u8>(&context, &bytes);
    let small = create_buffer_with_data::<Cpu, u8>(&context, &[10, 20, 30, 40, 50, 60]);
    let spans = [0..2, 4..6];
    let mut encoded = Vec::new();
    {
        let mut export = Snapshot::<Cpu>::new(&context, Stream::Export(&mut encoded));
        export.ranges(b"TEST", MaybeMut::Const(&small), &spans).unwrap();
        export.full(b"BODY", MaybeMut::Const(&payload)).unwrap();
        export.ranges(b"TAIL", MaybeMut::Const(&small), &spans).unwrap();
        export.flush_transfers().unwrap();
    }
    let mut expected = Vec::new();
    for (tag, data) in [(b"TEST", &[10, 20, 50, 60][..]), (b"BODY", &bytes[..]), (b"TAIL", &[10, 20, 50, 60][..])] {
        expected.extend_from_slice(tag);
        expected.extend_from_slice(&(data.len() as u64).to_le_bytes());
        expected.extend_from_slice(data);
    }
    assert!(encoded == expected, "batched export changed the wire format");

    let mut first = create_buffer_with_data::<Cpu, u8>(&context, &[0; 6]);
    let mut last = create_buffer_with_data::<Cpu, u8>(&context, &[0; 6]);
    let mut body = context.create_buffer_gpu(bytes.len()).unwrap();
    let mut input = encoded.as_slice();
    let mut import = Snapshot::<Cpu>::new(&context, Stream::Import(&mut input));
    import.ranges(b"TEST", MaybeMut::Mut(&mut first), &spans).unwrap();
    import.full(b"BODY", MaybeMut::Mut(&mut body)).unwrap();
    import.ranges(b"TAIL", MaybeMut::Mut(&mut last), &spans).unwrap();
    import.flush_transfers().unwrap();
    drop(import);
    assert!(input.is_empty());
    assert!(buffer_to_vec::<Cpu, u8>(&context, &body) == bytes);
    for buffer in [&first, &last] {
        assert_eq!(buffer_to_vec::<Cpu, u8>(&context, buffer), [10, 20, 0, 0, 50, 60]);
    }
}

#[uzu_test]
#[ignore]
fn scheduled_prefill_preserves_state_while_decode_is_active() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    assert!(model.decoder.has_ngram_embeddings() && model.speculator.is_some());
    // Two full blocks exercise skipped and retained draft rows. The partial
    // sampling block also yields and must resume without changing the logits.
    let prompt = (0..5635).map(|i| 100 + i % 71).collect::<Vec<u64>>();
    let run = || {
        let mut state = model.create_empty_state(Some(6144), 42).unwrap();
        let ids = turn(&runtime, &model, &mut state, &prompt);
        let mut bytes = Vec::new();
        model.write_snapshot(&mut state, &mut bytes).unwrap();
        (ids, bytes)
    };
    let (solo, reference) = run();
    let _active = model.batcher.decode_pass();
    let (concurrent, actual) = run();
    assert_eq!(concurrent, solo);
    assert!(actual == reference, "yielding to decode changed the accepted model state");
}

#[uzu_test]
#[ignore]
fn scheduled_checkpoint_matches_prompt_without_generation() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let mut full = model.create_empty_state(Some(6144), 42).unwrap();
    let mut checkpoint = model.create_empty_state(Some(6144), 42).unwrap();
    // Early blocks cross the sparse ranking threshold before the draft window starts.
    let prompt = (0..5123).map(|i| 100 + i % 71).collect::<Vec<u64>>();
    runtime.block_on(async {
        let mut stream = LanguageModelStream::new_scheduled(
            &model,
            &prompt.chunks(512).map(LanguageModelInput::Tokens).collect::<Vec<_>>(),
            &mut full,
            model.default_stream_options(),
            || false,
        )
        .await
        .unwrap()
        .unwrap();
        stream.close().await.unwrap();
        assert!(LanguageModelStream::prefill_checkpoint(&model, &prompt, &mut checkpoint, &|| false).await.unwrap());
    });
    // Separate calls retain every draft tap and compute the full last layer.
    // Compare the same target batches with and without the cache-only path.
    let mut reference = model.create_empty_state(Some(6144), 42).unwrap();
    for chunk in prompt.chunks(512) {
        assert!(
            runtime
                .block_on(LanguageModelStream::prefill_checkpoint(&model, chunk, &mut reference, &|| false))
                .unwrap()
        );
    }
    assert_eq!(checkpoint.tokens(), prompt);
    assert_eq!(model.snapshot_len(&checkpoint).unwrap(), model.snapshot_len(&full).unwrap());
    let suffix = [223, 199, 167];
    let expected = turn(&runtime, &model, &mut reference, &suffix);
    assert_eq!(turn(&runtime, &model, &mut full, &suffix), expected);
    assert_eq!(turn(&runtime, &model, &mut checkpoint, &suffix), expected);
    let baseline = next_logits(&model, &mut reference);
    let actual = next_logits(&model, &mut checkpoint);
    assert_eq!(baseline.len(), actual.len());
    for (row, (left, right)) in
        baseline.chunks_exact(model.vocab_size).zip(actual.chunks_exact(model.vocab_size)).enumerate()
    {
        assert!(kl_divergence(left, right) < 0.005, "cache-only logits diverged at row {row}");
    }
}

// Have the actual Metal kernel mark live keys. An inverse layout bug will
// emit a sentinel byte or change the number of exported bytes.
#[uzu_test]
fn snapshot_excludes_padding_and_rejected_rows() {
    use crate::{
        backends::common::{
            Backend, Kernels,
            gpu_types::kv_cache_update::Copy,
            kernel::{KVCacheUpdateKernel, kv_layout::KVLayout},
        },
        tests::helpers::{create_buffer_with_data, create_context, submit_command_buffer},
        utils::maybe_mut::MaybeMut,
    };
    let context = create_context::<Metal>();
    for (dim, heads) in [(128, 8), (256, 2)] {
        for format in [0, 1] {
            let layout = KVLayout::new(dim, heads, 32, format);
            let update = <<Metal as Backend>::Kernels as Kernels<Metal>>::KVCacheUpdateKernel::new(
                &context, dim, heads, format, false,
            )
            .unwrap();
            let marked = |bytes| {
                let mut data = vec![0xa5u8; bytes];
                data[..bytes / 2].fill(0x11);
                create_buffer_with_data::<Metal, u8>(&context, &data)
            };
            let mut keys = marked(layout.code_bytes(64));
            let mut values = marked(layout.code_bytes(64));
            let mut scales = marked(layout.scale_bytes(64));
            let mut v_scales = marked(layout.scale_bytes(64));
            for tail in [1, 2, 3, 17, 31, 32] {
                let mut commands = context.create_command_buffer(None, None).unwrap();
                let copies = (0..tail)
                    .map(|source| Copy {
                        source,
                        destination: source + 32,
                    })
                    .collect::<Vec<_>>();
                update.encode(
                    &mut keys,
                    Some(&mut values),
                    &mut scales,
                    Some(&mut v_scales),
                    &copies,
                    tail,
                    4, // The source and destination rows do not overlap.
                    &mut commands,
                );
                submit_command_buffer(commands);
                let rows = 32 + tail;
                for (plane, buffer, stride) in
                    [(Plane::Key, &keys, dim), (Plane::Value, &values, dim), (Plane::Scale, &scales, 2)]
                {
                    let ranges = live_ranges(layout, rows, plane).unwrap();
                    let mut encoded = Vec::new();
                    let mut snapshot = Snapshot::test_export(&context, &mut encoded);
                    snapshot.ranges(b"TEST", MaybeMut::Const(buffer), &ranges).unwrap();
                    snapshot.flush_transfers().unwrap();
                    drop(snapshot);
                    let payload = &encoded[12..];
                    assert_eq!(payload.len(), (rows * heads * stride) as usize);
                    assert!(payload.iter().all(|&v| v == 0x11));
                }
            }
        }
    }
}

#[uzu_test]
#[ignore]
fn lora_snapshot_requires_the_same_adapter() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let adapters = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters");
    let pi = model.load_lora(&adapters.join("qwen4-pi")).unwrap();
    let hermes_adapter = model.load_lora(&adapters.join("qwen4-hermes")).unwrap();
    let fresh = |adapter| model.create_empty_state_with_lora(Some(512), 42, adapter).unwrap();
    let mut original = fresh(Some(pi.as_ref()));
    let mut hermes = fresh(Some(hermes_adapter.as_ref()));
    let mut base = model.create_empty_state(Some(512), 42).unwrap();
    let prompt = [101, 102, 103];
    turn(&runtime, &model, &mut original, &prompt);
    let mut pi_bytes = Vec::new();
    model.write_snapshot(&mut original, &mut pi_bytes).unwrap();
    assert_eq!(model.snapshot_len(&original).unwrap(), pi_bytes.len() as u64);
    assert!(model.read_snapshot(&mut hermes, &mut pi_bytes.as_slice()).is_err());
    assert!(hermes.tokens().is_empty());
    assert!(model.read_snapshot(&mut fresh(None), &mut pi_bytes.as_slice()).is_err());

    turn(&runtime, &model, &mut base, &prompt);
    let mut base_bytes = Vec::new();
    model.write_snapshot(&mut base, &mut base_bytes).unwrap();
    assert_eq!(base_bytes[4..12], 1u64.to_le_bytes());
    assert!(model.read_snapshot(&mut fresh(Some(pi.as_ref())), &mut base_bytes.as_slice()).is_err());
    model.read_snapshot(&mut fresh(None), &mut base_bytes.as_slice()).unwrap();

    let mut reset = fresh(Some(pi.as_ref()));
    model.read_snapshot(&mut reset, &mut pi_bytes.as_slice()).unwrap();
    assert_eq!(original.tokens(), reset.tokens());
    assert!(next_logits(&model, &mut original) == next_logits(&model, &mut reset));
}

#[uzu_test]
#[ignore]
fn lora_mixed_batch_matches_isolated_logits() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let adapters = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters");
    let pi = model.load_lora(&adapters.join("qwen4-pi")).unwrap();
    let hermes = model.load_lora(&adapters.join("qwen4-hermes")).unwrap();
    let context = &engine.context;
    assert!(model.decoder.supports_decode_batch());
    let selections = [None, Some(pi.as_ref()), Some(hermes.as_ref())];
    // Replay the same prefill, decode and verification sizes as scheduled_decode_matches_isolated_logits.
    let run = |adapters: &[Option<&crate::engine::language_model::LoRA<Metal>>], batch: bool| {
        let mut states = adapters
            .iter()
            .map(|&adapter| model.create_empty_state_with_lora(Some(512), 42, adapter).unwrap().transformer_state)
            .collect::<Vec<_>>();
        let mut logits = vec![Vec::<bf16>::new(); states.len()];
        for tokens in [&[10u32, 43, 66][..], &[13][..], &[12, 13, 24, 35, 46, 57, 68, 79][..], &[31][..]] {
            let mut commands = context.create_command_buffer(None, None).unwrap();
            let dim = BatchTopology::flat(tokens.len() as u32);
            let mut passes = Vec::new();
            let mut outputs = Vec::new();
            for state in &mut states {
                state.prepare(state.context_length(), dim.size()).unwrap();
                model.decoder.prepare_ngram_rows(state, tokens, None).unwrap();
                let ids = commands.allocate_constant_from_slice(tokens).unwrap();
                let pass = model.decoder.begin(&ids, &dim, Some((0..dim.size()).into()), &mut commands).unwrap();
                if batch {
                    let pass = model.decoder.encode_batch_prefix(pass, &dim, state, &mut commands).unwrap();
                    passes.push((pass, &dim, state));
                } else {
                    outputs.push(model.decoder.finish(pass, &dim, state, &mut commands).unwrap());
                }
            }
            if batch {
                outputs = model.decoder.finish_batch(passes, &mut commands).unwrap();
            }
            assert_eq!(outputs.len(), states.len());
            let mut readbacks = Vec::new();
            for (state, output) in states.iter_mut().zip(outputs) {
                state.encode_accept(&dim, &(0..dim.size()).collect::<Vec<_>>(), &mut commands).unwrap();
                let size = tokens.len() * model.vocab_size * size_of::<bf16>();
                let mut readback = context.create_buffer_gpu(size).unwrap();
                commands.encode_copy((&output.logits.unwrap()).subrange(..size), &mut readback);
                readbacks.push(readback);
            }
            block_on(commands.end_encoding().submit().wait_until_completed()).unwrap();
            for (lane, buf) in logits.iter_mut().zip(readbacks) {
                lane.extend(block_on(context.copyout::<bf16>(&buf)).unwrap());
            }
        }
        logits
    };
    let isolated = run(&selections, false);
    let mixed = run(&selections, true);
    let mut shifted = selections;
    shifted.rotate_right(1);
    let mut reordered = run(&shifted, true);
    reordered.rotate_left(1);
    assert!(mixed == reordered, "lane order changed the adapter logits");
    let mean_kl = |a: &[bf16], b: &[bf16]| {
        assert_eq!(a.len(), b.len());
        a.chunks_exact(model.vocab_size)
            .zip(b.chunks_exact(model.vocab_size))
            .map(|(left, right)| kl_divergence(left, right))
            .sum::<f64>()
            / (a.len() / model.vocab_size) as f64
    };
    // Rotating lanes preserves the rows per expert. A homogeneous batch can change these counts.
    let mut total = 0.;
    let mut scores = [[0.; 3]; 3];
    // Keep the initial three prefill rows and one decode row visible separately.
    let prefix = 4 * model.vocab_size;
    let mut prefix_total = 0.;
    let mut prefix_scores = [[0.; 3]; 3];
    for (index, &adapter) in selections.iter().enumerate() {
        let control = run(&[adapter; 3], true);
        scores[index] = std::array::from_fn(|lane| mean_kl(&control[index], &mixed[lane]));
        prefix_scores[index] = std::array::from_fn(|lane| mean_kl(&control[index][..prefix], &mixed[lane][..prefix]));
        let prefix_kl = mean_kl(&isolated[index][..prefix], &mixed[index][..prefix]);
        println!(
            "First four rows, lane {index}, isolated vs mixed KL {prefix_kl:.6}, control vs mixed KL {:?}",
            prefix_scores[index]
        );
        assert!(prefix_kl.is_finite());
        prefix_total += prefix_kl;
        let divergence = mean_kl(&isolated[index], &mixed[index]);
        println!(
            "Lane {index}, isolated vs mixed KL {divergence:.6}, isolated vs homogeneous KL {:.6}, control vs mixed KL {:?}",
            mean_kl(&isolated[index], &control[index]),
            scores[index]
        );
        assert!(divergence < 0.025, "lane {index} diverged from isolated inference");
        total += divergence;
        for other in 0..index {
            assert!(isolated[index] != isolated[other] && mixed[index] != mixed[other]);
        }
    }
    for lane in 0..selections.len() {
        for other in 0..selections.len() {
            if lane != other {
                assert!(scores[lane][lane] < scores[other][lane], "lane {lane} matched control {other}");
                assert!(
                    prefix_scores[lane][lane] < prefix_scores[other][lane],
                    "first four rows of lane {lane} matched control {other}"
                );
            }
        }
    }
    let mean = total / selections.len() as f64;
    println!("First four rows, mixed and isolated mean KL {:.6}", prefix_total / selections.len() as f64);
    println!("Mixed and isolated mean KL {mean:.6}");
}

#[uzu_test]
#[ignore]
fn lora_cache_only_matches_full_attention() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let path = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters/qwen4-pi");
    let pi = model.load_lora(&path).unwrap();
    let context = &engine.context;
    let run = |cache_only| {
        let mut state = model.create_empty_state_with_lora(Some(512), 42, Some(&pi)).unwrap();
        let transformer = &mut state.transformer_state;
        let tokens = [10u32, 43, 66, 13];
        let dim = BatchTopology::flat(4);
        let mut commands = context.create_command_buffer(None, None).unwrap();
        transformer.prepare(0, dim.size()).unwrap();
        model.decoder.prepare_ngram_rows(transformer, &tokens, None).unwrap();
        let ids = commands.allocate_constant_from_slice(&tokens).unwrap();
        let mut pass = model.decoder.begin(&ids, &dim, None, &mut commands).unwrap();
        if cache_only {
            pass.skip_hidden_features();
        }
        model.decoder.finish(pass, &dim, transformer, &mut commands).unwrap();
        transformer.encode_accept(&dim, &[0, 1, 2, 3], &mut commands).unwrap();
        drop(ids);
        block_on(commands.end_encoding().submit().wait_until_completed()).unwrap();
        next_logits(&model, &mut state)
    };
    assert!(run(true) == run(false), "cache-only attention changed the next logits");
}

#[uzu_test]
#[ignore]
fn qwen4_loop_inference_and_restore() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let cache = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters");
    let prompt = model
        .tokenizer()
        .encode("The capital of France is", false)
        .unwrap()
        .get_ids()
        .iter()
        .map(|&id| id as u64)
        .collect::<Vec<_>>();
    for fixed in [None, Some(2), Some(3)] {
        let path = cache.join(if fixed.is_none() {
            "qwen4-adaptive"
        } else {
            "qwen4-loop"
        });
        let adapter = model.load_qwen4_loop(&path, fixed).unwrap();
        let fresh = || model.create_empty_state_with_loop(Some(1024), 42, adapter.clone()).unwrap();
        let mut state = fresh();
        let tokens = turn(&runtime, &model, &mut state, &prompt);
        let text = model.tokenizer().decode(&tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), false).unwrap();
        println!("loop={fixed:?}, output={text:?}, passes={:?}", state.loop_counts());
        assert_eq!(state.loop_counts().iter().sum::<u64>(), state.tokens().len() as u64);
        if let Some(n) = fixed {
            assert_eq!(state.loop_counts()[n - 1], state.tokens().len() as u64);
        }
        let mut data = Vec::new();
        model.write_snapshot(&mut state, &mut data).unwrap();
        let mut base = model.create_empty_state(Some(1024), 42).unwrap();
        assert!(model.read_snapshot(&mut base, &mut data.as_slice()).is_err());
        let mut restored = fresh();
        model.read_snapshot(&mut restored, &mut data.as_slice()).unwrap();
        assert_eq!(turn(&runtime, &model, &mut state, &prompt), turn(&runtime, &model, &mut restored, &prompt));
    }
}

#[uzu_test]
#[ignore]
fn qwen4_loop_commits_only_first_pass() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let cache = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters/qwen4-adaptive");
    let mut adapter = model.load_qwen4_loop(&cache, None).unwrap();
    let mut snapshot = |threshold| {
        // Force either immediate exit or full depth with exactly the same inputs and weights.
        std::sync::Arc::get_mut(&mut adapter).unwrap().thresholds = Some([threshold; 2]);
        let mut state = model.create_empty_state_with_loop(Some(1024), 42, adapter.clone()).unwrap();
        for chunk in [&[101u64; 35][..], &[102; 7][..], &[103][..]] {
            assert!(
                runtime
                    .block_on(LanguageModelStream::prefill_checkpoint(&model, chunk, &mut state, &|| false))
                    .unwrap()
            );
        }
        let mut data = Vec::new();
        model.write_snapshot(&mut state, &mut data).unwrap();
        (data, state.loop_counts())
    };
    let (short, one) = snapshot(4.);
    let (deep, three) = snapshot(0.);
    assert_eq!(one, [43, 0, 0]);
    assert_eq!(three, [0, 0, 43]);
    let coda = [b"MIXR".as_slice(), &28u64.to_le_bytes()].concat();
    let end = short.windows(coda.len()).position(|w| w == coda).unwrap();
    assert!(short[..end] == deep[..end], "Extra passes changed the first-pass state");
    assert!(short[end..] != deep[end..], "Extra passes did not affect the coda");
}

#[uzu_test]
#[ignore]
fn qwen4_loop_shared_suffix_matches_solo() {
    let runtime = Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let root = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/uzu/adapters");
    let adapters = [
        model.load_qwen4_loop(&root.join("qwen4-adaptive"), None).unwrap(),
        model.load_qwen4_loop(&root.join("qwen4-loop"), Some(2)).unwrap(),
        model.load_qwen4_loop(&root.join("qwen4-loop"), Some(3)).unwrap(),
    ];
    let ctx = &engine.context;
    let run = |batch: bool| {
        let pool = ctx.create_allocation_pool();
        let mut cmd = ctx.create_command_buffer(None, Some(pool.clone())).unwrap();
        let mut states =
            adapters.each_ref().map(|a| model.create_empty_state_with_loop(Some(512), 42, a.clone()).unwrap());
        let topology = BatchTopology::flat(1);
        let mut passes = Vec::new();
        let mut outputs = Vec::new();
        for (i, state) in states.iter_mut().enumerate() {
            let token = [91 + i as u32];
            let cache = &mut state.transformer_state;
            cache.prepare(0, 1).unwrap();
            model.decoder.prepare_ngram_rows(cache, &token, None).unwrap();
            let ids = cmd.allocate_constant_from_slice(&token).unwrap();
            let mut pass = model.decoder.begin(&ids, &topology, Some((0..1).into()), &mut cmd).unwrap();
            drop(ids);
            pass.transformer = block_on(model.decoder.transformer().encode_loop(
                pass.transformer,
                &topology,
                cache,
                &adapters[i],
                &mut state.loop_counts,
                &pool,
                None,
                &mut cmd,
            ))
            .unwrap();
            if batch {
                let pass = model.decoder.encode_batch_prefix(pass, &topology, cache, &mut cmd).unwrap();
                passes.push((pass, &topology, cache));
            } else {
                outputs.push(model.decoder.finish(pass, &topology, cache, &mut cmd).unwrap());
            }
        }
        if batch {
            outputs = model.decoder.finish_batch(passes, &mut cmd).unwrap();
        }
        let buffers: Vec<_> = outputs
            .into_iter()
            .map(|output| {
                assert!(output.hidden_features.is_empty());
                let size = model.vocab_size * size_of::<bf16>();
                let mut gpu = ctx.create_buffer_gpu(size).unwrap();
                cmd.encode_copy((&output.logits.unwrap()).subrange(..size), &mut gpu);
                gpu
            })
            .collect();
        block_on(cmd.end_encoding().submit().wait_until_completed()).unwrap();
        buffers.iter().map(|b| block_on(ctx.copyout::<bf16>(b)).unwrap()).collect::<Vec<_>>()
    };
    let solo = run(false);
    let shared = run(true);
    assert_eq!(shared.len(), adapters.len());
    for (i, (a, b)) in solo.iter().zip(&shared).enumerate() {
        let kl = kl_divergence(a, b);
        assert!(kl < 0.025, "lane {i} diverged from solo decode, KL {kl}");
    }
}
