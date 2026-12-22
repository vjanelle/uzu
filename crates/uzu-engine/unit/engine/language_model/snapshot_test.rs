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
    check_accepted_state(3075, 4096);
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
        Self {
            stream: Stream::Export(out),
            length: 0,
            context,
            staging: None,
        }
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
                    let payload = &encoded[12..];
                    assert_eq!(payload.len(), (rows * heads * stride) as usize);
                    assert!(payload.iter().all(|&v| v == 0x11));
                }
            }
        }
    }
}
