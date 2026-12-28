use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use derive_more::Debug;
use futures::executor::block_on;
use half::bf16;
use thiserror::Error;
use tokenizers::Tokenizer;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context,
        },
        cpu::Cpu,
    },
    data_type::DataType,
    encodable_block::{batch_topology::BatchTopology, decoder::DecoderError},
    engine::{Engine, language_model::EngineLoadLanguageModelError},
    tests::{helpers::for_each_non_cpu_backend, path::get_test_model_path},
    utils::size_for_shape::size_for_shape,
};

const PROMPT: &str = "The quick brown fox jumps over the lazy dog. In 1969 Apollo 11 landed on the Moon, and Neil \
                      Armstrong took the first steps on its surface. Write a short Python function that returns the \
                      sum of two integers:";
const DECODE_STEPS: usize = 8;
const MEAN_KL_LIMIT: f64 = 5e-3;
const MAX_KL_LIMIT: f64 = 2.5e-2;

#[derive(Debug, Error)]
enum LogitsError<B: Backend> {
    #[error("Load error: {0}")]
    Load(#[from] EngineLoadLanguageModelError<B>),
    #[error("Decoder error: {0}")]
    Decoder(#[from] DecoderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

/// Logits of every position of `tokens` (a prefill, then `DECODE_STEPS` single-token steps), and the longest GPU
/// time of one command buffer.
fn logits<B: Backend>(
    engine: &Arc<Engine<B>>,
    model_path: &Path,
    tokens: &[u32],
) -> Result<(Vec<bf16>, Option<Duration>), LogitsError<B>> {
    // Loading blocks on GPU work itself (Metal prepares weight layouts), which a `futures` executor cannot nest.
    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
    let model = runtime.block_on(engine.load_language_model(model_path))?;
    let context = &engine.context;
    let mut state =
        model.decoder.create_empty_state(model.recommended_context_length(), context).map_err(LogitsError::Backend)?;
    let allocation_pool = context.create_allocation_pool();

    let (prefill, decode) = tokens.split_at(tokens.len() - DECODE_STEPS);
    let mut logits = Vec::new();
    let mut longest = None;
    for chunk in std::iter::once(prefill).chain(decode.chunks(1)) {
        let rows = chunk.len() as u32;
        state.prepare(state.context_length(), rows).map_err(LogitsError::Backend)?;
        let mut command_buffer =
            context.create_command_buffer(None, Some(allocation_pool.clone())).map_err(LogitsError::Backend)?;
        let token_ids = command_buffer.allocate_constant_from_slice(chunk).map_err(LogitsError::Backend)?;
        let topology = BatchTopology::flat(rows);

        let pass = model.decoder.begin(&token_ids, &topology, Some((0..rows).into()), &mut command_buffer)?;
        let output = model.decoder.finish(pass, &topology, &mut state, &mut command_buffer)?;

        state
            .encode_accept(&topology, &(0..rows).collect::<Box<[u32]>>(), &mut command_buffer)
            .map_err(LogitsError::Backend)?;

        // A backend may round a scratch buffer up, so the copy names the logits' own size.
        let size = size_for_shape(&[rows, model.vocab_size as u32], DataType::BF16);
        let chunk_logits = output.logits.expect("an output range was requested");
        let mut readback = context.create_buffer_gpu(size).map_err(LogitsError::Backend)?;
        command_buffer.encode_copy((&chunk_logits).subrange(..size), &mut readback);
        drop(token_ids);

        let completed =
            block_on(command_buffer.end_encoding().submit().wait_until_completed()).map_err(LogitsError::Backend)?;
        longest = longest.max(completed.gpu_execution_time());
        logits.extend(block_on(context.copyout::<bf16>(&readback)).map_err(LogitsError::Backend)?);
    }
    Ok((logits, longest))
}

#[cfg(backend = "vulkan")]
fn does_not_fit(error: &(dyn Error + 'static)) -> bool {
    use crate::backends::vulkan::{Error as VkError, VkBufferError};

    std::iter::successors(Some(error), |error| (*error).source())
        .any(|error| matches!(error.downcast_ref(), Some(VkError::Buffer(VkBufferError::DoesNotFit { .. }))))
}
// Constants can't outlive the command buffer they were allocated from, so the rest of the pass gets
// its own copy of the ids.

#[cfg(not(backend = "vulkan"))]
fn does_not_fit(_error: &(dyn Error + 'static)) -> bool {
    false
}

fn log_probabilities(logits: &[bf16]) -> Vec<f64> {
    let max = logits.iter().map(|logit| logit.to_f64()).fold(f64::NEG_INFINITY, f64::max);
    let log_sum = logits.iter().map(|logit| (logit.to_f64() - max).exp()).sum::<f64>().ln() + max;
    logits.iter().map(|logit| logit.to_f64() - log_sum).collect()
}

/// KL(golden || logits) of one position, in nats.
pub(super) fn kl_divergence(
    golden: &[bf16],
    logits: &[bf16],
) -> f64 {
    let (golden, logits) = (log_probabilities(golden), log_probabilities(logits));
    golden.iter().zip(&logits).map(|(golden, logits)| golden.exp() * (golden - logits)).sum()
}

/// Compares every GPU backend with the CPU's next-token distributions. `TEST_MODEL` is a registry id or a model
/// directory; `TEST_GOLDEN` is the CPU logits file, written by the CPU when missing.
#[uzu_test]
#[ignore]
fn next_token_distributions_match_cpu_golden() {
    let model_path = get_test_model_path();
    let model_name = model_path.file_name().expect("the model path has no directory name").to_string_lossy();
    let golden_path = PathBuf::from(std::env::var("TEST_GOLDEN").expect("TEST_GOLDEN is not set"));

    let tokenizer = Tokenizer::from_bytes(fs::read(model_path.join("tokenizer.json")).unwrap()).unwrap();
    let tokens = tokenizer.encode(PROMPT, true).unwrap().get_ids().to_vec();
    assert!(tokens.len() > DECODE_STEPS, "the prompt is {} tokens", tokens.len());

    let golden: Vec<bf16> = if golden_path.exists() {
        let bytes = fs::read(&golden_path).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|bytes| bf16::from_bits(u16::from_le_bytes(*bytes))).collect()
    } else {
        println!("{model_name}: computing golden logits on the CPU into {}", golden_path.display());
        let engine = block_on(Engine::<Cpu>::new()).unwrap();
        let (golden, _) = logits(&engine, &model_path, &tokens).unwrap();
        let bytes = golden.iter().flat_map(|logit| logit.to_bits().to_le_bytes()).collect::<Vec<u8>>();
        fs::write(&golden_path, bytes).unwrap();
        println!("{model_name}: wrote {}", golden_path.display());
        golden
    };
    assert!(
        !golden.is_empty() && golden.len().is_multiple_of(tokens.len()),
        "{} holds {} logits, not a multiple of {} tokens",
        golden_path.display(),
        golden.len(),
        tokens.len()
    );
    let vocab_size = golden.len() / tokens.len();

    for_each_non_cpu_backend!(|B| {
        let engine = block_on(Engine::<B>::new()).unwrap();
        let device = engine.context.device_name().unwrap_or(<B as Backend>::NAME).to_owned();
        match logits(&engine, &model_path, &tokens) {
            Ok((logits, longest)) => {
                assert_eq!(logits.len(), golden.len(), "{model_name} on {device}: logits size");
                let divergences = golden
                    .chunks_exact(vocab_size)
                    .zip(logits.chunks_exact(vocab_size))
                    .map(|(golden, logits)| kl_divergence(golden, logits))
                    .collect::<Vec<f64>>();
                let mean = divergences.iter().sum::<f64>() / divergences.len() as f64;
                let max = divergences.iter().copied().fold(0.0, f64::max);
                println!(
                    "{model_name} on {device} against {}: {} tokens, KL mean {mean:.3e}, max {max:.3e} nats, longest \
                     command buffer {longest:?}",
                    golden_path.display(),
                    tokens.len()
                );
                assert!(
                    mean.is_finite() && mean < MEAN_KL_LIMIT && max < MAX_KL_LIMIT,
                    "{model_name} on {device}: KL mean {mean:.3e} (limit {MEAN_KL_LIMIT:e}), max {max:.3e} (limit \
                     {MAX_KL_LIMIT:e})"
                );
            },
            Err(error) if does_not_fit(&error) => println!("{model_name} on {device}: does not fit ({error})"),
            Err(error) => panic!("{model_name} on {device}: {error}"),
        }
    });
}

/// Compare distinct lengths and prefixes, then reuse both caches on the next step.
#[cfg(backend = "metal")]
#[uzu_test]
#[ignore]
fn scheduled_decode_matches_isolated_logits() {
    use crate::backends::metal::Metal;
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    assert!(model.decoder.supports_decode_batch());
    let context = &engine.context;
    let mut states = (0..6).map(|_| model.decoder.create_empty_state(Some(1024), context).unwrap()).collect::<Vec<_>>();
    // A second isolated run measures the model's own variation. Metal MoE
    // reductions can choose different experts even for identical inputs.
    let mut control = 0.0;
    let mut batched = 0.0;
    let mut count = 0;
    for inputs in [
        [&[10u32, 43, 66][..], &[887u32, 22][..]],
        [&[13][..], &[876][..]],
        [&[12, 13, 24, 35, 46, 57, 68, 79][..], &[88, 77, 66, 55, 44, 33, 22, 11][..]],
        [&[31][..], &[876][..]],
    ] {
        let mut commands = context.create_command_buffer(None, None).unwrap();
        let dims = inputs.map(|tokens| BatchTopology::flat(tokens.len() as u32));
        let mut passes = Vec::new();
        let mut outputs = Vec::new();
        for (index, state) in states.iter_mut().enumerate() {
            let tokens = inputs[index % 2];
            let dim = &dims[index % 2];
            state.prepare(state.context_length(), dim.size()).unwrap();
            model.decoder.prepare_ngram_rows(state, tokens, None).unwrap();
            let ids = commands.allocate_constant_from_slice(tokens).unwrap();
            let pass = model.decoder.begin(&ids, dim, Some((0..dim.size()).into()), &mut commands).unwrap();
            if index < 4 {
                outputs.push(model.decoder.finish(pass, dim, state, &mut commands).unwrap());
            } else {
                let pass = model.decoder.encode_batch_prefix(pass, dim, state, &mut commands).unwrap();
                passes.push((pass, dim, state));
            }
        }
        outputs.extend(model.decoder.finish_batch(passes, &mut commands).unwrap());
        let mut readbacks = Vec::new();
        for (index, (state, output)) in states.iter_mut().zip(outputs).enumerate() {
            let dim = &dims[index % 2];
            state.encode_accept(dim, &(0..dim.size()).collect::<Vec<_>>(), &mut commands).unwrap();
            let size = size_for_shape(&[dim.size(), model.vocab_size as u32], DataType::BF16);
            let mut readback = context.create_buffer_gpu(size).unwrap();
            commands.encode_copy((&output.logits.unwrap()).subrange(..size), &mut readback);
            readbacks.push(readback);
        }
        block_on(commands.end_encoding().submit().wait_until_completed()).unwrap();
        for index in 0..2 {
            let read = |i: usize| block_on(context.copyout::<bf16>(&readbacks[i])).unwrap();
            let reference = read(index);
            let repeat = read(index + 2);
            let actual = read(index + 4);
            let other = read(5 - index);
            assert_eq!(reference.len(), actual.len());
            for (row, expected) in reference.chunks(model.vocab_size).enumerate() {
                let range = row * model.vocab_size..(row + 1) * model.vocab_size;
                let divergence = kl_divergence(expected, &actual[range.clone()]);
                let other_row = row % dims[1 - index].size() as usize;
                let start = other_row * model.vocab_size;
                let swapped = kl_divergence(expected, &other[start..start + model.vocab_size]);
                assert!(divergence < swapped, "row {row} matched the other session");
                control += kl_divergence(expected, &repeat[range]);
                batched += divergence;
                count += 1;
            }
        }
    }
    let (control, batched) = (control / count as f64, batched / count as f64);
    println!("Mean KL divergence for repeated isolated runs {control:.5}, batched runs {batched:.5}");
    assert!(batched <= control + MAX_KL_LIMIT);
}

#[cfg(backend = "metal")]
#[uzu_test]
#[ignore]
fn scheduled_streams_share_passes_and_stop_prefill() {
    use crate::{
        backends::metal::Metal,
        engine::language_model::stream::{FAST_PREFILL_BLOCK, LanguageModelInput, LanguageModelStream},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    // Cancellation is checked between prefill blocks, before the final token.
    let mut state = model.create_empty_state(Some((2 * FAST_PREFILL_BLOCK) as u32), 42).unwrap();
    let polls = AtomicUsize::new(0);
    let stopped = runtime
        .block_on(LanguageModelStream::new_scheduled(
            &model,
            &[LanguageModelInput::Tokens(&[12; FAST_PREFILL_BLOCK + 1])],
            &mut state,
            model.default_stream_options(),
            || polls.fetch_add(1, Ordering::Relaxed) > 0,
        ))
        .unwrap()
        .is_none();
    assert!(stopped && (1..=FAST_PREFILL_BLOCK).contains(&state.tokens().len()));

    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for id in 0..4 {
            let (model, runtime, start) = (&model, &runtime, &start);
            scope.spawn(move || {
                let mut state = model.create_empty_state(Some(2048), id).unwrap();
                let prompt = vec![100 + id; id as usize + 4];
                let mut stream = runtime
                    .block_on(LanguageModelStream::new_scheduled(
                        model,
                        &[LanguageModelInput::Tokens(&prompt)],
                        &mut state,
                        model.default_stream_options(),
                        || false,
                    ))
                    .unwrap()
                    .unwrap();
                start.wait();
                for _ in 0..64 {
                    assert!(runtime.block_on(stream.generate()).unwrap().is_some());
                }
                runtime.block_on(stream.close()).unwrap();
                drop(stream);
                assert!(state.tokens().starts_with(&prompt));
                assert_eq!(state.tokens().len(), prompt.len() + 64);
            });
        }
    });
    let shared = model.batcher.shared_passes.load(Ordering::Relaxed);
    println!("{shared} multi-session GPU passes");
    assert!(shared > 0);
}

/// Compare one decoder with and without priority. Keep the competing
/// prefill scheduled in both cases so its chunk size stays the same.
#[cfg(backend = "metal")]
#[uzu_test]
#[ignore]
fn scheduled_decode_during_prefill() {
    use crate::{
        backends::metal::Metal,
        engine::language_model::stream::{LanguageModelInput, LanguageModelStream, SamplingMethod},
    };
    use std::time::Instant;

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let model = runtime.block_on(engine.load_language_model(&get_test_model_path())).unwrap();
    let prompt: Vec<u64> = (0..8192).map(|i| 100 + i % 3000).collect();

    // Alternate the order to reduce the effect of changes in GPU load.
    for scheduled in [false, true, true, false, false, true] {
        let mut state = model.create_empty_state(Some(16384), 42).unwrap();
        let input = [LanguageModelInput::Tokens(&prompt[..128])];
        let mut options = model.default_stream_options();
        options.sampling_method = SamplingMethod::Greedy;
        let mut stream = if scheduled {
            runtime
                .block_on(LanguageModelStream::new_scheduled(&model, &input, &mut state, options, || false))
                .unwrap()
                .unwrap()
        } else {
            model.stream(&input, &mut state, options).unwrap()
        };
        for _ in 0..64 {
            assert!(runtime.block_on(stream.generate()).unwrap().is_some());
        }
        let mut other = model.create_empty_state(Some(16384), 43).unwrap();
        let before = stream.metrics().num_decode_forward_passes;
        let start = Instant::now();
        let (tokens, elapsed) = std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let mut prefill = runtime
                    .block_on(LanguageModelStream::new_scheduled(
                        &model,
                        &[LanguageModelInput::Tokens(&prompt)],
                        &mut other,
                        model.default_stream_options(),
                        || false,
                    ))
                    .unwrap()
                    .unwrap();
                runtime.block_on(prefill.close()).unwrap();
                start.elapsed().as_secs_f64()
            });
            let mut tokens = 0;
            while !worker.is_finished() {
                assert!(runtime.block_on(stream.generate()).unwrap().is_some());
                tokens += 1;
            }
            (tokens, worker.join().unwrap())
        });
        let passes = stream.metrics().num_decode_forward_passes - before;
        runtime.block_on(stream.close()).unwrap();
        assert_eq!(other.tokens(), prompt);
        assert!(passes > 0);
        println!(
            "Scheduled {scheduled}, decode {:.1} tok/s, {:.1} passes/s, prefill {elapsed:.3} s",
            tokens as f64 / elapsed,
            passes as f64 / elapsed
        );
    }
}
