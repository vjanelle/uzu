use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use futures::{
    FutureExt,
    channel::oneshot,
    future::{BoxFuture, Shared},
};
use parking_lot::{Condvar, Mutex};

use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
    },
    encodable_block::{
        batch_topology::BatchTopology,
        decoder::{Decoder, DecoderEncodeOutput, DecoderError, DecoderPass},
        transformer::TransformerState,
    },
};

// Keep the Metal MoE fast path, including when each chat proposes a tree.
const MAX_ROWS: u32 = 32;
const JOIN_WINDOW: Duration = Duration::from_micros(200);

pub(super) type Completion = Shared<BoxFuture<'static, Result<(), String>>>;
type Executable<B> = <<B as Backend>::CommandBuffer as CommandBuffer<B>>::Executable;

pub(super) enum Dispatch<B: Backend> {
    Solo(DecoderPass<B>),
    Batch(DecoderEncodeOutput<B>, BatchInput<B>),
}

/// Record while the CPU reads n-grams, then submit once all input commands
/// have reached the GPU queue. Dropping a participant cancels a pending pass.
struct Gate<B: Backend> {
    commands: Option<Executable<B>>,
    waiting: Vec<oneshot::Sender<Completion>>,
    remaining: usize,
}

pub(super) struct BatchInput<B: Backend> {
    gate: Arc<Mutex<Gate<B>>>,
    pool: Arc<B::AllocationPool>,
}

impl<B: Backend> Drop for BatchInput<B> {
    fn drop(&mut self) {
        let mut gate = self.gate.lock();
        if gate.commands.take().is_some() {
            let waiting = std::mem::take(&mut gate.waiting);
            drop(gate);
            drop(waiting);
        }
    }
}

impl<B: Backend> BatchInput<B> {
    pub async fn submit(self) -> Result<(Completion, Arc<B::AllocationPool>), DecoderError<B>> {
        let cancelled = || DecoderError::Batch("input cancelled before submission".to_owned());
        let response = {
            let mut gate = self.gate.lock();
            if gate.commands.is_none() {
                return Err(cancelled());
            }
            gate.remaining -= 1;
            if gate.remaining == 0 {
                let pending = gate.commands.take().unwrap().submit();
                let completion =
                    async move { pending.wait_until_completed().await.map(|_| ()).map_err(|error| error.to_string()) }
                        .boxed()
                        .shared();
                let waiting = std::mem::take(&mut gate.waiting);
                drop(gate);
                for waiter in waiting {
                    let _ = waiter.send(completion.clone());
                }
                return Ok((completion, self.pool.clone()));
            }
            let (sender, response) = oneshot::channel();
            gate.waiting.push(sender);
            response
        };
        let completion = response.await.map_err(|_| cancelled())?;
        Ok((completion, self.pool.clone()))
    }
}

struct Lane<B: Backend> {
    pass: Option<DecoderPass<B>>,
    topology: BatchTopology<B>,
    state: TransformerState<B>,
    reply: mpsc::Sender<(TransformerState<B>, BatchTopology<B>, Result<Dispatch<B>, String>)>,
}

/// The first ready stream records the pass. Followers wait only for CPU
/// encoding. Each stream then submits its own sampling and acceptance work.
pub(super) struct DecodeBatcher<B: Backend> {
    #[cfg(test)]
    pub(super) shared_passes: AtomicUsize,
    active: AtomicUsize,
    #[cfg(backend = "metal")]
    decoding: AtomicUsize,
    #[cfg(backend = "metal")]
    prefilling: AtomicUsize,
    #[cfg(backend = "metal")]
    prefill: async_lock::Mutex<()>,
    ready: Mutex<Vec<Lane<B>>>,
    changed: Condvar,
    // A previous batch can still need its scratch pages for acceptance.
    pools: Mutex<Vec<Arc<B::AllocationPool>>>,
}

pub(super) struct Registration<'a>(&'a AtomicUsize);

impl<'a> Registration<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl<B: Backend> DecodeBatcher<B> {
    pub fn new() -> Self {
        Self {
            #[cfg(test)]
            shared_passes: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            #[cfg(backend = "metal")]
            decoding: AtomicUsize::new(0),
            #[cfg(backend = "metal")]
            prefilling: AtomicUsize::new(0),
            #[cfg(backend = "metal")]
            prefill: async_lock::Mutex::new(()),
            ready: Mutex::new(Vec::new()),
            changed: Condvar::new(),
            pools: Mutex::new(Vec::new()),
        }
    }

    pub fn register(&self) -> Registration<'_> {
        Registration::new(&self.active)
    }

    // A registered stream may pause between tokens. Reserve GPU time only
    // while generate() has a pass in progress.
    #[cfg(backend = "metal")]
    pub fn decode_pass(&self) -> Registration<'_> {
        Registration::new(&self.decoding)
    }

    #[cfg(backend = "metal")]
    pub fn prefill_pass(&self) -> Registration<'_> {
        Registration::new(&self.prefilling)
    }

    #[cfg(backend = "metal")]
    fn is_decoding(&self) -> bool {
        self.decoding.load(Ordering::Relaxed) != 0
    }

    #[cfg(backend = "metal")]
    pub fn can_pipeline_prefill(&self) -> bool {
        self.prefilling.load(Ordering::Relaxed) == 1 && self.active.load(Ordering::Relaxed) == 0 && !self.is_decoding()
    }

    // When a decoder is active, let only one long prompt submit a chunk.
    // Decoders never take this lock, including when they form a batch.
    #[cfg(backend = "metal")]
    pub async fn prefill_turn(&self) -> Option<async_lock::MutexGuard<'_, ()>> {
        if !self.is_decoding() {
            return None;
        }
        Some(self.prefill.lock().await)
    }

    #[cfg(backend = "metal")]
    pub async fn yield_to_decode(
        &self,
        _turn: async_lock::MutexGuard<'_, ()>,
        elapsed: Duration,
    ) {
        self.pause_for_decode(elapsed).await;
    }

    #[cfg(backend = "metal")]
    pub async fn pause_for_decode(
        &self,
        elapsed: Duration,
    ) {
        // Give decode at most one chunk's worth of time. Bound the delay
        // even if a decoder stalls or another request slows the GPU.
        if self.is_decoding() {
            futures_timer::Delay::new(elapsed.min(Duration::from_millis(64))).await;
        }
    }

    pub fn can_join(
        &self,
        rows: u32,
        speculative_ngram: bool,
    ) -> bool {
        // With two speculative streams, independent passes overlap each
        // verifier with the other stream's draft and on-disk n-gram read.
        let minimum = if speculative_ngram {
            3
        } else {
            2
        };
        rows < MAX_ROWS && self.active.load(Ordering::Relaxed) >= minimum
    }

    pub fn finish(
        &self,
        context: &B::Context,
        decoder: &Decoder<B>,
        pass: DecoderPass<B>,
        topology: &mut BatchTopology<B>,
        state: &mut TransformerState<B>,
    ) -> Result<Dispatch<B>, DecoderError<B>> {
        let (reply, response) = mpsc::channel();
        let mut ready = self.ready.lock();
        let rows = topology.size();
        // Never wait for another executor task to *start*. A leader is
        // already running, and releases its group even on a single thread.
        while ready.iter().map(|lane| lane.topology.size()).sum::<u32>() + rows > MAX_ROWS {
            self.changed.wait(&mut ready);
        }
        let leader = ready.is_empty();
        ready.push(Lane {
            pass: Some(pass),
            topology: std::mem::replace(topology, BatchTopology::flat(0)),
            state: state.take_for_batch(),
            reply,
        });
        if leader {
            self.changed.wait_while_for(
                &mut ready,
                |lanes| {
                    lanes.len() < self.active.load(Ordering::Relaxed)
                        && lanes.iter().map(|lane| lane.topology.size()).sum::<u32>() < MAX_ROWS
                },
                JOIN_WINDOW,
            );
            let mut lanes = std::mem::take(&mut *ready);
            self.changed.notify_all();
            drop(ready);

            if lanes.len() == 1 {
                let lane = lanes.pop().unwrap();
                *state = lane.state;
                *topology = lane.topology;
                return Ok(Dispatch::Solo(lane.pass.unwrap()));
            }
            match self.encode(context, decoder, &mut lanes) {
                Ok(outputs) => {
                    for (lane, output) in lanes.into_iter().zip(outputs) {
                        let _ = lane.reply.send((lane.state, lane.topology, Ok(output)));
                    }
                },
                Err(error) => {
                    let message = error.to_string();
                    for lane in lanes {
                        let _ = lane.reply.send((lane.state, lane.topology, Err(message.clone())));
                    }
                },
            }
        } else {
            self.changed.notify_all();
            drop(ready);
        }
        let (returned, dim, output) = response.recv().expect("decode batch leader exited during encoding");
        *state = returned;
        *topology = dim;
        output.map_err(DecoderError::Batch)
    }

    fn encode(
        &self,
        context: &B::Context,
        decoder: &Decoder<B>,
        lanes: &mut [Lane<B>],
    ) -> Result<Vec<Dispatch<B>>, DecoderError<B>> {
        let pool = {
            let mut pools = self.pools.lock();
            if let Some(pool) = pools.iter().find(|p| Arc::strong_count(p) == 1) {
                pool.clone()
            } else {
                let pool = context.create_allocation_pool();
                pools.push(pool.clone());
                pool
            }
        };
        let mut commands =
            context.create_command_buffer(Some("decode batch"), Some(pool.clone())).map_err(DecoderError::Backend)?;
        let passes =
            lanes.iter_mut().map(|lane| (lane.pass.take().unwrap(), &lane.topology, &mut lane.state)).collect();
        let outputs = decoder.finish_batch(passes, &mut commands)?;
        #[cfg(test)]
        self.shared_passes.fetch_add(1, Ordering::Relaxed);

        let gate = Arc::new(Mutex::new(Gate {
            commands: Some(commands.end_encoding()),
            remaining: lanes.len(),
            waiting: Vec::with_capacity(lanes.len() - 1),
        }));
        Ok(outputs
            .into_iter()
            .map(|output| {
                Dispatch::Batch(
                    output,
                    BatchInput {
                        gate: gate.clone(),
                        pool: pool.clone(),
                    },
                )
            })
            .collect())
    }
}

#[cfg(all(test, backend = "cpu"))]
#[path = "../../../unit/engine/language_model/batch_test.rs"]
mod tests;
