use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use futures::{FutureExt, executor::block_on};
use parking_lot::Mutex;
use uzu_engine_macros::uzu_test;

use super::{BatchInput, Gate};
use crate::backends::{
    common::{Backend, CommandBufferEncoding, Context},
    cpu::Cpu,
};

fn pair() -> ([BatchInput<Cpu>; 2], Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let pool = context.create_allocation_pool();
    let mut commands = context.create_command_buffer(None, Some(pool.clone())).unwrap();
    commands.push_command(move || {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    let gate = Arc::new(Mutex::new(Gate {
        commands: Some(commands.end_encoding()),
        waiting: Vec::new(),
        remaining: 2,
    }));
    (
        std::array::from_fn(|_| BatchInput {
            gate: gate.clone(),
            pool: pool.clone(),
        }),
        count,
    )
}

#[uzu_test]
fn scheduled_batch_submits_once_after_all_inputs() {
    let ([a, b], count) = pair();
    let mut first = Box::pin(a.submit());
    assert!(first.as_mut().now_or_never().is_none());
    let (second, _) = block_on(b.submit()).unwrap();
    let (first, _) = block_on(first).unwrap();
    block_on(first).unwrap();
    block_on(second).unwrap();
    assert_eq!(count.load(Ordering::Relaxed), 1);
}

#[uzu_test]
fn scheduled_batch_cancels_if_either_input_disappears() {
    for drop_ready in [false, true] {
        let ([a, b], count) = pair();
        let mut first = Box::pin(a.submit());
        assert!(first.as_mut().now_or_never().is_none());
        if drop_ready {
            drop(first);
            assert!(block_on(b.submit()).is_err());
        } else {
            drop(b);
            assert!(first.now_or_never().unwrap().is_err());
        }
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }
}

#[uzu_test]
fn scheduled_batch_respects_speculative_overlap_and_row_limit() {
    let batcher = super::DecodeBatcher::<Cpu>::new();
    let _first = batcher.register();
    assert!(!batcher.can_join(1, false));
    let _second = batcher.register();
    assert!(batcher.can_join(1, false));
    assert!(!batcher.can_join(8, true));
    let third = batcher.register();
    assert!(batcher.can_join(8, true));
    assert!(!batcher.can_join(32, false));
    drop(third);
    assert!(!batcher.can_join(8, true));
}
