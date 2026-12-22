use uzu_engine_macros::uzu_test;

use super::prefill_token_chunks;

#[uzu_test]
fn scheduled_prefill_chunks_preserve_order_and_bound() {
    for length in [0, 1, 511, 512, 513, 716, 717, 1024, 4097, 124000] {
        let tokens = (0..length).collect::<Vec<u64>>();
        for ramp in [false, true] {
            let chunks = prefill_token_chunks(&tokens, true, ramp);
            assert!(chunks.iter().all(|chunk| (1..=512).contains(&chunk.len())));
            assert!(chunks.into_iter().flatten().eq(tokens.iter()));
        }
    }
}

#[uzu_test]
fn scheduled_prefill_preserves_batches_across_checkpoint_restores() {
    let tokens = (0..3210).collect::<Vec<u64>>();
    for ramp in [false, true] {
        let plan = |tokens| prefill_token_chunks(tokens, true, ramp);
        let full = plan(&tokens);
        for split in (512..tokens.len()).step_by(512) {
            let mut resumed = plan(&tokens[..split]);
            resumed.extend(plan(&tokens[split..]));
            assert_eq!(resumed, full);
        }
    }
}

#[uzu_test]
fn priority_streams_share_the_model_and_release_waiting_chats() {
    use super::Schedule;
    use futures::{FutureExt, executor::block_on};

    block_on(async {
        let gate = async_lock::RwLock::new(());
        let chat = Schedule::enter(&gate, false).await;
        chat.checkpoint().await;
        let first = Schedule::enter(&gate, true).await;
        let second = Schedule::enter(&gate, true).now_or_never().unwrap();
        first.checkpoint().await;
        let mut waiting = Box::pin(chat.checkpoint());
        assert!(waiting.as_mut().now_or_never().is_none());
        drop(first);
        assert!(waiting.as_mut().now_or_never().is_none());
        drop(second);
        assert!(waiting.now_or_never().is_some());
        let review = Schedule::enter(&gate, true).await;
        assert!(chat.checkpoint().now_or_never().is_none());
        drop(review);
        assert!(chat.checkpoint().now_or_never().is_some());
    });
}
