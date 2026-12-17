use uzu_engine_macros::uzu_test;

use super::prefill_token_chunks;

#[uzu_test]
fn scheduled_prefill_chunks_preserve_order_and_bound() {
    for length in [0, 1, 511, 512, 513, 716, 717, 1024, 4097, 124000] {
        let tokens = (0..length).collect::<Vec<u64>>();
        for ramp in [false, true] {
            let chunks = prefill_token_chunks(&tokens, 512, ramp);
            assert!(chunks.iter().all(|chunk| (1..=512).contains(&chunk.len())));
            assert!(chunks.into_iter().flatten().eq(tokens.iter()));
        }
    }
}
