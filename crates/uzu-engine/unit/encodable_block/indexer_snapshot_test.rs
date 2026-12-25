use uzu_engine_macros::uzu_test;

use super::*;
use crate::{
    backends::metal::Metal,
    engine::language_model::snapshot::Snapshot,
    tests::helpers::{create_buffer_with_data, create_context, submit_command_buffer},
};

#[uzu_test]
fn snapshot_excludes_sparse_draft_rows_and_unused_tail() {
    let context = create_context::<Metal>();
    let capacity = ATTENTION_SUFFIX_CAPACITY as usize;
    // The fourth accepted node supplies one block. The other nodes supply
    // the tail. Mark only these draft rows and let Metal copy the live data.
    let accepted = [1, 2, 3, 5, 7, 9, 11];
    for tail in 0..=3 {
        let marked = |stride: usize, rows: &[usize], marker: u8| {
            let mut bytes = vec![0xa5; (capacity + 3) * stride];
            for &row in rows {
                bytes[row * stride..(row + 1) * stride].fill(marker);
            }
            create_buffer_with_data::<Metal, u8>(&context, &bytes)
        };
        // The first three unpooled rows are reserved for the accepted tail.
        let draft = &[10, 12, 14][..tail];
        let mut state = IndexerCache::<Metal> {
            head_dim: 128,
            compression_ratio: 4,
            max_cached_blocks: 3,
            block_codes: Box::new(marked(128, &[5], 0x11)),
            block_scales: Box::new(marked(2, &[5], 0x22)),
            unpooled_keys: marked(256, draft, 0x33),
            unpooled_rope_coordinates: Some(marked(12, draft, 0x44)),
            accept: <<Metal as Backend>::Kernels as Kernels<Metal>>::IndexerCacheUpdateKernel::new(
                &context, 128, 4, true,
            )
            .unwrap(),
        };
        let mut commands = context.create_command_buffer(None, None).unwrap();
        state.encode_accept(0, &accepted[..4 + tail], &mut commands);
        submit_command_buffer(commands);

        let mut encoded = Vec::new();
        let mut snapshot = Snapshot::test_export(&context, &mut encoded);
        IndexerCache::snapshot(MaybeMut::Const(&state), &mut snapshot, 4 + tail as u32).unwrap();
        snapshot.flush_transfers().unwrap();
        drop(snapshot);
        let mut payload = &encoded[4 + 6 * 8..];
        for (tag, size, marker) in
            [(b"ICOD", 128, 0x11), (b"ISCL", 2, 0x22), (b"ITAI", tail * 256, 0x33), (b"IROP", tail * 12, 0x44)]
        {
            assert_eq!(&payload[..4], tag);
            assert_eq!(&payload[4..12], &(size as u64).to_le_bytes());
            assert!(payload[12..12 + size].iter().all(|&byte| byte == marker));
            payload = &payload[12 + size..];
        }
        assert!(payload.is_empty());
    }
}
