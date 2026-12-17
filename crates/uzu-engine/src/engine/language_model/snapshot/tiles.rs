use std::{io, ops::Range};

use super::check;
use crate::backends::common::kernel::kv_layout::KVLayout;

#[derive(Clone, Copy)]
pub(crate) enum Plane {
    Key,
    Value,
    Scale,
}

// Inverse of KVShape in backends/metal/kernel/attention/kv_layout.h.
// Complete tiles are contiguous. In the final tile each head has its own
// 32-row region. MXU interleaves four keys per group of channels.
pub(crate) fn live_ranges(
    layout: KVLayout,
    rows: u32,
    plane: Plane,
) -> io::Result<Vec<Range<usize>>> {
    const TILE: usize = 32;
    let heads = layout.num_kv_heads as usize;
    let dim = layout.head_dim as usize;
    let mxu = layout.backend_opaque_layout == 1;
    check(layout.key_alignment == TILE as u32 && layout.backend_opaque_layout <= 1)?;
    check(matches!((dim, heads), (128, 8) | (256, 2)))?;
    let scale = matches!(plane, Plane::Scale);
    let width = if scale {
        2
    } else {
        dim
    };
    let tail = rows as usize % TILE;
    let full = (rows as usize - tail).checked_mul(width * heads).ok_or_else(super::invalid)?;
    let mut spans = Vec::<Range<usize>>::new();
    let mut append = |start, end| {
        if let Some(last) = spans.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            spans.push(start..end);
        }
    };
    if full != 0 {
        append(0, full);
    }
    if tail == 0 {
        return Ok(spans);
    }
    for head in 0..heads {
        let start = full + head * TILE * width;
        if !mxu {
            append(start, start + tail * width);
            continue;
        }
        let step = if scale {
            2
        } else {
            4
        };
        for byte in (0..TILE * width).step_by(step) {
            let row = match plane {
                Plane::Scale => (byte / 2 % 8) * 4 + byte / 16,
                Plane::Key => byte / (4 * dim) * 4 + byte / 4 % 4,
                // A 64-channel slice holds two 128-byte key pairs.
                Plane::Value => byte / (4 * dim) * 4 + byte / 128 % 2 * 2 + byte / 4 % 2,
            };
            if row < tail {
                append(start + byte, start + byte + step);
            }
        }
    }
    Ok(spans)
}
