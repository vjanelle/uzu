use std::{any::Any, io, ops::Range};

use futures::executor::block_on;

use super::{Snapshot, Stream, check, invalid};
use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
        CpuBuffer, GpuBuffer,
    },
    utils::maybe_mut::MaybeMut,
};

const STAGING: usize = 8 * 1024 * 1024;

pub(crate) fn transfer_error<E>(_: E) -> io::Error {
    io::Error::other("Model snapshot transfer failed")
}

// On Metal the global staging allocation is shared CPU/GPU memory.
// Private sparse storage is only accessed by the GPU.
fn shared<B: Backend>(buffer: &mut B::GlobalGpuBuffer) -> io::Result<&mut [u8]> {
    let shared = (buffer as &mut dyn Any).downcast_mut::<B::GlobalBufferCpuGpu>().ok_or_else(invalid)?;
    Ok(shared.as_slice_mut())
}

impl<B: Backend> Snapshot<'_, B> {
    pub(crate) fn full(
        &mut self,
        tag: &[u8; 4],
        buffer: MaybeMut<'_, B::GlobalGpuBuffer>,
    ) -> io::Result<()> {
        use crate::backends::common::Buffer;
        let size = buffer.size();
        self.ranges(tag, buffer, &[0..size])
    }

    pub(crate) fn kv(
        &mut self,
        tag: &[u8; 4],
        buffer: MaybeMut<'_, Box<dyn GpuBuffer<B>>>,
        spans: &[Range<usize>],
    ) -> io::Result<()> {
        let buffer = match buffer {
            MaybeMut::Const(b) => MaybeMut::Const(b.as_ref()),
            MaybeMut::Mut(b) => MaybeMut::Mut(b.as_mut()),
        };
        self.ranges(tag, buffer, spans)
    }

    // The range list describes a contiguous prefix and, at most, one scattered
    // final tile. Pack only live spans, including individual two-byte scales.
    pub(crate) fn ranges<T: GpuBuffer<B> + ?Sized>(
        &mut self,
        tag: &[u8; 4],
        mut buffer: MaybeMut<'_, T>,
        ranges: &[Range<usize>],
    ) -> io::Result<()> {
        let mut size = 0usize;
        let mut end = 0;
        let limit = buffer.size().min(buffer.allocated_bytes());
        for range in ranges {
            check(end <= range.start && range.start <= range.end && range.end <= limit)?;
            size = size.checked_add(range.len()).ok_or_else(invalid)?;
            end = range.end;
        }
        self.section(tag, &[size as u64])?;
        self.count(size)?;
        if size == 0 || matches!(self.stream, Stream::Size) {
            return Ok(());
        }
        if self.staging.is_none() {
            self.staging = Some(self.context.create_buffer_gpu(STAGING).map_err(transfer_error)?);
        }
        let staging = self.staging.as_mut().ok_or_else(invalid)?;
        let mut spans = ranges.iter().cloned();
        let mut next = spans.next();
        while size != 0 {
            let chunk = size.min(STAGING);
            if let Stream::Import(input) = &mut self.stream {
                input.read_exact(&mut shared::<B>(staging)?[..chunk])?;
            }
            let mut encoder = self.context.create_command_buffer(None, None).map_err(transfer_error)?;
            let mut offset = 0;
            while offset < chunk {
                let span = next.as_mut().ok_or_else(invalid)?;
                let len = span.len().min(chunk - offset);
                let device = span.start..span.start + len;
                let host = offset..offset + len;
                if len != 0 {
                    match &mut buffer {
                        MaybeMut::Const(src) => {
                            encoder.encode_copy((*src).subrange(device), (&mut *staging).subrange_mut(host))
                        },
                        MaybeMut::Mut(dst) => {
                            encoder.encode_copy((&*staging).subrange(host), (&mut **dst).subrange_mut(device))
                        },
                    }
                }
                offset += len;
                span.start += len;
                if span.start == span.end {
                    next = spans.next();
                }
            }
            block_on(encoder.end_encoding().submit().wait_until_completed()).map_err(transfer_error)?;
            if let Stream::Export(out) = &mut self.stream {
                out.write_all(&shared::<B>(staging)?[..chunk])?;
            }
            size -= chunk;
        }
        Ok(())
    }
}
