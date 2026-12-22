//! Version 2 stores plaintext. BLAKE3 checksums detect corruption before
//! a header or a chunk reaches the snapshot reader.
use std::{
    fs::File,
    io::{self, Read, Write},
};

const MAGIC: &[u8; 8] = b"UZUPFX02";
const CHECKSUM: usize = blake3::OUT_LEN;
const HEADER: usize = 4 * 32 + 3 * 8;
const CHUNK: u64 = (8 << 20) - CHECKSUM as u64;
const PREFIX: u64 = (40 + HEADER + CHECKSUM) as u64;

pub(super) type Id = [u8; 32];

pub(super) fn random_id() -> io::Result<Id> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(|_| io::Error::other("Cache randomness unavailable"))?;
    Ok(bytes)
}

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub namespace: Id,
    pub visible: Id,
    pub complete: Id,
    pub state: Id,
    pub message_count: u64,
    pub metadata_len: u64,
    pub state_len: u64,
}

impl Header {
    fn chunks(&self) -> u64 {
        self.metadata_len.div_ceil(CHUNK) + self.state_len.div_ceil(CHUNK)
    }

    pub(super) fn encoded_len(
        &self,
        len: u64,
    ) -> io::Result<u64> {
        if self.message_count == 0
            || self.metadata_len == 0
            || self.state_len == 0
            || self.metadata_len.checked_add(self.state_len) != Some(len)
        {
            return Err(invalid());
        }
        len.checked_add(PREFIX).and_then(|v| v.checked_add(self.chunks() * CHECKSUM as u64)).ok_or_else(invalid)
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER);
        for digest in [&self.namespace, &self.visible, &self.complete, &self.state] {
            bytes.extend_from_slice(digest);
        }
        for count in [self.message_count, self.metadata_len, self.state_len] {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Self {
        Self {
            namespace: bytes[..32].try_into().unwrap(),
            visible: bytes[32..64].try_into().unwrap(),
            complete: bytes[64..96].try_into().unwrap(),
            state: bytes[96..128].try_into().unwrap(),
            message_count: u64::from_le_bytes(bytes[128..136].try_into().unwrap()),
            metadata_len: u64::from_le_bytes(bytes[136..144].try_into().unwrap()),
            state_len: u64::from_le_bytes(bytes[144..152].try_into().unwrap()),
        }
    }
}

fn header_checksum(
    id: &Id,
    header: &[u8],
) -> blake3::Hash {
    blake3::Hasher::new().update(MAGIC).update(id).update(header).finalize()
}

struct Stream {
    header_checksum: blake3::Hash,
    remaining: [u64; 2],
    counter: u64,
    count: u64,
    buf: Vec<u8>,
    failed: bool,
}

impl Stream {
    fn new(
        header_checksum: blake3::Hash,
        header: &Header,
    ) -> Self {
        Self {
            header_checksum,
            remaining: [header.metadata_len, header.state_len],
            counter: 0,
            count: header.chunks(),
            buf: Vec::new(),
            failed: false,
        }
    }

    fn len(&self) -> usize {
        self.remaining[usize::from(self.remaining[0] == 0)].min(CHUNK) as usize
    }

    // Reserve once on first use. Startup reads only the fixed-size header.
    fn reserve_buffer(&mut self) -> io::Result<()> {
        if self.buf.capacity() == 0 {
            let max = self.remaining[0].max(self.remaining[1]).min(CHUNK) as usize;
            self.buf.try_reserve_exact(max + CHECKSUM).map_err(|_| io::ErrorKind::OutOfMemory)?;
        }
        Ok(())
    }

    // Bind the bytes to their record and position. The header fixes the
    // metadata and state boundaries, so neither section can move unnoticed.
    fn advance(&mut self) -> blake3::Hash {
        let section = usize::from(self.remaining[0] == 0);
        let len = self.len();
        let checksum = blake3::Hasher::new()
            .update(self.header_checksum.as_bytes())
            .update(&self.counter.to_le_bytes())
            .update(&self.buf[..len])
            .finalize();
        self.remaining[section] -= len as u64;
        self.counter += 1;
        checksum
    }
}

struct Writer<'a> {
    file: &'a mut File,
    stream: Stream,
}

impl Write for Writer<'_> {
    fn write(
        &mut self,
        input: &[u8],
    ) -> io::Result<usize> {
        let s = &mut self.stream;
        if s.failed || (!input.is_empty() && s.len() == 0) {
            s.failed = true;
            return Err(invalid());
        }
        if input.is_empty() {
            return Ok(0);
        }
        let n = (s.len() - s.buf.len()).min(input.len());
        s.reserve_buffer()?;
        s.buf.extend_from_slice(&input[..n]);
        if s.buf.len() == s.len() {
            s.failed = true;
            let checksum = s.advance();
            s.buf.extend_from_slice(checksum.as_bytes());
            self.file.write_all(&s.buf)?;
            s.buf.clear();
            s.failed = false;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

pub(super) fn write_record(
    file: &mut File,
    id: Id,
    header: &Header,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    let bytes = header.encode();
    let checksum = header_checksum(&id, &bytes);
    file.write_all(MAGIC)?;
    file.write_all(&id)?;
    file.write_all(&bytes)?;
    file.write_all(checksum.as_bytes())?;
    let mut out = Writer {
        file,
        stream: Stream::new(checksum, header),
    };
    write(&mut out)?;
    if out.stream.failed || out.stream.counter != out.stream.count {
        return Err(invalid());
    }
    Ok(())
}

pub(super) struct Reader {
    pub file: File,
    pub header: Header,
    stream: Stream,
    offset: usize,
    pub corrupt_payload: bool,
}

impl Reader {
    pub fn open(
        mut file: File,
        id: Id,
        wrong_length: impl FnOnce(&File, Header),
    ) -> io::Result<Self> {
        let mut prefix = [0; PREFIX as usize];
        file.read_exact(&mut prefix)?;
        if &prefix[..8] != MAGIC || prefix[8..40] != id {
            return Err(invalid());
        }
        let bytes = &prefix[40..40 + HEADER];
        let checksum = header_checksum(&id, bytes);
        if &prefix[40 + HEADER..] != checksum.as_bytes() {
            return Err(invalid());
        }
        let header = Header::decode(bytes);
        let len = header.metadata_len.checked_add(header.state_len).ok_or_else(invalid)?;
        if header.encoded_len(len)? != file.metadata()?.len() {
            // The header checksum matched and the stat succeeded. An I/O error
            // alone must never cause the caller to remove the record.
            wrong_length(&file, header);
            return Err(invalid());
        }
        Ok(Self {
            file,
            header,
            stream: Stream::new(checksum, &header),
            offset: 0,
            corrupt_payload: false,
        })
    }

    pub fn complete(&self) -> bool {
        let s = &self.stream;
        !s.failed && self.offset == s.buf.len() && s.counter == s.count
    }
}

impl Read for Reader {
    fn read(
        &mut self,
        out: &mut [u8],
    ) -> io::Result<usize> {
        let s = &mut self.stream;
        if s.failed {
            return Err(invalid());
        }
        if out.is_empty() {
            return Ok(0);
        }
        if self.offset == s.buf.len() {
            let len = s.len();
            if len == 0 {
                return Ok(0);
            }
            s.failed = true;
            s.buf.clear();
            s.reserve_buffer()?;
            s.buf.resize(len + CHECKSUM, 0);
            if let Err(error) = self.file.read_exact(&mut s.buf) {
                self.corrupt_payload = error.kind() == io::ErrorKind::UnexpectedEof;
                return Err(error);
            }
            let checksum = s.advance();
            if &s.buf[len..] != checksum.as_bytes() || (s.counter == s.count && self.file.read(&mut [0])? != 0) {
                self.corrupt_payload = true;
                return Err(invalid());
            }
            s.buf.truncate(len);
            self.offset = 0;
            s.failed = false;
        }
        let n = (s.buf.len() - self.offset).min(out.len());
        out[..n].copy_from_slice(&s.buf[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}
