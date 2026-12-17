//! Version 1: envelope, sealed fixed-size header, metadata chunks, state chunks.
//! The header determines every boundary. No chunk length comes from plaintext.
use std::{
    fs::File,
    io::{self, Read, Write},
};

use ring::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    rand::{SecureRandom, SystemRandom},
};

const MAGIC: &[u8; 8] = b"UZUPFX01";
const TAG: usize = 16;
const HEADER: usize = 4 * 32 + 3 * 8;
const CHUNK: u64 = (8 << 20) - TAG as u64;
const PREFIX: u64 = (40 + HEADER + TAG) as u64;

pub(super) type Id = [u8; 32];

pub(super) fn random_id() -> io::Result<Id> {
    let mut bytes = [0; 32];
    SystemRandom::new().fill(&mut bytes).map_err(|_| io::Error::other("Cache randomness unavailable"))?;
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
        1 + self.metadata_len.div_ceil(CHUNK) + self.state_len.div_ceil(CHUNK)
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
        len.checked_add(PREFIX).and_then(|v| v.checked_add((self.chunks() - 1) * TAG as u64)).ok_or_else(invalid)
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER + TAG);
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

struct Cipher {
    key: LessSafeKey,
    envelope: [u8; 40],
}

impl Cipher {
    fn new(
        master: &Id,
        id: Id,
    ) -> io::Result<Self> {
        let key = blake3::keyed_hash(master, &id);
        let key = UnboundKey::new(&AES_256_GCM, key.as_bytes()).map_err(|_| invalid())?;
        let mut envelope = [0; 40];
        envelope[..8].copy_from_slice(MAGIC);
        envelope[8..].copy_from_slice(&id);
        Ok(Self {
            key: LessSafeKey::new(key),
            envelope,
        })
    }

    // Counter zero authenticates the header, including both lengths that define
    // the total count. Each data record binds that count explicitly.
    fn context(
        &self,
        section: u8,
        counter: u64,
        len: usize,
        count: u64,
    ) -> (Nonce, Aad<[u8; 65]>) {
        let mut aad = [0; 65];
        aad[..40].copy_from_slice(&self.envelope);
        aad[40] = section;
        aad[41..49].copy_from_slice(&counter.to_le_bytes());
        aad[49..57].copy_from_slice(&(len as u64).to_le_bytes());
        aad[57..].copy_from_slice(&count.to_le_bytes());
        let mut nonce = [0; 12];
        nonce[4..].copy_from_slice(&counter.to_le_bytes());
        (Nonce::assume_unique_for_key(nonce), Aad::from(aad))
    }
}

struct Stream {
    cipher: Cipher,
    remaining: [u64; 2],
    counter: u64,
    count: u64,
    buf: Vec<u8>,
    failed: bool,
}

impl Stream {
    fn new(
        cipher: Cipher,
        header: &Header,
    ) -> Self {
        Self {
            cipher,
            remaining: [header.metadata_len, header.state_len],
            counter: 1,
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
            self.buf.try_reserve_exact(max + TAG).map_err(|_| io::ErrorKind::OutOfMemory)?;
        }
        Ok(())
    }

    fn advance(&mut self) -> (Nonce, Aad<[u8; 65]>) {
        let section = usize::from(self.remaining[0] == 0);
        let len = self.len();
        let context = self.cipher.context(section as u8 + 1, self.counter, len, self.count);
        self.remaining[section] -= len as u64;
        self.counter += 1;
        context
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
            // A failed write must never retry the same nonce.
            s.failed = true;
            let (nonce, aad) = s.advance();
            s.cipher.key.seal_in_place_append_tag(nonce, aad, &mut s.buf).map_err(|_| invalid())?;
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

pub(super) fn seal(
    file: &mut File,
    master: &Id,
    id: Id,
    header: &Header,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    let cipher = Cipher::new(master, id)?;
    let (nonce, aad) = cipher.context(0, 0, HEADER, 0);
    let mut bytes = header.encode();
    cipher.key.seal_in_place_append_tag(nonce, aad, &mut bytes).map_err(|_| invalid())?;
    file.write_all(&cipher.envelope)?;
    file.write_all(&bytes)?;
    let mut out = Writer {
        file,
        stream: Stream::new(cipher, header),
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
        master: &Id,
        id: Id,
        wrong_length: impl FnOnce(&File, Header),
    ) -> io::Result<Self> {
        let cipher = Cipher::new(master, id)?;
        let mut envelope = [0; 40];
        file.read_exact(&mut envelope)?;
        if envelope != cipher.envelope {
            return Err(invalid());
        }
        let mut bytes = [0; HEADER + TAG];
        file.read_exact(&mut bytes)?;
        let (nonce, aad) = cipher.context(0, 0, HEADER, 0);
        let plaintext =
            cipher.key.open_in_place(nonce, aad, &mut bytes).map_err(|_| io::ErrorKind::PermissionDenied)?;
        let header = Header::decode(plaintext);
        let len = header.metadata_len.checked_add(header.state_len).ok_or_else(invalid)?;
        if header.encoded_len(len)? != file.metadata()?.len() {
            // The header authenticated and the stat succeeded. An I/O error
            // alone must never cause the caller to remove the record.
            wrong_length(&file, header);
            return Err(invalid());
        }
        Ok(Self {
            file,
            header,
            stream: Stream::new(cipher, &header),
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
            s.buf.resize(len + TAG, 0);
            if let Err(error) = self.file.read_exact(&mut s.buf) {
                self.corrupt_payload = error.kind() == io::ErrorKind::UnexpectedEof;
                return Err(error);
            }
            let (nonce, aad) = s.advance();
            if s.cipher.key.open_in_place(nonce, aad, &mut s.buf).is_err()
                || (s.counter == s.count && self.file.read(&mut [0])? != 0)
            {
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
