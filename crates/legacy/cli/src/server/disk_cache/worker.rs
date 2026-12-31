//! One writer and one reader. Take each permit before starting a blocking task.
use std::{
    io::{self, Read, Write},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::{Instant, timeout_at},
};
use uzu::{session::chat::ChatSession, types::session::chat::ChatMessage};

use super::{
    DiskStore, Header,
    identity::{History, HistoryKey},
};
use crate::server::{
    pool::{IdleCharge, Lease, Pool, SharedCharge},
    state::ChatSlot,
};

const MAX_METADATA: u64 = 8 << 20;

#[derive(Clone, Copy, Default)]
pub(in crate::server) struct Counters {
    pub hits: u64,
    pub misses: u64,
    pub failures: u64,
    pub skipped: u64,
    pub unchanged: u64,
    pub written: u64,
    pub bytes_written: u64,
    pub outgoing_bytes: usize,
    pub read_time: Duration,
    pub write_time: Duration,
}

struct Shared {
    store: Arc<DiskStore>,
    writer: Arc<Semaphore>,
    reader: Arc<Semaphore>,
    outgoing_limit: usize,
    deadline: OnceLock<Instant>,
    counters: Mutex<Counters>,
}

#[derive(Clone)]
pub(in crate::server) struct DiskCache(Arc<Shared>);

impl DiskCache {
    pub fn new(
        store: Arc<DiskStore>,
        budget: usize,
    ) -> Self {
        Self(Arc::new(Shared {
            store,
            writer: Arc::new(Semaphore::new(1)),
            reader: Arc::new(Semaphore::new(1)),
            outgoing_limit: budget.min(2 << 30),
            deadline: OnceLock::new(),
            counters: Mutex::default(),
        }))
    }

    pub fn attach(
        &self,
        pool: &mut Arc<Pool<ChatSlot>>,
    ) {
        let disk = self.clone();
        let pool = Arc::get_mut(pool).expect("attach before admission");
        pool.before_evict(ChatSlot::track_eviction);
        pool.on_evict(move |slot, bytes| disk.try_save(slot, bytes));
    }

    /// Shared instructions use the same reader, writer and space limits as chat
    /// snapshots, with a separate namespace.
    pub fn load_prompt(
        &self,
        namespace: &[u8; 32],
        keys: &[(usize, [u8; 32])],
        cancelled: &(dyn Fn() -> bool + Sync),
        reserve: impl FnOnce(usize) -> Option<SharedCharge<ChatSlot>>,
    ) -> Option<(usize, Vec<u8>, SharedCharge<ChatSlot>)> {
        let _permit = self.0.reader.try_acquire().ok()?;
        let headers = self.0.store.headers();
        let (index, (id, header)) = keys.iter().enumerate().rev().find_map(|(i, (count, digest))| {
            headers
                .iter()
                .find(|(_, h)| {
                    h.namespace == *namespace
                        && h.visible == *digest
                        && h.message_count == *count as u64
                        && h.metadata_len == 1
                })
                .map(|entry| (i, entry))
        })?;
        let start = Instant::now();
        let mut pin = self.0.store.claim(*id)?.open()?;
        let len = usize::try_from(header.state_len).ok()?;
        let charge = reserve(len)?;
        let mut tag = [0];
        pin.read_exact(&mut tag).ok()?;
        if tag != [1] {
            return None;
        }
        let mut bytes = vec![0; len];
        for chunk in bytes.chunks_mut(8 << 20) {
            if cancelled() {
                return None;
            }
            pin.read_exact(chunk).ok()?;
        }
        if pin.read(&mut tag).ok()? != 0 {
            return None;
        }
        let _ = pin.mark_used();
        self.0.counters.lock().unwrap().read_time += start.elapsed();
        Some((index, bytes, charge))
    }

    pub fn save_prompt(
        &self,
        namespace: [u8; 32],
        key: (usize, [u8; 32]),
        bytes: Arc<Vec<u8>>,
    ) {
        let (count, digest) = key;
        if self.0.store.headers().iter().any(|(_, h)| h.namespace == namespace && h.visible == digest) {
            return;
        }
        let Some(permit) = self
            .0
            .writer
            .clone()
            .try_acquire_owned()
            .ok()
            .filter(|_| self.0.deadline.get().is_none() && bytes.len() <= self.0.outgoing_limit)
        else {
            self.0.counters.lock().unwrap().skipped += 1;
            return;
        };
        let job = WriteJob {
            disk: self.clone(),
            _permit: permit,
        };
        self.0.counters.lock().unwrap().outgoing_bytes = bytes.len();
        if std::thread::Builder::new()
            .name("prompt-save".into())
            .spawn(move || {
                let start = Instant::now();
                let disk = &job.disk;
                let store = &disk.0.store;
                let len = bytes.len() as u64 + 1;
                let header = Header {
                    namespace,
                    visible: digest,
                    complete: digest,
                    state: digest,
                    message_count: count as u64,
                    metadata_len: 1,
                    state_len: len - 1,
                };
                let result = store.put(&header, len, |out| {
                    let mut out = TimedWriter(disk, out);
                    out.write_all(&[1])?;
                    for chunk in bytes.chunks(8 << 20) {
                        out.write_all(chunk)?;
                    }
                    Ok(())
                });
                let mut counters = disk.0.counters.lock().unwrap();
                counters.write_time += start.elapsed();
                if result.is_ok() {
                    counters.written += 1;
                    counters.bytes_written += header.encoded_len(len).unwrap();
                } else {
                    counters.skipped += 1;
                }
            })
            .is_err()
        {
            self.0.counters.lock().unwrap().skipped += 1;
        }
    }

    pub fn track(
        &self,
        key: HistoryKey,
    ) -> super::Pending {
        self.0.store.track(key)
    }

    pub fn stats(&self) -> Counters {
        *self.0.counters.lock().unwrap()
    }

    pub fn try_save(
        &self,
        slot: ChatSlot,
        bytes: usize,
    ) {
        if !slot.eligible() {
            return;
        }
        let permit = self
            .0
            .writer
            .clone()
            .try_acquire_owned()
            .ok()
            .filter(|_| bytes <= self.0.outgoing_limit && self.0.deadline.get().is_none());
        let Some(permit) = permit else {
            self.0.counters.lock().unwrap().skipped += 1;
            return;
        };
        self.0.counters.lock().unwrap().outgoing_bytes = bytes;
        self.submit(slot, permit, None);
    }

    // A blocking filesystem call must not extend Tokio's shutdown wait.
    // The worker owns its session, checkpoint, lock and all GPU buffers until completion.
    fn submit(
        &self,
        slot: ChatSlot,
        permit: OwnedSemaphorePermit,
        charge: Option<IdleCharge<ChatSlot>>,
    ) {
        let job = WriteJob {
            disk: self.clone(),
            _permit: permit,
        };
        if std::thread::Builder::new()
            .name("prefix-save".into())
            .spawn(move || {
                let start = Instant::now();
                let result = job.disk.save(&slot, charge.is_some());
                drop(slot);
                drop(charge);
                let mut counters = job.disk.0.counters.lock().unwrap();
                counters.write_time += start.elapsed();
                match result {
                    Ok(0) => counters.unchanged += 1,
                    Ok(n) => {
                        counters.written += 1;
                        counters.bytes_written += n;
                    },
                    Err(_) => counters.skipped += 1,
                }
            })
            .is_err()
        {
            self.0.counters.lock().unwrap().skipped += 1;
        }
    }

    fn check_time(&self) -> io::Result<()> {
        if self.0.deadline.get().is_some_and(|&end| Instant::now() >= end) {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }

    fn save(
        &self,
        slot: &ChatSlot,
        protect: bool,
    ) -> io::Result<u64> {
        self.check_time()?;
        let (key, history) = slot.saved_history().ok_or(io::ErrorKind::InvalidData)?;
        let session = slot.snapshot_session().ok_or(io::ErrorKind::InvalidData)?;
        let state_len = session.snapshot_len()?;
        let metadata = serde_json::to_vec(&history)?;
        drop(history);
        let metadata_len = metadata.len() as u64;
        let store = &self.0.store;
        let len = metadata_len.checked_add(state_len).ok_or(io::ErrorKind::InvalidData)?;
        if metadata_len > MAX_METADATA || len > store.stats().limit {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // Include the accepted IDs, seeds and all live backend state. The same
        // visible conversation can have different sampled IDs or hidden state.
        let mut hash = blake3::Hasher::new_keyed(&key.namespace);
        hash.update(b"uzu/accepted/v1").update(&metadata_len.to_le_bytes()).update(&metadata);
        session.write_snapshot(&mut TimedWriter(self, &mut hash))?;
        self.check_time()?;
        let header = Header {
            namespace: key.namespace,
            visible: key.visible,
            complete: key.complete,
            message_count: key.message_count,
            state: *hash.finalize().as_bytes(),
            metadata_len,
            state_len,
        };
        let existing = || store.headers().into_iter().find_map(|(id, h)| (h == header).then_some(id));
        if let Some(id) = existing() {
            if protect {
                store.protect(id);
            }
            return Ok(0);
        }
        store.put(&header, len, |out| {
            let mut out = TimedWriter(self, out);
            out.write_all(&metadata)?;
            drop(metadata);
            session.write_snapshot(&mut out)?;
            self.check_time()
        })?;
        if protect && let Some(id) = existing() {
            store.protect(id);
        }
        header.encoded_len(len)
    }

    pub async fn flush(
        &self,
        pool: &Pool<ChatSlot>,
        deadline: Instant,
    ) {
        let _ = self.0.deadline.set(deadline);
        let acquire = || timeout_at(deadline, self.0.writer.clone().acquire_owned());
        let Ok(Ok(mut permit)) = acquire().await else {
            tracing::warn!("Prefix cache flush timed out");
            return;
        };
        while let Some((slot, charge)) = pool.take_newest() {
            if slot.eligible() {
                if Instant::now() >= deadline {
                    tracing::warn!("Prefix cache flush timed out");
                    return;
                }
                self.submit(slot, permit, Some(charge));
                let Ok(Ok(next)) = acquire().await else {
                    tracing::warn!("Prefix cache flush timed out");
                    return;
                };
                permit = next;
            }
        }
    }

    /// Resolve the selected header and count the outcome of one disk attempt.
    pub async fn read(
        &self,
        lease: &Lease<ChatSlot>,
        messages: &[ChatMessage],
        session_id: Option<&str>,
    ) -> io::Result<Option<ChatSlot>> {
        let Some((namespace, id)) = lease.disk_candidate() else {
            self.0.counters.lock().unwrap().misses += 1;
            return Ok(None);
        };
        let start = Instant::now();
        let reader = Reader {
            disk: self,
            lease,
            id,
            session_id,
        };
        let key =
            self.0.store.headers().into_iter().find_map(|(file, header)| {
                (id == file && namespace == header.namespace).then(|| HistoryKey::from(header))
            });
        let result = match key {
            Some(key) => reader.restore(&key, messages).await,
            None => Ok(None),
        };
        let mut counters = self.0.counters.lock().unwrap();
        counters.read_time += start.elapsed();
        match &result {
            Ok(Some(_)) => counters.hits += 1,
            Ok(None) => counters.misses += 1,
            Err(_) => counters.failures += 1,
        }
        result
    }
}

struct WriteJob {
    disk: DiskCache,
    _permit: OwnedSemaphorePermit,
}

impl Drop for WriteJob {
    fn drop(&mut self) {
        self.disk.0.counters.lock().unwrap().outgoing_bytes = 0;
    }
}

struct TimedWriter<'a>(&'a DiskCache, &'a mut dyn Write);

impl Write for TimedWriter<'_> {
    fn write(
        &mut self,
        bytes: &[u8],
    ) -> io::Result<usize> {
        self.0.check_time()?;
        self.1.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.check_time()?;
        self.1.flush()
    }
}

// The caller can drop the future during a GPU copy. Cancel the next read and
// keep the admission permit on the worker until the synchronous copy drains.
struct Cancel(Arc<AtomicBool>);

impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct CheckedReader<'a>(&'a AtomicBool, &'a mut dyn Read);

impl Read for CheckedReader<'_> {
    fn read(
        &mut self,
        bytes: &mut [u8],
    ) -> io::Result<usize> {
        if self.0.load(Ordering::Acquire) {
            // read_exact retries Interrupted.
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        self.1.read(bytes)
    }
}

struct Reader<'a> {
    disk: &'a DiskCache,
    lease: &'a Lease<ChatSlot>,
    session_id: Option<&'a str>,
    id: [u8; 32],
}

impl Reader<'_> {
    /// Recheck both tiers and pin the record. The blocking worker validates
    /// the file and restores a private session before returning it to the lease.
    async fn restore(
        &self,
        key: &HistoryKey,
        messages: &[ChatMessage],
    ) -> io::Result<Option<ChatSlot>> {
        let Ok(permit) = self.disk.0.reader.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let Some(claim) = self.lease.with_idle(|idle| {
            if idle.iter().any(|(slot, _)| slot.ready_key().is_some_and(|other| key.conflicts(other))) {
                return None;
            }
            self.disk.0.store.claim(self.id)
        }) else {
            return Ok(None);
        };
        let admission = self.lease.hold();
        let slot = self.lease.private_copy(self.session_id);
        let store = self.disk.0.store.clone();
        let key = *key;
        let cancel = Cancel(Arc::default());
        let cancelled = cancel.0.clone();
        let incoming = messages.to_vec();
        let session_id = self.session_id.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            let _guards = (admission, permit);
            let slot = slot;
            let session_id = session_id.as_deref();
            if cancelled.load(Ordering::Acquire) {
                return Err(io::ErrorKind::ConnectionAborted.into());
            }
            let mut pin = claim.open().ok_or(io::ErrorKind::InvalidData)?;
            let header = *pin.header();
            if HistoryKey::from(header) != key
                || header.metadata_len > MAX_METADATA
                || header.state_len > store.stats().limit
            {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let mut reader = CheckedReader(&cancelled, &mut pin);
            let mut metadata = vec![0; header.metadata_len as usize];
            reader.read_exact(&mut metadata)?;
            let history: History = serde_json::from_slice(&metadata)?;
            drop(metadata);
            let session = {
                // An identified session can match the visible history even
                // after a new user message ends the previous reasoning scope.
                // Treat that as a miss before allocating any backend state.
                let mut allowed = true;
                let checked = ChatSession::check_snapshot_history(reader, |saved| {
                    allowed = slot.preserve_thinking.permits(&incoming, saved);
                    allowed && history.matches_candidate(&incoming, session_id, saved, key)
                });
                if !allowed {
                    return Ok(None);
                }
                let checked = checked?;
                if cancelled.load(Ordering::Acquire) {
                    return Err(io::ErrorKind::ConnectionAborted.into());
                }
                let session = tokio::runtime::Handle::current()
                    .block_on(slot.fresh_session())
                    .map_err(|_| io::ErrorKind::InvalidData)?;
                session.read_checked_snapshot(checked)?;
                session
            };
            slot.install_restored(session, history, key, incoming, session_id)
                .map_err(|_| io::ErrorKind::InvalidData)?;
            if cancelled.load(Ordering::Acquire) {
                return Err(io::ErrorKind::ConnectionAborted.into());
            }
            let _ = pin.mark_used();
            Ok(Some(slot))
        })
        .await
        .map_err(|_| io::ErrorKind::Other)?
    }
}
