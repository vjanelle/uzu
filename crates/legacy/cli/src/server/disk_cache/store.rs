use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Write},
    path::Path,
    sync::{Arc, Mutex},
    time::SystemTime,
};

use super::{
    directory::Directory,
    identity::HistoryKey,
    record::{self, Header, Id, Reader},
};

const MAX_RECORDS: usize = 4096;
const FREE_FLOOR: u64 = 5 << 30;

#[cfg(target_os = "macos")]
fn local_key(new: bool) -> io::Result<Id> {
    use security_framework::os::macos::keychain::SecKeychain;
    const SERVICE: &str = "ai.trymirai.uzu.prefix-cache";
    const ACCOUNT: &str = "local-v1";
    const ITEM_NOT_FOUND: i32 = -25300;
    let unavailable = || io::Error::new(io::ErrorKind::PermissionDenied, "Cache key unavailable");
    let keychain = SecKeychain::default().map_err(|_| unavailable())?;
    match keychain.find_generic_password(SERVICE, ACCOUNT) {
        Ok((password, _)) => password.as_ref().try_into().map_err(|_| unavailable()),
        Err(e) if new && e.code() == ITEM_NOT_FOUND => {
            let key = record::random_id()?;
            // Add only. A concurrent creator must never lose its key.
            keychain.add_generic_password(SERVICE, ACCOUNT, &key).map_err(|_| unavailable())?;
            Ok(key)
        },
        Err(_) => Err(unavailable()),
    }
}

#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub bytes: u64,
    pub limit: u64,
    pub entries: usize,
    pub evictions: u64,
}

struct Entry {
    header: Header,
    bytes: u64,
    used: SystemTime,
    protected: bool,
    evicting: bool,
}

#[derive(Default)]
struct Index {
    entries: HashMap<Id, Entry>,
    reader: Option<Id>,
    pending: Vec<HistoryKey>,
    // Charge corrupt and incompatible files without making them eligible for eviction.
    stats: Stats,
}

impl Index {
    fn insert(
        &mut self,
        id: Id,
        header: Header,
        bytes: u64,
        used: SystemTime,
    ) {
        self.entries.insert(
            id,
            Entry {
                header,
                bytes,
                used,
                protected: false,
                evicting: false,
            },
        );
    }

    fn plan(
        &mut self,
        bytes: u64,
    ) -> io::Result<Vec<Id>> {
        let max_bytes = self.stats.limit.checked_sub(bytes).ok_or(io::ErrorKind::StorageFull)?;
        let max_entries = MAX_RECORDS - usize::from(bytes != 0);
        if self.stats.bytes <= max_bytes && self.stats.entries <= max_entries {
            return Ok(Vec::new());
        }
        let mut candidates: Vec<_> = self
            .entries
            .iter()
            .filter(|(id, entry)| Some(**id) != self.reader && !entry.protected)
            .map(|(&id, entry)| (entry.used, id, entry.bytes))
            .collect();
        candidates.sort_unstable();
        let mut remaining = self.stats.bytes;
        let mut victims = Vec::new();
        for (_, id, size) in candidates {
            remaining -= size;
            victims.push(id);
            if remaining <= max_bytes && self.stats.entries - victims.len() <= max_entries {
                for victim in &victims {
                    self.entries.get_mut(victim).unwrap().evicting = true;
                }
                return Ok(victims);
            }
        }
        Err(io::ErrorKind::StorageFull.into())
    }
}

struct Shared {
    dir: Directory,
    index: Mutex<Index>,
}

// Keep the branch visible until the writer publishes its header or skips it.
pub struct Pending {
    shared: Arc<Shared>,
    key: HistoryKey,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut index = self.shared.index.lock().unwrap();
        let position = index.pending.iter().position(|&k| k == self.key).unwrap();
        index.pending.swap_remove(position);
    }
}

pub struct DiskStore {
    shared: Arc<Shared>,
    encryption: Id,
    lookup: Id,
    // Keep writes disabled after a failed cleanup until startup accounts for
    // every file again. The reader can still use committed records.
    writer: Mutex<bool>,
    #[cfg(test)]
    free: Option<u64>,
}

impl DiskStore {
    pub fn open(
        root: &Path,
        limit: u64,
    ) -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        return Self::open_with(root, limit, local_key);
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (root, limit);
            Err(io::ErrorKind::Unsupported.into())
        }
    }

    #[cfg(test)]
    pub fn open_for_test(
        root: &Path,
        limit: u64,
        key: Id,
    ) -> io::Result<Self> {
        Self::open_with(root, limit, |_| Ok(key))
    }

    #[cfg(test)]
    pub fn set_free_for_test(
        &mut self,
        bytes: u64,
    ) {
        self.free = Some(bytes);
    }

    pub(super) fn open_with(
        root: &Path,
        limit: u64,
        key: impl FnOnce(bool) -> io::Result<Id>,
    ) -> io::Result<Self> {
        Self::open_with_free(
            root,
            limit,
            key,
            #[cfg(test)]
            None,
        )
    }

    pub(super) fn open_with_free(
        root: &Path,
        limit: u64,
        key: impl FnOnce(bool) -> io::Result<Id>,
        #[cfg(test)] free: Option<u64>,
    ) -> io::Result<Self> {
        if limit == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let dir = Directory::lock(root)?;
        let ids = dir.records(MAX_RECORDS)?;
        let secret = key(ids.is_empty())?;
        let encryption = blake3::derive_key("uzu prefix-cache v1 encryption", &secret);
        let lookup = blake3::derive_key("uzu prefix-cache v1 lookup", &secret);
        let mut index = Index::default();
        index.stats.limit = limit;
        let mut auth_failed = false;
        for id in ids {
            let file = dir.read(id)?;
            let meta = file.metadata()?;
            index.stats.bytes = index.stats.bytes.checked_add(meta.len()).ok_or(io::ErrorKind::InvalidData)?;
            index.stats.entries += 1;
            match Reader::open(file, &encryption, id, |file, _| {
                // Only the authenticated length can establish truncation or trailing bytes.
                if dir.remove_corrupt(id, file).is_ok() {
                    index.stats.bytes -= meta.len();
                    index.stats.entries -= 1;
                    index.stats.evictions += 1;
                }
            }) {
                Ok(reader) => index.insert(id, reader.header, meta.len(), meta.modified()?),
                Err(e) => match e.kind() {
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => (),
                    io::ErrorKind::PermissionDenied => auth_failed = true,
                    _ => return Err(e),
                },
            }
        }
        if auth_failed && index.entries.is_empty() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let store = Self {
            shared: Arc::new(Shared {
                dir,
                index: Mutex::new(index),
            }),
            encryption,
            lookup,
            writer: Mutex::new(false),
            #[cfg(test)]
            free,
        };
        store.reserve(0)?;
        Ok(store)
    }

    pub fn stats(&self) -> Stats {
        self.shared.index.lock().unwrap().stats
    }

    pub fn lookup_key(&self) -> &Id {
        &self.lookup
    }

    pub(super) fn track(
        &self,
        key: HistoryKey,
    ) -> Pending {
        self.shared.index.lock().unwrap().pending.push(key);
        Pending {
            shared: self.shared.clone(),
            key,
        }
    }

    pub(super) fn pending(&self) -> Vec<HistoryKey> {
        self.shared.index.lock().unwrap().pending.clone()
    }

    // Includes busy entries for ambiguity checks. Does no file I/O.
    pub fn headers(&self) -> Vec<(Id, Header)> {
        self.shared.index.lock().unwrap().entries.iter().map(|(&id, entry)| (id, entry.header)).collect()
    }

    // Call between sequential shutdown saves to keep newer snapshots.
    pub fn protect(
        &self,
        id: Id,
    ) {
        if let Some(entry) = self.shared.index.lock().unwrap().entries.get_mut(&id) {
            entry.protected = true;
        }
    }

    // Only the writer, or startup before publication, can make a reservation.
    fn reserve(
        &self,
        bytes: u64,
    ) -> io::Result<()> {
        #[cfg(not(test))]
        let free = self.shared.dir.available()?;
        #[cfg(test)]
        let free = self.free.map_or_else(|| self.shared.dir.available(), Ok)?;
        if free.checked_sub(bytes).is_none_or(|remaining| remaining < FREE_FLOOR) {
            return Err(io::ErrorKind::StorageFull.into());
        }
        let victims = self.shared.index.lock().unwrap().plan(bytes)?;
        for id in &victims {
            let result = self.shared.dir.remove(*id);
            let mut index = self.shared.index.lock().unwrap();
            if let Err(error) = result {
                for entry in index.entries.values_mut() {
                    entry.evicting = false;
                }
                return Err(error);
            }
            let victim = index.entries.remove(id).unwrap();
            index.stats.bytes -= victim.bytes;
            index.stats.entries -= 1;
            index.stats.evictions += 1;
        }
        Ok(())
    }

    pub fn put(
        &self,
        header: &Header,
        len: u64,
        write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut cleanup_failed = self.writer.try_lock().map_err(|_| io::ErrorKind::WouldBlock)?;
        if *cleanup_failed {
            return Err(io::Error::other("Cache cleanup required"));
        }
        let bytes = header.encoded_len(len)?;
        let id = record::random_id()?;
        self.reserve(bytes)?;
        let mut temp = self.shared.dir.temporary(id, &mut cleanup_failed)?;
        record::seal(&mut temp.file, &self.encryption, id, header, write)?;
        let meta = temp.file.metadata()?;
        if meta.len() != bytes {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let used = meta.modified()?;
        temp.commit()?;
        let mut index = self.shared.index.lock().unwrap();
        index.insert(id, *header, bytes, used);
        index.stats.bytes += bytes;
        index.stats.entries += 1;
        Ok(())
    }

    // Hold the pool lock through this in-memory claim. An idle branch cannot
    // appear or move to the pending list between the two index checks.
    pub(super) fn claim(
        &self,
        id: Id,
    ) -> Option<Claim> {
        let mut index = self.shared.index.lock().unwrap();
        let entry = index.entries.get(&id)?;
        let header = entry.header;
        let key = HistoryKey::from(header);
        if index.reader.is_some()
            || entry.evicting
            || index.pending.iter().any(|&other| key.conflicts(other))
            || index.entries.values().any(|other| key.conflicts(other.header.into()))
        {
            return None;
        }
        index.reader = Some(id);
        Some(Claim {
            shared: self.shared.clone(),
            id,
            header,
        })
    }

    #[cfg(test)]
    pub fn try_pin(
        &self,
        id: Id,
    ) -> Option<PinnedRecord> {
        self.claim(id)?.open(self)
    }
}

pub(super) struct Claim {
    shared: Arc<Shared>,
    id: Id,
    header: Header,
}

impl Claim {
    // Open the file only after releasing both index locks.
    pub(super) fn open(
        self,
        store: &DiskStore,
    ) -> Option<PinnedRecord> {
        let file = self.shared.dir.read(self.id).ok()?;
        let reader = Reader::open(file, &store.encryption, self.id, |file, actual| {
            if actual == self.header {
                self.invalidate(file);
            }
        });
        match reader {
            Ok(reader) if reader.header == self.header => Some(PinnedRecord {
                reader,
                claim: self,
            }),
            Err(e)
                if !matches!(
                    e.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof | io::ErrorKind::PermissionDenied
                ) =>
            {
                None
            },
            _ => {
                // Keep the file and its charge when the header cannot authenticate.
                // Do not use the stale header for matching or duplicate detection.
                self.shared.index.lock().unwrap().entries.remove(&self.id);
                None
            },
        }
    }

    fn invalidate(
        &self,
        file: &File,
    ) {
        let shared = &self.shared;
        let id = self.id;
        let entry = shared.index.lock().unwrap().entries.remove(&id);
        // Keep charging the file if cleanup fails. Do not match or protect it.
        if let Some(entry) = entry
            && shared.dir.remove_corrupt(id, file).is_ok()
        {
            let mut index = shared.index.lock().unwrap();
            index.stats.entries -= 1;
            index.stats.bytes -= entry.bytes;
            index.stats.evictions += 1;
        }
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.shared.index.lock().unwrap().reader = None;
    }
}

pub struct PinnedRecord {
    reader: Reader,
    claim: Claim,
}

impl PinnedRecord {
    pub fn header(&self) -> &Header {
        &self.reader.header
    }

    // Call only after the restored conversation passes validation.
    pub fn mark_used(&self) -> io::Result<()> {
        if !self.reader.complete() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let now = SystemTime::now();
        self.reader.file.set_modified(now)?;
        let mut index = self.claim.shared.index.lock().unwrap();
        index.entries.get_mut(&self.claim.id).unwrap().used = now;
        Ok(())
    }
}

impl Read for PinnedRecord {
    fn read(
        &mut self,
        out: &mut [u8],
    ) -> io::Result<usize> {
        let result = self.reader.read(out);
        // Only a malformed or unauthenticated payload invalidates its file.
        // Keep cancelled reads, history mismatches and transient I/O errors.
        if self.reader.corrupt_payload {
            self.claim.invalidate(&self.reader.file);
        }
        result
    }
}
