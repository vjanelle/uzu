//! Immutable Qwen4 instruction checkpoints. Entries never contain chat history.
//! Each server owns one cache. Disk namespaces also bind the credential and model.
use std::{
    collections::VecDeque,
    io,
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

use shoji::traits::{State, backend::chat_token::PREFILL_BLOCK as BLOCK};
use uzu::session::chat::ChatSession;

#[cfg(any(target_os = "macos", target_os = "linux"))]
use super::disk_cache::worker::DiskCache;
use super::{
    dashboard::Api,
    disk_cache::identity::Routing,
    pool::{Pool, SharedCharge},
    state::ChatSlot,
};

type Digest = [u8; 32];
type Key = (usize, Digest);

#[derive(Clone, Copy, Default, serde::Serialize)]
pub(super) struct Stats {
    pub budget: usize,
    bytes: usize,
    entries: usize,
    hits: usize,
    disk_hits: usize,
    tokens: usize,
    evictions: usize,
    estimated_saved_ms: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Hit {
    pub source: &'static str,
    pub ms: f64,
}

struct Checkpoint {
    _charge: SharedCharge<ChatSlot>,
    key: Key,
    bytes: Arc<Vec<u8>>,
}

#[derive(Default)]
struct Index {
    entries: VecDeque<Checkpoint>,
    stats: Stats,
    // Use observed prefill work only. Never count snapshot export as time saved.
    prefill_ms: f64,
    prefilled: usize,
}

impl Index {
    fn reserve(
        &mut self,
        len: usize,
    ) -> bool {
        if len > self.stats.budget {
            return false;
        }
        // Do not evict useful entries if active restores or a pending disk
        // write pin too much memory for this checkpoint to fit.
        let pinned: usize = self
            .entries
            .iter()
            .filter(|entry| Arc::strong_count(&entry.bytes) > 1)
            .map(|entry| entry.bytes.len())
            .sum();
        if pinned > self.stats.budget - len {
            return false;
        }
        while self.stats.bytes > self.stats.budget - len {
            let Some(i) = self.entries.iter().position(|e| Arc::strong_count(&e.bytes) == 1) else {
                return false;
            };
            let victim = self.entries.remove(i).unwrap();
            self.stats.bytes -= victim.bytes.len();
            self.stats.evictions += 1;
        }
        true
    }

    fn insert(
        &mut self,
        key: Key,
        bytes: Vec<u8>,
        charge: SharedCharge<ChatSlot>,
        speculative: bool,
    ) {
        self.stats.bytes += bytes.len();
        let entry = Checkpoint {
            key,
            bytes: Arc::new(bytes),
            _charge: charge,
        };
        // Evict a new midpoint first. A hit promotes it like any other entry.
        if speculative {
            self.entries.push_front(entry);
        } else {
            self.entries.push_back(entry);
        }
    }

    fn longest(
        &mut self,
        keys: &[Key],
    ) -> Option<(Key, Arc<Vec<u8>>)> {
        let i = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| keys.binary_search_by_key(&e.key.0, |k| k.0).is_ok_and(|i| keys[i] == e.key))
            .max_by_key(|(_, e)| e.key.0)?
            .0;
        let entry = self.entries.remove(i)?;
        let hit = (entry.key, entry.bytes.clone());
        self.entries.push_back(entry);
        Some(hit)
    }
}

pub(super) struct SharedPrefixes {
    pool: std::sync::Weak<Pool<ChatSlot>>,
    namespaces: [Digest; 2],
    index: Mutex<Index>,
    tool_midpoint: bool,
    // Only one request may reserve space and publish a checkpoint at a time.
    // Other requests can restore an immutable entry or continue normally.
    capture: Mutex<()>,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    disk: Option<DiskCache>,
}

// Each key is the digest of the entire path from token zero. Check block
// boundaries as well as the tool and system boundaries, in a single pass.
fn path(
    namespace: &Digest,
    tokens: &[u64],
    tools: usize,
) -> Vec<Key> {
    let mut hash = blake3::Hasher::new_keyed(namespace);
    let mut keys = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        hash.update(&token.to_le_bytes());
        let n = i + 1;
        // The system frame starts its own batch sequence after the tools.
        let offset = if n > tools {
            n - tools
        } else {
            n
        };
        if n >= BLOCK && (offset.is_multiple_of(BLOCK) || n == tools || n == tokens.len()) {
            keys.push((n, *hash.finalize().as_bytes()));
        }
        if n == tools {
            // A later hit must also match this boundary, even for identical tokens.
            hash.update(&[0xff]);
        }
    }
    keys
}

impl SharedPrefixes {
    pub fn new(
        pool: &Arc<Pool<ChatSlot>>,
        budget: usize,
        routing: Option<&Routing>,
        #[cfg(any(target_os = "macos", target_os = "linux"))] disk: Option<DiskCache>,
        tool_midpoint: bool,
    ) -> Self {
        let namespaces = [Api::OpenAI, Api::Anthropic].map(|api| {
            let base = routing.map_or([api as u8; 32], |r| r.namespace(api));
            blake3::derive_key("uzu/shared-instructions/v1", &base)
        });
        Self {
            pool: Arc::downgrade(pool),
            namespaces,
            tool_midpoint,
            index: Mutex::new(Index {
                stats: Stats {
                    budget,
                    ..Stats::default()
                },
                ..Index::default()
            }),
            capture: Mutex::new(()),
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            disk,
        }
    }

    pub fn stats(&self) -> Stats {
        let index = self.index.lock().unwrap();
        Stats {
            entries: index.entries.len(),
            ..index.stats
        }
    }

    pub fn attach(
        self: &Arc<Self>,
        session: &ChatSession,
        api: Api,
        digest: Option<Digest>,
        hit: Arc<OnceLock<Hit>>,
    ) {
        let cache = self.clone();
        let _ = session.on_fresh_prompt(move |state, tokens, tools, cancel| {
            if tokens.len() < BLOCK
                || !matches!(
                    tokio::runtime::Handle::current().runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::MultiThread
                )
            {
                return Ok((0, 0));
            }
            tokio::task::block_in_place(|| {
                cache.prepare(api, digest, state, tokens, tools, &hit, &|| cancel.is_cancelled())
            })
        });
    }

    fn prepare(
        &self,
        api: Api,
        digest: Option<Digest>,
        state: &mut dyn State,
        tokens: &[u64],
        tools: usize,
        hit: &OnceLock<Hit>,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> io::Result<(usize, usize)> {
        let namespace = super::state::adapter_namespace(self.namespaces[api as usize], digest);
        let tools = if tools >= BLOCK {
            tools
        } else {
            0
        };
        let keys = path(&namespace, tokens, tools);
        let start = Instant::now();
        let Some(pool) = self.pool.upgrade() else {
            return Ok((0, 0));
        };
        let found = self.index.lock().unwrap().longest(&keys);
        let mut cached = 0;
        let mut from_disk = false;
        if let Some((key, bytes)) = found {
            if cancelled() {
                return Err(io::ErrorKind::ConnectionAborted.into());
            }
            state.restore_checkpoint(&tokens[..key.0], &bytes)?;
            cached = key.0;
            // Keep internal tool checkpoints in RAM. Persist reused full frames.
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            if cached >= tools
                && let Some(disk) = &self.disk
            {
                disk.save_prompt(namespace, key, bytes);
            }
        } else {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            if let Some(disk) = &self.disk
                && let Ok(_write) = self.capture.try_lock()
                && let Some((i, bytes, charge)) = disk.load_prompt(&namespace, &keys, cancelled, |n| {
                    self.index.lock().unwrap().reserve(n).then(|| pool.borrow_idle_bytes(n)).flatten()
                })
            {
                // Verify the complete model state and token sequence before
                // publishing the record to other requests.
                let key = keys[i];
                state.restore_checkpoint(&tokens[..key.0], &bytes)?;
                self.index.lock().unwrap().insert(key, bytes, charge, false);
                cached = key.0;
                from_disk = true;
            }
        }
        let restore_ms = start.elapsed().as_secs_f64() * 1000.;
        let processed = self.capture_suffix(&pool, state, tokens, tools, &keys, cached, cancelled)?;
        if cached > 0 && !cancelled() {
            let _ = hit.set(Hit {
                source: if from_disk {
                    "shared_disk"
                } else {
                    "shared_ram"
                },
                ms: restore_ms,
            });
            let mut index = self.index.lock().unwrap();
            index.stats.hits += 1;
            index.stats.disk_hits += usize::from(from_disk);
            index.stats.tokens += cached;
            if index.prefilled > 0 {
                index.stats.estimated_saved_ms +=
                    (index.prefill_ms * cached as f64 / index.prefilled as f64 - restore_ms).max(0.);
            }
        }
        Ok((processed, cached))
    }

    fn capture_suffix(
        &self,
        pool: &Pool<ChatSlot>,
        state: &mut dyn State,
        tokens: &[u64],
        tools: usize,
        keys: &[Key],
        cached: usize,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> io::Result<usize> {
        let Ok(_write) = self.capture.try_lock() else {
            return Ok(cached);
        };
        // One optional full-state copy can survive edits to later tools.
        // Align it to a lookup boundary even if the next frame changes length.
        let midpoint = if self.tool_midpoint {
            tools / (2 * BLOCK) * BLOCK
        } else {
            0
        };
        // Keep the tool frame independently reusable when system text varies.
        // Keep a block boundary before the dynamic tail.
        let total = tokens.len();
        let split = tools + total.saturating_sub(tools + BLOCK) / BLOCK * BLOCK;
        let mut processed = cached;
        for end in [midpoint, tools, split, total] {
            // A hit from a longer tool frame may leave a short final tool batch.
            // Finish that batch before starting any system checkpoint.
            if end <= processed || (end != tools && end - processed < BLOCK) || cancelled() {
                continue;
            }
            let Some(&key) = keys.iter().find(|k| k.0 == end) else {
                continue;
            };
            if self.index.lock().unwrap().entries.iter().any(|e| e.key == key) {
                // Another writer won the race after lookup. The stream will
                // finish the remaining frames at their original boundaries.
                break;
            }
            let start = Instant::now();
            let mut charge = None;
            let snapshot = state.prefill_checkpoint(
                &tokens[processed..end],
                &mut |len| {
                    let mut index = self.index.lock().unwrap();
                    index.prefill_ms += start.elapsed().as_secs_f64() * 1000.;
                    index.prefilled += end - processed;
                    // The speculative copy may use spare capacity only.
                    if end == midpoint && len > index.stats.budget - index.stats.bytes {
                        return false;
                    }
                    if !index.reserve(len) {
                        return false;
                    }
                    charge = pool.borrow_idle_bytes(len);
                    charge.is_some()
                },
                cancelled,
            )?;
            processed = end;
            if let (Some(bytes), Some(charge)) = (snapshot, charge) {
                self.index.lock().unwrap().insert(key, bytes, charge, end == midpoint);
            }
        }
        Ok(processed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct RecordingState(Vec<u8>, Vec<usize>);

    impl State for RecordingState {
        fn prefill_checkpoint(
            &mut self,
            tokens: &[u64],
            reserve: &mut dyn FnMut(usize) -> bool,
            _: &(dyn Fn() -> bool + Sync),
        ) -> io::Result<Option<Vec<u8>>> {
            self.0.extend(tokens.iter().map(|&t| u8::try_from(t).unwrap()));
            self.1.push(self.0.len());
            Ok(reserve(self.0.len()).then(|| self.0.clone()))
        }

        fn restore_checkpoint(
            &mut self,
            tokens: &[u64],
            bytes: &[u8],
        ) -> io::Result<()> {
            assert!(self.0.is_empty());
            assert!(tokens.iter().copied().eq(bytes.iter().copied().map(u64::from)));
            self.0.extend_from_slice(bytes);
            Ok(())
        }
    }

    #[test]
    fn system_checkpoints_follow_the_tool_frame() {
        let tokens = vec![1; 3210 + 1700];
        let keys = path(&[0; 32], &tokens, 3210);
        let ends: Vec<_> = keys.iter().map(|key| key.0).collect();
        assert_eq!(ends, [512, 1024, 1536, 2048, 2560, 3072, 3210, 3722, 4234, 4746, 4910]);
        let longer = path(&[0; 32], &tokens, 3722);
        // A block before the first frame end is independent of later edits.
        assert_eq!(keys[..6], longer[..6]);
        // The same token count after a different frame end used different batches.
        assert_ne!(keys.last(), longer.last());
    }

    #[test]
    fn lora_shared_prompts_stay_separate_without_disk() {
        let pool = Pool::with_cache(2, 0, 200_000, ChatSlot::prepare_for_cache, || unreachable!()).unwrap();
        let cache = SharedPrefixes::new(
            &pool,
            100_000,
            None,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            None,
            true,
        );
        for expected in [0, 2048] {
            for digest in [None, Some([1; 32]), Some([2; 32])] {
                let mut state = RecordingState::default();
                let (_, cached) = cache
                    .prepare(Api::OpenAI, digest, &mut state, &[1; 2048], 2048, &OnceLock::new(), &|| false)
                    .unwrap();
                assert_eq!(cached, expected);
            }
        }
    }

    #[test]
    fn short_tool_tail_does_not_merge_into_system_prefill() {
        let pool = Pool::with_cache(2, 0, 200_000, ChatSlot::prepare_for_cache, || unreachable!()).unwrap();
        let cache = SharedPrefixes::new(
            &pool,
            100_000,
            None,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            None,
            true,
        );
        let mut state = RecordingState::default();
        cache.prepare(Api::OpenAI, None, &mut state, &[1; 6144], 6144, &OnceLock::new(), &|| false).unwrap();
        let mut state = RecordingState::default();
        let mut tokens = vec![1; 4910];
        tokens[3100] = 2;
        let result = cache.prepare(Api::OpenAI, None, &mut state, &tokens, 3210, &OnceLock::new(), &|| false).unwrap();
        assert_eq!(result, (4910, 3072));
        assert_eq!(state.1, [3210, 4234, 4910]);
    }

    #[test]
    fn shared_prefix_reuses_only_unchanged_tool_blocks() {
        for (enabled, budget, expected) in [(false, 100_000, 0), (true, 100_000, 6144), (true, 42_336, 0)] {
            let pool = Pool::with_cache(2, 0, 200_000, ChatSlot::prepare_for_cache, || unreachable!()).unwrap();
            let cache = SharedPrefixes::new(
                &pool,
                budget,
                None,
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                None,
                enabled,
            );
            let run = |tokens: &[u64], tools| {
                let mut state = RecordingState::default();
                let (processed, cached) =
                    cache.prepare(Api::OpenAI, None, &mut state, tokens, tools, &OnceLock::new(), &|| false).unwrap();
                assert_eq!(processed, tokens.len());
                assert!(tokens.iter().copied().eq(state.0.into_iter().map(u64::from)));
                assert!(cache.stats().bytes <= budget);
                cached
            };
            let mut tokens = vec![1; 15_000];
            assert_eq!(run(&tokens, 13_000), 0);
            assert_eq!(run(&tokens, 13_000), 15_000);
            tokens[13_000] = 2;
            assert_eq!(run(&tokens, 13_000), 13_000);
            // A longer last tool changes the midpoint of the new frame. The
            // original block boundary still matches if it survived eviction.
            tokens.splice(12_999..13_000, vec![3; 1025]);
            assert_eq!(run(&tokens, 14_024), expected);
            tokens[6143] = 4;
            assert_eq!(run(&tokens, 14_024), 0);
        }
    }

    #[test]
    fn shared_prefix_evicts_unused_midpoints_before_complete_frames() {
        let pool = Pool::with_cache(2, 0, 8192, ChatSlot::prepare_for_cache, || unreachable!()).unwrap();
        let cache = SharedPrefixes::new(
            &pool,
            4096,
            None,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            None,
            true,
        );
        let run = |token| {
            let mut state = RecordingState::default();
            cache.prepare(Api::OpenAI, None, &mut state, &[token; 2048], 2048, &OnceLock::new(), &|| false).unwrap()
        };
        assert_eq!(run(1), (2048, 0));
        assert_eq!(run(1), (2048, 2048));
        assert_eq!(run(2), (2048, 0));
        assert_eq!(cache.stats().evictions, 2);
        assert_eq!(pool.cache_stats().budget, 4096);
        assert_eq!(run(1), (2048, 2048));
        assert_eq!(run(2), (2048, 2048));
    }

    #[test]
    fn shared_prefix_longest_boundaries_and_budget() {
        let pool = Pool::with_cache(2, 0, 100, ChatSlot::prepare_for_cache, || unreachable!()).unwrap();
        let mut index = Index::default();
        index.stats.budget = 64;
        let mut tokens = vec![4; 1600];
        let keys = path(&[1; 32], &tokens, 700);
        for &key in &keys[1..3] {
            assert!(index.reserve(32));
            index.insert(key, vec![0; 32], pool.borrow_idle_bytes(32).unwrap(), false);
        }
        assert_eq!(pool.cache_stats().budget, 36);
        assert!(pool.borrow_idle_bytes(37).is_none());
        assert!(index.longest(&path(&[2; 32], &tokens, 700)).is_none());
        let (key, pinned) = index.longest(&keys).unwrap();
        assert_eq!(key.0, 700 + BLOCK);
        tokens[701] = 5;
        assert_eq!(index.longest(&path(&[1; 32], &tokens, 700)).unwrap().0.0, 700);
        tokens[0] = 6;
        assert!(index.longest(&path(&[1; 32], &tokens, 700)).is_none());
        assert!(!index.reserve(65));
        assert!(!index.reserve(64));
        assert_eq!(index.stats.evictions, 0);
        assert!(index.reserve(32));
        assert_eq!(index.longest(&keys).unwrap().0, key);
        assert!(!index.reserve(64));
        drop(pinned);
        assert!(index.reserve(64));
        assert_eq!(pool.cache_stats().budget, 100);
        assert!(path(&[1; 32], &tokens[..BLOCK - 1], 0).is_empty());
    }
}
