//! One admission queue for both chat APIs. No lock spans inference.
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Result, ensure};
use futures_util::{FutureExt, future::BoxFuture};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(super) struct Pool<T> {
    capacity: Arc<Semaphore>,
    active: Arc<Semaphore>,
    total: usize,
    stopping: AtomicBool,
    before_evict: fn(&mut T),
    evict: Option<Box<dyn Fn(T, usize) + Send + Sync>>,
    slots: Arc<Mutex<Slots<T>>>,
    prepare: fn(&T) -> Option<usize>,
    create: Box<dyn Fn() -> T + Send + Sync>,
}

struct Slots<T> {
    // Oldest first. The weight of an idle session cannot change until it is leased.
    idle: Vec<(T, usize)>,
    used: usize,
    budget: usize,
    evictions: usize,
}

#[derive(Clone, Copy, serde::Serialize)]
pub(super) struct CacheStats {
    pub idle: usize,
    pub bytes: usize,
    pub budget: usize,
    pub evictions: usize,
}

// The shutdown worker can outlive the flush deadline. Release the idle
// charge only when the worker releases its session.
pub(super) struct IdleCharge<T> {
    slots: Arc<Mutex<Slots<T>>>,
    bytes: usize,
}

impl<T> Drop for IdleCharge<T> {
    fn drop(&mut self) {
        self.slots.lock().unwrap().used -= self.bytes;
    }
}

// Shared checkpoints borrow unused space. An empty cache leaves the full
// budget available to conversation slots. Failed exports return the charge.
pub(super) struct SharedCharge<T> {
    slots: Arc<Mutex<Slots<T>>>,
    bytes: usize,
}

impl<T> Drop for SharedCharge<T> {
    fn drop(&mut self) {
        self.slots.lock().unwrap().budget += self.bytes;
    }
}

pub(super) type Reservation<T> = BoxFuture<'static, Admission<T>>;

pub(super) struct Admission<T> {
    pool: Arc<Pool<T>>,
    _active: OwnedSemaphorePermit,
    _capacity: OwnedSemaphorePermit,
}

pub(super) struct Lease<T> {
    admission: Arc<Admission<T>>,
    value: Option<T>,
    retain: bool,
}

impl<T: Send + 'static> Pool<T> {
    pub fn new(
        parallel: usize,
        queued: usize,
        create: impl Fn() -> T + Send + Sync + 'static,
    ) -> Result<Arc<Self>> {
        // Without byte accounting, keep the original limit of one session per permit.
        Self::with_cache(parallel, queued, parallel, |_| Some(1), create)
    }

    pub fn with_cache(
        parallel: usize,
        queued: usize,
        budget: usize,
        prepare: fn(&T) -> Option<usize>,
        create: impl Fn() -> T + Send + Sync + 'static,
    ) -> Result<Arc<Self>> {
        ensure!(parallel > 0, "--max-parallel must be positive");
        ensure!(parallel.saturating_add(queued) <= Semaphore::MAX_PERMITS, "chat capacity is too large");
        Ok(Arc::new(Self {
            capacity: Arc::new(Semaphore::new(parallel + queued)),
            active: Arc::new(Semaphore::new(parallel)),
            total: parallel + queued,
            stopping: AtomicBool::new(false),
            before_evict: |_| {},
            evict: None,
            slots: Arc::new(Mutex::new(Slots {
                idle: Vec::new(),
                used: 0,
                budget,
                evictions: 0,
            })),
            prepare,
            create: Box::new(create),
        }))
    }

    // This hook runs under the pool lock. Publish only a fixed-size key here.
    pub fn before_evict(
        &mut self,
        track: fn(&mut T),
    ) {
        self.before_evict = track;
    }

    pub fn on_evict(
        &mut self,
        evict: impl Fn(T, usize) + Send + Sync + 'static,
    ) {
        self.evict = Some(Box::new(evict));
    }

    // Close admission before waiting for all queued requests and active reviews.
    pub async fn drain(&self) {
        self.stopping.store(true, Ordering::Release);
        let mut left = self.total;
        while left > 0 {
            let n = left.min(u32::MAX as usize);
            self.capacity.acquire_many(n as u32).await.unwrap().forget();
            left -= n;
        }
    }

    // Keep this session charged to the pool until the shutdown export finishes.
    pub fn take_newest(&self) -> Option<(T, IdleCharge<T>)> {
        let (slot, bytes) = self.slots.lock().unwrap().idle.pop()?;
        Some((
            slot,
            IdleCharge {
                slots: self.slots.clone(),
                bytes,
            },
        ))
    }

    pub fn borrow_idle_bytes(
        &self,
        bytes: usize,
    ) -> Option<SharedCharge<T>> {
        let mut slots = self.slots.lock().unwrap();
        if bytes > slots.budget - slots.used {
            return None;
        }
        slots.budget -= bytes;
        Some(SharedCharge {
            slots: self.slots.clone(),
            bytes,
        })
    }

    pub fn cache_stats(&self) -> CacheStats {
        let slots = self.slots.lock().unwrap();
        CacheStats {
            idle: slots.idle.len(),
            bytes: slots.used,
            budget: slots.budget,
            evictions: slots.evictions,
        }
    }

    #[cfg(test)]
    pub fn reserve(self: &Arc<Self>) -> Option<BoxFuture<'static, Lease<T>>> {
        Some(self.admit()?.map(Admission::any).boxed())
    }

    pub fn admit(self: &Arc<Self>) -> Option<Reservation<T>> {
        let capacity = self.capacity.clone().try_acquire_owned().ok()?;
        if self.stopping.load(Ordering::Acquire) {
            return None;
        }
        // Join the FIFO before spawning the response task. An exhausted task
        // budget would let the first poll yield before Tokio queues this request.
        let mut wait = Box::pin(self.active.clone().acquire_owned());
        let ready = tokio::task::coop::unconstrained(wait.as_mut()).now_or_never();
        let pool = self.clone();
        Some(Box::pin(async move {
            let active = match ready {
                Some(result) => result,
                None => wait.await,
            }
            .expect("the pool never closes its semaphore");
            Admission {
                pool,
                _active: active,
                _capacity: capacity,
            }
        }))
    }
}

impl<T> Admission<T> {
    // Isolate requests whose normalized history cannot identify a cache entry.
    pub fn uncached(
        self,
        init: impl FnOnce(&mut T),
    ) -> Lease<T> {
        let mut lease = self.select(|_| None, init);
        lease.retain = false;
        lease
    }

    #[cfg(test)]
    pub fn any(self) -> Lease<T> {
        self.lease(|_| Some(()), |_| {})
    }

    // A miss needs a fresh session. The next queued request may still need the
    // most recently released session, even if every permit is in use.
    pub fn lease<K: Ord>(
        self,
        mut rank: impl FnMut(&T) -> Option<K>,
        init: impl FnOnce(&mut T),
    ) -> Lease<T> {
        self.select(
            |idle| {
                idle.iter()
                    .enumerate()
                    .filter_map(|(i, (slot, _))| rank(slot).map(|key| (key, i)))
                    .max()
                    .map(|(_, i)| i)
            },
            init,
        )
    }

    // The selector can check all idle branches before it chooses a slot.
    pub(super) fn select(
        self,
        select: impl FnOnce(&[(T, usize)]) -> Option<usize>,
        init: impl FnOnce(&mut T),
    ) -> Lease<T> {
        let idle = {
            let mut slots = self.pool.slots.lock().unwrap();
            select(&slots.idle).map(|index| {
                let (value, weight) = slots.idle.remove(index);
                slots.used -= weight;
                value
            })
        };
        let value = idle.unwrap_or_else(|| {
            let mut slot = (self.pool.create)();
            init(&mut slot);
            slot
        });
        Lease {
            admission: Arc::new(self),
            value: Some(value),
            retain: true,
        }
    }
}

impl<T> Lease<T> {
    // Inspect fixed-size keys only. Do not perform I/O while the pool is locked.
    pub fn with_idle<R>(
        &self,
        inspect: impl FnOnce(&[(T, usize)]) -> R,
    ) -> R {
        inspect(&self.admission.pool.slots.lock().unwrap().idle)
    }

    pub fn hold(&self) -> Arc<Admission<T>> {
        self.admission.clone()
    }

    pub fn replace(
        &mut self,
        value: T,
    ) {
        self.value = Some(value);
    }
}

impl<T> std::ops::Deref for Lease<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value.as_ref().unwrap()
    }
}

impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        // Publish the session before the active permit wakes the next waiter.
        let value = self.value.take().unwrap();
        if !self.retain {
            return;
        }
        let pool = &self.admission.pool;
        let weight = (pool.prepare)(&value);
        if weight == Some(0) {
            return;
        }
        // Drop GPU buffers outside the pool lock. An oversized entry should
        // never evict useful smaller sessions just to be discarded itself.
        let mut evicted = Vec::new();
        let mut slots = pool.slots.lock().unwrap();
        let Some(weight) = weight.filter(|&n| n <= slots.budget) else {
            slots.evictions += 1;
            drop(slots);
            if let (Some(size), Some(save)) = (weight, &pool.evict) {
                save(value, size);
            }
            return;
        };
        while slots.used > slots.budget - weight {
            let (mut oldest, size) = slots.idle.remove(0);
            (pool.before_evict)(&mut oldest);
            slots.used -= size;
            slots.evictions += 1;
            evicted.push((oldest, size));
        }
        slots.used += weight;
        slots.idle.push((value, weight));
        drop(slots);
        if let Some(save) = &pool.evict {
            for (victim, size) in evicted {
                save(victim, size);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../unit/server/pool_test.rs"]
pub(super) mod tests;
