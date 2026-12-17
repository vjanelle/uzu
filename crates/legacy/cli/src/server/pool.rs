//! One admission queue for both chat APIs. No lock spans inference.
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use futures_util::{FutureExt, future::BoxFuture};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(super) struct Pool<T> {
    capacity: Arc<Semaphore>,
    active: Arc<Semaphore>,
    idle: Mutex<Vec<T>>,
    create: Box<dyn Fn() -> T + Send + Sync>,
}

pub(super) type Reservation<T> = BoxFuture<'static, Lease<T>>;

pub(super) struct Lease<T> {
    pool: Arc<Pool<T>>,
    value: Option<T>,
    _active: OwnedSemaphorePermit,
    _capacity: OwnedSemaphorePermit,
}

impl<T: Send + 'static> Pool<T> {
    pub fn new(
        parallel: usize,
        queued: usize,
        create: impl Fn() -> T + Send + Sync + 'static,
    ) -> Result<Arc<Self>> {
        ensure!(parallel > 0, "--max-parallel must be positive");
        ensure!(parallel.saturating_add(queued) <= Semaphore::MAX_PERMITS, "chat capacity is too large");
        Ok(Arc::new(Self {
            capacity: Arc::new(Semaphore::new(parallel + queued)),
            active: Arc::new(Semaphore::new(parallel)),
            idle: Mutex::default(),
            create: Box::new(create),
        }))
    }

    pub fn reserve(self: &Arc<Self>) -> Option<Reservation<T>> {
        let capacity = self.capacity.clone().try_acquire_owned().ok()?;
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
            let idle = pool.idle.lock().unwrap().pop();
            let value = Some(idle.unwrap_or_else(|| (pool.create)()));
            Lease {
                pool,
                value,
                _active: active,
                _capacity: capacity,
            }
        }))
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
        self.pool.idle.lock().unwrap().push(self.value.take().unwrap());
    }
}

#[cfg(test)]
#[path = "../../unit/server/pool_test.rs"]
mod tests;
