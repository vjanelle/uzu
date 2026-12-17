//! Private, immutable chat snapshots. Run file operations on blocking workers.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod directory;
pub(super) mod identity;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod record;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod store;

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) use record::Header;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) use store::{DiskStore, PinnedRecord, Stats};

#[cfg(test)]
#[path = "../../../unit/server/disk_cache_test.rs"]
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod tests;
