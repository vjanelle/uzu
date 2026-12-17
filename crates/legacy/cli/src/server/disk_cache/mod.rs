//! Private, immutable chat snapshots. Run file operations on blocking workers.
mod directory;
mod record;
mod store;

pub(super) use record::Header;
pub(super) use store::{DiskStore, PinnedRecord, Stats};

#[cfg(test)]
#[path = "../../../unit/server/disk_cache_test.rs"]
mod tests;
