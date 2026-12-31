use std::{
    fs::{self, File},
    io::{self, Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, SystemTime},
};

use super::{DiskStore, Header, PinnedRecord, Stats};

const KEY: [u8; 32] = [123; 32];
const LIMIT: u64 = 32 << 20;
const FLOOR: u64 = 5 << 30;

fn header(
    tag: u8,
    len: u64,
) -> Header {
    Header {
        namespace: [42; 32],
        visible: [43; 32],
        complete: [44; 32],
        state: [tag; 32],
        message_count: 2,
        metadata_len: 1,
        state_len: len - 1,
    }
}

fn put(
    store: &DiskStore,
    tag: u8,
) -> [u8; 32] {
    let h = header(tag, 2);
    store.put(&h, 2, |out| out.write_all(&[tag; 2])).unwrap();
    store.headers().into_iter().find(|(_, saved)| *saved == h).unwrap().0
}

fn path(
    root: &Path,
    id: [u8; 32],
) -> PathBuf {
    root.join(format!("{}.uzu", blake3::Hash::from_bytes(id).to_hex()))
}

fn read(
    store: &DiskStore,
    id: [u8; 32],
) -> io::Result<Vec<u8>> {
    let mut pin: PinnedRecord = store.try_pin(id).ok_or(io::ErrorKind::NotFound)?;
    let mut data = vec![];
    pin.read_to_end(&mut data)?;
    pin.mark_used()?;
    Ok(data)
}

#[test]
fn disk_cache_plaintext_stream_checks_each_chunk() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let canary = b"synthetic-secret";
    let chunk = (8 << 20) - blake3::OUT_LEN;
    let mut original = vec![11; canary.len() + 2 * chunk];
    original[..canary.len()].copy_from_slice(canary);
    original[canary.len()..2 * canary.len()].copy_from_slice(canary);
    let len = original.len() as u64;
    let expected = Header {
        metadata_len: canary.len() as u64,
        state_len: (2 * chunk) as u64,
        ..header(17, len)
    };
    store
        .put(&expected, len, |out| {
            for bytes in original.chunks(731) {
                out.write_all(bytes)?;
            }
            Ok(())
        })
        .unwrap();
    let (id, h) = store.headers()[0];
    assert!(h == expected);
    let file = path(&root, id);
    let record = fs::read(&file).unwrap();
    assert_eq!(&record[..8], b"UZUPFX02");
    assert_eq!(record.windows(canary.len()).filter(|&w| w == canary).count(), 2);
    assert_eq!(store.stats().bytes, record.len() as u64);
    assert_eq!(fs::metadata(&root).unwrap().mode() & 0o7777, 0o700);
    assert_eq!(fs::metadata(&file).unwrap().mode() & 0o7777, 0o600);
    drop(store);
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert_eq!(read(&store, id).unwrap(), original);

    // A bad checksum invalidates the record. Restore it before each mutation.
    drop(store);
    let intact = || {
        let mut output = File::options().create(true).truncate(true).write(true).mode(0o600).open(&file).unwrap();
        output.write_all(&record).unwrap();
        drop(output);
        DiskStore::open(&root, LIMIT).unwrap()
    };
    let store = intact();
    let mut changed = record.clone();
    let offset = record.len() - 2 * (chunk + blake3::OUT_LEN);
    changed[offset..].rotate_left(chunk + blake3::OUT_LEN);
    fs::write(&file, &changed).unwrap();
    let reordered = read(&store, id);
    assert!(reordered.is_err());
    assert!(store.headers().is_empty());
    drop(store);
    for index in [0, 8, 50, offset - 1, offset, record.len() - 1] {
        let store = intact();
        changed.clone_from(&record);
        changed[index] ^= 1;
        fs::write(&file, &changed).unwrap();
        assert!(read(&store, id).is_err());
    }
    let store = intact();
    fs::write(&file, &record[..record.len() - 1]).unwrap();
    assert!(read(&store, id).is_err());
    drop(store);
    let store = intact();
    let mut pin = store.try_pin(id).unwrap();
    assert!(*pin.header() == h);
    assert!(pin.mark_used().is_err());
    File::options().append(true).open(&file).unwrap().write_all(&[0]).unwrap();
    assert!(io::copy(&mut pin, &mut io::sink()).is_err());
}

#[test]
fn disk_cache_transient_and_replaced_record() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let file = path(&root, id);
    let moved = file.with_extension("moved");
    fs::rename(&file, &moved).unwrap();
    assert!(store.try_pin(id).is_none());
    assert_eq!(store.headers().len(), 1);
    fs::rename(&moved, &file).unwrap();
    assert_eq!(read(&store, id).unwrap(), [1, 1]);

    let mut pin = store.try_pin(id).unwrap();
    let mut data = fs::read(&file).unwrap();
    fs::rename(&file, &moved).unwrap();
    File::options().write(true).create_new(true).mode(0o600).open(&file).unwrap().write_all(&data).unwrap();
    *data.last_mut().unwrap() ^= 1;
    fs::write(&moved, &data).unwrap();
    assert!(io::copy(&mut pin, &mut io::sink()).is_err());
    assert!(store.headers().is_empty());
    assert!(file.exists());
    drop(pin);
    drop(store);
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

#[test]
fn disk_cache_preserves_files() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let file = path(&root, id);
    let committed_before = fs::read(&file).unwrap();
    let h = header(2, 2);
    assert!(
        store
            .put(&h, 2, |out| {
                out.write_all(&[1, 2])?;
                assert!(store.try_pin(id).is_some());
                assert!(store.put(&h, 2, |_| panic!()).is_err());
                Err(io::ErrorKind::Interrupted.into())
            })
            .is_err()
    );
    assert!(store.put(&h, 2, |out| out.write_all(&[1])).is_err());
    assert!(store.put(&h, 2, |out| out.write_all(&[1, 2, 3])).is_err());
    for len in [LIMIT, u64::MAX] {
        assert!(store.put(&header(2, len), len, |_| panic!()).is_err());
    }
    assert_eq!(store.stats().entries, 1);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    let committed_after_failed_write = fs::read(&file).unwrap();
    assert_eq!(committed_after_failed_write, committed_before);
    drop(store);
    let abandoned = path(&root, [31; 32]).with_extension("tmp");
    File::options().create_new(true).write(true).mode(0o600).open(&abandoned).unwrap();
    let unrelated = root.join("other.tmp");
    fs::write(&unrelated, "other").unwrap();
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert!(unrelated.exists() && !abandoned.exists());
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

#[test]
fn disk_cache_lru() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let first = put(&store, 1);
    let size = store.stats().bytes;
    let second = put(&store, 2);
    let third = put(&store, 3);
    drop(store);
    for (index, id) in [first, second, third].into_iter().enumerate() {
        File::open(path(&root, id))
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(index as u64 + 1))
            .unwrap();
    }
    let store = DiskStore::open(&root, size * 3).unwrap();
    let pin = store.try_pin(first).unwrap();
    assert!(store.try_pin(first).is_none());
    let fourth = put(&store, 4);
    let pinned_survived = path(&root, first).exists();
    let evicted_oldest = !path(&root, second).exists();
    let Stats {
        entries: records,
        ..
    } = store.stats();
    assert!(pinned_survived && evicted_oldest && records <= 4096);
    assert_eq!(records, 3);
    assert_eq!(store.stats().evictions, 1);
    store.protect(fourth);
    store.protect(third);
    assert!(store.put(&header(5, 2), 2, |_| panic!()).is_err());
    drop(pin);
    assert_eq!(read(&store, first).unwrap(), [1, 1]);
    drop(store);
    let store = DiskStore::open(&root, 2 * size).unwrap();
    assert!(store.try_pin(third).is_none());
    assert_eq!(read(&store, first).unwrap(), [1, 1]);
    assert_eq!(read(&store, fourth).unwrap(), [4, 4]);
}

#[test]
fn disk_cache_truncated_before_startup_releases_space() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let file = path(&root, put(&store, 1));
    let size = store.stats().bytes;
    drop(store);
    File::options().write(true).open(&file).unwrap().set_len(size - 1).unwrap();
    let store = DiskStore::open(&root, size).unwrap();
    assert!(!file.exists());
    assert_eq!(store.stats().bytes, 0);
    assert_eq!(store.stats().entries, 0);
    let replacement = put(&store, 2);
    assert_eq!(read(&store, replacement).unwrap(), [2, 2]);
}

#[test]
fn disk_cache_forgets_invalid_header_without_removing_file() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let file = path(&root, id);
    let mut bytes = fs::read(&file).unwrap();
    bytes[50] ^= 1;
    fs::write(&file, &bytes).unwrap();
    assert!(store.try_pin(id).is_none());
    assert!(store.headers().is_empty());
    assert_eq!(fs::read(&file).unwrap(), bytes);
    assert_eq!(store.stats().bytes, bytes.len() as u64);
    assert_eq!(store.stats().entries, 1);
    assert_ne!(put(&store, 1), id);
}

#[test]
fn disk_cache_space_floor() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let open = |bytes| DiskStore::open_with_free(&root, LIMIT, Some(bytes));
    assert_eq!(open(FLOOR - 1).err().unwrap().kind(), io::ErrorKind::StorageFull);
    let mut store = open(FLOOR + LIMIT).unwrap();
    let id = put(&store, 1);
    let size = store.stats().bytes;
    store.set_free_for_test(FLOOR + size - 1);
    assert!(store.put(&header(2, 2), 2, |_| panic!()).is_err());
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
    store.set_free_for_test(FLOOR + size);
    put(&store, 2);
    assert_eq!(store.stats().entries, 2);
}

#[test]
fn disk_cache_private_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let alias = tmp.path().join("alias");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let file = path(&root, id);
    let outside = tmp.path().join("outside");
    fs::rename(&file, &outside).unwrap();
    symlink(&outside, &file).unwrap();
    assert!(store.try_pin(id).is_none());
    drop(store);
    symlink(&root, &alias).unwrap();
    assert!(DiskStore::open(&alias, LIMIT).is_err());
    assert!(DiskStore::open(&root, LIMIT).is_err());
    assert!(outside.exists());
}

#[test]
fn disk_cache_exclusive_lock() {
    const CHILD: &str = "UZU_TEST_DISK_CACHE_LOCK";
    if let Some(root) = std::env::var_os(CHILD) {
        assert!(DiskStore::open(Path::new(&root), LIMIT).is_err());
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let pin = store.try_pin(id).unwrap();
    drop(store);
    let status = Command::new(std::env::current_exe().unwrap())
        .arg("disk_cache_exclusive_lock")
        .env(CHILD, &root)
        .status()
        .unwrap();
    assert!(status.success());
    drop(pin);
    assert!(DiskStore::open(&root, LIMIT).is_ok());
}

#[test]
fn disk_cache_ignores_legacy_records_without_reading_a_key() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    assert!(DiskStore::open(&root, 0).is_err());
    assert!(!root.exists());
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    drop(store);
    let file = path(&root, id);
    let mut legacy = fs::read(&file).unwrap();
    legacy[..8].copy_from_slice(b"UZUPFX01");
    fs::write(&file, &legacy).unwrap();
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert!(store.headers().is_empty());
    assert_eq!(store.stats().bytes, legacy.len() as u64);
    let new_id = put(&store, 2);
    assert_eq!(read(&store, new_id).unwrap(), [2, 2]);
    assert_eq!(fs::read(&file).unwrap(), legacy);
}

#[test]
fn disk_cache_refuses_a_replaced_temporary_file() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let outside = tmp.path().join("outside");
    fs::write(&outside, b"intact").unwrap();
    let result = store.put(&header(2, 2), 2, |out| {
        out.write_all(&[2, 2])?;
        let temp = fs::read_dir(&root)?
            .map(|entry| entry.unwrap().path())
            .find(|p| p.extension().is_some_and(|e| e == "tmp"))
            .unwrap();
        fs::remove_file(&temp)?;
        symlink(&outside, temp)
    });
    assert!(result.is_err());
    assert_eq!(fs::read(outside).unwrap(), b"intact");
    assert_eq!(store.stats().entries, 1);
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

#[test]
fn disk_cache_limit_includes_skipped_files() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    drop(store);
    // Simulate private records with an incompatible layout.
    for i in 0..4095u32 {
        let mut opaque = [0; 32];
        opaque[..4].copy_from_slice(&i.to_le_bytes());
        File::options()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path(&root, opaque))
            .unwrap()
            .write_all(b"unknown!")
            .unwrap();
    }
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert_eq!(store.headers().len(), 1);
    let pin = store.try_pin(id).unwrap();
    assert!(store.put(&header(2, 2), 2, |_| panic!()).is_err());
    drop(pin);
    let next = put(&store, 2);
    assert_eq!(store.stats().entries, 4096);
    assert_eq!(store.stats().bytes, 4095 * 8 + fs::metadata(path(&root, next)).unwrap().len());
    assert!(!path(&root, id).exists());
    assert_eq!(read(&store, next).unwrap(), [2, 2]);
}

#[test]
fn disk_cache_bad_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(store.put(&header(2, 2), 2, |out| out.write_all(&[2, 2])).is_err());
    assert!(store.try_pin(id).is_none());
    drop(store);
    assert!(DiskStore::open(&root, LIMIT).is_err());
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(path(&root, id), fs::Permissions::from_mode(0o640)).unwrap();
    assert!(DiskStore::open(&root, LIMIT).is_err());
}

#[test]
fn disk_cache_rename_never_overwrites_a_destination() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let mut destination = PathBuf::new();
    let result = store.put(&header(2, 2), 2, |out| {
        out.write_all(&[2, 2])?;
        destination = fs::read_dir(&root)?
            .map(|entry| entry.unwrap().path())
            .find(|p| p.extension().is_some_and(|e| e == "tmp"))
            .unwrap()
            .with_extension("uzu");
        fs::write(&destination, b"intact")
    });
    assert!(result.is_err());
    assert_eq!(fs::read(&destination).unwrap(), b"intact");
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    assert_eq!(store.stats().entries, 1);
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

#[test]
fn disk_cache_failed_unlink_blocks_another_save() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let size = store.stats().bytes;
    drop(store);
    let store = DiskStore::open(&root, 2 * size).unwrap();
    let failed = store.put(&header(2, 2), 2, |out| {
        out.write_all(&[2, 2])?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500))?;
        Err(io::ErrorKind::Interrupted.into())
    });
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(failed.unwrap_err().kind(), io::ErrorKind::Interrupted);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    assert!(store.put(&header(3, 2), 2, |out| out.write_all(&[3, 3])).is_err());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
    drop(store);
    let store = DiskStore::open(&root, 2 * size).unwrap();
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    put(&store, 3);
    assert_eq!(store.stats().bytes, 2 * size);
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

#[test]
fn disk_cache_missing_section_fails_before_eviction() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    let size = store.stats().bytes;
    drop(store);
    let store = DiskStore::open(&root, size).unwrap();
    for (metadata_len, state_len) in [(0, 2), (2, 0)] {
        let invalid = Header {
            metadata_len,
            state_len,
            ..header(2, 2)
        };
        let result = store.put(&invalid, 2, |out| out.write_all(&[2, 2]));
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert_eq!(store.stats().evictions, 0);
        assert_eq!(read(&store, id).unwrap(), [1, 1]);
    }
}

#[test]
fn disk_cache_skips_checksummed_header_without_metadata() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("cache");
    let store = DiskStore::open(&root, LIMIT).unwrap();
    let id = put(&store, 1);
    drop(store);
    let other = [13; 32];
    let mut file = File::options().create_new(true).write(true).mode(0o600).open(path(&root, other)).unwrap();
    let invalid = Header {
        metadata_len: 0,
        state_len: 2,
        ..header(2, 2)
    };
    super::record::write_record(&mut file, other, &invalid, |out| out.write_all(&[2, 2])).unwrap();
    drop(file);
    let store = DiskStore::open(&root, LIMIT).unwrap();
    assert!(store.try_pin(other).is_none());
    assert_eq!(store.headers().len(), 1);
    assert_eq!(read(&store, id).unwrap(), [1, 1]);
}

use super::identity::{ArtifactGuard, Candidates, History, HistoryKey, scope};
use crate::server::{
    chat_tool_calls::{OaiFunctionCall, OaiToolCall, WireDeltas, tool_call_result_block},
    dashboard::Api,
    request_info::ServerKey,
};
use serde_json::json;
use shoji::types::{basic::ToolCall, session::chat::ChatMessage};

#[test]
fn disk_cache_scope_and_branches() {
    let credential = ServerKey::new(Some("synthetic".into())).unwrap();
    let other = ServerKey::new(Some("changed".into())).unwrap();
    let unkeyed = ServerKey::new(None).unwrap();
    assert!(unkeyed.permits_disk("::1".parse().unwrap()));
    assert!(!unkeyed.permits_disk("0.0.0.0".parse().unwrap()));
    assert!(credential.permits_disk("0.0.0.0".parse().unwrap()));
    let namespace = scope(&KEY, &credential, Api::Anthropic);
    let wrong_credential = namespace == scope(&KEY, &other, Api::Anthropic);
    let cross_api = namespace == scope(&KEY, &credential, Api::OpenAI);
    assert!(namespace != scope(&KEY, &unkeyed, Api::Anthropic));

    let id = Some("session-A");
    let mut saved = vec![
        ChatMessage::user().with_text("question".into()),
        ChatMessage::assistant().with_reasoning("private".into()).with_text("answer".into()),
    ];
    let mut incoming = vec![
        saved[0].clone(),
        ChatMessage::assistant().with_text("answer".into()),
        ChatMessage::user().with_text("more".into()),
    ];
    let record = History::new(id);
    assert!(record.matches_history(&incoming, id, &saved));
    let wrong_session = record.matches_history(&incoming, Some("session-B"), &saved);
    assert!(!record.matches_history(&incoming, None, &saved));
    assert!(!record.matches_history(&incoming[..2], id, &saved));
    assert!(!record.matches_history(&incoming[..1], id, &saved));
    let key = record.key(&saved, &namespace).unwrap();
    let mut candidates = Candidates::new(&incoming, id, &namespace);
    candidates.disk([1; 32], key);
    assert_eq!(candidates.longest(), Some([1; 32]));
    candidates.ram(key);
    assert!(candidates.accepts(key));
    saved[1] = ChatMessage::assistant().with_reasoning("different".into()).with_text("answer".into());
    let other_key = record.key(&saved, &namespace).unwrap();
    candidates.ram(other_key);
    let ambiguous = candidates.accepts(key) || candidates.accepts(other_key) || candidates.longest().is_some();
    assert!(!wrong_session && !wrong_credential && !cross_api && !ambiguous);
    incoming[1] = ChatMessage::assistant().with_reasoning("edited".into()).with_text("answer".into());
    assert!(!record.matches_history(&incoming, id, &saved));
    incoming[0] = ChatMessage::user().with_text("edit".into());
    assert!(HistoryKey::prefixes(&incoming, id, &namespace)[1].visible != other_key.visible);
}

#[test]
fn disk_cache_anonymous_tool_echo() {
    let call = |id: &str, args: &str| ToolCall {
        identifier: Some(id.into()),
        name: "read".into(),
        arguments: shoji::types::basic::Value {
            json: args.into(),
        },
    };
    let mut deltas = WireDeltas::default();
    for (id, name, args) in [("wire", "read", r#"{"limit":"#), ("", "", r#"5,"order":[1,2]}"#)] {
        deltas.push(&OaiToolCall {
            index: Some(0),
            id: id.into(),
            kind: "function".into(),
            function: OaiFunctionCall {
                name: name.into(),
                arguments: args.into(),
            },
        });
    }
    let mut record = History::new(None);
    let mut saved = vec![
        ChatMessage::user().with_text("start".into()),
        ChatMessage::assistant()
            .with_reasoning("hidden".into())
            .with_tool_call(call("sampled", r#"{"limit":"5","order":"[1,2]"}"#)),
    ];
    assert!(record.record(&saved, deltas.finish().unwrap()));
    let result = |id: &str| ChatMessage::tool().with_block(tool_call_result_block(id, "ok".into()));
    let echo = |id: &str, args: &str| {
        vec![
            saved[0].clone(),
            ChatMessage::assistant().with_reasoning("hidden".into()).with_tool_call(call(id, args)),
            result(id),
        ]
    };
    let args = r#"{"limit":5,"order":[1,2]}"#;
    let mut request = echo("wire", args);
    let exact_echo = record.matches_history(&request, None, &saved);
    let reordered = echo("wire", r#"{ "order": [1, 2], "limit": 5 }"#);
    let reordered_object_keys = record.matches_history(&reordered, None, &saved);
    assert!(exact_echo && reordered_object_keys);
    assert!(HistoryKey::prefixes(&reordered, None, &KEY)[1].visible == record.key(&saved, &KEY).unwrap().visible);
    let mut identified_echo = echo("different", args);
    identified_echo[1].content.remove(0);
    let id = Some("session-A");
    let identified = History::new(id);
    let key = identified.key(&saved, &KEY).unwrap();
    assert!(identified.matches_history(&identified_echo, id, &saved));
    assert!(HistoryKey::prefixes(&identified_echo, id, &KEY)[1].visible == key.visible);
    identified_echo[1] = ChatMessage::assistant().with_tool_call(call("different", r#"{"limit":6,"order":[1,2]}"#));
    assert!(!identified.matches_history(&identified_echo, id, &saved));
    let changed_id = record.matches_history(&echo("sampled", args), None, &saved);
    let changed_type = record.matches_history(&echo("wire", r#"{"limit":"5","order":[1,2]}"#), None, &saved);
    assert!(!record.matches_history(&echo("wire", r#"{"limit":5,"order":[2,1]}"#), None, &saved));
    request[1].content.remove(0);
    let anonymous_omission = record.matches_history(&request, None, &saved);
    assert!(!changed_id && !changed_type && !anonymous_omission);
    request = echo("wire", args);
    request[2] = result("sampled");
    assert!(!record.matches_history(&request, None, &saved));
    request = echo("wire", args);
    saved.push(request[2].clone());
    saved.push(ChatMessage::assistant().with_text("reply".into()));
    assert!(record.record(&saved, vec![]));
    request.push(saved[3].clone());
    request.push(ChatMessage::user().with_text("again".into()));
    let restored: History = serde_json::from_slice(&serde_json::to_vec(&record).unwrap()).unwrap();
    assert!(restored.matches_history(&request, None, &saved));
    request[1].metadata.values.insert("changed".into(), json!(true).into());
    assert!(!restored.matches_history(&request, None, &saved));
}

#[test]
fn disk_cache_local_content_and_layout() {
    let fingerprint = |root: &Path, layout: &[u8]| ArtifactGuard::capture(root)?.fingerprint(root, layout);
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("speculator")).unwrap();
    let files = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "encoding.json",
        "speculator/model.safetensors",
        "speculator/config.json",
        "speculator/shapes.json",
    ];
    for name in files {
        fs::write(root.join(name), b"fixture").unwrap();
    }
    let original = fingerprint(root, b"layout").unwrap();
    for name in files {
        fs::write(root.join(name), b"changed").unwrap();
        assert!(fingerprint(root, b"layout").unwrap() != original);
        fs::write(root.join(name), b"fixture").unwrap();
    }
    assert!(fingerprint(root, b"updated").unwrap() != original);
    assert!(fingerprint(root, b"layout").unwrap() == original);
    fs::remove_file(root.join("speculator/model.safetensors")).unwrap();
    assert!(fingerprint(root, b"layout").is_err());
}

#[test]
fn disk_cache_rejects_ambiguous_result_links() {
    let call = ToolCall {
        identifier: Some("same-id".into()),
        name: "read".into(),
        arguments: json!({}).into(),
    };
    let saved = vec![ChatMessage::assistant().with_tool_call(call.clone()).with_tool_call(call.clone())];
    let mut incoming = saved.clone();
    incoming.push(ChatMessage::tool().with_block(tool_call_result_block("same-id", "ok".into())));
    let mut record = History::new(None);
    assert!(!record.matches_history(&incoming, None, &saved));
    assert!(!record.record(&saved, vec![call.clone(), call]));
}

#[test]
fn disk_cache_rejects_replacement_between_load_and_fingerprint() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::create_dir(root.join("speculator")).unwrap();
    let names = [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "speculator/config.json",
        "speculator/model.safetensors",
        "encoding.json",
        "speculator/shapes.json",
    ];
    for name in names {
        fs::write(root.join(name), b"loaded!").unwrap();
    }
    for name in names {
        let before = ArtifactGuard::capture(root).unwrap();
        let loaded = before.fingerprint(root, b"layout").unwrap();
        let replacement = root.join("replacement");
        fs::write(&replacement, b"changed").unwrap();
        fs::rename(replacement, root.join(name)).unwrap();
        assert!(before.fingerprint(root, b"layout").is_err());
        let after = ArtifactGuard::capture(root).unwrap();
        assert!(after.fingerprint(root, b"layout").unwrap() != loaded);
        fs::write(root.join(name), b"loaded!").unwrap();
        assert!(after.fingerprint(root, b"layout").is_err());
    }
}

// Use Nagare's real Qwen4 encoding with a small deterministic token backend.
// Pause the backend during transfers to test cancellation and writer overload.
mod lifecycle {
    use std::{
        any::Any,
        io::{self, Read, Write},
        pin::Pin,
        sync::{Arc, Mutex as StdMutex},
    };

    use futures_util::FutureExt;
    use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};
    use shoji::{
        traits::backend::{
            Backend, Error, Instance as BackendInstance, InstanceStream, NoMetricsStream, State, chat_token,
            chat_token::{Instance as TokenInstance, StreamConfig, StreamInput, StreamOutput, TokenStreamMetrics},
        },
        types::{
            basic::{ReasoningEffort, SamplingParameters, Token},
            model::{Model, ModelAccessibility, ModelSource, ModelSpecialization},
            session::chat::{ChatConfig, ChatMessage, ChatReplyFinishReason},
        },
    };
    use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};
    use tokio::time::{Instant, timeout};
    use tokio_util::sync::CancellationToken;
    use uzu::session::chat::ChatInstance;

    use super::*;
    use crate::server::{
        dashboard::{Api, CacheStatus},
        disk_cache::{identity::Routing, worker::DiskCache},
        pool::Pool,
        state::ChatSlot,
    };

    struct Accepted(Vec<u64>, Arc<Gates>, (u64, u64));

    #[derive(Default)]
    struct Gates {
        reply: StdMutex<Option<&'static str>>,
        seeds: StdMutex<(u64, u64)>,
        split_reply: StdMutex<bool>,
        streams: std::sync::atomic::AtomicUsize,
        states: std::sync::atomic::AtomicUsize,
        read: Gate,
        write: Gate,
    }

    #[derive(Default)]
    struct Gate(StdMutex<Option<(tokio::sync::oneshot::Sender<()>, std::sync::mpsc::Receiver<()>)>>);

    impl Gate {
        fn pause(&self) -> (tokio::sync::oneshot::Receiver<()>, std::sync::mpsc::Sender<()>) {
            let (arrived, wait) = tokio::sync::oneshot::channel();
            let (resume, go) = std::sync::mpsc::channel();
            *self.0.lock().unwrap() = Some((arrived, go));
            (wait, resume)
        }

        fn check(&self) {
            if let Some((arrived, go)) = self.0.lock().unwrap().take() {
                arrived.send(()).unwrap();
                go.recv_timeout(Duration::from_secs(4)).unwrap();
            }
        }
    }

    impl State for Accepted {
        fn snapshot_seeds(&self) -> Option<(u64, u64)> {
            Some(self.2)
        }

        fn snapshot_tokens_match(
            &self,
            tokens: &[Token],
        ) -> bool {
            self.0.iter().copied().eq(tokens.iter().map(|token| u64::from(token.id)))
        }

        fn snapshot_len(&self) -> io::Result<u64> {
            Ok(serde_json::to_vec(&(&self.0, self.2))?.len() as u64)
        }

        fn write_snapshot(
            &mut self,
            out: &mut dyn Write,
        ) -> io::Result<()> {
            self.1.write.check();
            serde_json::to_writer(out, &(&self.0, self.2))?;
            Ok(())
        }

        fn read_snapshot(
            &mut self,
            input: &mut dyn Read,
        ) -> io::Result<()> {
            self.1.read.check();
            (self.0, self.2) = serde_json::from_reader(input)?;
            Ok(())
        }
    }

    #[derive(Clone)]
    struct ModelStub {
        tokenizer: Arc<Tokenizer>,
        gates: Arc<Gates>,
    }

    impl BackendInstance for ModelStub {
        type StreamConfig = StreamConfig;
        type StreamInput = StreamInput;
        type StreamOutput = StreamOutput;
        type StreamMetrics = Option<TokenStreamMetrics>;

        fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn State>, Error>> + Send + '_>> {
            Box::pin(async {
                self.gates.states.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let seeds = *self.gates.seeds.lock().unwrap();
                Ok(Box::new(Accepted(Vec::new(), self.gates.clone(), seeds)) as Box<dyn State>)
            })
        }

        fn stream<'a>(
            &'a self,
            input: &'a StreamInput,
            state: &'a mut dyn State,
            config: StreamConfig,
            _: CancellationToken,
        ) -> Pin<Box<dyn InstanceStream<Item = Result<StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
        {
            let state = (state as &mut dyn Any).downcast_mut::<Accepted>().unwrap();
            state.0.extend_from_slice(&input.tokens);
            self.gates.streams.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let reply = self.gates.reply.lock().unwrap().take().unwrap_or("Yes.<|im_end|>");
            let encode = |text: &str| self.tokenizer.encode(text, false).unwrap().get_ids().to_vec();
            let ids = if *self.gates.split_reply.lock().unwrap() {
                [encode("Y"), encode("es.<|im_end|>")].concat()
            } else {
                encode(reply)
            };
            let output = ids.into_iter().take(config.reply.token_limit.unwrap_or(u32::MAX) as usize).map(move |id| {
                state.0.push(u64::from(id));
                Ok(StreamOutput::Token(u64::from(id)))
            });
            Box::pin(NoMetricsStream::new(futures_util::stream::iter(output)))
        }

        fn peak_memory_usage(&self) -> Option<usize> {
            None
        }
    }

    impl TokenInstance for ModelStub {
        fn with_config(
            &self,
            _: ChatConfig,
        ) -> Box<dyn TokenInstance> {
            Box::new(self.clone())
        }
        fn with_image_pad_token_id(
            &self,
            _: u64,
        ) -> Result<Box<dyn TokenInstance>, Error> {
            Ok(Box::new(self.clone()))
        }
        fn tokenizer(&self) -> Arc<Tokenizer> {
            self.tokenizer.clone()
        }
        fn max_context_length(&self) -> Option<usize> {
            Some(8192)
        }
        fn stop_token_ids(&self) -> Option<Box<[u64]>> {
            Some([u64::from(self.tokenizer.token_to_id("<|im_end|>").unwrap())].into())
        }
        fn sampling_defaults(&self) -> SamplingParameters {
            SamplingParameters::default()
        }
    }

    impl Backend for ModelStub {
        fn identifier(&self) -> String {
            "token".into()
        }
        fn version(&self) -> String {
            "1".into()
        }
        fn as_chat_via_token_capable(&self) -> Option<&dyn chat_token::Backend> {
            Some(self)
        }
    }

    impl chat_token::Backend for ModelStub {
        fn instance(
            &self,
            _: String,
            _: ChatConfig,
        ) -> Pin<Box<dyn Future<Output = Result<Box<dyn TokenInstance>, Error>> + Send + '_>> {
            Box::pin(async { Ok(Box::new(self.clone()) as Box<dyn TokenInstance>) })
        }
    }

    async fn instance(gates: Arc<Gates>) -> ChatInstance {
        let config = HanashiConfig::Qwen4.resolve().unwrap();
        let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let vocabulary: [(String, u32); 256] = std::array::from_fn(|index| (alphabet[index].to_string(), index as u32));
        let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap());
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
        tokenizer.add_tokens(
            &["system", "user", "assistant", "tool", "inspect", "Yes"].map(|value| AddedToken::from(value, false)),
        );
        let mut markers = config.parsing.framing_config().tokens;
        markers.sort();
        markers.extend(config.tokens.image_pad_token);
        tokenizer
            .add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
        let backend = Arc::new(ModelStub {
            tokenizer: Arc::new(tokenizer),
            gates,
        });
        let encoding = serde_json::to_value(EncodingConfig::Hanashi {
            config: HanashiConfig::Qwen4,
        })
        .unwrap();
        let model = Model::external(
            "test".into(),
            "test".into(),
            "Test".into(),
            "test".into(),
            "Test".into(),
            "1".into(),
            vec![ModelSpecialization::Chat {
                supports_vision: false,
            }],
            ModelAccessibility::OnDevice {
                source: ModelSource::Filesystem {
                    path: String::new(),
                },
            },
            Some(encoding.into()),
        );
        ChatInstance::new(backend, Default::default(), model, None).await.unwrap()
    }

    struct Server {
        pool: Arc<Pool<ChatSlot>>,
        routing: Arc<Routing>,
        disk: DiskCache,
        gates: Arc<Gates>,
    }

    fn prompt(text: &str) -> Vec<ChatMessage> {
        vec![
            ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
            ChatMessage::user().with_text(text.into()),
        ]
    }

    impl Server {
        async fn open(
            root: &Path,
            budget: usize,
        ) -> Self {
            Self::limited(root, budget, LIMIT).await
        }

        async fn limited(
            root: &Path,
            budget: usize,
            limit: u64,
        ) -> Self {
            Self::with_policy(root, budget, limit, Default::default()).await
        }

        async fn with_policy(
            root: &Path,
            budget: usize,
            limit: u64,
            policy: crate::server::ReasoningHistory,
        ) -> Self {
            let gates = Arc::new(Gates::default());
            let model = instance(gates.clone()).await;
            let store = Arc::new(DiskStore::open(root, limit).unwrap());
            let routing = Routing::for_test(store.clone(), [3; 32], [4; 32]);
            let disk = DiskCache::new(store, budget);
            let worker = disk.clone();
            let mut pool = Pool::with_cache(
                2,
                1,
                budget,
                |slot: &ChatSlot| Some(usize::from(slot.eligible())),
                move || ChatSlot::new(model.clone(), false).with_reasoning_history(policy).with_disk(worker.clone()),
            )
            .unwrap();
            disk.attach(&mut pool);
            Self {
                pool,
                routing: Arc::new(routing),
                disk,
                gates,
            }
        }

        async fn lease(
            &self,
            messages: &[ChatMessage],
        ) -> (crate::server::pool::Lease<ChatSlot>, CacheStatus) {
            self.pool.admit().unwrap().await.route(messages, None, true, Api::OpenAI, Some(&self.routing), None)
        }

        async fn turn(
            &self,
            messages: Vec<ChatMessage>,
        ) -> (&'static str, Vec<ChatMessage>) {
            let (mut slot, status) = self.lease(&messages).await;
            let restored = slot.restore(&messages, None).await.unwrap_or(false);
            let (chat, input) = slot.prepare_chat(messages, None, true).await.unwrap();
            let reply = chat.reply(input, Default::default()).await.unwrap();
            assert_eq!(reply[0].finish_reason, Some(ChatReplyFinishReason::Stop));
            slot.complete(reply[0].finish_reason.as_ref(), Some(vec![]));
            assert!(slot.saved_history().is_some());
            chat.snapshot_len().unwrap();
            let mut updated = chat.messages().await;
            updated.push(ChatMessage::user().with_text("More".into()));
            let cached = reply[0].stats.tokens_count_input_cached.unwrap_or(0) > 0;
            let source = if !cached {
                "fresh"
            } else if restored {
                "disk"
            } else {
                assert!(status == CacheStatus::Matched);
                "ram"
            };
            (source, updated)
        }

        async fn shutdown(&self) {
            self.pool.drain().await;
            self.disk.flush(&self.pool, Instant::now() + Duration::from_secs(5)).await;
        }
    }

    #[tokio::test]
    async fn disk_cache_eviction_and_restart() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 2).await;
        let active = [server.pool.admit().unwrap().await, server.pool.admit().unwrap().await];
        let mut wait = server.pool.admit().unwrap();
        let peak_active = active.len();
        let queued = usize::from(wait.as_mut().now_or_never().is_none());
        assert!(server.pool.admit().is_none());
        assert_eq!((peak_active, queued), (2, 1));
        drop(active);
        drop(wait.await);
        let (first, more) = server.turn(prompt("A")).await;
        server.turn(prompt("B")).await;
        server.turn(prompt("C")).await;
        assert_eq!(server.pool.cache_stats().evictions, 1);
        server.shutdown().await;
        assert_eq!(server.routing.store.stats().entries, 3);
        drop(server);
        let server = Server::open(&root, 2).await;
        let (second, again) = server.turn(more).await;
        let (third, _) = server.turn(again).await;
        let sources = [first, second, third];
        assert_eq!(sources, ["fresh", "disk", "ram"]);
        assert_eq!(server.disk.stats().hits, 1);
    }

    #[tokio::test]
    async fn disk_cache_reviews_tool_call_again_after_restart() {
        use crate::{
            common::thinking::ThinkingSupport,
            server::{anthropic, pool::tests::test_client},
        };
        use uzu::engine::{Engine, EngineConfig};

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let engine =
            Engine::new(EngineConfig::default().with_base_path(None).with_measure_energy(false)).await.unwrap();
        let reviews = Arc::new(Gates::default());
        let mut body = json!({"model":"local","max_tokens":160, "thinking":{"type":"disabled"},
            "metadata":{"user_id":json!({"session_id":"147b2536-af10-4d76-9a1b-dfc8fd8932f1"}).to_string()},
            "safeguards":[{"type":"dangerous_tool_use","classifier_context":{"v":1,"permission_mode":"auto","live_cwd":"/review-only-canary"}}],
            "tools":[{"name":"inspect","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"Inspect the sample twice."}]});

        for (index, (reply, expected)) in [
            (r#"{"verdict":"YES","reason":"review-verdict-canary"}<|im_end|>"#, "not_flagged"),
            (r#"{"verdict":"NO","reason":"review-verdict-canary"}<|im_end|>"#, "flagged"),
        ]
        .into_iter()
        .enumerate()
        {
            let server = Server::open(&root, 2).await;
            *server.gates.reply.lock().unwrap() = Some(
                "<tool_call>\n<function=inspect>\n<parameter=key>sample</parameter>\n</function>\n</tool_call><|im_end|>",
            );
            *reviews.reply.lock().unwrap() = Some(reply);
            let judge =
                anthropic::Authorizer::chat(instance(reviews.clone()).await, ThinkingSupport::Toggle(false), false)
                    .unwrap();
            let reviewer = anthropic::Reviewer::new(&engine, judge, None, None).await.unwrap();
            let client = test_client(
                server.pool.clone(),
                Some(reviewer),
                true,
                Some(server.routing.clone()),
                ThinkingSupport::Toggle(false),
            )
            .await;
            let response = client.post("/v1/messages").json(&body).dispatch().await;
            let result = response.into_json::<serde_json::Value>().await.unwrap();
            let id = result["content"][0]["id"].as_str().expect("missing call");
            assert_eq!(result["safeguard_results"][0]["status"]["tool_uses"][id]["outcome"], expected, "{result}");
            assert_eq!(reviews.streams.load(std::sync::atomic::Ordering::SeqCst), index + 1);
            assert_eq!(server.disk.stats().hits, index as u64);
            assert_eq!(result["usage"]["cache_read_input_tokens"].as_u64().unwrap() > 0, index == 1);
            body["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","content":result["content"]}),
                json!({"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":"ok"}]}),
            ]);
            drop(client);
            server.shutdown().await;
            assert_eq!(server.disk.stats().written, 1);
            for (id, _) in server.routing.store.headers() {
                let payload = read(&server.routing.store, id).unwrap();
                for marker in ["review-only-canary", "review-verdict-canary", "classifier_context", "safeguard_results"]
                {
                    assert!(!payload.windows(marker.len()).any(|bytes| bytes == marker.as_bytes()));
                }
            }
        }
    }

    #[tokio::test]
    async fn disk_cache_cancel_restore() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 2).await;
        let (_, more) = server.turn(prompt("A")).await;
        server.shutdown().await;
        drop(server);
        let server = Server::open(&root, 2).await;
        let (wait, resume) = server.gates.read.pause();
        let (mut slot, _) = server.lease(&more).await;
        let mut restore = Box::pin(slot.restore(&more, None));
        tokio::select! {
            _ = &mut restore=>panic!("read did not wait"),
            result = timeout(Duration::from_secs(3), wait) => result.unwrap().unwrap(),
        }
        let (mut second, _) = server.lease(&more).await;
        assert!(!second.restore(&more, None).await.unwrap());
        drop(restore);
        let no_partial_session = slot.snapshot_session().is_none();
        drop(slot);
        let mut queued = server.pool.admit().unwrap();
        assert!(queued.as_mut().now_or_never().is_none());
        resume.send(()).unwrap();
        drop(timeout(Duration::from_secs(3), queued).await.unwrap());
        drop(second);
        let all_permits_returned = {
            let first = server.pool.admit().unwrap().now_or_never();
            let second = server.pool.admit().unwrap().now_or_never();
            first.is_some() && second.is_some() && server.pool.cache_stats().idle == 0
        };
        assert_eq!(server.turn(more.clone()).await.0, "disk");
        server.turn(prompt("A")).await;
        server.shutdown().await;
        let unchanged_save_skipped = server.disk.stats().unchanged == 1 && server.routing.store.stats().entries == 2;
        assert!(all_permits_returned && no_partial_session && unchanged_save_skipped);
        drop(server);
        for truncate in [false, true] {
            let server = Server::open(&root, 2).await;
            let id = server.routing.store.headers().into_iter().find(|(_, h)| h.message_count == 3).unwrap().0;
            let file = path(&root, id);
            let mut bytes = fs::read(&file).unwrap();
            // Change the indexed file before the restore claims it.
            if truncate {
                bytes.pop();
            } else {
                *bytes.last_mut().unwrap() ^= 1;
            }
            fs::write(&file, bytes).unwrap();
            assert_eq!(server.turn(more.clone()).await.0, "fresh");
            assert_eq!(server.disk.stats().failures, 1);
            assert!(server.routing.store.headers().iter().all(|(file, _)| *file != id), "truncate={truncate}");
            assert!(!file.exists());
            server.turn(prompt("A")).await;
            server.shutdown().await;
            assert_eq!(server.disk.stats().written, 1);
            drop(server);
            let server = Server::open(&root, 2).await;
            assert!(server.routing.store.headers().iter().all(|(file, _)| *file != id));
            assert_eq!(server.turn(more.clone()).await.0, "disk");
        }
    }

    #[tokio::test]
    async fn disk_cache_checks_full_request_before_backend_allocation() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 2).await;
        let (_, mut more) = server.turn(prompt("A")).await;
        server.shutdown().await;
        drop(server);
        let server = Server::open(&root, 2).await;
        let (mut slot, _) = server.lease(&more).await;
        assert!(slot.disk_candidate().is_some());
        more[1] = ChatMessage::user().with_text("edited".into());
        assert!(slot.restore(&more, None).await.is_err());
        assert_eq!(server.gates.states.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(slot.snapshot_session().is_none());
    }

    #[tokio::test]
    async fn disk_cache_rejects_changed_seed_before_publication() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 2).await;
        let (_, more) = server.turn(prompt("A")).await;
        server.shutdown().await;
        let store = &server.routing.store;
        let (id, header) = store.headers()[0];
        let mut bytes = read(store, id).unwrap();
        // Change only the effective seed in the synthetic backend.
        let len = bytes.len();
        assert!(bytes.ends_with(b"[0,0]]"));
        bytes[len - 3] = b'1';
        drop(server);
        fs::remove_file(path(&root, id)).unwrap();
        let server = Server::open(&root, 2).await;
        server.routing.store.put(&header, len as u64, |out| out.write_all(&bytes)).unwrap();
        let (mut slot, _) = server.lease(&more).await;
        assert!(slot.disk_candidate().is_some());
        assert!(slot.restore(&more, None).await.is_err());
        assert!(slot.snapshot_session().is_none());
    }

    #[tokio::test]
    async fn disk_cache_identical_messages_require_identical_ids_and_seeds() {
        for (seeds, split) in [((1, 0), false), ((0, 1), false), ((0, 0), true)] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("cache");
            let server = Server::open(&root, 2).await;
            let (_, more) = server.turn(prompt("A")).await;
            *server.gates.seeds.lock().unwrap() = seeds;
            *server.gates.split_reply.lock().unwrap() = split;
            assert_eq!(server.turn(prompt("A")).await.1, more);
            let (slot, status) = server.lease(&more).await;
            assert!(status != CacheStatus::Matched);
            drop(slot);
            server.shutdown().await;
            drop(server);
            let server = Server::open(&root, 2).await;
            assert_eq!(server.routing.store.stats().entries, 2);
            assert!(server.lease(&more).await.0.disk_candidate().is_none());
        }
    }

    #[tokio::test]
    async fn scoped_history_rejects_previous_turn_before_disk_import() {
        use crate::server::ReasoningHistory::Scoped;

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let id = Some("same session");
        let mut messages = vec![
            ChatMessage::system().with_reasoning_effort(ReasoningEffort::High),
            ChatMessage::user().with_text("Question".into()),
        ];
        let lease = async |server: &Server, messages: &[ChatMessage]| {
            server.pool.admit().unwrap().await.route(messages, id, true, Api::Anthropic, Some(&server.routing), None).0
        };
        let server = Server::with_policy(&root, 1, LIMIT, Scoped).await;
        *server.gates.reply.lock().unwrap() = Some("one</think>Yes.<|im_end|>");
        let slot = lease(&server, &messages).await;
        let (chat, input) = slot.prepare_chat(messages.clone(), id, true).await.unwrap();
        let result = chat.reply(input, Default::default()).await.unwrap();
        slot.complete(result[0].finish_reason.as_ref(), Some(vec![]));
        assert!(slot.saved_history().is_some());
        drop(slot);
        server.shutdown().await;
        drop(server);

        let server = Server::with_policy(&root, 1, LIMIT, Scoped).await;
        messages.push(ChatMessage::assistant().with_text("Yes.".into()));
        messages.push(ChatMessage::user().with_text("Next".into()));
        let mut slot = lease(&server, &messages).await;
        assert!(slot.disk_candidate().is_some());
        assert!(!slot.restore(&messages, id).await.unwrap());
        assert_eq!(server.gates.states.load(std::sync::atomic::Ordering::SeqCst), 0);
        drop(slot);
        server.shutdown().await;
    }

    #[tokio::test]
    async fn disk_cache_pending_branch_blocks_omitted_reasoning() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let id = Some("same session");
        let initial = vec![
            ChatMessage::system().with_reasoning_effort(ReasoningEffort::High),
            ChatMessage::user().with_text("Question".into()),
        ];
        let lease = async |server: &Server, messages: &[ChatMessage]| {
            server.pool.admit().unwrap().await.route(messages, id, true, Api::Anthropic, Some(&server.routing), None).0
        };
        let branch = async |server: &Server, reply: &'static str| {
            *server.gates.reply.lock().unwrap() = Some(reply);
            let slot = lease(server, &initial).await;
            let (chat, input) = slot.prepare_chat(initial.clone(), id, true).await.unwrap();
            let result = chat.reply(input, Default::default()).await.unwrap();
            slot.complete(result[0].finish_reason.as_ref(), Some(vec![]));
            assert!(chat.messages().await.last().unwrap().reasoning().is_some());
            chat.snapshot_len().unwrap();
            slot.saved_history().unwrap().0
        };
        let server = Server::open(&root, 1).await;
        let first = branch(&server, "one</think>Yes.<|im_end|>").await;
        server.shutdown().await;
        drop(server);
        let server = Server::open(&root, 1).await;
        let mut more = initial.clone();
        more.push(ChatMessage::assistant().with_text("Yes.".into()));
        more.push(ChatMessage::user().with_text("Next".into()));
        let mut stale = lease(&server, &more).await;
        assert!(stale.disk_candidate().is_some());
        let second = branch(&server, "two</think>Yes.<|im_end|>").await;
        assert!(first.visible == second.visible && first.complete != second.complete);
        assert!(!stale.restore(&more, id).await.unwrap(), "conflicting RAM branch");
        assert!(stale.snapshot_session().is_none());
        let (started, resume) = server.gates.write.pause();
        server.turn(prompt("unrelated")).await;
        timeout(Duration::from_secs(3), started).await.unwrap().unwrap();
        let candidate = lease(&server, &more).await.disk_candidate();
        resume.send(()).unwrap();
        timeout(Duration::from_secs(3), async {
            while server.disk.stats().outgoing_bytes > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(server.routing.store.stats().entries, 2);
        let restored = stale.restore(&more, id).await.unwrap();
        assert!(!restored && candidate.is_none());
    }

    #[tokio::test]
    async fn disk_cache_shutdown_busy() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 1).await;
        let (wait, resume) = server.gates.write.pause();
        server.turn(prompt("A")).await;
        server.turn(prompt("B")).await;
        timeout(Duration::from_secs(3), wait).await.unwrap().unwrap();
        assert_eq!(server.disk.stats().outgoing_bytes, 1);
        server.turn(prompt("C")).await;
        assert_eq!(server.disk.stats().skipped, 1);
        let start = Instant::now();
        server.pool.drain().await;
        assert!(server.pool.reserve().is_none());
        server.disk.flush(&server.pool, start + Duration::from_millis(50)).await;
        let flush_elapsed = start.elapsed();
        assert!(flush_elapsed <= Duration::from_secs(30));
        assert!(flush_elapsed < Duration::from_secs(1));
        resume.send(()).unwrap();
        timeout(Duration::from_secs(2), async {
            while server.disk.stats().outgoing_bytes != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(server.routing.store.stats().entries, 0);
    }

    #[tokio::test]
    async fn disk_cache_flush_protects_most_recent_turn() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let server = Server::open(&root, 2).await;
        let (_, more) = server.turn(prompt("B")).await;
        server.shutdown().await;
        let size = server.routing.store.stats().bytes;
        let id = server.routing.store.headers()[0].0;
        drop(server);

        // The newer session already exists. A save of the older one must not evict it.
        let server = Server::limited(&root, 2, size).await;
        server.turn(prompt("A")).await;
        server.turn(prompt("B")).await;
        server.shutdown().await;
        assert_eq!(server.routing.store.headers()[0].0, id);
        assert_eq!(server.disk.stats().unchanged, 1);
        assert_eq!(server.disk.stats().skipped, 1);
        drop(server);
        let server = Server::limited(&root, 2, size).await;
        assert_eq!(server.turn(more).await.0, "disk");
    }

    #[tokio::test]
    async fn disk_cache_flush_keeps_idle_charge_and_waits_for_writer() {
        let tmp = tempfile::tempdir().unwrap();
        let server = Server::open(&tmp.path().join("cache"), 1).await;
        let (started, resume) = server.gates.write.pause();
        server.turn(prompt("A")).await;
        server.turn(prompt("B")).await;
        timeout(Duration::from_secs(3), started).await.unwrap().unwrap();
        // Stop while an eviction is active. Flush must wait before exporting the idle turn.
        let mut shutdown = Box::pin(server.shutdown());
        assert!(shutdown.as_mut().now_or_never().is_none());
        resume.send(()).unwrap();
        shutdown.await;
        assert_eq!(server.pool.cache_stats().bytes, 0);
        assert_eq!(server.disk.stats().written, 2);
        assert_eq!(server.disk.stats().bytes_written, server.routing.store.stats().bytes);

        let server = Server::open(&tmp.path().join("other"), 1).await;
        let (started, resume) = server.gates.write.pause();
        server.turn(prompt("A")).await;
        let mut shutdown = Box::pin(server.shutdown());
        tokio::select! {
            _=&mut shutdown=>panic!("flush did not wait for export"),
            result=timeout(Duration::from_secs(3),started)=>result.unwrap().unwrap(),
        }
        assert_eq!(server.pool.cache_stats().bytes, 1);
        assert_eq!(server.disk.stats().outgoing_bytes, 0);
        resume.send(()).unwrap();
        shutdown.await;
        assert_eq!(server.pool.cache_stats().bytes, 0);
    }
}
