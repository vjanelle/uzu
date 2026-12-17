# Persistent disk prefix cache implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resume evicted Qwen4 chat sessions after a server restart without repeating the saved prefill.

**Architecture:** The engine exports accepted state through bounded streams. Nagare rebuilds the conversation and checks the continuation. The CLI authenticates records, manages storage, schedules saves and restores, and reports outcomes.

**Tech Stack:** Rust, Metal, Hanashi, Tokio, Rocket, BLAKE3, ring, and macOS Keychain.

**Spec:** [Persistent disk cache for chat prefixes](../specs/2026-12-16-disk-prefix-cache-design.md)

## Global constraints

* Support local Qwen4-35B-A3B-M with the bundled DFlash model on macOS Metal. Support text and tools only.
* Default to 8192 MiB of idle RAM and 0 GiB of disk. Zero RAM or `--no-prefix-cache` disables both tiers.
* Keep both APIs, streaming, FIFO admission, review isolation, disconnect handling, and HTTP 429 behavior.
* Use one reader and one writer, no backlog, at most two 8 MiB staging buffers per direction.
* Bound outgoing state by the smaller of 2 GiB and the RAM budget. Flush for at most 30 seconds after drain.
* Use `~/.cache/uzu/prefix-cache/`, 0700 directories, 0600 files, at most 4096 records and at least 5 GiB free.
* Never log payloads or identifiers. Never persist review state, credentials, or plaintext. Use synthetic test data.
* Run commands from the repository root. Set `RUSTC_BOOTSTRAP=uzu_engine` for Cargo. For Metal tests set `TEST_MODEL="$HOME/.cache/uzu/models/trymirai/Qwen4-35B-A3B-M"`.
* Paths below use E = `crates/uzu-engine`, L = `crates/legacy`, C = `crates/legacy/cli`, S = `crates/legacy/cli/src/server`.
* Each commit includes only the files for its task. Use `git diff --cached --check` before committing.

## Review focus

1. Ring wrap and a partial sparse index block must never export uninitialized rows.
2. Anonymous clients can echo typed JSON from a streamed tool call whose ID differs from the sampled ID.
3. Two saved branches can share visible text while their omitted reasoning differs.
4. A missing key, a locked directory, or a full volume must preserve previously committed records.
5. A canceled restore or shutdown with an active writer must release permits and keep unfinished state private.

---

### Task 1 — Accepted model state

**Files:** Create `E/src/engine/language_model/snapshot.rs` and `E/unit/engine/language_model/snapshot_test.rs`.
Modify `E/src/engine/language_model/{mod,state}.rs`, `E/src/encodable_block/{transformer,transformer_layer,dflash}.rs`,
`E/src/encodable_block/mixer/{mod,attention/state,attention/indexer,delta_net,short_conv}.rs` and
`E/src/encodable_block/stream_op/{mod,ngram_injection}.rs`. Extend `E/unit/engine/language_model/logits_test.rs`.

**Interfaces:** Consume the closed `LanguageModelState<B>`. Add methods on `LanguageModel<B>` taking a mutable state and a blocking stream.
Use `snapshot_len(&self, state: &LanguageModelState<B>) -> io::Result<u64>`,
`write_snapshot(&self, state: &mut LanguageModelState<B>, out: &mut dyn Write) -> io::Result<()>` and
`read_snapshot(&self, state: &mut LanguageModelState<B>, input: &mut dyn Read) -> io::Result<()>`.
Read only into a fresh state. Call these methods on a blocking worker.

- [x] Write `snapshot_restores_accepted_state` and `snapshot_rejects_invalid_layout`. Use the existing KL helper.

```rust
assert_eq!(written, predicted);
assert_eq!(restored.tokens(), original.tokens());
assert_eq!(greedy_after_restore, greedy_after_ram);
assert!(mean_kl < 0.005 && max_kl < 0.025);
assert!(bad_layout.is_err() && truncated.is_err() && pending_accept.is_err());
```

- [x] Run `cargo test --offline -p uzu-engine --lib snapshot_ -- --include-ignored --test-threads 1`. Confirm the missing snapshot methods fail.
- [x] Implement one ordered traversal for size, export, and import. Use fixed-width little-endian values, tagged sections and checked lengths. Match the target layout before copying. Reject unsupported components.
- [x] Export accepted tokens, seed, context, ring and RoPE positions, KV codes and scales, sparse index blocks and tail coordinates, recurrent buffers, n-gram state, and draft windows. Recreate empty scratch state. Map sparse pages first. Copy only live rows via bounded Metal transfers and wait for completion before recycling storage.
- [x] Verify sparse index block offsets start at `ATTENTION_SUFFIX_CAPACITY` and unpooled tails start at row 0, as specified by `E/src/backends/metal/kernel/attention/indexer_cache_update.metal`.
- [x] Repeat the command. Require passing follow-ups after partial index blocks, skipped draft rows, ring wrap and multiple turns. Verify no sentinel bytes from unused storage enter the stream.
- [x] Commit `Snapshot accepted Qwen4 model state with bounded Metal transfers`.

### Task 2 — Chat state and continuation

**Files:** Modify `L/shoji/src/traits/backend/mod.rs`, `L/uzu/src/engine/bridge/{chat_token_backend,chat_token_state}.rs`,
`L/hanashi/src/chat/{mod,hanashi/continuation}.rs` and `L/nagare/src/chat/{mod,token}.rs`.
Create `L/nagare/src/chat/snapshot.rs` and `L/nagare/src/chat/snapshot_tests.rs`.

**Interfaces:** Expose Task 1 through optional methods of `shoji::traits::State` with the same stream arguments and unsupported defaults.
Retain an `Arc<LanguageModel<B>>` in the bridge state to access its device context on the worker.
Expose blocking `ChatSession::snapshot_len(&self) -> io::Result<u64>`, `write_snapshot(&self, out: &mut dyn Write) -> io::Result<()>`,
and `read_snapshot(&self, input: &mut dyn Read) -> io::Result<()>`. Require exclusive idle ownership. Keep the candidate private until validated.

- [x] Write `snapshot_rebuilds_tool_boundary` and `snapshot_refuses_partial_turns` with a mock token backend.

```rust
assert_eq!(restored_suffix, original_suffix);
assert_eq!(restored_history, original_history);
assert!(canceled.is_err() && truncated.is_err() && image.is_err());
```

- [x] Run `cargo test --offline -p nagare snapshot_`. Confirm the missing methods fail.
- [x] Save normalized messages, exact accepted IDs, decoder continuation information and both seeds. Use a successful engine close and terminal stop or complete tool call as eligibility gates. Reject pending work, mismatched token positions, or unsupported encodings.
- [x] Rebuild Hanashi validation and parser state from the exact tokens without a model pass. Validate the suffix before inheriting any omitted content. On rejection return the untouched incoming messages for one fresh prefill. Remove token fragments from restore diagnostics.
- [x] Repeat the test and run `cargo test --offline -p hanashi continuation`. Require both suites to pass.
- [x] Commit `Preserve validated Hanashi chat continuations across snapshots`.

### Task 3 — Encrypted storage

**Files:** Add `S/disk_cache/{mod,record,store}.rs` and `C/unit/server/disk_cache_test.rs`. Modify `S/mod.rs`, `C/Cargo.toml` and `Cargo.lock`.

**Interfaces:** Use `DiskStore::open(root: &Path, limit: u64) -> io::Result<Self>`. Use a test-only opening path with a temporary directory and a supplied key.
Use `put(&self, header: &Header, len: u64, write: impl FnOnce(&mut dyn Write) -> io::Result<()>) -> io::Result<()>`
and `try_pin(&self, id: [u8; 32]) -> Option<PinnedRecord>`. The pin owns an authenticated reader and releases on drop.
Header fields are namespace, visible and complete digests, state identity, message count and encoded lengths.

- [x] Write `disk_cache_authenticated_stream`, `disk_cache_preserves_files` and `disk_cache_lru`.

```rust
assert_eq!(decrypted, original);
assert!(!contains_canary && wrong_key.is_err() && reordered.is_err());
assert_eq!(committed_after_failed_write, committed_before);
assert!(pinned_survived && evicted_oldest && records <= 4096);
```

- [x] Run `cargo test --offline -p cli disk_cache_`. Confirm the missing store fails.
- [x] Use the locked ring 0.17.14 AES-256-GCM implementation, keyed BLAKE3 with separate derivation labels, and security-framework 3.7.0 on macOS. Generate a local 32-byte Keychain secret only for a new store. Separate file keys by random 32-byte file IDs. Authenticate envelope, counter, section, order, size and total count. Verify the complete stream and EOF.
- [x] Use private no-follow opens, an exclusive lifetime lock, checked reservations and unpinned LRU eviction. Reserve ciphertext bytes including overhead before writing. Sync temporary file, rename, sync parent, then publish. Rebuild the index from authenticated headers and modification times. Skip invalid records. Reject unknown keys without deletion. Clean abandoned temporary files under lock and ignore unrelated files.
- [x] Repeat the tests. Include truncation, trailing data, oversize claims, symlinks, a competing process, interrupted rename, startup pruning and a simulated 5 GiB free-space boundary.
- [x] Commit `Store authenticated snapshots under a bounded private disk cache`.

### Task 4 — Identity and routing

**Files:** Add `S/disk_cache/identity.rs`. Modify `S/{state,request_info,chat_completions,chat_tool_calls}.rs`,
`S/anthropic/{mod,response}.rs` and `C/unit/server/{pool_test,disk_cache_test}.rs`.

**Interfaces:** Compute `namespace(instance: &ChatInstance, server_key: &ServerKey, api: Api, lookup_key: &[u8; 32]) -> io::Result<[u8; 32]>`.
Implement `HistoryKey::prefixes(messages: &[ChatMessage], session: Option<&str>, namespace: &[u8; 32]) -> Vec<HistoryKey>`.
Use one `matches_history` check for RAM and decrypted candidates. Reuse `extends_history` for identified requests.

- [x] Write `disk_cache_scope_and_branches` and `disk_cache_anonymous_tool_echo`.

```rust
assert!(exact_echo && reordered_object_keys);
assert!(!changed_id && !changed_type && !anonymous_omission);
assert!(!wrong_session && !wrong_credential && !cross_api && !ambiguous);
```

- [x] Run `cargo test --offline -p cli disk_cache_`. Confirm missing identity logic fails.
- [x] Fingerprint verified model, draft, tokenizer, template, encoding, configuration, backend layout and format versions at startup. Hash local contents when no verified digest exists. Scope by authentication domain and API. Permit unkeyed persistence only on loopback.
- [x] Save the actual emitted tool IDs, names, typed arguments and links, including assembled streaming deltas. Compute incremental keyed boundary digests. Reject ambiguous hidden histories across both indexes. Always validate the full candidate. Keep disk-off behavior unchanged.
- [x] Repeat the tests for both APIs, with and without streaming. Require credential changes, model changes, tool edits and partial histories to miss.
- [x] Commit `Scope durable prefix reuse to verified chat histories`.

### Task 5 — Lifecycle and server integration

**Files:** Add `S/disk_cache/worker.rs`. Modify `C/src/main.rs`, `S/{runner,pool,state,chat_completions,anthropic/mod}.rs`,
`S/disk_cache/mod.rs` and `C/unit/server/{pool_test,disk_cache_test}.rs`.

**Interfaces:** Use `try_save(&self, slot: ChatSlot, bytes: usize)`, `async fn restore(&self, key: &HistoryKey, messages: &[ChatMessage]) -> io::Result<Option<ChatSlot>>`
and `async fn flush(&self, pool: &Pool<ChatSlot>, deadline: tokio::time::Instant)` on the server's disk cache.

- [x] Write `disk_cache_eviction_and_restart`, `disk_cache_cancel_restore` and `disk_cache_shutdown_busy`.

```rust
assert_eq!((peak_active, queued), (2, 1));
assert_eq!(sources, ["fresh", "disk", "ram"]);
assert!(all_permits_returned && no_partial_session && unchanged_save_skipped);
assert!(flush_elapsed <= Duration::from_secs(30));
```

- [x] Run `cargo test --offline -p cli disk_cache_`. Confirm missing worker behavior fails.
- [x] Add `--prefix-cache-disk-gib` with checked conversion and no storage access when disabled. Create the worker only for supported models. Transfer eligible victims outside the pool lock without waiting. Pin and read only on RAM miss after admission. Preserve cancellation and review ownership through actual completion.
- [x] Drain requests on shutdown. Flush eligible idle sessions newest first within the common deadline. Protect newer records during the flush and skip unchanged snapshots. Drain submitted GPU work before freeing its buffers.
- [x] Repeat the tests plus `cargo test --offline -p cli server::pool`. Require recovery on failed reads, writer overload, zero budgets and concurrent use of one record.
- [x] Commit `Restore idle conversations after eviction and clean restart`.

### Task 6 — Instrumentation and end-to-end verification

**Files:** Modify `S/{dashboard.rs,dashboard.html,request_log.rs}`, `C/unit/server/dashboard_test.rs`, and `README.md`.
Add `scripts/disk-prefix-cache.py` for isolated local runs.

**Interfaces:** Add `cache_source`, `restore_ms`, and `arrival_to_first_token_ms` to dashboard samples. Add disk counters, timing, writer bytes and disabled reason to the authenticated metrics snapshot.

- [x] Write `disk_cache_metrics` and the restart harness.

```rust
assert_eq!(sample.cached, Some(84000));
assert_eq!(sample.input, Some(84014));
assert!(arrival_ms >= queue_ms + restore_ms && !metrics_contain_canary);
```

- [x] Run `cargo test --offline -p cli disk_cache_metrics` and verify missing metrics fail.
- [x] Record the first output once per request. Separate fresh, RAM, disk, and failed restore outcomes. Keep prefill and API usage semantics. Document opt-in settings, key loss, limits and safe cleanup.
- [x] Run `cargo test --offline -p cli`, `cargo build --offline -p cli` and the Task 1 tests. Require no new failures.
- [x] Run `python3 scripts/disk-prefix-cache.py --model "$TEST_MODEL"` on an isolated server. Check eviction and promotion, restart, tools and both APIs. Report median and p95 latency, startup hash cost, bytes, peak RAM and competing decode speed. Require faster 84k median restores than fresh prefill for warm and verified cold reads. Leave cold verification explicitly incomplete without an isolated storage test. Never flush the user's filesystem cache.
- [x] Commit `Report disk reuse and verify restart latency`.

## Verification record, 2026-12-17

These measurements use commit `797eab73` after the final review fixes.

The local Qwen4-35B-A3B-M Metal benchmark used synthetic requests and an isolated test key.
The server used two permits. Each latency trial used one active chat with 84,069 input tokens.
RAM and disk each reused 84,054 tokens. All replies matched at temperature zero.
The warm comparison used 12 GiB of idle RAM to prevent eviction during measurement.

| Source | Median time to first output | p95 |
| --- | ---: | ---: |
| Fresh prefill | 12,504 ms | 12,729 ms |
| RAM | 128 ms | 129 ms |
| Disk after restart, warm filesystem | 437 ms | 469 ms |

Each row has three trials. The p95 is the largest sample. The median disk restore took 402 ms within the 437 ms total.
The model fingerprint took 14.7 to 15.0 seconds before the server accepted requests.
A new 983,226,643-byte snapshot took 1.40 seconds to hash and save. New saves read the accepted state twice.
The writer held 1,333,641,896 bytes of state. Peak reported Metal allocation was 31,581,143,040 bytes.
Peak child RSS was 4,801,757,184 bytes. The two memory measurements can overlap.

A separate 512-token request decoded at 362 tokens/s alone, 366 during a save and 352 during a restore.
Each condition had one run. The measurements cover the whole decode, with partial overlap.
The restart test also checked tool arguments, API token counts, forced eviction and a reduced disk limit.

- [ ] Verify the median after a restart with physical cold reads on an isolated volume.
- [ ] Verify production Keychain access on a dedicated test account.

The test did not flush the system cache or modify the user Keychain.
The 84k HTTP test compared replies and token counts. A separate Metal test used a prompt of 84,003 tokens.
It confirmed byte equality after restore and matching greedy IDs for two more turns.
Mean KL divergence was 0.000015 nats. Maximum KL divergence was 0.000036 nats.
