# Persistent disk cache for chat prefixes

Date: 2026-12-16

Status: Proposed for review

## Goal

Resume a long conversation after its session leaves RAM or the server restarts.
Keep the existing active request limit, FIFO queue, and independent session state.
Apply the same rules to streaming and nonstreaming requests on both chat APIs.

In a local Qwen4-35B-A3B-M test, one 84,023-token input used about 1.24 GiB of idle RAM.
It took 28 seconds to produce the first token under the load at the time.
The disk format and restore speed have not been measured. RAM usage is only a sizing reference.

## Approaches

| When to save | Benefit | Cost |
| --- | --- | --- |
| **On RAM eviction and clean shutdown** | Survives restarts and avoids writes on every tool turn | A crash can lose recent turns |
| On eviction with a temporary key | Limits retention to one server run | Cannot restore after restart |
| After each completed turn | Preserves more work after a crash | Rewrites large sessions and competes with generation for memory bandwidth |

The user selected the first approach with encryption and a disk limit.
The user also selected the identity rules below. The remaining settings and technical choices are proposals.

## Operation

The required first configuration is local Qwen4-35B-A3B-M with its bundled DFlash draft on macOS Metal.
Support Hanashi text conversations and tool calls. Enable other configurations only after they pass the same restore tests.
Require a complete saved conversation followed by at least one new message.
Exclude partial prompt matching, arbitrary token checkpoints, remote models, images and audio from the first release.
Unsupported sessions keep their existing RAM behavior. Never persist review sessions, authorization evidence, API credentials, or search responses outside the chat history.

Proposed server options for the current workload

```sh
--max-parallel 5 --queue-depth 32 --prefix-cache-mib 8192 --prefix-cache-disk-gib 32
```

* Default the disk limit to 0. A positive whole number of GiB enables persistence. Check for integer overflow.
* Keep the RAM default at 8192 MiB. The disk limit applies to the whole cache directory across models.
* `--no-prefix-cache` or a zero RAM limit disables both tiers. A zero disk limit leaves RAM caching unchanged.
* Disabled persistence never opens the disk cache or requests a key. Disabling the feature leaves prior files in place.
* Use `~/.cache/uzu/prefix-cache/`, outside model checkouts. To clear the cache, stop the server and remove only this directory.

### Identity and matching

Authenticate each request before cache lookup. A session ID is a routing hint. It is client supplied and cannot authenticate a user.
Treat a server credential as one trust domain. Bind the cache to that domain and the API family. A credential change causes a miss.
Allow an unkeyed server to use disk only on loopback, in a separate domain. A shared server key does not provide per-user isolation.

1. For identified Claude requests, require the same validated `metadata.user_id` and all previous messages in order.
   Apply the existing comparison for omitted assistant reasoning, tool IDs, and equivalent tool arguments.
   An edit to supplied reasoning or any other incompatible change invalidates the candidate.
2. For requests without an ID, require exact equality of the complete saved messages, including reasoning, tool data and metadata.
   Never match an identified record to an anonymous request. Do not introduce a new OpenAI header.
   For tool calls, save the final ID, name and typed arguments that the API sent, alongside the internal model history.
   Assemble streamed fragments before recording them. Compare the echoed call with that API representation.
   Ignore JSON spacing and object key order. Require identical types, values, array order, IDs and result links.
   Require all saved reasoning even if the API omitted it. If the client cannot supply it, the request misses.
3. Apply these rules to both tiers while disk caching is enabled. This prevents a later RAM hit from bypassing the disk rules.
   Keep separate branches for the same ID. If two candidates have the same visible history but different hidden state, reject ambiguous reuse.
   Compare keyed digests of visible and complete histories in the RAM and disk indexes to detect this case without disk reads.
   Use a separate digest of the accepted state to identify identical saves. Never use a digest alone to authorize a restore.
4. Validate the rendered continuation with Hanashi and the token backend before generation. Retain the sampled token IDs.
   If validation fails, discard the candidate and process the original request without inherited reasoning.

### Read path

1. Use the existing admission queue. Find the longest compatible idle RAM session first. A RAM hit performs no disk I/O.
2. On a RAM miss, find candidates in a bounded in-memory index of authenticated file headers.
   Use a keyed digest of the namespace, identity, and ordered message prefix, plus its message count.
   Compute candidate digests incrementally at message boundaries. For identified requests, omit assistant reasoning and tool arguments
   and IDs from this lookup digest where the comparator allows differences. Always compare the full decrypted history before reuse.
3. Search longest first. Claim one record under a short lock and pin it against deletion. Never share mutable model state.
   If a record is busy, being written, or unavailable, continue with a fresh session. Do not wait behind disk writes.
4. Authenticate and validate metadata before allocating model buffers. Restore chunks into a new, isolated session.
   Publish the session only after all checks pass. Feed the new messages through the normal generation path.
   Keep the immutable disk record for recovery until normal eviction. Update its recency after a successful restore.
5. Hold the active permit through restore, generation, and any review. A disconnect cancels further reads and drains submitted GPU work.
   Release the pin and permit on every exit. A failed restore triggers one normal prefill with the original request.
   Never retry after output has started. Preserve normal errors from inference itself.

### Write path and resource limits

Only save completed, reusable turns. Require a normal stop or a complete tool call, a successful stream close,
and an idle session with consistent token and model positions. Exclude canceled, failed, truncated, and incomplete turns.
Record eligibility at the end of generation. A token count or web search cannot make a session eligible.

* In `server/pool.rs`, transfer ownership of each eligible LRU victim after releasing the pool lock.
  Hand it to one background writer without waiting. Do not serialize, copy GPU buffers, or perform file I/O in `Lease::drop`.
  A response never waits for a save. Preserve the current review lifetime, including timed-out checks that still hold the lease.
* During normal operation, allow one outgoing session at a time, with no backlog. Limit this additional live state to the smaller of 2 GiB and the RAM budget.
  Skip a save if the writer is busy or the session exceeds this limit. Report skipped saves and memory held by the writer.
  Limit concurrent restores to one. A busy reader causes a normal prefill. Use at most two 8 MiB staging buffers per direction.
  Release each staging buffer only after GPU completion. Active sessions, weights, and filesystem cache are outside the idle RAM limit.
* On a clean stop, stop admission, drain existing work, and finish the active write.
  Save remaining eligible idle sessions sequentially, most recently used first. Keep their memory charged to the idle pool during export.
  The limit on additional live state does not apply to these sessions.
  Avoid rewriting an identical saved state. Prefer the most recent sessions if space runs out.
  Use a 30-second total flush deadline after request drain. Report incomplete saves. A crash preserves only committed records.
* Reserve the complete encoded size before writing. Include temporary files, headers, encryption overhead and committed files.
  Keep at least 5 GiB free on the cache volume. Evict least recently used unpinned files until both limits permit the write.
  Reject an oversized entry before eviction. If no victim can free enough space, skip the write.
  Enforce the limit at startup and before each save. Use a hard limit of 4096 entries to bound the index and startup scan.

## Snapshot contract

The CLI owns admission, identity, storage and retention. Nagare owns the chat history and continuation checks.
The Uzu bridge and engine own the model state. Extend those existing boundaries with optional snapshot support.
Backends must explicitly support every state component before saving. A partial snapshot is unusable.

| Owner | Data for one completed turn |
| --- | --- |
| Nagare and Hanashi | Normalized messages including omitted reasoning, ordered tool declarations and calls, exact token IDs, template and decoding state needed to append |
| Language model and bridge | Accepted token sequence, context length and capacity, positions, effective session sampling seed and backend seed |
| Attention | Live key and value codes and scales, cache lengths, RoPE positions, ring order, sparse index blocks and unpooled tail with coordinates |
| DeltaNet and convolution | Accepted recurrent and convolution buffers, initialization flags and valid history lengths |
| N-gram injection | Accepted convolution state and recent token history |
| DFlash | Draft context length, capacity, each layer's live attention window and positions |

Use `LanguageModelStream::close` as the GPU acceptance boundary. Confirm that all pending accepts have completed.
Recreate parsers and validators from the installed configuration and exact saved tokens. Rebuild transient state on restore.
Do not replay the prefix through the model. Do not save weights, kernel objects, pointers, scratch buffers, rejected draft rows,
uninitialized padding, or unmapped sparse pages. Preserve ring offsets and skipped draft positions.
Use bounded GPU copies for private Metal buffers. Map the required destination pages before upload.
Each component must define its valid ranges from the current layout. Reject unknown layouts.

Bind each snapshot to the format and engine state versions, backend and device layout, context settings, model weights,
draft weights, tokenizer, encoding, template, and model configuration. Use verified content digests for all loaded artifacts.
For local files without verified hashes, compute the fingerprint once at startup before the server accepts requests.
This can increase startup time for large models. Measure it separately so the first request can use the disk cache.
Never use a model name or file path alone as proof of compatibility. Keep the model checkpoint alive during export and restore.

## Storage and privacy

Use one immutable file per snapshot and a rebuildable memory index. Avoid a second persistent database.
Use a private directory with mode `0700` and regular files with mode `0600`. Verify owner and permissions.
Resolve the cache parent once to support mounted volumes. Reject symlinks in the private directory and use no-follow opens.
Hold an exclusive directory lock for the server lifetime. A second process uses RAM only.

* Use a random 256-bit key stored in the local macOS Keychain. Never derive encryption keys from the server password.
  Use a vetted authenticated encryption implementation with independent keys for encryption and lookup digests.
  Use a fresh per-file key derived from a random file identifier and unique nonce counters per encrypted record.
* Store a small versioned envelope, encrypted lookup header, encrypted conversation metadata, and authenticated state chunks.
  Bind section type, file identity, chunk order, length and total record count to authentication.
  Use opaque random filenames. Only size, access times, format and random identifiers may be visible.
  Treat the files as sensitive. They can contain prompts, tool results, and private reasoning.
* Reject unknown versions, invalid sizes, overlapping or missing sections, wrong layouts, trailing bytes, and authentication errors.
  Derive allocation bounds from the trusted model and configured limits. Never pass unchecked disk lengths to the GPU.
  Store only stable values in a versioned format. Never dump Rust structs directly.
* Write to a private temporary file on the same volume. Sync the file, rename atomically, then sync the directory.
  Publish the index entry last. Rebuild it from authenticated headers at startup. Use file modification time for LRU across restarts.
  Remove abandoned temporary files only under the exclusive lock. Ignore unrelated files.
* If the key, lock, or storage is unavailable, disable the disk tier and show a reason. Never write plaintext.
  A missing key with existing records must not trigger automatic key replacement or mass deletion.
  Skip corrupt or incompatible entries. Log only reason codes and aggregate counts.

## Operator feedback

Keep the existing cache percentage and API token usage fields. Count restored tokens once, only after successful reuse.
Show the source for each request and distinguish RAM hits, disk hits, fresh prefills, and failed restores.
Report disk usage, budget, entry count, hits, misses, evictions, skipped writes, restore failures, and read and write durations.
Expose disk restore latency separately. The existing prefill timer starts after input preparation and cannot show disk wait.
Measure end-to-end first-token latency from request arrival as a separate value. Include queue time in this value.
Keep prompts, paths, identifiers and digests out of dashboard metrics and cache logs.
In particular, suppress the token text in Nagare's `describe_reprefill` diagnostics on a restore failure.

## Acceptance checks

* Compare a RAM continuation and a disk continuation from the same saved turn on Qwen4 Metal.
  Check the next-token logits with the limits in `crates/uzu-engine/unit/engine/language_model/logits_test.rs`.
  Require mean KL divergence below 0.005 nats and maximum below 0.025 nats. Compare greedy token IDs, tool arguments, usage, and subsequent turns.
  Cover an 84k-token prompt, ring wrap, sparse index tails, recurrent state, n-gram history, and DFlash acceptance.
* Force RAM eviction with three interleaved conversations and two permits. Repeat after clean shutdown and restart.
  Check cold miss, disk hit, promotion to RAM, unchanged shutdown, and correct eviction at a reduced disk limit.
* Test both APIs with and without streaming. Echo a tool call whose API ID and argument types differ from the internal call.
  Verify a hit with complete content and a miss after changing an ID or argument type on an anonymous request.
  Reject wrong IDs, changed tools, edited prompts, missing anonymous reasoning,
  ambiguous branches, credential changes, and changes to model files or layout. Verify permission checks still run.
* Inject power loss before rename, truncated and reordered chunks, invalid lengths, wrong keys, full disks, and lock contention.
  Confirm that each failure leaves the server usable. Check that neither files nor metrics expose a test secret in plaintext.
* Test cancellation during restore, concurrent requests for the same snapshot, overload, and shutdown during a save.
  Check permit release, bounded memory, FIFO order, and dashboard availability.
* Compare fresh prefill, RAM restore, and disk restore at the same prompt lengths and concurrency.
  Report median and p95 first-token latency, bytes written, peak memory, and concurrent decode throughput.
  Require a lower median first-token latency for disk reuse than for fresh prefill at 84k tokens in both tests.
  Test a process restart with a warm filesystem cache and a separate run with verified reads from storage.
  Use an isolated test system for cold reads. Do not flush the user's filesystem cache.
  If cold reads cannot be verified, report that release check as incomplete.

The builder can choose internal Rust types, the authenticated encryption library, and the test harness.
Keep disk caching opt-in until correctness and performance checks pass. No change to Claude Code configuration is required.
