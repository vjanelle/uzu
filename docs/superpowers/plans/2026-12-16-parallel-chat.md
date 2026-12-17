# Bounded parallel chat implementation plan

> Use superpowers:executing-plans or superpowers:subagent-driven-development to complete these tasks in order.

Build a shared pool for OpenAI and Anthropic chat in Rust, Rocket and Tokio.
Use the [approved design](../specs/2026-12-16-parallel-chat-design.md).
All source paths below are relative to `crates/legacy/cli`.

## Global constraints

Default to 8 active requests and 32 waiting requests. Keep weights shared.
Hold each slot through review. Reject overflow with HTTP 429. Preserve the existing review deadline.
Keep decision-only servers, dashboard and model discovery independent.

## Review focus

Check zero waiting capacity, canceled queue entries, cross-client prompt reuse,
concurrent continuations for one session and release of slots after backend errors.

### Task 1 - Shared capacity

- [x] Add tests in `unit/server/pool_test.rs` for 8 active requests, 32 waiting requests, rejection of request 41, FIFO order, zero queue depth and cancellation.
- [x] Run `cargo test --offline -p cli server::pool`. Confirm the missing pool fails the tests.
- [x] Add `src/server/pool.rs` and register it in `src/server/mod.rs`. Use a bounded reservation and a fair wait for exclusive access. Return capacity on drop.
- [x] Repeat the pool tests. Require all tests to pass.

### Task 2 - Connect both APIs

- [x] Add tests for invalid limits, HTTP 429 responses, session isolation and concurrent history updates.
- [x] Add `--max-parallel` and `--queue-depth` in `src/main.rs`. Create session slots in `src/server/runner.rs` from a shared chat instance.
- [x] Reserve before streaming in `src/server/chat_completions.rs` and `src/server/anthropic/mod.rs`. Account for token counts and search requests. Drain canceled generations before returning their slots.
- [x] Keep chat review state isolated and share auxiliary checks. Protect compaction history from overlapping turns in `src/server/anthropic/review/history.rs`.
- [x] Update the repository README and `crates/legacy/cli-tools/readme/template.md` with limits, memory costs and overload behavior.
- [x] Run `cargo test --offline -p cli` and `cargo build --offline -p cli`. Verify simultaneous requests, overload, clean recovery and model availability on a separate loopback port.
