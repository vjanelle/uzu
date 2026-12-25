# Qwen4 Pi and Hermes LoRA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the base model, Pi and Hermes on one server.

**Architecture:** Attach an immutable adapter to each selected token backend instance. Keep base weights shared and bind corrections to attention state per session. Use the existing admission queue and bind every reusable cache to the selected weights.

**Tech Stack:** Rust, Uzu Metal, Rocket, PEFT JSON and safetensors.

**Spec:** [Approved design](../specs/2026-12-25-qwen4-harness-lora-design.md)

## Global Constraints

- Target Apple silicon and Qwen4-35B-A3B-M. Keep DFlash and the configured permission reviewer intact.
- Use optional local directories via `--pi-lora DIR` and `--hermes-lora DIR`. No request paths or hot reload.
- Require 80 FP32 tensors per adapter, rank 32 and alpha 64. Check all ten target layers.
- Keep one queue and memory budget. Preserve existing labels when neither adapter is configured.
- Stage only implementation changes. Preserve pre-existing README and CLI edits.

## Review Focus

- Reject invalid configuration, missing tensors and nonfinite weights.
- Keep gate rows in head order. Leave indexer rows unchanged.
- Never restore a base snapshot or one adapter's state under another adapter.
- Reject unknown IDs before streaming. Retain old behavior without adapters.
- Concurrent requests with the same session ID must use their own weights.

### Task 1. Load and apply corrections

**Files:** Create `crates/uzu-engine/src/engine/language_model/lora.rs` and `crates/uzu-engine/unit/engine/language_model/lora_test.rs`. Modify `crates/uzu-engine/src/engine/language_model/mod.rs` and the attention module under `crates/uzu-engine/src/encodable_block/mixer/attention/`.

**Interface:** `LanguageModel::load_lora(&self, path: &Path) -> Result<Arc<LoRA<B>>, ...>` loads the immutable weights and their digest.

- [ ] Add tests for invalid metadata, incomplete tensors and FP32 reference corrections. Assert `assert_eq!(&output[5120..5760], &base[5120..5760])` per row.
- [ ] Run `RUSTC_BOOTSTRAP=uzu_engine cargo test --offline --locked -p uzu-engine --lib lora`. Confirm missing implementation.
- [ ] Validate the exact PEFT layout. Pack Q, K and V inputs together. Split query and gate by 256-wide heads.
- [ ] Encode both low-rank projections before the base consumes its input. Compensate for fused input rotation. Add corrections to original-basis output.
- [ ] Repeat the tests for one and multiple rows. Check both public adapters. Commit the engine changes by path.

### Task 2. Bind adapters to sessions and snapshots

**Files:** Modify `crates/uzu-engine/src/engine/language_model/{state,snapshot}.rs`, the transformer state and attention state. Modify `crates/legacy/shoji/src/traits/backend/chat_token.rs`, `crates/legacy/uzu/src/engine/bridge/chat_token_backend.rs` and `crates/legacy/nagare/src/chat/chat_instance.rs`.

**Interface:** `ChatInstance::with_lora(&self, path: &Path) -> Result<Self, ChatSessionError>` derives a new instance sharing the loaded model. The token backend supplies the adapter to new states.

- [ ] Add tests for mixed sessions, reset and snapshot mismatch. Assert `assert!(model.read_snapshot(&mut hermes, &mut pi_bytes.as_slice()).is_err())`.
- [ ] Run the engine LoRA tests with the local Qwen4-M model. Confirm the new cases fail.
- [ ] Attach layer weights to each session. Apply them to normal, cache-only and batched attention. Preserve draft and base paths.
- [ ] Include the adapter digest in snapshot identity and verify it on import.
- [ ] Compare isolated and mixed logits and repeat the snapshot tests. Commit the session changes by path.

### Task 3. Select and advertise model IDs

**Files:** Modify `crates/legacy/cli/src/main.rs`, `crates/legacy/cli/src/server/{runner,models,state,chat_completions,anthropic/mod}.rs` and cache routing. Test in `crates/legacy/cli/unit/server/`. Document usage in `README.md`.

**Interface:** Resolve optional model strings to the base instance or a configured alias before admission. Share the existing pool.

- [ ] Add discovery, fallback, unknown ID and cross-session tests. Assert `assert_eq!(ids, [base, "qwen4-pi", "qwen4-hermes"])` with both flags.
- [ ] Run `RUSTC_BOOTSTRAP=uzu_engine cargo test --offline --locked -p cli`. Confirm the new tests fail.
- [ ] Load the configured adapters once. Resolve IDs for both APIs and token counting. Reject unknown IDs with HTTP 400 when enabled.
- [ ] Partition slot selection and shared and disk cache identities. Keep the reviewer on its original instance.
- [ ] Rerun CLI tests. Exercise streaming, ordinary responses, repeated histories and concurrent requests on a temporary loopback server. Verify invalid IDs fail before streaming.
- [ ] Document the tested launch and selection procedure. Check the staged diff and commit only owned changes.
