# Pi and Hermes LoRA models on one Uzu server

## Goal

Let Pi and Hermes select their own Qwen4 adapter with the existing request model field.
Keep the base model available for other clients and for permission reviews.
One server shares one copy of the Qwen4-35B-A3B-M base weights.

## Approaches

The user requested model selection after discussing runtime adapters on a shared base.
I recommend binding each adapter to a chat instance that shares the loaded model.
That gives each request a stable selection while other clients generate text.
Separate processes would need separate ports and could duplicate the base weights.
Merging the corrections into two checkpoints would need additional storage and a new quantization step.

## Proposed server behavior

These interface choices are my proposal.

- Target macOS on Apple silicon with Metal for the first release. Other backends must reject adapter requests at startup if unsupported.
- Accept optional local directories through `--pi-lora DIR` and `--hermes-lora DIR` when serving the local Qwen4-M checkpoint.
- Read `adapter_config.json` and `adapter_model.safetensors` once at startup. Never accept file paths from HTTP clients.
- List the original ID and each configured alias in `/v1/models`. Use `qwen4-pi` and `qwen4-hermes`.
- Use the same selection for OpenAI chat completions and Anthropic messages, including streams and token counting.
- With adapters enabled, reject unknown model IDs before admission with HTTP 400. An omitted or blank optional model selects the base.
- Preserve current label handling when neither flag is present. Keep the base model as the permission reviewer when it already serves that role.
- Fail startup for invalid or incompatible adapters. Identify the file and the incompatible field or tensor.

## Adapter contract

Support the standard Harness Hub [Pi](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) and [Hermes](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted) releases.
Each uses PEFT LoRA with rank 32 and alpha 64 on Qwen/Qwen4-35B-A3B.
Check the base architecture, target modules, scaling, data types, dimensions and complete tensor set before use.
Reject unsupported variants, extra trained parameters, missing layers and invalid numbers.

The two adapters each contain 80 FP32 tensors.
They affect layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39.
Apply the correction `2 B(Ax)` to the corresponding projection in the original model basis.
Preserve the input before a destructive transform or compensate for any fused input rotation.
Add the correction after the base projection returns to the original output basis.

| Projection | Input width | Output width |
| --- | ---: | ---: |
| Query and gate | 2048 | 8192 |
| Key | 2048 | 512 |
| Value | 2048 | 512 |
| Attention output | 4096 | 2048 |

Split the interleaved query and gate rows by head.
Uzu stores query, key, value, indexer and gate rows together in that order.
Leave the 640 indexer rows unchanged.
Apply the correction during prefill, cache-only prefill, decode and target verification.
Keep the existing draft weights and sampling rules.
The implementation can choose the kernel and buffer layout after numerical checks.

## Session and cache isolation

Resolve the model before the server selects a chat slot. Keep one admission queue and the existing global limits.
Use immutable adapter data per instance and carry its selection through state creation, reset and batched decoding.
Never change the active adapter globally. Each mixer uses the adapter for its own session.
Shared feed-forward work stays unchanged.

Separate idle sessions, shared prefixes, disk entries and snapshots by adapter identity.
Use a digest of the configuration and weights where state can survive a restart.
Never restore a snapshot under a different adapter or the base model.
Keep permission checks on the configured reviewer, independent of the client model.

## Verification

- Compare the projection corrections against an independent FP32 calculation for single and multiple rows. Check gate ordering, rotation and indexer preservation.
- Check malformed files and incorrect targets. Verify that base-only inference remains unchanged.
- Test model discovery, invalid IDs, streaming and ordinary responses on both APIs.
- Compare isolated and concurrent requests using the real adapters and identical prompts. Include repeated session IDs, cache hits and snapshot restoration.
- Check that the base, Pi and Hermes produce distinct logits on a fixed input. Confirm that each matches its own isolated run within numerical tolerance.

Training, checkpoint conversion, general PEFT support, the combined Dymoo adapter and hot reload are outside this change.
