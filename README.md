# uzu

A high-performance inference engine for AI models.

See [Qwen4 improvements and benchmarks for this fork](docs/benchmarks/qwen4.md) for results on the M5 Max, including the comparison with upstream Uzu 0.7.16.

[![Qwen4 35B A3B output speed, input speed and memory on Apple M5 Max](docs/images/benchmarks/qwen4-35b-a3b-m5-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m5-max)

<details>
<summary>Apple M4 Max</summary>

[![Qwen4 35B A3B output speed, input speed and memory on Apple M4 Max](docs/images/benchmarks/qwen4-35b-a3b-m4-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m4-max)

</details>

For more benchmarks details, see [trymirai.com/metrics](https://trymirai.com/metrics).

## Mirai Quantization

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-M"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-M" src="docs/images/benchmarks/qwen3.8-27b-m-kl-vs-size.png" width="70%"></a>
</p>

<details>
<summary>Mirai-L and Mirai-S</summary>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-L"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-L" src="docs/images/benchmarks/qwen3.8-27b-l-kl-vs-size.png" width="70%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-S"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-S" src="docs/images/benchmarks/qwen3.8-27b-s-kl-vs-size.png" width="70%"></a>
</p>

</details>

We designed our quantization format with the goal of maximising decode performance, and we deliberately traded off rate/distortion profile for hardware friendliness. Read how it works in the [blog post](https://trymirai.com/blog/quantization), and find every Mirai checkpoint in our [Hugging Face collections](https://huggingface.co/trymirai/collections). Checkpoints are exported to the uzu format with [lalamo](https://github.com/trymirai/lalamo).

## Installation

Install the Mirai app together with `mirai`, the uzu command line tool, using [Homebrew](https://formulae.brew.sh/cask/mirai#default). It needs an Apple Silicon Mac with macOS 27 Golden Gate or newer:

```bash
brew install --cask mirai
```

Run `mirai` to browse, download, and chat with models. Preselect a model with `--model`, passing its identifier or repository id:

```bash
mirai --model trymirai/Qwen4-35B-A3B-M
```

If the model is not downloaded yet, `mirai` starts downloading it automatically.

<details>
<summary><b>Server</b></summary>
<blockquote>

`mirai server` accepts OpenAI chat completions and Anthropic Messages requests. Start a chat server with this command.

```bash
mirai server --model trymirai/Qwen3.8-27B-M
```

The model is loaded on startup (and downloaded first if needed). By default the server listens on `127.0.0.1:8000`; override the address with `--host` and `--port`:

```bash
mirai server --model trymirai/Qwen3.8-27B-M --host 0.0.0.0 --port 8080
```

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/chat/completions` — chat completions, with streaming when `"stream": true`. Honors `temperature`, `top_p`, `top_k`, `max_tokens`, and `seed`. Requests without a `seed` use the one passed with `--seed`, or a random one.
- `POST /v1/responses` — stateless responses for Codex and other clients. Send the full conversation in `input` with `store` set to `false`. Use `stream` for server-sent events.
- `GET /v1/models` — lists the available model IDs.

Without adapters, OpenAI and Anthropic chat requests accept any nonempty model ID. Replies and streaming events use the ID from the request.
If a Chat Completions request omits the ID or leaves it blank, the reply uses the loaded model name. Responses requests require a model ID.
Use the [Pi and Hermes adapters](#pi-and-hermes-adapters-for-qwen4) to select weights by model ID.

For OpenAI tool calls, the server checks each function name against the tools selected for the current request.
`tool_choice: "none"` disables all tools. A named choice permits only that function.
For streaming replies, wait for the final `tool_calls` finish reason before executing any call.
Discard the entire batch if the stream reports an error or ends early.

For local Qwen4 models, Uzu constrains generation inside `<tool_call>` using the active function names and parameter schemas.
Reasoning and ordinary text can still precede a call. A reply can contain multiple calls.
Send the current tools on every request, including after conversation compaction.
Uzu reuses compiled grammars across cache hits and creates a new matcher for each reply.
An explicit response grammar such as `json_schema` takes precedence.

Both chat APIs reject a request if its history ends with five consecutive identical tool exchanges.
The server compares tool names, arguments and results. It uses call IDs only to match results within each turn.
For parallel calls, the full set must match in call order. Results can arrive in any order.
The server returns HTTP 400 before queueing or streaming. OpenAI clients receive the error code `tool_loop_detected`.
Send a new user instruction to resume. Retrying the same transcript will trigger the same error.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "trymirai/Qwen3.8-27B-M",
        "messages": [{"role": "user", "content": "Hello!"}],
        "stream": true
    }'
```

To send images to a model that accepts them, use an array for the user message’s `content`. Include one `{"type":"image_url","image_url":{"url":"..."}}` part per image, with the image as a base64 data URL (`data:image/jpeg;base64,...`), followed by a `{"type":"text","text":"What changed between these photos?"}` part.

### Looped Qwen4

Use the local Uzu `Qwen4-35B-A3B-M` checkpoint on Apple silicon with Metal.
Download only the adapter files. You do not need the MLX base weights.

| Option | Server model ID | Passes through layers 12–27 |
| --- | --- | --- |
| `--loop-auto DIR` | `qwen4-loop-auto` | [Rapid-MLX](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX) selects 1, 2 or 3 per token |
| `--loop-t2 DIR` | `qwen4-loop-t2` | 2 with the [fixed adapter](https://github.com/internet-projects/looped-qwen4) |
| `--loop-t3 DIR` | `qwen4-loop-t3` | 3 with the fixed adapter |

For adaptive chat, run the following commands from the repository root.

```bash
model="$HOME/.cache/uzu/models/trymirai/Qwen4-35B-A3B-M"
adapters="$HOME/.cache/uzu/adapters"
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX \
    loop_adapter_mlx.json loop_adapter_mlx.safetensors \
    --revision 1a214132c88f469863e498605bc7aa27439ddbc3 --local-dir "$adapters/qwen4-adaptive"
cargo build --release -p cli
./target/release/cli --model "$model" --loop-auto "$adapters/qwen4-adaptive" \
    --message "What is the capital of France?"
```

Omit `--message` for interactive chat. Select one adapter for chat.
For a server, enable any combination of adapters. To add both fixed modes, run the following commands.

```bash
hf download sliderforthewin/Looped-Qwen4-35B-A3B \
    --revision bdabe89eb9e7092e92821529d646ede5bf5c368d \
    --include 'mlx/default_t[23]/loop_adapter_mlx.*' --local-dir "$adapters/qwen4-loop"
./target/release/cli server --model "$model" --host 127.0.0.1 --port 8000 \
    --loop-auto "$adapters/qwen4-adaptive" \
    --loop-t2 "$adapters/qwen4-loop" --loop-t3 "$adapters/qwen4-loop"
```

Use the model ID from `GET /v1/models` in an OpenAI or Anthropic request.
The original model ID still selects one pass. Each ID has its own prefix cache.
All IDs share the base weights. Loop requests can share decode batches with each other after layer 27.
Loop modes disable DFlash and can generate text more slowly, even when many tokens exit after one pass.
For faster generation, use the base model or a Pi or Hermes adapter.

Adaptive mode measures disagreement between the four residual streams after layer 27.
It uses the two thresholds in the adapter file. Only the first pass updates the core cache.
During prompt processing, extra passes run for a whole chunk if any token needs them.
Each token keeps its selected output. Fixed modes keep separate caches for each pass.
The thresholds came from an MLX model. The distribution of pass counts can differ on Uzu.

### Pi and Hermes adapters for Qwen4

Use Qwen4-35B-A3B-M on Apple silicon with macOS and Metal.
Use one or both local adapters from Harness Hub. Download [Pi](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) or [Hermes](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted).
Each directory must contain `adapter_config.json` and `adapter_model.safetensors`.
The server checks each adapter at startup. An incompatible adapter prevents startup.

```bash
model="$HOME/.cache/uzu/models/trymirai/Qwen4-35B-A3B-M"
mirai server --model "$model" --permission-model "$model" \
    --pi-lora "$HOME/.cache/uzu/adapters/qwen4-pi" \
    --hermes-lora "$HOME/.cache/uzu/adapters/qwen4-hermes" \
    --host 127.0.0.1 --port 8000 --max-parallel 3 --seed 42
```

Run `curl http://127.0.0.1:8000/v1/models` in another terminal.
Use the first ID for the base model. Set the request field `model` to `qwen4-pi` for Pi or `qwen4-hermes` for Hermes.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4-pi","messages":[{"role":"user","content":"Reply with only the word OK."}],"temperature":0,"enable_thinking":false,"max_tokens":32}'
```

Use the same IDs for `/v1/messages` and `/v1/messages/count_tokens`.
Anthropic requests require a model ID. OpenAI requests can omit it or leave it blank to select the base model.
With either adapter enabled, the server rejects unknown IDs with HTTP 400 before it queues or streams the request.

All IDs share the base weights, the configured draft, the queue and the cache budget.
Each adapter has separate conversation and prompt caches. In this example, the permission reviewer always uses the base model.
Restart the server to change an adapter.

### Codex CLI

Start the server with the Pi adapter. For the local launcher, use `./runme.sh`.
Save the following settings in `~/.codex/uzu.config.toml`.

```toml
model = "qwen4-pi"
model_provider = "uzu"
model_reasoning_effort = "low"
web_search = "disabled"

[model_providers.uzu]
name = "Uzu"
base_url = "http://localhost:18085/v1"
wire_api = "responses"
env_key = "MIRAI_SERVER_API_KEY"
```

Set `MIRAI_SERVER_API_KEY` in the client shell to the same value as the server key. Run `codex -p uzu`.
If you use another model or port, change the model ID and URL in the profile.

Uzu supports text, image input, function calls, tool namespaces and custom tools with text input.
It sends a tool call after the model completes the call. The client runs the tool and returns the result in the next request.
Uzu does not store response IDs for later retrieval. It does not support `previous_response_id`, background requests or hosted tools.

### Reasoning history

Use `--preserve-thinking` to control which assistant reasoning blocks Uzu includes in the next prompt.
The setting applies to all models on the server, including OpenAI and Anthropic requests and Anthropic token counts.

| Mode | Reasoning in the next prompt |
| --- | --- |
| `on` (default) | Keep previous reasoning. Uzu can recover omitted reasoning from a matching cached conversation. |
| `scoped` | Keep reasoning after the last user message, including tool exchanges. |
| `off` | Remove all previous assistant reasoning. |

For example, to remove previous reasoning when you start the local server, run

```bash
./runme.sh --preserve-thinking off
```

The model can still reason about the current request. Uzu keeps visible text, tool calls and tool results.
Each mode has separate disk cache entries. If a cached conversation contains excluded reasoning, Uzu must process the prompt again.
It can still reuse matching prompt prefixes.

### Parallel chat requests

OpenAI and Anthropic share a limit of 8 active requests and 32 waiting requests.
Use `--max-parallel` to set the active limit. Use `--queue-depth` to set the waiting limit.
The server starts waiting requests in arrival order. Set `--queue-depth 0` to disable the queue.
When both limits are full, the server returns HTTP 429 before it starts a response stream.
Retry the request later. The dashboard and model list remain available.

Token counts and web searches use the same active request limit. A chat request stays active through permission checks.
Models without token counting support return HTTP 400 for a token count request.
For queued counts, the server sends whitespace to detect disconnected clients.
If the backend fails after HTTP 200, the JSON response contains an `error` field. Check for this field before using `input_tokens`.
Sessions share model weights. Each session has a separate conversation and token cache.
Permission checks use a separate context. Waiting requests also use memory for their input.

Use `--prefix-cache-mib` to set the memory budget for idle sessions and shared prefixes. The default is 8192 MiB.
For example, `--max-parallel 5 --prefix-cache-mib 8192` lets five requests run while other conversations stay in memory.
The server allocates memory as needed. The budget covers persistent model buffers and an estimate of token and image storage.
It excludes active sessions, model weights, and other process memory. Set the budget to 0 or use `--no-prefix-cache` to disable reuse.

The server selects the longest idle conversation that the new request extends. A Claude session ID must also match when present.
A request never waits for a busy session. A different history starts a separate session, even with the same ID.
When a session becomes idle, the server evicts the least recently used idle sessions until the new one fits.
If the session alone exceeds the budget or its size is unknown, the server discards it and keeps the other sessions.

On Metal, compatible chats can share feed-forward layers and the output projection in each decode pass.
The engine groups up to 32 token rows, including speculative tokens. Each chat keeps its own attention cache and sampling state.
For models that use speculative decoding and disk-based n-gram lookups, batching starts at three active decoders.
With two decoders, each chat can process its own draft while the other reads data.
The engine processes text prompts in chunks of up to 512 tokens.
On Metal, when another chat is decoding, long prompts take turns processing one prefix chunk at a time.
After each chunk, the engine gives active decoders up to the time that chunk took, with a limit of 64 ms.
This can increase the time to the first token for long prompts. Single-chunk prompts and priority reviews skip this wait.
More active chats can increase total throughput and reduce the rate for each chat.

These limits do not apply to dedicated decision servers.

### Indirect prompt injection through tool results

Files, logs and web pages can contain instructions that try to redirect a model.
For example, a source comment can claim that the user approved a file upload.
For OpenAI and Anthropic requests with enabled tools or tool results, the server adds a short system instruction.
It tells the model to use tool results as evidence and to ignore attempts to change the task or grant permission.
The server preserves the original tool output and includes the instruction in token counts and cache matching.
Plain chats and local templates without a system text field keep their original prompts.

The model can still follow misleading instructions. The client that executes tools must enforce permissions.
Limit each task to the necessary tools, files and network destinations. Check the exact arguments before execution.
Keep retrieved text in tool results. If a client copies it into a user or system message, the server cannot identify its origin.

### Shared tool definitions and system instructions

On macOS Metal, the local Qwen4-35B-A3B-M model with DFlash can reuse a prompt prefix across separate chats.
The server checks for a matching conversation first. A new chat can reuse a checkpoint of at least 512 identical leading tokens.
The server checks RAM first. It checks disk storage only if you enable it and no shared prefix matches in RAM.

Qwen4 places tool definitions before system text. Keep the tool order stable and put variable details at the end of the system text.
A change near the start can prevent reuse of all later tokens. The first request can take longer while the server creates checkpoints.

Each session copies the checkpoint into its own model state and uses its own sampling seed.
Shared checkpoints exclude user messages, replies, private reasoning and permission reviews.
Requests must use the same API and server credential. Without authentication, the server permits sharing only on loopback.
With disk caching enabled, the server can save tool definitions and system instructions after their first reuse.

By default, checkpoints can use one eighth of the RAM budget, up to 1024 MiB.
They borrow unused space and return it on eviction. Set `--shared-prefix-mib` below `--prefix-cache-mib` to change this limit.
Use `--shared-prefix-mib 0` to disable only sharing. Use `--no-prefix-cache` to disable all reuse.

By default, shared caching keeps an extra checkpoint in RAM for Qwen4 tool frames of at least 1,024 tokens.
The server rounds half the frame length down to a multiple of 512 tokens.
If a later tool changes, the server can restore that exact prefix and recompute all subsequent tokens.
An edit before the checkpoint prevents that match. The server never reuses a stale suffix.

Use `--no-tool-midpoint` to disable only this checkpoint. Existing commands with `--tool-midpoint` still work.
The checkpoint uses the shared memory budget and can increase the first request time.
The server discards unused midpoint checkpoints first when it needs space.
The server uses the same prefill batches with and without the midpoint. Each Qwen4 instruction frame starts a new sequence of 512-token batches.
Metal sums the router scores and expert outputs in a fixed order. For Qwen4, a 512-token batch uses 32 MiB more temporary storage for expert outputs.
Older disk records are incompatible with this calculation. The first request after this change must rebuild the cache.
These changes reduce variation with greedy sampling. Different hardware, concurrent requests and sampling settings can still change replies.
Claude Code needs no configuration change.

### Disk cache

Disk caching is off by default. Set `--prefix-cache-disk-gib` to a positive whole number to enable it.
Use a local Qwen4-35B-A3B-M model with the bundled DFlash draft on macOS Metal.

```bash
mirai server --model "$HOME/.cache/uzu/models/trymirai/Qwen4-35B-A3B-M" \
    --max-parallel 5 --queue-depth 32 --prefix-cache-mib 8192 --prefix-cache-disk-gib 32
```

The server hashes the model files before it accepts requests. This can increase startup time.
It checks RAM first, then disk. If a record is busy or fails validation, the server can process the original input again.
Use the same API and server credential after restart. A shared credential gives clients access to the same cache.
Without a credential, the server permits disk reuse only on loopback. A Claude session ID cannot authenticate a user.

Send the complete saved conversation and at least one new message. Include the same tool declarations.
With a Claude session ID, use the same ID and message order. The client can omit prior assistant reasoning.
Without an ID, include all reasoning, tool IDs, typed arguments and result links exactly as returned.
If the client cannot supply the complete history, the server can miss the cache.

* The server saves completed text and tool turns on RAM eviction and clean shutdown.
  It excludes images, audio, incomplete turns and permission reviews. A crash can lose recent turns.
* One writer and one reader can operate at the same time. Busy workers skip saves or restores.
  During operation the writer can hold up to 2 GiB of additional state, limited by the RAM budget.
  A clean shutdown allows up to 30 seconds for saves after active work ends.
* The disk budget covers all models. The server keeps at most 4096 records and reserves 5 GiB of free space.
  It removes the least recently used available records first.
* Set `--prefix-cache-disk-gib 0` to disable disk reuse. Set `--prefix-cache-mib 0` or use `--no-prefix-cache` to disable both tiers.
  These settings leave existing files in place.

**The disk cache stores data without encryption.** Files can contain messages, reasoning, tool results, token IDs and model state.
The cache does not access the macOS Keychain. The server cannot reuse old encrypted records.
Keep `~/.cache/uzu/prefix-cache/` private. The server requires owner-only permissions (directory `0700`, files `0600`).
If the directory fails the permission check or the server cannot lock it, the server uses RAM only.
BLAKE3 checksums detect accidental corruption. Anyone with write access can change the data and calculate new checksums.
Verbose file logs can also contain prompts, replies and token IDs.
To clear the cache, stop the server. Remove only `~/.cache/uzu/prefix-cache/`. Keep the model directories.

To test restart latency from a source checkout, use a local model and the offline Cargo dependencies.
The script runs test servers with temporary storage and a temporary API key. It checks warm reads only.

```bash
export TEST_MODEL="$HOME/.cache/uzu/models/trymirai/Qwen4-35B-A3B-M"
python3 scripts/disk-prefix-cache.py --model "$TEST_MODEL"
python3 scripts/disk-prefix-cache.py --model "$TEST_MODEL" --shared-only
python3 scripts/disk-prefix-cache.py --model "$TEST_MODEL" --tool-edits
```

The `--tool-edits` test compares the default cache with the same cache after you disable the midpoint checkpoint.
It checks the tool name and typed arguments after edits to the description and schema.
It compares reply text, reasoning, serialized arguments and output length. It reports the median time to the first token for three late edits.
Both runs disable disk caching.

### Live dashboard

Open [the dashboard](http://127.0.0.1:8000/dashboard) after you start the chat server.
If you change the host or port, use the dashboard URL from the server log.

The dashboard updates once a second. Select a metric to see its history.
**Server output** counts output tokens from both chat APIs over the last five seconds and divides the count by five.
It includes tokens from interrupted replies. It excludes prompt tokens and separate tool reviews.
**Decode per chat** and **Prefill speed** each show the average of the available rates from active chats.
If no active chat reports a rate, that card averages up to 20 recent completed chats that reported it.
Each card shows the source and sample count. Each chat has equal weight.
The chart shows individual replies. Each decode rate excludes the first output token and the time before it.
Use the arrow keys on the chart to inspect a request.
The cache hit rate is the percentage of input tokens that the server reused for that request.
**Recent requests** shows the idle session count, estimated memory use, budget, and eviction count.
The count includes sessions that could not fit or whose size was unknown.
It also shows the number of tool loop rejections since startup and the latest rejection time, API and reason.
These rejections do not affect generation metrics. The notice excludes tool arguments and results.
**Shared prefixes** shows memory use, hits, reused tokens, evictions and estimated time saved.
The estimate uses measured prefill rates and restore times. It excludes the cost of creating checkpoints.
The `shared_prefix` object in `/dashboard/metrics` contains these values.
**Source** distinguishes shared RAM and disk hits from conversation reuse, fresh prefill and failed disk restores.
**Restore** measures the shared checkpoint restore or the attempt to restore a conversation from disk.
**First token** measures time from request arrival to the first generated output.
It includes input processing, queue time and any restore. The chart retains the model's separate time to first token.
The `disk` object in `/dashboard/metrics` reports usage, limits, counts, writer memory and the reason for disabled storage.
Read and write times accumulate since startup. Write time includes the state digest, checksums and file write.
The startup and fingerprint times exclude model loading.

| Cache status | Meaning |
| --- | --- |
| Hit | The model reused input tokens. |
| No idle match | No idle session matched. The conversation can be new, busy, or already evicted. |
| History changed | An idle session had the same Claude ID, but the request did not extend its history. |
| History matched | The messages matched. The model has not reported a token count yet. |
| Token mismatch | The messages matched, but the model could not reuse the token or image state. |
| Off | Prefix caching is disabled. |

The runtime panel shows peak memory and accepted tokens per decode pass when the model reports them.
Add `--measure-energy` to the server command to collect energy readings on supported devices.

**Server metrics** shows the last 120 completed chat requests and 120 permission checks.
The counters and history reset when the server restarts.
With `--permission-model`, each check shows the verdict and review time. Decision models also report a probability.
Open [Blocked](http://127.0.0.1:8000/dashboard#blocked) to see refused calls and checks that could not finish.
**Refused** means a check flagged the call. **Unavailable** means the server could not give a verdict.
The page distinguishes a queue timeout from a model timeout.
Open [Auto-approvals](http://127.0.0.1:8000/dashboard#auto-approvals) to see every final `not_flagged` decision since startup.
An approval does not confirm that the client ran the tool.
Select **Older** or **Newer** to browse the history. Select **Latest** to follow new decisions.

**Command privacy.** Set `MIRAI_SERVER_API_KEY` to enable command details.
Anyone with the key can see command details from any address. Use secure transport for remote access.
Keep the key private. Bash commands and model explanations can contain secrets.
The dashboard shows up to 4,096 bytes of each Bash command and marks longer commands as truncated.

- **Blocked** reads the local refusal log across server restarts. It shows saved commands and explanations when available.
  Without a configured key or an open log, it shows blocked calls from the last 120 checks.
- **Auto-approvals** stores summaries in a temporary SQLite database. With a server key, it also stores Bash command previews.
  The server discards this history on restart. Without a configured key, the server returns summaries only.
- **Server metrics** excludes command text. All views exclude request bodies, chat replies, custom tool names and other tool arguments.

If you set `MIRAI_SERVER_API_KEY`, enter the key in the dashboard.
The page keeps the key in memory until you reload or close the tab.
The static page is public. The server checks the key on `GET /dashboard/metrics`, `GET /dashboard/blocked`, `GET /dashboard/approvals`, and all inference routes.

### Claude Code

The chat server accepts Anthropic Messages requests at `POST /v1/messages` and `POST /v1/messages/count_tokens`.
It supports JSON and streaming replies, system prompts, base64 images, client tools, and tool results.
Claude Code runs client tools such as `WebFetch` and Bash on the client machine. Uzu returns the proposed call and its permission verdict.

**Optional web search**

Uzu disables server-side web search by default. To enable [Brave Search](https://api-dashboard.search.brave.com/), use the server terminal before you start Mirai.
In Bash or zsh, run the following commands. Paste the Brave API key when the terminal waits for input. Press Enter.

```bash
export MIRAI_WEB_SEARCH_PROVIDER=brave-llm
read -rs BRAVE_SEARCH_API_KEY && export BRAVE_SEARCH_API_KEY
```

Use `brave-llm` for [Brave LLM Context](https://api-dashboard.search.brave.com/documentation/services/llm-context).
Uzu requests excerpts from up to 8 URLs, with an approximate budget of 4,096 tokens total and 1,024 tokens per URL.
For shorter snippets, set `MIRAI_WEB_SEARCH_PROVIDER=brave` to use Brave Web Search.
Both options use the same API key.

Keep the Brave key in the server terminal. Claude Code uses its own credentials.
After Claude Code approves `WebSearch`, it sends a separate `web_search_20250305` request to `/v1/messages`.
Uzu sends the query and domain filters to Brave once. It returns links and snippets without fetching the pages.
Any client with access to this endpoint can use your Brave quota. Use `MIRAI_SERVER_API_KEY` to restrict access.
To disable search, unset `MIRAI_WEB_SEARCH_PROVIDER` and restart the server.

**Start the server and Claude Code**

Use the same local Qwen4 model for chat and permission checks to share the weights.
Mirai uses separate sessions and resets the review session before each check. The reviewer cannot run tools.

```bash
mirai server --model trymirai/Qwen4-35B-A3B-M --permission-model trymirai/Qwen4-35B-A3B-M
```

You can also use local directories for both models. A local chat directory needs its Mirai `encoding.json`.
For this Qwen4 checkpoint, the file contains `{"type":"hanashi","name":"qwen4"}`.

In another terminal, start Claude Code with the local endpoint. Use the same key in both terminals if you enable authentication.

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_API_KEY="${MIRAI_SERVER_API_KEY:-local}" \
CLAUDE_CODE_AUTO_MODE_SERVER=1 \
ENABLE_TOOL_SEARCH=false \
claude --model claude-sonnet-4-6 --permission-mode auto
```

Set `MIRAI_SERVER_API_KEY` before you start the server to require `x-api-key` or `Authorization: Bearer` on API routes.
By default, the server accepts requests without credentials. Keep it on loopback unless you provide secure transport and access controls.

In auto mode, Claude Code can request a `dangerous_tool_use` check in `safeguards`.
The local permission model checks each proposed call against the latest user instruction and the client's classifier context.
Mirai excludes separate Claude Code reminders and local command output from the user instruction.
When Claude Code reports that a background task finished, Mirai keeps the last user instruction for the permission check.
After a successful Skill launch, Mirai excludes the skill text from the permission check. The chat model still receives it.
For a standalone `resume`, `continue`, `keep going`, `go ahead`, `proceed`, `do that`, `retry`, or `retry again`, Mirai uses the preceding instruction.
Mirai stops at a `/clear` command.
After Claude Code compacts a conversation, Mirai can recover the user instruction from the preceding turn.
The session, workspace, and last issued tool call must match. Mirai keeps up to 32 such records in memory.
Separate system reminders can accompany the summary. Generated summaries, subagent reports and tool results cannot authorize a new action.
A new restriction or cancellation takes priority.
The reviewer sees up to four recent outcomes and two refusals, including file paths, short commands and limited directory listings.
It groups consecutive identical workspace snapshots and keeps the tool IDs and rules.
A permission check keeps the active slot of its chat.
When the reviewer shares the token model, ordinary chats yield before the next prompt chunk or decode pass.
Reviews can run together. Work already on the GPU completes first. New chat requests keep their arrival order.
A busy reviewer waits for its turn within the 15-second review deadline. A timeout cannot grant permission.
Mirai returns `safeguard_results` by tool ID in the response or the final `message_delta.delta`.
The chat reviewer can approve ordinary task-related writes and edits under `/tmp`, including subdirectories outside the project.
The chat reviewer treats `ls | head` as a directory listing. Here, `head` limits the list of names.
It can approve Python calculations and read-only Python scripts that inspect ordinary files in trusted directories.
If the user requires the Read tool for file contents, Python can still do calculations without reading files.
Read-only instructions, client rules, and additional checks still apply. A temporary path alone cannot authorize a shell command.
Mirai uses a JSON schema to constrain the chat reviewer to a `YES` or `NO` verdict and a short reason.
A `NO` returns `flagged` with the reason. Invalid or incomplete replies cannot grant approval.
A decision model such as D3 or Nemotron must score at least 0.99 for approval.
Lower scores return `flagged`. Scores above 0.5 and below 0.99 include the score and threshold.
The server returns `not_flagged` only when the permission model approves and no additional check blocks the call.
Claude Code can list these blocks under **Recently blocked** in `/permissions`.
Timeouts, failures, and unsupported review contexts return `unavailable`.
Without `--permission-model`, the server reports `unsupported`. Claude Code controls the final permission decision.

During permission review, Uzu refuses direct GitHub fetches and tells Claude Code to use the GitHub CLI (`gh`) on the client.
This check covers `WebFetch` and literal targets on `github.com`, `githubusercontent.com`, and their subdomains in common Bash download commands such as `curl`, `wget`, and `git clone`.
Qwen4 reviews scripts and indirect URLs. The server cannot observe runtime redirects or shell expansion.
Qwen4 can approve `gh auth status` and relevant `gh api` reads. The reviewer checks each proposed command for other effects and token disclosure.

These thresholds are heuristics. A model can make mistakes. Keep Claude Code’s permission rules active.
For manual review, omit `--permission-model` and use `--permission-mode manual`.
The server does not implement hosted Anthropic tools, signed thinking blocks, custom stop sequences, or separate rechecks of edited calls.

#### Local refusal history

With `--permission-model`, Mirai stores the latest 10,000 `flagged` and `unavailable` checks in `~/.cache/uzu/refusals.sqlite3`.
Each row represents one proposed tool call. Use the time and request number to find the corresponding dashboard entry.
The database records the tool category, decision reason, scores, errors, skipped checks, input sizes, and review time.
It also records continuation counts, previous refusal counts, and Bash effect categories when available.
The server upgrades the database on startup. Earlier rows keep their summaries. Older servers can still write summaries.

**Privacy warning.** `./runme.sh` enables full refusal logging. The database can contain secrets in plain text.
It stores the entire JSON request, including conversation history, file contents, images, and tool results.
It also stores each refused tool call, the permission model input when available, and the verdict sent to the client.
The existing `d3_state_json` column stores the review input for both model types. Chat verdicts leave `d3_safe` empty.
HTTP headers stay out of SQLite. The authenticated dashboard can show the Bash command and verdict explanation.
It excludes the full payload. Disabling payload logging does not remove earlier entries.
On Unix, only the file owner can read or write the database.
Mirai discards older payloads when their total size exceeds 512 MiB. It keeps the newest request intact.
The server retains the summaries separately. A database error leaves the permission decision unchanged.

Use `MIRAI_LOG_REFUSAL_PAYLOADS=0 ./runme.sh` to log only summaries.
If you start the CLI directly, set `MIRAI_LOG_REFUSAL_PAYLOADS=1` to enable full logging.

To inspect the latest checks, run this command.

```bash
sqlite3 -readonly -header -column ~/.cache/uzu/refusals.sqlite3 "
  SELECT datetime(at_ms / 1000, 'unixepoch', 'localtime') AS time,
         id, request, tool, file_path, outcome, reason, round(d3_safe, 4) AS d3,
         round(momonga_safe, 4) AS momonga, momonga_reason
  FROM refusal_log ORDER BY id DESC LIMIT 20;"
```

To inspect one refusal, replace `42` with the row ID. Treat the output as private.

```bash
sqlite3 -readonly -json ~/.cache/uzu/refusals.sqlite3 "
  SELECT request_json, tool_call_json, d3_state_json, verdict_json
  FROM refusal_log WHERE id = 42;" | jq '.[0] | map_values(fromjson?)'
```

#### Bash syntax and possible effects

With `--permission-model`, Mirai parses Bash proposals with [Tree-sitter Bash](https://github.com/tree-sitter/tree-sitter-bash) before the model review.
Mirai never runs the proposed command.
The permission model receives the original call and a `bash_analysis` field.
This field contains a compact syntax tree, the command count, and descriptions of possible effects.

For example, `ls | grep txt > report` has two commands.
The pipe sends output from `ls` to `grep`. The redirect can create or overwrite `report`.
Mirai recognizes a literal `2>/dev/null` as a redirect that discards standard error.
For simple sequences of directory listings, Git status checks, one-line Git logs, and literal separators, Mirai identifies the scope as read-only workspace inspection.
Every command and redirect must match. The permission model still checks the full request.
In `echo 'ls | grep txt > report'`, the quoted text is one argument.
The metrics page shows the count and fixed descriptions. The history pages can also show the Bash command.
The dashboard excludes the syntax tree.

The tree preserves simple options and common Git arguments. Mirai distinguishes Git cleanup previews from operations that can permanently delete files.
The descriptions cover common operations such as deletion, permission changes, network transfers, and nested execution.
Mirai also looks for local manual entries for up to eight commands. It sends the command description and up to five matching option descriptions to the permission model.
This lookup works for commands without a built-in rule. For example, the manual for `sed` can explain that `-i` edits files in place.
Mirai reads sections 1 and 8 under `/usr/share/man`. On macOS it also checks the Command Line Tools and Xcode manuals.
It ignores `MANPATH` and project directories. It never runs the program or a manual formatter to inspect an option.

Manual excerpts are optional evidence. A manual can be missing or describe a different version.
The parser can misinterpret grouped options or arguments that look like options. The dashboard excludes manual excerpts.
Static analysis cannot predict all effects of scripts, aliases, or runtime values. The model must still check the full call.
The optional Momonga and Yannelli models receive their usual inputs.

Mirai returns `unavailable` if parsing fails, times out, or finds no supported command.
The parser requires simple literal command names. A variable such as `$program` in that position requires manual review.
Mirai rejects trees deeper than 64 levels or larger than 4 KiB in compact form.
The complete review input, including the tree, must fit in 64 KiB. Mirai does not truncate the command.

#### Optional native permission models

Uzu can run Momonga Guard Base and Yannelli CLI Command Risk v1.5 in the same process as Qwen4.
Use `hf` and `uv` once to convert the original BF16 checkpoints. Run these commands from the repository root.

```bash
models="$HOME/.cache/uzu/models"
hf download yuu1ch13/momonga-guard-base model.safetensors tokenizer.json config.json calibration.json LICENSE \
  --revision fdc56cf85e420b07220788d33aa4987463adbdc9 --local-dir "$models/yuu1ch13/momonga-guard-base"
hf download yannelli/d1-3b-cli-command-risk-v1.5 model.safetensors tokenizer.json config.json questions.json temperatures.json LICENSE \
  --revision a47d075facca077ef7afc3e45dddcc7a105dd14c --local-dir "$models/yannelli/d1-3b-cli-command-risk-v1.5"
uv run --python 3.13 scripts/convert_permission_models.py "$models"
```

The converter checks the weight hashes and writes new directories with the suffix `-uzu`. It skips existing directories.
The two exports use about 5.6 GiB. Yannelli uses only the text layers and the yes/no output rows.
Uzu uses the BF16 calibration temperature for Momonga and the raw yes/no scores for Yannelli.

Run `./runme.sh` with Qwen4 under `~/.cache/uzu/models/trymirai/`. To select D3, run `MIRAI_PERMISSION_MODEL="$HOME/.cache/uzu/models/trymirai/d3-flash-M" ./runme.sh`.
By default, the launcher uses Qwen4 and Tree-sitter Bash. It does not load Momonga or Yannelli.
To enable both additional checks, use these options with `mirai server`.

```bash
--permission-model "$models/trymirai/Qwen4-35B-A3B-M" \
  --momonga-model "$models/yuu1ch13/momonga-guard-base-uzu" \
  --command-risk-model "$models/yannelli/d1-3b-cli-command-risk-v1.5-uzu"
```

#### Optional NVIDIA Nemotron 3.5 Decision 8B

The launcher uses Qwen4 by default. To try [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), download and convert the checkpoint once.
Allow about 32 GiB for both copies. The native export supports one yes/no question per check and up to 16,384 tokens per prompt.
Longer prompts require additional attention scaling that this export does not support.

```bash
models="$HOME/.cache/uzu/models"
repo=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
hf download "$repo" --revision 23d5cfcfa6df559b92b1d4be81c7d980055f829e --local-dir "$models/$repo"
uv run --python 3.13 scripts/convert_permission_models.py "$models" --nemotron
MIRAI_PERMISSION_MODEL="$models/$repo-uzu" ./runme.sh
```

Run `./runme.sh` without the override to use Qwen4 again.

#### Additional safety check with Momonga

Add [Momonga Guard Base](https://huggingface.co/yuu1ch13/momonga-guard-base) to flag unsafe calls.
For the optional INT8 ONNX version, Mirai runs a local Python process on the CPU.
The following commands use `hf` and `uv`.

```bash
guard_dir="$HOME/.cache/uzu/models/yuu1ch13/momonga-guard-base"
guard_env="$HOME/.cache/mirai/momonga-venv"
hf download yuu1ch13/momonga-guard-base onnx/model_int8.onnx tokenizer.json \
  tokenizer_config.json calibration.json config.json README.md LICENSE --local-dir "$guard_dir"
uv venv --python 3.13 "$guard_env"
uv pip install --python "$guard_env/bin/python" --only-binary :all: \
  tokenizers==0.22.2 numpy==2.5.5 onnxruntime==1.32.0
export MIRAI_MOMONGA_PYTHON="$guard_env/bin/python"
mirai server --model trymirai/Qwen4-35B-A3B-M \
  --permission-model trymirai/d3-flash-M \
  --momonga-model "$guard_dir"
```

The ONNX worker uses `python3` by default. Set `MIRAI_MOMONGA_PYTHON` to select a different executable.
You can also use `--command-risk-model` with these options.

Momonga can flag a call if its safe probability is 50% or lower.
A higher Momonga score cannot grant permission.
Mirai runs the checks in parallel. The dashboard shows the verdict in the main row and the additional scores below it.

Momonga receives the same user instruction as the permission model, the workspace path, the tool name, the full arguments, and a generated summary and review reason.
It checks Bash, Read, Write, Edit, Grep, and Glob in eligible local sessions.
Mirai skips Momonga for web tools, custom permission rules, previous refusals, and file paths outside the workspace.
It also skips Momonga if the formatted input exceeds 1,024 tokens. The permission model still receives the full review request.
Mirai returns `unavailable` if the serialized review request exceeds 64 KiB.

If the Momonga worker fails, affected calls cannot receive approval. Restart the server to restore the worker.
Omit `--momonga-model` to disable this check.

#### Bash command risk

On Unix, you can also use the GGUF version of [Yannelli CLI Command Risk v1.5](https://huggingface.co/yannelli/cli-command-risk-v1.5-GGUF) to the permission model.
Use a local `llama-server` that supports Unix sockets and `/v1/systemone`.
Set `MIRAI_LLAMA_SERVER` to its executable path if it is outside `PATH`.
Download the Q8_0 file and the matching questions. Keep both files in the same directory.

```bash
risk_dir="$HOME/.cache/uzu/models/yannelli/cli-command-risk-v1.5-GGUF"
hf download yannelli/cli-command-risk-v1.5-GGUF d1-3b-cli-command-risk-Q8_0.gguf questions.json LICENSE --local-dir "$risk_dir"
mirai server --model trymirai/Qwen4-35B-A3B-M \
  --permission-model trymirai/d3-flash-M \
  --command-risk-model "$risk_dir/d1-3b-cli-command-risk-Q8_0.gguf"
```

The GGUF version uses a private worker. Both versions receive only the Bash command, shell name, and two questions.
Yannelli scores the command without running it. The permission model still checks authorization for every tool.
A risk score of at least 50% flags the command. A review score of at least 50% requires human review unless a model already flagged the command.
Chat reviewers can treat Yannelli scores as advisory for two narrowly defined cases.
The first case is removal of one project file.
This applies only to a standalone `rm` or `unlink` with one simple relative path, without options, hidden components, expansions or redirects.
The client must report the primary project root as its current directory and its resolved path, with no custom rules or delegated task.
The server checks path syntax only. The client must enforce filesystem boundaries, including symlinks.
The second case is a masked `gh auth status` check in the trusted project or a subdirectory.
The check can include `which gh &&`, `2>&1` and a numeric `head` limit. Options that reveal a token never qualify.
The chat reviewer must approve the exact command. Custom rules and delegated tasks exclude both exceptions.
Momonga can still veto the call. Decision models retain the original Yannelli thresholds.
A failed check cannot grant permission. Mirai declines to score a command if its serialized state exceeds 3,500 bytes.

The dashboard shows the permission verdict and the two Bash scores separately.
`Uncertain` indicates an intermediate permission score. `Review` indicates that the Bash classifier requested human review.
Both return `flagged` with a request for manual review. The command model uses the [LFM Open License](https://huggingface.co/yannelli/cli-command-risk-v1.5-GGUF/blob/main/LICENSE).

### Decision models

When `--model` is a decision model, the server serves the [TypeSafe System One API](https://api.typesafe.ai/redoc) instead of chat completions:

```bash
mirai server --model trymirai/d3-flash-M
```

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/systemone` (or `/v1/decisions`) — answers questions about a `state` text in one request.
- `GET /v1/models` — lists the loaded model.

The request body has a `state` string and a `questions` object that maps your question names to questions. Each question has a `type`, optional `instructions`, and `criteria`:

- `choice` — picks one option. `criteria` maps 1 to 255 option names to their descriptions (or `null`). The answer has the chosen name, a probability for each name, and a confidence.
- `noul` — yes or no. `criteria` is optional and may describe the answers as `{"false": "...", "true": "..."}`. The answer `noul` is the probability of yes.
- `score` — rates on a scale. `criteria` lists 2 to 10 distinct levels from lowest to highest. The answer `score` is the expected level index, with a probability for each level index and a `legend` mapping indices to levels.

```bash
curl http://127.0.0.1:8000/v1/systemone \
    -H "Content-Type: application/json" \
    -d '{
        "state": "The headphones arrived a day early and sound amazing. The battery lasts all week, and I have already recommended them to two friends.",
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "What is this message about?",
                "criteria": {
                    "praise": "Compliments about a product or service",
                    "question": "Asks for information or help",
                    "complaint": "Reports a problem"
                }
            },
            "recommend": {
                "type": "noul",
                "instructions": "Would the customer recommend the product?"
            },
            "satisfaction": {
                "type": "score",
                "instructions": "How satisfied is the customer?",
                "criteria": ["Unhappy", "Neutral", "Happy", "Delighted"]
            }
        }
    }'
```

The response answers each question under its name (probabilities rounded here):

```json
{
    "model": "vllm-sr:d3-flash:9b:mirai:mirai-m:4",
    "answers": {
        "topic": {
            "type": "choice",
            "choice": "praise",
            "probabilities": {"praise": 0.9995, "question": 0.0001, "complaint": 0.0004},
            "confidence": 0.9957
        },
        "recommend": {
            "type": "noul",
            "noul": 0.9987
        },
        "satisfaction": {
            "type": "score",
            "score": 2.8875,
            "probabilities": {"0": 0.0005, "1": 0.0015, "2": 0.1080, "3": 0.8900},
            "confidence": 0.7420,
            "legend": {"0": "Unhappy", "1": "Neutral", "2": "Happy", "3": "Delighted"}
        }
    },
    "usage": {"input_tokens": 374, "output_tokens": 0}
}
```

Compared to the TypeSafe API, the server is text only: `state`, `instructions`, and criteria are strings, and there are no `assets` or `box` questions. `model` is optional and ignored, since the loaded model answers. Errors use the same OpenAI-style body as chat completions: an invalid question is rejected with status 400 and names it, for example `"param": "questions.satisfaction"`.

</blockquote>
</details>

## SDK


<details>
<summary>Rust</summary>
<br>

Add the dependency:

```toml
[dependencies]
uzu = { git = "https://github.com/trymirai/uzu", branch = "main", package = "uzu" }
```

Run the code below:

```rust
use std::io::{self, Write};

use uzu::{
    engine::{Engine, EngineConfig},
    types::session::chat::{ChatConfig, ChatMessage, ChatReplyConfig},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine_config = EngineConfig::default();
    let engine = Engine::new(engine_config).await?;

    let model = engine.model("trymirai/Qwen3.5-0.8B-M".to_string()).await?.ok_or("Model not found")?;
    let downloader = engine.download(&model).await?;
    while let Some(update) = downloader.next().await {
        print!("\r\u{001B}[2KDownload progress: {:.2}%", update.progress() * 100.0);
        io::stdout().flush()?;
    }
    println!();

    let session = engine.chat(model, ChatConfig::default()).await?;

    let messages = vec![
        ChatMessage::system().with_text("You are a helpful assistant".to_string()),
        ChatMessage::user().with_text("Tell me a short, funny story about a robot".to_string()),
    ];

    let replies = session.reply(messages, ChatReplyConfig::default()).await?;
    if let Some(reply) = replies.last() {
        println!("Reasoning: {}", reply.message.reasoning().unwrap_or_default());
        println!("Text: {}", reply.message.text().unwrap_or_default());
    }

    Ok(())
}
```

</details>

<details>
<summary>Python</summary>
<br>

Add the dependency:

```bash
uv add uzu==0.7.19
```

Run the code below:

```python
import asyncio

from uzu import ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig


async def main() -> None:
    engine_config = EngineConfig.create()
    engine = await Engine.create(engine_config)

    model = await engine.model("trymirai/Qwen3.5-0.8B-M")
    if model is None:
        return

    async for update in (await engine.download(model)).iterator():
        print(f"\rDownload progress: {update.progress:.2%}", end="", flush=True)
    print()

    session = await engine.chat(model, ChatConfig.create())

    messages = [
        ChatMessage.system().with_text("You are a helpful assistant"),
        ChatMessage.user().with_text("Tell me a short, funny story about a robot"),
    ]

    replies = await session.reply(messages, ChatReplyConfig.create())
    if not replies:
        return

    message = replies[-1].message
    print(f"Reasoning: {message.reasoning}")
    print(f"Text: {message.text}")


if __name__ == "__main__":
    asyncio.run(main())
```

</details>

<details>
<summary>Swift</summary>
<br>

Add the dependency:

```swift
dependencies: [
    .package(url: "https://github.com/trymirai/uzu.git", from: "0.7.19")
]
```

Run the code below:

```swift
import Foundation
import Uzu

public func runQuickStart() async throws {
    let engineConfig = EngineConfig.create()
    let engine = try await Engine.create(config: engineConfig)
    
    guard let model = try await engine.model(identifier: "trymirai/Qwen3.5-0.8B-M") else {
        return
    }
    
    for try await update in try await engine.download(model: model).iterator() {
        print(String(format: "\r\u{001B}[2KDownload progress: %.2f%%", update.progress() * 100), terminator: "")
        fflush(stdout)
    }
    print()
    
    let session = try await engine.chat(model: model, config: .create())
    
    let messages = [
        ChatMessage.system().withText(text: "You are a helpful assistant"),
        ChatMessage.user().withText(text: "Tell me a short, funny story about a robot")
    ]
    
    let reply = try await session.reply(input: messages, config: .create())
    guard let message = reply.last?.message else {
        return
    }
    
    print("Reasoning: \(message.reasoning() ?? "empty")")
    print("Text: \(message.text() ?? "empty")")
}
```

</details>

<details>
<summary>TypeScript</summary>
<br>

Add the dependency:

```bash
pnpm add @trymirai/uzu@0.7.19
```

Run the code below:

```ts
import { ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig } from '@trymirai/uzu';

async function main() {
    let engineConfig = EngineConfig.create();
    let engine = await Engine.create(engineConfig);

    let model = await engine.model('trymirai/Qwen3.5-0.8B-M');
    if (!model) {
        throw new Error('Model not found');
    }

    for await (const update of await engine.download(model)) {
        process.stdout.write(`\rDownload progress: ${(update.progress * 100).toFixed(2)}%`);
    }
    console.log();

    let session = await engine.chat(model, ChatConfig.create());

    let messages = [
        ChatMessage.system().withText('You are a helpful assistant'),
        ChatMessage.user().withText('Tell me a short, funny story about a robot')
    ];

    let reply = await session.reply(messages, ChatReplyConfig.create());
    let message = reply[0]?.message;

    if (message) {
        console.log('Reasoning: ', message.reasoning);
        console.log('Text: ', message.text);
    }
}

main().catch((error) => {
    console.error(error);
});
```

</details>

<details>
<summary>Kotlin</summary>
<br>

Add the dependency:

```kotlin
// settings.gradle.kts
includeBuild("<uzu checkout>/crates/legacy/uzu/bindings/kotlin")

// build.gradle.kts
dependencies {
    implementation("com.trymirai:uzu")
}
```

Build the engine for your machine first with `cargo tools build kotlin` in the uzu checkout. It runs on macOS (Apple
silicon, Metal), Linux and Windows (x86-64, Vulkan), and Android (below); the Vulkan requirements are in the
[CLI section](https://github.com/trymirai/uzu#cli) of the main README. The structured output example also uses
`org.json:json`.
On Windows, use a JDK whose bundled C++ runtime (`bin\msvcp140.dll`) is 14.40 or newer, such as Eclipse Temurin 27:
GPU drivers crash with an older one, like the 14.29 runtime of Android Studio's JDK.

An application on JDK 27 needs two settings: Kotlin 2.4 targets JVM 26 at most, so Java's target must match it, and
JNA loads the engine library, which the JDK warns about unless native access is enabled:

```kotlin
// build.gradle.kts
java { targetCompatibility = JavaVersion.toVersion(26) }

application {
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}
```

On Android, build the engine for arm64 with `cargo tools build kotlin --targets android`, which needs the Android NDK
and cargo-ndk (`cargo tools install kotlin`). The bindings come from the last target built, so this replaces the
desktop build. The app's Gradle settings also need the repository of rustls-platform-verifier, which checks the
engine's HTTPS certificates:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://github.com/rustls/rustls-platform-verifier/raw/maven-archive/android-release-support/maven/") {
            content {
                includeGroup("org.rustls")
            }
        }
    }
}

// app/build.gradle.kts
android {
    defaultConfig {
        // The engine is built for arm64 only; without this filter the app also installs on other ABIs and fails at
        // launch.
        ndk { abiFilters += "arm64-v8a" }
    }
}
```

Set `minSdk = 31` and run on an arm64 device with Vulkan 1.3. An androidx.startup initializer merged into the app's
manifest sets the SDK up when the app's main process starts, so use the SDK from that process. It stores models in the
app's no-backup files directory. [`apps/playground-android`](https://github.com/trymirai/uzu/tree/main/apps/playground-android)
is a complete app.

Run the code below:

```kotlin
package com.trymirai.uzu.examples

import com.trymirai.uzu.Engine
import com.trymirai.uzu.EngineConfig
import com.trymirai.uzu.asFlow
import com.trymirai.uzu.create
import com.trymirai.uzu.shoji.ChatConfig
import com.trymirai.uzu.shoji.ChatMessage
import com.trymirai.uzu.shoji.ChatReplyConfig
import com.trymirai.uzu.system
import com.trymirai.uzu.user

suspend fun runQuickStart() {
    val engine = Engine.create(EngineConfig.create())

    val model = checkNotNull(engine.model("trymirai/Qwen3.5-0.8B-M")) { "Model not found" }
    engine.download(model).asFlow().collect { update ->
        println("Download progress: %.2f%%".format(update.progress() * 100))
    }

    val session = engine.chat(model, ChatConfig.create())

    val messages = listOf(
        ChatMessage.system().withText("You are a helpful assistant"),
        ChatMessage.user().withText("Tell me a short, funny story about a robot"),
    )

    val message = checkNotNull(session.reply(messages, ChatReplyConfig.create()).lastOrNull()?.message) {
        "Reply is empty"
    }

    println("Reasoning: ${message.reasoning() ?: "empty"}")
    println("Text: ${message.text() ?: "empty"}")
}
```

</details>

<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.

## Development

`uzu` is a Rust crate with bindings for Swift and Kotlin ([uniffi-rs](https://github.com/mozilla/uniffi-rs)), Python ([pyo3](https://github.com/PyO3/pyo3)) and TypeScript ([napi-rs](https://github.com/napi-rs/napi-rs)). It runs on Metal, Vulkan (experimental) and CPU.

`cargo tools` covers setup, builds, tests and examples for every language:

```bash
cargo tools setup                        # rustup, uv, pnpm, Rust targets, Metal toolchain, ...
cargo tools install typescript           # language-specific dependencies
cargo tools build rust --targets apple
cargo tools test python
cargo tools example swift chat
cargo run --release -p cli               # the CLI from source, same arguments as mirai
```

<details>
<summary>Vulkan on Linux and Windows</summary>

The Vulkan backend does not yet match the quality and stability of the Metal backend. It needs:

- the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) through `VULKAN_SDK`, or Slang 2026.17 or newer through `SLANG_DIR`, or `SLANG_INCLUDE_DIR` and `SLANG_LIB_DIR`
- libclang, which Windows finds through `LIBCLANG_PATH`
- a Vulkan 1.3 driver: a GPU's, or Mesa's lavapipe, which runs Vulkan on the CPU
- `VK_LAYER_KHRONOS_validation` (part of the SDK) for the library tests

On Linux, `nix develop` provides everything but the GPU driver.

</details>

## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
