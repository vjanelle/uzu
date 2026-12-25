# Qwen4 improvements and benchmarks

On an Apple M5 Max, increasing the maximum prefill batch from 1,024 to 2,048 tokens **raised median prefill throughput by 7.8%**.
The client received the first answer content **441 ms sooner** on prompts of about 39,000 tokens.
All 12 paired requests passed the recall check and produced matching reply hashes.

This comparison measures the last change within the fork.
Against upstream Uzu 0.7.16, the earlier fork delivered **6.4% higher aggregate output throughput** but passed four fewer items out of 1,825.
**The final 2,048-token build has no full-suite comparison with upstream yet.**

## What changed

| Area | Behavior in the fork |
| --- | --- |
| [Server](../../crates/legacy/cli/src/main.rs) | The OpenAI and Anthropic endpoints share a pool. The defaults allow eight active requests and 32 waiting requests. Permission checks count toward the active limit. |
| [Scheduling](../../crates/uzu-engine/src/engine/language_model/batch.rs) | Compatible Metal streams can decode together. When a decoder is active, long prompts take turns submitting chunks. Permission reviews have priority. |
| [Prefill](../../crates/uzu-engine/src/engine/language_model/stream/stream.rs) | Ordinary Metal requests with n-gram embeddings and speculative decoding can process up to 2,048 tokens of final, unshared text per batch. Shared checkpoints retain the 512-token stride. |
| [Metal execution](../../crates/uzu-engine/src/encodable_block/transformer.rs) | The engine overlaps n-gram reads with GPU work, batches gated residual writes, fuses shared expert output and skips unused attention and draft work. |
| [Conversation reuse](../../crates/legacy/hanashi/src/chat/hanashi/continuation.rs) | A validated continuation preserves sampled token IDs. The server can reuse idle sessions, shared system and tool prefixes, and disk snapshots. |
| [Local launch](../../runme.sh) | The launcher builds and runs the release binary. The dashboard reports cache use, queue time and request timing. |

During contention, a full 2,048-token batch can yield to decode at three points between groups of layers.
This keeps the token rows together. Changing the row grouping can change which experts the model selects.

## Test setup

The December 24, 2026 runs used an Apple M5 Max with 128 GiB of unified memory, macOS 27.3.1, Metal and `trymirai/Qwen4-35B-A3B-M`.
The release servers ran locally with energy measurement enabled.
The comparisons below disabled prefix caching. The cache diagnostics used separate runs.

| Reference | What was measured |
| --- | --- |
| [Upstream Uzu 0.7.16](https://github.com/trymirai/uzu/commit/35010c7c2bf27f74443c2d04045b101b9578701d) | Full suite, repeated long prompts and a control for the batch-size experiment |
| [Earlier fork](https://github.com/vjanelle/uzu/commit/12449e6f) | The full suite ran on the working tree before this commit. The repeated release comparison used this commit. |
| [Final fork](https://github.com/vjanelle/uzu/commit/34414ae7) | Paired long prompts and concurrent requests on the 2,048-token build |
| [qwaly](https://github.com/ker2x/qwaly/tree/ee3f9a2b7e18ca2f0db76ce4bec60c3932af4ce0) | Suite version 1, scoring version 2 |

### How to read the numbers

- **Server prefill rate** divides newly processed input tokens by server time to first token (TTFT). Uzu starts this timer after input preparation.
- **Arrival to first token** includes queue time and preparation. The first token can contain reasoning.
- **First content** measures client time until qwaly receives nonempty answer content. Reasoning can delay this event.
- **Aggregate output rate** divides all generated tokens by elapsed wall time. Individual requests share the GPU and can decode more slowly.

## Long prompts and batch size

Each experiment used the same three qwaly recall items at concurrency one, with four runs per item.
The nominal 32K workload produced 39,439, 39,156 and 39,270 input tokens after formatting and tokenization.
Each row reports the median of 12 requests. Compare rows within each experiment because absolute rates varied between runs.

| Experiment | Server and batch plan | Prefill (tok/s) | Server TTFT (s) | First content (ms) |
| --- | --- | ---: | ---: | ---: |
| Release comparison | Upstream, adaptive | 7,662.7 | 5.110 | 5,217.5 |
| Release comparison | Earlier fork, 1,024 | 7,238.4 | 5.440 | 5,546.0 |
| Batch-size experiment | Upstream, adaptive | 8,118.9 | 4.850 | 4,936.5 |
| Batch-size experiment | Fork, 1,024 | 7,419.3 | 5.295 | 5,389.0 |
| Batch-size experiment | Fork, 2,048 | 7,981.3 | 4.920 | 5,022.0 |
| Batch-size experiment | Fork, 4,096 | 8,152.6 | 4.825 | 4,921.5 |
| Batch-size experiment | Fork, adaptive | 8,099.3 | 4.860 | 4,950.5 |
| Final comparison | Earlier fork, 1,024 | 6,794.1 | 5.780 | 5,916.5 |
| Final comparison | Final fork, 2,048 | **7,326.5** | **5.365** | **5,475.5** |

The earlier release trailed upstream by 5.5% on median prefill speed.
In the separate batch-size experiment, the 2,048-token variant trailed its upstream control by 1.7%.
The 4,096-token variant was fastest, but its reply hashes matched the 1,024-token variant in only 8 of 12 comparisons.
All variants passed all recall checks. A different hash indicates different text and does not establish a wrong answer.

In the final comparison, the 2,048-token build was faster on all 12 pairs.
Each build ran first in two of the four rounds.
The [long-prompt measurements](qwen4-long.csv) identify the three experiments as `release`, `batch_size` and `final`.
The `ramp` plan uses adaptive chunk sizes. The batch-size experiment used a temporary build with a selectable plan.

## Two concurrent requests

The test asked the model to write a Python module that analyzes synthetic weather records.
It started a 113,946-token prompt, then started a 7,255-token prompt 1.7 seconds later.
The short request finished before the long request emitted its first streamed text in every trial.
Both requests used temperature zero and seed 42. The output limits were 84 tokens for the long prompt and 88 for the short prompt.
The server allowed two active requests.

| Median of four trials per build | 1,024 tokens | 2,048 tokens |
| --- | ---: | ---: |
| Short request, arrival to first token | 2.283 s | 2.182 s |
| Short request, decode | 130.8 tok/s | 135.0 tok/s |
| Short request, 95th percentile gap between stream events | 77.8 ms | 73.8 ms |
| Long request, arrival to first token | 18.662 s | 17.857 s |
| Long request, decode | 312.8 tok/s | 283.7 tok/s |
| Long request, total client time | 18.951 s | 18.163 s |

The long request finished 0.79 seconds sooner despite a **9.3% drop in its decode rate**.
Each build repeated its own output across trials. The two builds generated different text for both prompts.
This limits conclusions about decode speed because speculative acceptance depends on the text.
The [concurrent measurements](qwen4-concurrent.csv) include all 16 request records.

## Full qwaly suite against upstream

Each server processed the same 1,825 items and 458,616 input tokens once.
The client used concurrency four for nine categories and one for long-context recall.
Server logs confirmed zero cached tokens for every request.

| Metric | Upstream 0.7.16 | Earlier fork |
| --- | ---: | ---: |
| Wall time | 73 min 50 s | 70 min 56 s |
| Output tokens | 1,683,857 | 1,721,890 |
| Aggregate output | 380.1 tok/s | 404.6 tok/s |
| Median client time to first content | 4,213 ms | 1,521.5 ms |
| Mean of category scores | 90.5% | 91.7% |
| Items passed | 1,687 | 1,683 |
| Truncated replies | 24 | 29 |
| Request errors | 0 | 0 |

The fork generated 6.4% more tokens per second and finished 3.9% sooner.
The first-content medians exclude requests without a recorded content event, leaving 1,803 upstream samples and 1,804 fork samples.

qwaly gives each category equal weight. The fork gained five passes on 40 instruction-following items and lost five on 500 MATH-500 items.
Across all categories, 29 items changed from fail to pass and 33 changed from pass to fail.
The higher category average therefore coincided with four fewer passes.

| Category | Items | Upstream passes | Fork passes | Upstream output (tok/s) | Fork output (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| QA | 150 | 147 | 147 | 123.6 | 161.2 |
| Reasoning | 200 | 199 | 196 | 383.7 | 407.3 |
| Arithmetic chain | 200 | 200 | 199 | 481.6 | 505.9 |
| State tracking | 200 | 187 | 188 | 476.0 | 491.7 |
| GSM8K Platinum | 188 | 187 | 187 | 374.5 | 403.4 |
| MMLU-Pro | 300 | 247 | 245 | 264.0 | 278.3 |
| MATH-500 | 500 | 458 | 453 | 368.5 | 395.9 |
| Instruction following | 40 | 30 | 35 | 150.4 | 159.5 |
| Long-context recall | 3 | 3 | 3 | 32.0 | 28.1 |
| Tokenizer | 44 | 29 | 30 | 64.2 | 77.1 |

The [category totals](qwen4-suite.csv) include output counts and elapsed time. The full run includes a small amount of time between categories.
Long-context recall spends most of its time processing input, so its output rate is especially sensitive to prefill speed.

## Cache hits and idle time

In the [earlier cache test](../superpowers/plans/2026-12-16-disk-prefix-cache.md#verification-record-2026-12-17), the server reused 84,054 of 84,069 tokens.
Median time to first output was 12,504 ms for fresh input, 128 ms for RAM reuse and 437 ms for a disk restore after restart.
Each condition had three trials. The filesystem cache was warm, and the timings exclude server startup.

Separate diagnostic builds exposed two remaining delays.

| New tokens | After 18 s idle | Immediate repeat | After 45 s idle | Immediate repeat |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 287.0 ms | 27.8 ms | 212.6 ms | 27.3 ms |
| 301 | 275.3 ms | 51.0 ms | 261.7 ms | 51.1 ms |

These are server TTFT values for synthetic RAM hits with about 38,000–40,000 cached tokens.
Each idle cell represents one request. Each repeat cell gives the median of the next three requests.
Direct waiting for n-gram reads took at most 3.2 ms in the four idle requests.
In a separate 13-second idle trial, Metal buffer residency operations took 149 ms of the 186 ms before the first token.
The trace did not isolate an individual Metal call.

Before the TTFT timer starts, [continuation validation](../../crates/legacy/hanashi/src/chat/hanashi/continuation.rs) tokenizes and parses the previous text again.
With 41 new tokens, median boundary checks took 38 ms at 36,000 cached tokens and 127 ms at 165,000 cached tokens.
Each median covers six CPU trials. Reusing a verified boundary and reusing Metal buffers remain open experiments.

## Repeat the qwaly comparison

Use a separate checkout for each revision. Build the release server in each checkout.
Set `MODEL` to the local Qwen4 model directory. Export the same temporary `MIRAI_SERVER_API_KEY` in both terminals.
Use an idle GPU and a separate loopback port. Start one server for each full-suite run.

```sh
cargo build --release --locked -p cli
./target/release/cli server --model "$MODEL" --host 127.0.0.1 --port 18086 \
  --measure-energy --no-prefix-cache
```

For the fork, append `--max-parallel 4` to match the measured server capacity.
In a second terminal, use the pinned qwaly build. Set `RESULTS` to a new output directory for each run.

```sh
export QWALY_API_KEY="$MIRAI_SERVER_API_KEY"
qwaly --url http://127.0.0.1:18086/v1 --model Qwen4-35B-A3B-M \
  --categories all --concurrency 4 --long-sizes 32768 --long-items 3 --plain --out "$RESULTS"
```

For the paired long test, replace `--categories all` with `--categories long` and set `--concurrency 1`.
For this test, also pass `--permission-model "$MODEL"` to each fork server. Use separate ports for the two builds and update the client URL accordingly.
Run the builds in order A–B, B–A, B–A, A–B, with A at 1,024 tokens and B at 2,048 tokens.
Verify the formatted token counts and zero cache hits in the server logs.
Use the server logs for prefill rates and the qwaly JSON for client timing, verdicts and reply hashes.
