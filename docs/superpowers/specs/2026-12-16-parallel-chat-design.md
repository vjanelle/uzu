# Bounded parallel chat requests

OpenAI and Anthropic requests share the chat server's capacity. The defaults are
`--max-parallel 8` active requests and `--queue-depth 32` additional requests.
Process waiting requests in arrival order. Return HTTP 429 in the client's API format
when all slots are full. Leave the dashboard and model listing available.

## Approaches

The approved design uses isolated sessions that share model weights. Each active
request owns a slot through generation and any permission checks. Separate chat and
review limits would complicate admission and increase memory pressure. A single
locked chat session would serialize generation even when capacity was available.

## Behavior

Each session owns its conversation and token cache. Check prompt compatibility
before reusing cached state. Keep permission state separate from chat. Cancel
disconnected requests and drain active inference before reuse. Do not transfer
user intent across concurrent branches. Preserve the review deadline and failure
behavior. The limits apply to the chat server. Dedicated decision servers and
GPU batching are outside this change.

Check saturation, FIFO order, cancellation, context isolation, overload responses
and recovery after an error. Verify concurrent inference locally when possible.
