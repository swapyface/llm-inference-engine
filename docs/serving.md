# Serving API v1.0

The server exposes a local, experimental integer-token inference API. It is
not an OpenAI-compatible endpoint and cannot generate meaningful language:
the decoder has small deterministic, untrained weights.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /healthz | Process liveness and package version |
| GET | /readyz | Worker readiness; 503 when unavailable |
| POST | /v1/generate | JSON result or SSE token stream |
| DELETE | /v1/requests/{request_id} | Cooperative cancellation of a live request |
| GET | /metrics | Prometheus text exposition |

The request is JSON: `{"prompt":[1,2,3],"max_new_tokens":4,"stream":false}`.
Prompt IDs must be integers in [0, 127], with total prompt and output budget
at most 128 tokens. No extra fields are accepted. The JSON body is capped at
16 KiB. The response contains request ID, status, generated token IDs, TTFT,
queue delay and total worker latency in milliseconds.

Streaming returns `text/event-stream`, an initial `start` event carrying
the request ID, zero or more ordered `token` events with index and token,
then `done` or `error` carrying the terminal status and result. HTTP header
`X-Request-ID` identifies the request. An HTTP 200 stream can end with an
error event; clients must inspect the terminal event. The server does not
guarantee one TCP packet per token. Token timestamps are model-side, not
network delivery times.

| Status | Meaning |
|---|---|
| 200 | JSON completed, or accepted SSE stream |
| 400 | Malformed JSON |
| 413 / 415 | Oversized body / unsupported media type |
| 422 | Invalid input, context, token or cache budget |
| 429 | Engine queue or live request limit; Retry-After: 1 |
| 404 | Unknown or already released cancellation ID |
| 409 | JSON request cancelled |
| 503 | Unavailable or failed worker; server concurrency rejection |
| 504 | JSON request timed out |

The client can cancel using the request ID while connected. A disconnected
stream triggers cleanup; completed responses are forgotten after delivery,
and abandoned terminal records expire after the request deadline plus five
seconds. A disconnected or stalled client might miss the terminal event.
Timeout and cancellation are observed between model iterations, not hard
execution deadlines or preemption. Retained response state is bounded by
active-plus-queue limits and token budget. The service has no durable request
history, retry/idempotency protocol, or reconnection/replay semantics.

## Run and test

```bash
python -m pip install '.[serve,test]'
llm-inference-serve --host 127.0.0.1 --port 8000 --max-batch 4 --max-queue 16 --budget-kib 512
python scripts/smoke_http.py --base http://127.0.0.1:8000
python -m unittest discover -s tests -v
```

Use `--backend torch` with the optional torch dependency to run the CPU Torch
decoder. `--cache-mode contiguous|paged|paged_prefix` controls the cache;
paged without prefix sharing is the default. One process, one worker, one
model. The CLI limits Uvicorn concurrency and uses a 5-second keepalive.
The test suite covers concurrent JSON, SSE equivalence, input validation,
overload, cancellation, timeout, backend failure, metric accounting and
cleanup. The socket smoke exercises eight concurrent JSON requests, SSE,
early disconnect, input errors and final zero live/active KV state. CI runs
the smoke against both CPU backends and a built non-root container.

## Monitoring

Counters: submitted, rejected, completed, cancelled, failed, timed out,
generated output tokens (including partial responses), prefix hits/reused
tokens/evictions when paged. Gauges: queued, active and retained live
requests, active/peak KV payload, reserved/resident pool bytes, readiness.
TTFT and end-to-end latency histograms use seconds and completed requests
only. No prompt, token or request-ID labels. Uvicorn-level errors, malformed
requests and network disconnect timings are not included in engine counters.

Scrape `/metrics` locally. Example PromQL: 
`histogram_quantile(0.95, sum by (le) (rate(inference_ttft_seconds_bucket[5m])))`.
Counters reset on restart. Active KV occupancy is not process RSS; pool
reservation, resident pages, scratch, model weights and allocator overhead differ.

## Trust and limitations

Bind to loopback and publish Docker port to loopback only. No authentication,
authorization, TLS, persistent audit or multi-tenant isolation is implemented.
Do not expose directly to the internet or process sensitive input. Prefix
reuse remains opt-in for a single trusted domain; exact token tuples are
retained in the prefix index. Before any external deployment add an authenticated
gateway, TLS, request/network limits, tenant-separated worker pools, security
review and operational observability. No pretrained model downloads, GPU
performance validation or production SLAs are part of v1.0.
