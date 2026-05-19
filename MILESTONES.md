# Inference Gateway — Milestone Planning

**Project:** Minimal LLM serving engine → self-hosted inference gateway with prefix-cache-aware load balancing, request batching, and autoscaling.  
**Goal:** Explore systems tradeoffs in production model serving — not to ship a product, but to build something real enough that the tradeoffs bite you.

---

## Architecture Overview

```
                        ┌───────────────────────────────┐
                        │  Serving Engine (M0)           │
                        │                                │
                        │  ┌──────────┐  ┌───────────┐  │
                        │  │Scheduler │  │ KV Cache  │  │
                        │  └────┬─────┘  └─────┬─────┘  │
                        │       │               │        │
                        │  ┌────▼───────────────▼──────┐ │
                        │  │     Model Forward Pass     │ │  ← HuggingFace / llama.cpp
                        │  └────────────────────────────┘ │
                        │  /v1/completions (SSE)           │
                        └────────────────────────────────┘
                                       │
                    becomes one replica in the gateway tier
                                       │
Client                                 ▼
  │    ┌──────────────────────────────────────────┐
  └───►│              Gateway (M1–M4)             │
       │  ┌────────┐  ┌───────────┐               │
       │  │ Router │  │  Batcher  │               │
       │  └────┬───┘  └─────┬─────┘               │
       │       │             │                    │
       │  ┌────▼─────────────▼──────────────────┐ │
       │  │        Load Balancer                 │ │  ← prefix-cache-aware (M3)
       │  └────┬──────────┬──────────────────────┘ │
       └───────┼──────────┼────────────────────────┘
               │          │
          ┌────▼──┐  ┌────▼──┐
          │ eng/0 │  │ eng/1 │  ...  ← M0 engine replicas
          └───────┘  └───────┘

               ▲
         ┌─────┴──────┐
         │ Autoscaler │  ← watches queue depth (M4)
         └────────────┘
```

Each milestone isolates one class of tradeoff. M0 is the foundation — understanding the runtime layer makes every gateway decision in M1–M5 more grounded.

---

## Milestone 0 — Minimal Serving Engine

**Time budget:** 1–2 days  
**Goal:** Build a tiny inference server from scratch: concurrent request handling, naive then continuous batching, a simple KV cache, a streaming API, and TTFT/throughput metrics. This is the replica the gateway will later route to — and building it yourself means you'll understand exactly what the gateway is working around.

Use HuggingFace `transformers` (or `llama.cpp` via Python bindings) for the forward pass. You are not writing CUDA kernels. The interesting work is the scheduler and cache management above the model.

### Phase A — Single-request baseline (half day)

- [ ] Load a small model at startup (GPT-2 or TinyLlama; fits on CPU for dev)
- [ ] `/v1/completions` endpoint: accepts `{ prompt, max_tokens }`, runs greedy decode, returns full response
- [ ] Track and log: TTFT (time from request received to first token), total latency, tokens/sec
- [ ] A request queue: requests go in, a single worker loop pulls them out and runs inference

### Phase B — Naive static batching (few hours)

- [ ] Worker loop waits up to `batch_wait_ms` or `max_batch_size`, then runs a batched forward pass
- [ ] Pad sequences to the same length within a batch (left-pad)
- [ ] Stream tokens back per-request via SSE as they're decoded
- [ ] Measure: throughput (tokens/sec) and TTFT p99 vs. single-request baseline
- [ ] Observe the padding waste: log how many of each batch's tokens are padding

### Phase C — Continuous batching upgrade (few hours)

Replace the static batcher with an iteration-level scheduler:

- [ ] **Prefill queue**: new requests waiting to have their prompt processed
- [ ] **Running set**: requests currently in decode, iterated together each step
- [ ] Each decode step: run one forward pass over the running set, yield one token per sequence, check for stop conditions (EOS / `max_tokens`)
- [ ] After each step: admit new requests from the prefill queue if there is capacity (`max_running`)
- [ ] Remove finished sequences immediately — don't wait for the slowest sequence in the batch

Key difference from naive batching: a new request can join mid-generation, and a finished request leaves without blocking others.

- [ ] Measure: compare throughput and TTFT p50/p99 between naive and continuous batching under concurrent load (fire 10–20 simultaneous requests)

### Phase D — KV cache

- [ ] Store `past_key_values` (HuggingFace) or equivalent per in-flight sequence
- [ ] On each decode step, pass cached KV state forward so attention only runs on the new token, not the full sequence
- [ ] Track memory: log KV cache size per sequence (bytes), total cache footprint across running set
- [ ] Implement a simple eviction policy: if memory exceeds a threshold, reject new requests with `503` rather than OOMing

This is the naive version — each sequence owns its own cache, no sharing. That gap is what M3 (prefix-cache-aware routing) addresses at the gateway layer.

### Phase E — Metrics endpoint

- [ ] `/metrics` (Prometheus): `engine_requests_total`, `engine_ttft_seconds` (histogram), `engine_tokens_per_second`, `engine_batch_size` (gauge), `engine_kv_cache_bytes`
- [ ] `/health` and `/ready` (ready = model loaded, not currently OOM-evicting)

### Tradeoffs to log before moving on

| Observation | Why it matters for the gateway |
|---|---|
| Continuous batching p99 improvement over naive batching | Motivates why the gateway batcher in M2 is less important when replicas already do CB |
| KV cache memory growth vs. sequence length | Explains why prefix sharing (M3) is worth the routing complexity |
| TTFT degrades as running set grows | Motivates autoscaling (M4) — you can't just add more requests to one engine indefinitely |

---

## Milestone 1 — Repo Skeleton & Gateway Stub

**Goal:** One command brings up a working end-to-end stack: the M0 engine as a replica, the gateway as a stub, and observability wired in.

### Deliverables

- [ ] Repo structure: `engine/`, `gateway/`, `balancer/`, `batcher/`, `autoscaler/`, `bench/`, `config/`
- [ ] `docker-compose.yml`: gateway stub + 2–3 M0 engine instances + Prometheus + Grafana
- [ ] Gateway exposes `/v1/chat/completions` and `/v1/completions` (OpenAI-compatible)
- [ ] Config schema (YAML/TOML): replica addresses, timeouts, feature flags
- [ ] Makefile: `make up`, `make down`, `make bench`, `make test`

### Tradeoff to log
Single-process gateway (internal goroutines) vs. sidecar-per-replica. Pick single-process; note what changes if you move to sidecar (replica-local state becomes easier, coordination becomes harder).

---

## Milestone 2 — Core Gateway & Dumb Load Balancing

**Goal:** Real traffic flows through the gateway. Load balancing is round-robin — boring by design, because you need a baseline.

### Deliverables

- [ ] HTTP reverse proxy that forwards requests and streams SSE responses back
- [ ] Round-robin load balancer with health-check-based exclusion (uses `/health` and `/ready` from M0)
- [ ] Per-request tracing: assigned replica, queue wait time, TTFT, total latency
- [ ] `/metrics`: requests/sec, error rate, per-replica queue depth, TTFT p50/p95/p99
- [ ] Integration tests: 100 requests, all succeed, distribution is roughly even

### Tradeoff to explore
**Least-connections vs. round-robin.** Identical at uniform load. Make one replica artificially slow and measure queue depth skew. Document when least-connections wins and what it costs (per-replica state, coordination).

---

## Milestone 3 — Gateway Request Batching

**Goal:** The gateway groups compatible in-flight requests into batches before forwarding — useful for replicas that don't do continuous batching, and for controlling which requests arrive together for prefix sharing.

Note: because the M0 engine already does continuous batching, this milestone's main payoff is understanding the *interaction* between gateway-level and engine-level batching — not raw throughput gain.

### Deliverables

- [ ] **Batcher component**: collects requests for up to `batch_wait_ms` or until `max_batch_size`
- [ ] Two strategies, config-switchable:
  - `static`: fixed window, flush every N ms
  - `dynamic`: flush when the oldest request in the window has waited `max_wait_ms`, or batch is full
- [ ] Metrics: batch size distribution, batch wait time, per-request wait overhead
- [ ] A/B flag to compare batching on vs. off

### Tradeoff to explore
**Throughput vs. tail latency.** Sweep `batch_wait_ms` from 0 to 200 ms. Plot TTFT p50 vs. p99. Find the knee. Compare the shape of this curve against what you saw in the M0 engine — if the engine does CB, gateway batching may add latency without adding throughput. Confirm or refute this empirically.

---

## Milestone 4 — Prefix-Cache-Aware Load Balancing

**Goal:** Route requests to the replica most likely to have the prompt's prefix already in its KV cache, reducing redundant prefill computation.

### Background
You built the KV cache in M0 and saw it grow per-sequence. If two requests share a long prefix (e.g., the same system prompt), the second one has to re-run the full prefill unless it lands on the same replica that processed the first. The gateway can make this routing decision — but it has to track cache state without direct visibility into replica memory.

### Deliverables

- [ ] **Prefix hasher**: rolling hash of the prompt up to `prefix_depth` tokens (treat as bytes for the prototype; or use the tokenizer if you already have it loaded)
- [ ] **Cache state tracker** per replica:
  - Radix tree or hash map: prefix hash → `(replica_id, last_seen, approx_size_bytes)`
  - Updated on each request the gateway dispatches
  - TTL-based eviction to approximate actual KV eviction on the replica
- [ ] **Routing rule**:
  1. Hash the incoming prompt at `prefix_depth` granularity
  2. Walk from longest to shortest prefix match
  3. Route to matching replica if healthy and queue depth < `overload_threshold`
  4. Fall back to least-connections otherwise
- [ ] Config knobs: `prefix_depth`, `cache_ttl_seconds`, `overload_threshold_queue_depth`
- [ ] Metric: `gateway_prefix_cache_hit_rate` (gateway's estimate), `gateway_prefix_false_positive_rate` (routed to a replica that had evicted the prefix — observable when TTFT is high despite a "hit")

### Tradeoffs to explore

**Cache hit rate vs. load imbalance.** The cache-aware router concentrates same-prefix requests on one replica, potentially overloading it. Find the request rate at which cache-aware routing starts *hurting* p99 latency compared to round-robin.

**Staleness.** The gateway tracker is an approximation of replica KV cache state. The M0 engine evicts under memory pressure but the gateway doesn't know. Instrument false positive rate — you already exposed `/metrics` from the engine, so you can cross-reference.

---

## Milestone 5 — Autoscaling

**Goal:** Monitor queue depth and scale the replica pool up and down automatically.

### Deliverables

- [ ] **Autoscaler**: ticks every 10 s
  - Scale up: per-replica queue depth > `scale_up_threshold` for > `scale_up_window_s`
  - Scale down: all replicas below `scale_down_threshold` for > `scale_down_window_s`
  - Cooldown: no re-scale within `cooldown_s` of last event
- [ ] Replica lifecycle: on scale-up, start a new M0 engine instance (Docker API), wait for `/ready`, add to pool; on scale-down, drain then terminate
- [ ] Metrics: replica count over time, scale events, drain duration
- [ ] Bench: step-function traffic increase; assert scale-up happens and latency recovers

### Tradeoffs to explore

**Reactive vs. predictive.** The M0 engine has a non-trivial startup time (model load). Reactive autoscaling pays that full cost during a spike. Prototype a warm-spare strategy (one idle replica always running) and measure latency cost of each under a step function. 

**Scale-down and prefix state.** The cache-aware router from M4 may have concentrated prefix state on the replica being drained. Document the gap: prefix state is lost on scale-down, there's no migration path in this prototype. Articulate what a real solution would look like (state transfer, consistent hashing of prefixes to replicas).

---

## Milestone 6 — Observability, Benchmarking, and Tradeoff Write-Up

**Goal:** Make the tradeoffs visible and measurable end-to-end across both the engine and gateway layers.

### Deliverables

- [ ] **Benchmark harness** (`bench/`): replays a synthetic request trace
  - Configurable: concurrency, arrival distribution (Poisson / bursty), prefix reuse rate, prompt length distribution
  - Outputs: latency CDF, throughput, cache hit rate, replica utilization
- [ ] **Grafana dashboards**:
  - Dashboard 1: Engine internals — batch size, KV cache bytes, CB running set size, TTFT
  - Dashboard 2: Gateway overview — RPS, error rate, queue depth, TTFT p50/p99
  - Dashboard 3: Prefix cache — hit rate, false positive rate, prefix depth distribution
  - Dashboard 4: Autoscaling — replica count, scale events, queue depth over time
- [ ] **Tradeoff matrix** (`docs/tradeoffs.md`):

| Decision | Optimizes | Sacrifices | Knob |
|---|---|---|---|
| Continuous vs. naive batching (engine) | TTFT p99, GPU util | Scheduling complexity | `max_running` |
| KV cache size limit (engine) | Memory safety | Request rejection rate | `kv_cache_max_bytes` |
| Larger gateway batch window | Throughput (for non-CB replicas) | TTFT tail latency | `batch_wait_ms` |
| Cache-aware routing | Prefill cost | Load balance, hot-replica risk | `prefix_depth`, `overload_threshold` |
| Longer cache TTL | Hit rate | Stale state, false positives | `cache_ttl_seconds` |
| Reactive autoscaling | Cost | Latency during scale-up | `scale_up_window_s` |
| Predictive autoscaling | Scale-up latency | Cost (idle warm replica) | warm spare count |

---

## Cross-Cutting Concerns

**Streaming correctness**: SSE responses must not be corrupted when requests are batched or retried. Test this explicitly at both the engine and gateway layers.

**Backpressure**: when all replicas are overloaded, return `503` with `Retry-After` — don't queue indefinitely.

**Request cancellation**: client disconnect should cancel the upstream request so the engine frees the running-set slot.

**Security**: request size limits, rate limiting per client, no SSRF via model outputs.

---

## Suggested Stack

| Component | Choice | Why |
|---|---|---|
| Serving engine | Python (`transformers` + `asyncio`) | Fast to iterate; HF model API is well-known |
| Gateway | Go (`net/http` + goroutines) | First-class streaming, low overhead, easy concurrency |
| Config | TOML | Simple, no magic |
| Metrics | Prometheus + Grafana | Standard; easy to query in bench harness |
| Container orchestration | Docker Compose (dev) | Keep simple until M5 autoscaling forces the issue |
| Bench harness | Python (`asyncio` + `httpx`) | Fastest to write; matches engine language |

---

## Open Questions

1. **Tokenization at the gateway**: prefix hashing needs token IDs. Does the gateway run a tokenizer, or does the client send token IDs? Running a tokenizer in the gateway adds ~50 MB and startup latency; client-side tokenization leaks model internals to the caller.

2. **Replica-reported cache state**: should the M0 engine expose a `/cache` endpoint (actual prefix hashes in KV cache) so the gateway tracker can be accurate? Makes M4 more realistic but couples the gateway to engine internals — which real systems (vLLM, TGI) do expose.

3. **Multi-model routing**: one gateway per model, or one gateway routing across models? Multi-model adds a routing tier but doesn't change the load balancing logic. Out of scope here, but worth calling out.

4. **Request prioritization**: batch interactive vs. batch inference jobs separately. Natural next step after M6.
