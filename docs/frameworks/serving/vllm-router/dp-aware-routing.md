---
title: "vLLM Router: Data-Parallel-Aware Routing"
summary: "How vLLM Router turns each data-parallel rank into a routable pseudo-worker, pins requests with X-data-parallel-rank, and keeps P/D KV transfer aligned with the selected rank."
layout: default
confidence: medium
sources:
  - raw/frameworks/serving/vllm-router/router-codebase--github-aaad26899d00.md
  - derived/repo-analysis/frameworks/serving/vllm-router/router/aaad26899d0052cb62c0998346380db80d54d24a/important-files.md
  - raw/frameworks/serving/vllm/vllm-codebase--github-a0c092ee72c0.md
  - derived/repo-analysis/frameworks/serving/vllm/vllm/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b/important-files.md
updated: 2026-11-27
code_links: strict
code_evidence: strict
---

# vLLM Router: Data-Parallel-Aware Routing

**Repository:** [vllm-project/router](https://github.com/vllm-project/router)

**Inspected commits:**
`aaad26899d0052cb62c0998346380db80d54d24a` (vLLM Router) and
`a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b` (vLLM).

**Verification boundary:** clean, commit-pinned static reading. No router
process, vLLM data-parallel server, GPU, KV-transfer fabric, or Kubernetes
cluster was executed. The router-side emission and the vLLM-side header
consumption were both inspected statically; the actual engine dispatch and KV
transfer were not run.

## The Short Version

Data-parallel (DP) aware routing is a **topology expansion**, not a separate
balancing policy. When `--intra-node-data-parallel-size N` is greater than one,
the router turns each configured worker URL into `N` pseudo-workers named
`base@0` through `base@N-1`. Every existing policy then selects one of those
pseudo-workers. At dispatch, the router strips the `@rank` suffix, sends the
request to the base URL, and adds an `X-data-parallel-rank` header that names
the chosen engine.

This gives the router a rank-level placement unit while keeping one HTTP
endpoint per server. It also creates a deliberate split: selection, circuit
breaking, and KV locality are per rank, while health and `/get_load` polling
remain per base server.

## Why It Exists

The router's configuration assumes a vLLM server can front several
data-parallel engines behind one HTTP address. If the router modeled that
address as one worker, three things would be impossible:

- **Spread:** a round-robin or random policy could only alternate between
  servers, not between the engines inside a server.
- **Affinity:** a session or prefix could be pinned to a server but not to the
  rank that already holds its KV cache.
- **Locality:** KV-aware scoring could not distinguish "this rank has the
  blocks" from "another rank on the same server has them."

DP-aware routing removes that ambiguity by making the rank the routable unit.
The cost is that one configured URL becomes `N` registry entries, so every
per-worker signal must be interpreted carefully.

> **Intuition:** think of `base@rank` as a routing label, not a network
> address. The label participates in policy decisions; the wire request still
> goes to `base`.

## The Pseudo-Worker Model

The router's worker abstraction already separates identity from endpoint. A
DP-aware worker keeps both:

| Concept | Representation | Used for |
|---|---|---|
| Registry identity | `http://host:port@rank` | Policy input, load accounting, circuit breaker, metrics |
| Wire endpoint | `http://host:port` | Actual HTTP or gRPC request |
| Rank selector | `X-data-parallel-rank: rank` | Telling the server which engine should execute |
| DP group size | `dp_size` | Validating ranks and expanding discovery results |

<a class="code-link" href="../../../../external-repos/router/src/core/worker.rs#L538" data-code-repo="router-aaad26899d00" data-code-path="src/core/worker.rs" data-code-line="538" data-code-end-line="582"><code>DPAwareWorker</code></a>
stores `base_url`, `dp_rank`, and `dp_size`, and constructs its registry URL as
`format!("{}@{}", base_url, dp_rank)`. The `Worker` implementation then makes
the split explicit:

- <a class="code-link" href="../../../../external-repos/router/src/core/worker.rs#L652" data-code-repo="router-aaad26899d00" data-code-path="src/core/worker.rs" data-code-line="652" data-code-end-line="658"><code>dp_rank()</code> and <code>dp_size()</code></a>
  expose the rank to policies and KV indexing.
- <a class="code-link" href="../../../../external-repos/router/src/core/worker.rs#L660" data-code-repo="router-aaad26899d00" data-code-path="src/core/worker.rs" data-code-line="660" data-code-end-line="664"><code>prepare_request()</code></a>
  is intentionally a no-op. The rank is no longer written into the JSON body.
- <a class="code-link" href="../../../../external-repos/router/src/core/worker.rs#L666" data-code-repo="router-aaad26899d00" data-code-path="src/core/worker.rs" data-code-line="666" data-code-end-line="670"><code>endpoint_url()</code></a>
  returns the base URL, which also avoids parsing `@rank` as URL userinfo for
  IPv6 or credentialed endpoints.

The URL grammar is parsed by
<a class="code-link" href="../../../../external-repos/router/src/routers/http/dp_utils.rs#L181" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/dp_utils.rs" data-code-line="181" data-code-end-line="188"><code>parse_worker_url()</code></a>,
which returns `(base, Some(rank))` for a DP URL and `(url, None)` otherwise.
<a class="code-link" href="../../../../external-repos/router/src/routers/http/dp_utils.rs#L190" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/dp_utils.rs" data-code-line="190" data-code-end-line="200"><code>expand_dp_ranks()</code></a>
preserves an explicitly pinned rank, rejects a pinned rank outside the declared
DP size, and otherwise expands `0..dp_size`.

## Where Ranks Enter the Topology

Ranks enter the topology through four routes, and each route uses a different
source of truth.

> **Warning:** IGW is not one of these routes. In IGW mode the top-level router
> is `RouterManager`, and
> <a class="code-link" href="../../../../external-repos/router/src/routers/router_manager.rs#L155" data-code-repo="router-aaad26899d00" data-code-path="src/routers/router_manager.rs" data-code-line="155" data-code-end-line="205"><code>RouterManager::add_worker()</code></a>
> registers one plain `BasicWorker` and never expands DP ranks. Kubernetes
> discovery reaches it through
> <a class="code-link" href="../../../../external-repos/router/src/service_discovery.rs#L489" data-code-repo="router-aaad26899d00" data-code-path="src/service_discovery.rs" data-code-line="489" data-code-end-line="497"><code>router.add_worker()</code></a>.
> The child regular router still inherits
> <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L661" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="661" data-code-end-line="661"><code>intra_node_data_parallel_size</code></a>,
> so its
> <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1992" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1992" data-code-end-line="2001"><code>typed dispatch</code></a>
> expects `base@rank` and can return 500 for a plain discovered URL. DP-aware
> routing is a single-router feature in this revision; the DP tests keep
> <a class="code-link" href="../../../../external-repos/router/tests/rust/test_dp_routing.rs#L250" data-code-repo="router-aaad26899d00" data-code-path="tests/rust/test_dp_routing.rs" data-code-line="250" data-code-end-line="280"><code>enable_igw: false</code></a>.

### Static startup

The regular router expands configured URLs before registering workers:

<a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L411" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="411" data-code-end-line="425"><code>Router::new()</code></a>
calls
<a class="code-link" href="../../../../external-repos/router/src/routers/http/dp_utils.rs#L94" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/dp_utils.rs" data-code-line="94" data-code-end-line="120"><code>get_dp_aware_workers()</code></a>
when `intra_node_data_parallel_size > 1`. The helper does not query the worker;
it simply appends `@0..@N-1`. The setting itself is
<a class="code-link" href="../../../../external-repos/router/src/config/types.rs#L39" data-code-repo="router-aaad26899d00" data-code-path="src/config/types.rs" data-code-line="39" data-code-end-line="42"><code>RouterConfig::intra_node_data_parallel_size</code></a>
and defaults to `1`.

### Dynamic worker addition

When a worker is added later, the same expansion happens again:

<a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2340" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2340" data-code-end-line="2380"><code>Router::add_worker()</code></a>
health-checks the base URL, expands it into DP URLs, skips ranks already in the
registry, and registers one `DPAwareWorker` per rank. This is why adding a
server is not a single registry write when DP is enabled.

### P/D startup and discovery

The P/D router does not assume one global DP size. For each prefill or decode
endpoint it calls
<a class="code-link" href="../../../../external-repos/router/src/routers/http/dp_utils.rs#L31" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/dp_utils.rs" data-code-line="31" data-code-end-line="77"><code>discover_dp_size()</code></a>,
which counts distinct `engine="..."` labels in the worker's `/metrics` output
and falls back to the configured flag when metrics are unavailable or the
worker uses `grpc://`. The result feeds
<a class="code-link" href="../../../../external-repos/router/src/routers/http/pd_router.rs#L517" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/pd_router.rs" data-code-line="517" data-code-end-line="556"><code>build_dp_workers()</code></a>,
which creates one `DPAwareWorker` per rank, or one `BasicWorker` with a known
`dp_size` when the URL has no pinned rank.

The same per-endpoint discovery runs when a server is added at runtime in
<a class="code-link" href="../../../../external-repos/router/src/routers/http/pd_router.rs#L981" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/pd_router.rs" data-code-line="981" data-code-end-line="990"><code>PdRouterBase::add_server()</code></a>.
Because prefill and decode are discovered independently, their DP sizes may
differ.

### vLLM-native registration

When vLLM instances register over ZMQ, the registration payload can carry a
`dp_size`. The service registry exposes it through
<a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_service_discovery.rs#L475" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_service_discovery.rs" data-code-line="475" data-code-end-line="486"><code>get_reported_dp_size()</code></a>.
The P/D discovery path then chooses the reported size, the configured size, or
a connector-specific default:

<a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L1004" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="1004" data-code-end-line="1045"><code>VllmPDRouter::discovery_candidates()</code></a>
uses the reported size for MoRI-IO, and otherwise takes
`max(reported, configured)` before expanding ranks. A registered `base@rank`
address stays pinned; a plain address expands.

## One Regular Request, End to End

The diagram follows a regular chat completion after the registry already
contains `base@0..base@N-1`. The worker-side split into engines is inferred
from the header contract; it was not executed.

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant R as Router
    participant P as Policy and registry
    participant S as vLLM server at base URL
    participant E as DP engine rank r

    Client->>R: POST /v1/chat/completions
    R->>R: Parse request and resolve model
    R->>P: Select among pseudo-workers base@0 through base@N-1
    P-->>R: Index of base@r
    R->>R: extract_dp_rank base@r to base and r
    R->>S: POST base/v1/chat/completions with X-data-parallel-rank r
    S->>E: Worker-side dispatch to engine r
    E-->>S: Generated tokens
    S-->>R: JSON body or SSE stream
    R-->>Client: Response
    R->>P: Release in-flight load for base@r
```

*[Editable Mermaid source](assets/dp-aware-request-path.mmd). The diagram is an
orientation layer synthesized from the pinned code path.*

1. **Ingress and selection.** The request enters the normal route and calls
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1395" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1395" data-code-end-line="1443"><code>Router::select_worker_for_model()</code></a>.
   The candidate list is already rank-expanded, so the policy returns an index
   into `base@0..base@N-1`, not an index into configured servers.
2. **Identity split.** In
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1992" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1992" data-code-end-line="2060"><code>Router::send_typed_request()</code></a>,
   the router calls `extract_dp_rank(worker_url)` to recover `(base, rank)`,
   builds the outbound URL from `base`, and records `Some(rank)` for the header.
   The request body is left unchanged.
3. **Header injection.** The dispatch path adds
   `X-data-parallel-rank: rank` through
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/dp_utils.rs#L222" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/dp_utils.rs" data-code-line="222" data-code-end-line="229"><code>add_dp_rank_header()</code></a>.
   Transparent proxying goes further:
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1302" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1302" data-code-end-line="1308"><code>it drops a client-supplied rank header</code></a>
   when the router selected a rank, so the worker sees the router's choice
   rather than an ambiguous duplicate.
4. **Return and release.** The response body remains owned by the request
   load guard. The guard releases the pseudo-worker's in-flight count on
   completion, error, or stream drop, so load-based policies see rank-level
   occupancy rather than server-level occupancy.

## Worker-Side Contract: What vLLM Does With the Header

The header is not advisory. In the inspected vLLM revision, the OpenAI serving
layer reads it, validates it, and uses it as the engine index.

| Stage | vLLM code | Behavior |
|---|---|---|
| Read and parse | <a class="code-link" href="../../../../external-repos/vllm/vllm/entrypoints/generate/base/serving.py#L204" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/entrypoints/generate/base/serving.py" data-code-line="204" data-code-end-line="214"><code>_get_data_parallel_rank()</code></a> | Reads `X-data-parallel-rank`, returns `int(rank_str)`, and returns `None` for a missing or non-integer value |
| Chat extraction | <a class="code-link" href="../../../../external-repos/vllm/vllm/entrypoints/openai/chat_completion/serving.py#L291" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/entrypoints/openai/chat_completion/serving.py" data-code-line="291" data-code-end-line="291"><code>_create_chat_completion()</code></a> | Calls the parser and passes `data_parallel_rank` into `engine_client.generate()` at <a class="code-link" href="../../../../external-repos/vllm/vllm/entrypoints/openai/chat_completion/serving.py#L370" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/entrypoints/openai/chat_completion/serving.py" data-code-line="370" data-code-end-line="370"><code>the generate call</code></a> |
| Completion extraction | <a class="code-link" href="../../../../external-repos/vllm/vllm/entrypoints/openai/completion/serving.py#L157" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/entrypoints/openai/completion/serving.py" data-code-line="157" data-code-end-line="157"><code>_create_completion()</code></a> | Same extraction, passed at <a class="code-link" href="../../../../external-repos/vllm/vllm/entrypoints/openai/completion/serving.py#L214" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/entrypoints/openai/completion/serving.py" data-code-line="214" data-code-end-line="214"><code>its generate call</code></a> |
| Validate the rank space | <a class="code-link" href="../../../../external-repos/vllm/vllm/v1/engine/input_processor.py#L264" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/v1/engine/input_processor.py" data-code-line="264" data-code-end-line="268"><code>InputProcessor.process_inputs()</code></a> | Rejects a rank outside `[0, num_ranks)`, where `num_ranks` is the local DP size when the server exposes only local engines and the global DP size otherwise |
| Select the engine | <a class="code-link" href="../../../../external-repos/vllm/vllm/v1/engine/core_client.py#L1468" data-code-repo="vllm-a0c092ee72c0" data-code-path="vllm/v1/engine/core_client.py" data-code-line="1468" data-code-end-line="1515"><code>DPLBAsyncMPClient.get_core_engine_for_request()</code></a> | Uses `request.data_parallel_rank` directly when present; only when it is `None` does it run the load-aware selection loop, then picks `self.core_engines[eng_index]` |

Two consequences follow:

- **A malformed header is not an error.** A non-integer value parses to `None`,
  so vLLM silently falls back to its own balancing. The router always emits an
  integer, but a hand-written client might not.
- **The rank spaces must agree.** The router's `base@rank` label and the
  server's engine index must use the same rank space. If the router's
  configured or discovered DP size is larger than the server's addressable
  engine count, the header can be rejected; if it is smaller, some engines are
  never selected.

## P/D Is More Than Two Regular Requests

In P/D mode, the rank must survive two handoffs: the request to the selected
prefill rank, and the KV-transfer metadata that tells decode where the prompt
KV lives.

- **Independent sizes.** Prefill and decode endpoints are discovered
  separately, so a deployment can run different DP sizes on each side.
- **Two pinned requests.** The prefill request gets the prefill rank header in
  <a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L2295" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="2295" data-code-end-line="2306"><code>process_vllm_two_stage_request()</code></a>,
  and the decode request gets the decode rank header in the same function at
  <a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L2480" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="2480" data-code-end-line="2491"><code>the decode dispatch</code></a>.
- **Rank-aware transfer parameters.**
  <a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L564" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="564" data-code-end-line="632"><code>build_prefill_kv_transfer_params()</code></a>
  adds `remote_dp_size`, and when the remote size is greater than one,
  `remote_dp_rank`. The decode side mirrors this with the prefill rank in
  <a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L641" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="641" data-code-end-line="700"><code>build_decode_kv_transfer_params()</code></a>.
- **Connector-specific identity.** Mooncake prefill bootstrap data is indexed
  by rank, and
  <a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L739" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="739" data-code-end-line="756"><code>get_mooncake_info()</code></a>
  looks up the `engine_id` for the selected prefill rank, falling back to any
  available engine only when the exact rank is missing.

> **Important:** a P/D rank is not only a placement decision. It is also part
> of the KV-transfer address. Selecting a rank but omitting its rank from
> `kv_transfer_params` would make the header and the transfer target disagree.

## What the Abstraction Preserves and Where It Leaks

The pseudo-worker is a real registry object, but not every signal behind it is
rank-specific.

| Signal | Granularity | Why it matters |
|---|---|---|
| Policy selection | Per rank | Round-robin, random, hashing, and KV-aware policies can choose an engine |
| In-flight load counter | Per rank | The router increments and decrements the selected pseudo-worker |
| Circuit breaker | Per rank | Each `DPAwareWorker` wraps its own `BasicWorker` and breaker |
| Health check | Per base server | <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1217" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1217" data-code-end-line="1235"><code>send_health_check()</code></a> strips `@rank` before probing `/health` |
| `/get_load` polling | Per base server | <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2627" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2627" data-code-end-line="2645"><code>get_worker_load_static()</code></a> strips `@rank`, so every rank of one server observes the same value |
| Metrics | Per pseudo-worker URL | Rank appears in the worker label, but the underlying server is shared |
| KV locality | Per `(instance_id, dp_rank)` | <a class="code-link" href="../../../../external-repos/router/src/policies/kv_aware.rs#L1052" data-code-repo="router-aaad26899d00" data-code-path="src/policies/kv_aware.rs" data-code-line="1052" data-code-end-line="1065"><code>target_for_worker()</code></a> builds a `RoutableTarget` from the worker's base identity and rank |

This split produces a specific behavior: a load-based policy can distinguish
ranks through the router's own in-flight counters, but an externally polled
`/get_load` number is shared by all ranks of a server. If the server reports an
aggregate load, the policy cannot see which rank is busy from that signal alone.

## How the Policies See Ranks

Most policies need no DP-specific code because they operate on the candidate
slice. Two policies do interpret the rank explicitly:

- **Consistent hash** extracts `(base, rank)` and, when a rank is present,
  requires an exact URL match instead of matching by base URL. See
  <a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L314" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="314" data-code-end-line="326"><code>extract_dp_info()</code></a>
  and the exact-match branch in
  <a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L328" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="328" data-code-end-line="399"><code>select_worker_with_headers()</code></a>.
  This is what lets a session key land on a specific engine rather than any
  engine of the same server.
- **KV-aware** registers each pseudo-worker as a target with
  `instance_id = worker.base_url()` and `dp_rank = worker.dp_rank()`. See
  <a class="code-link" href="../../../../external-repos/router/src/policies/kv_aware.rs#L1947" data-code-repo="router-aaad26899d00" data-code-path="src/policies/kv_aware.rs" data-code-line="1947" data-code-end-line="1970"><code>register_worker()</code></a>.
  Cache events already carry a `dp_rank`, so a block-location match can award
  credit to the exact engine that holds the blocks.

Power-of-two and sticky least-loaded policies work on the pseudo-worker list
without rank-specific code. Their quality depends on whether the load value
they read is rank-specific or shared, as described above.

## Failure Boundaries

| Boundary | Consequence | Limiting evidence |
|---|---|---|
| IGW plus service discovery with DP > 1 | `RouterManager` registers plain workers, so no ranks are created; the child router's DP dispatch can return 500 | `RouterManager::add_worker()` has no DP path; DP tests use `enable_igw: false` |
| Configured DP size differs from the server's real engine count | The router creates too many or too few pseudo-workers; a wrong rank may be rejected or ignored by the worker | vLLM rejects an out-of-range rank in `InputProcessor.process_inputs()` |
| `/metrics` unavailable or `--disable-log-stats` | P/D discovery falls back to the configured flag, which may be wrong per endpoint | Fallback path is explicit; no runtime test |
| Health is per base server | One unhealthy rank behind a healthy server is not detected by `/health` | `send_health_check()` strips the rank |
| `/get_load` is per base server | All ranks of one server can share one load number, hiding rank imbalance | `get_worker_load_static()` strips the rank |
| Client-supplied rank header | Transparent paths strip it when the router selects a rank; typed dispatch adds its own | <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1302" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1302" data-code-end-line="1308"><code>the strip is explicit</code></a> in the transparent path |
| P/D rank and transfer rank disagree | KV transfer may target the wrong engine even though both stages return success | `remote_dp_rank` construction is visible; transfer correctness was not run |
| Rank-pinned URL with an out-of-range rank | Expansion returns an error instead of silently clamping | `expand_dp_ranks()` rejects it |
| IPv6 or credentialed base URL | `@rank` must never reach the HTTP client as URL userinfo | `endpoint_url()` uses the base URL |

## Reading Order

1. Read `src/routers/http/dp_utils.rs` for the URL grammar, expansion, header,
   and `/metrics` discovery.
2. Read `src/core/worker.rs` around `DPAwareWorker` to see identity versus
   endpoint.
3. Read `Router::new()` and `Router::send_typed_request()` for the regular
   path.
4. Read vLLM's `_get_data_parallel_rank()`, `InputProcessor.process_inputs()`,
   and `DPLBAsyncMPClient.get_core_engine_for_request()` to see the header
   become a validated engine index.
5. Read `PdRouterBase::new()`, `build_dp_workers()`, and
   `VllmPDRouter::discovery_candidates()` for per-endpoint DP discovery.
6. Read `build_prefill_kv_transfer_params()` and `get_mooncake_info()` to see
   why the rank must also appear in the KV-transfer metadata.
7. Read the policy files last; most of them need no DP-specific code because
   the registry already presents ranks as independent candidates.

**One thing to remember:** DP-aware routing makes the rank the unit of
placement, but not the unit of health or server-reported load. The router's
in-flight accounting and KV index are rank-aware; the base server's `/health`
and `/get_load` endpoints are not.
