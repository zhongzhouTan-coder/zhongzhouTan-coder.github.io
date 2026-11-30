---
title: "llm-d Router: Repository Insight"
summary: "A code-and-architecture reading map of llm-d's router control plane: proxy/EPP split, InferencePool discovery, scheduling profiles, flow control, data layer, and latency-aware placement."
layout: default
confidence: medium
sources:
  - raw/frameworks/serving/llm-d-router/llm-d-codebase--github-490eca156700.md
  - derived/repo-analysis/frameworks/serving/llm-d-router/llm-d/490eca1567005ebbe07ca43e464f6aee3ae580e8/important-files.md
updated: 2026-11-27
code_links: strict
code_evidence: strict
---

# llm-d Router: Repository Insight

**Repository:** [llm-d/llm-d](https://github.com/llm-d/llm-d)

**Inspected commit:**
`490eca1567005ebbe07ca43e464f6aee3ae580e8`

**Verification boundary:** clean, commit-pinned static reading of the umbrella
repository's router architecture documentation. The EPP implementation lives in
the separate [`llm-d-router`](https://github.com/llm-d/llm-d-router) repository,
which was not read for this page; no proxy, EPP, model server, GPU, or
Kubernetes cluster was executed. Claims below describe documented design intent
and contracts, not measured runtime behavior.

> **Important:** this repository is the llm-d umbrella and deployment repo. It
> contains the authoritative router architecture under
> `docs/architecture/router/`, while the routing engine's Go source is in
> `llm-d-router`. Treat this page as an architecture map and use it to decide
> which implementation repository to read next.

## The Short Version

The llm-d Router is the intelligent entry point for inference requests in the
llm-d stack. It is deliberately split into two halves: a production-grade L7
**proxy** that owns the data plane, and an **Endpoint Picker (EPP)** that owns
LLM-aware placement and admission. The proxy parks each request and calls the
EPP over Envoy's `ext-proc` protocol; the EPP returns a specific model-server
pod, and the proxy forwards the original request there.

This split is the central design idea. llm-d does not reimplement TLS,
connection management, or HTTP/2 streaming. It reuses existing proxies (Istio,
agentgateway, Envoy AI Gateway, GKE load balancing) and injects only the
inference-specific decision layer. The documented EPP lifecycle is request
arrival, external processing, parsing, optional flow control, scheduling, and
proxy forwarding.

<a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/epp.md#L33" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/epp.md" data-code-line="33" data-code-end-line="42"><code>EPP request flow</code></a>

<a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/README.md#L14" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/README.md" data-code-line="14" data-code-end-line="42"><code>Router composition</code></a>

## What Counts as "the Router"

The documentation defines three terms precisely:

| Term | Meaning |
|---|---|
| **llm-d Router** | The complete entry point: proxy plus EPP |
| **Endpoint Picker (EPP)** | The routing intelligence and scoring engine |
| **Inference Gateway** | The router when deployed in Gateway Mode |

An `InferencePool` custom resource ties the two halves together: it tells the
EPP which pods are eligible and tells the Gateway controller where the EPP's
`ext-proc` service is. An optional **Inference Payload Processor (IPP)** runs
before the EPP at pool granularity, and an optional **Latency Predictor**
sidecar supplies predicted TTFT/TPOT to the EPP.

## Deployment Modes

The same request flow supports two operational shapes:

- **Standalone Mode:** the proxy runs as a sidecar beside the EPP in one pod.
  `ext-proc` traffic stays on `localhost`, and no `Gateway`, `HTTPRoute`, or
  gateway controller is required. This targets legacy Ingress clusters, local
  evaluation, batch inference, and RL post-training.
- **Gateway Mode (Inference Gateway):** the EPP attaches to a Gateway API
  proxy through an `InferencePool` backend reference. One shared Gateway can
  host multiple inference and traditional routes, with weighted splitting,
  mirroring, and multi-cluster load balancing.

<a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/proxy.md#L16" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/proxy.md" data-code-line="16" data-code-end-line="26"><code>Proxy request flow</code></a>

The EPP requires the proxy's `ext_proc` body modes to be
`FULL_DUPLEX_STREAMED`; that mode is what lets the EPP observe response bodies
for usage, latency, and training signals.

## InferencePool: Discovery and Wiring

`InferencePool` is the declarative bridge between three parties:

1. **EPP discovery:** a label `selector` defines which pods in the namespace are
   candidates; `targetPorts` says which pod port carries inference traffic.
2. **Gateway wiring:** `endpointPickerRef` tells the Gateway controller how to
   configure the proxy's `ext_proc` filter, so every pool-bound request is
   parked for the EPP.
3. **Failure policy:** `failureMode` (`FailOpen` or `FailClose`) decides whether
   the proxy bypasses a dead EPP or fails the request.

<a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/inferencepool.md#L23" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/inferencepool.md" data-code-line="23" data-code-end-line="37"><code>Endpoint discovery and gateway integration</code></a>

Membership is dynamic: scaling or readiness changes update the EPP's candidate
list without restarting it. All references are namespace-scoped.

> **Warning:** `FailOpen` trades pool-defense guarantees for availability. If
> the EPP is unreachable, requests pass through without queuing, fairness, or
> saturation gating, so they can land on an already-saturated backend.

## One Request, End to End

The diagram orients the Gateway Mode path; the numbered trace below follows the
same request and links each documented stage.

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant Proxy as L7 Proxy (Gateway or standalone)
    participant IPP as IPP (optional)
    participant EPP as EPP
    participant Sched as Scheduler (Filter → Score → Pick)
    participant EP as Model Server Endpoint

    Client->>Proxy: OpenAI-compatible request
    opt Pool-level payload processing
        Proxy->>IPP: ext_proc request
        IPP-->>Proxy: Header/body mutations and InferencePool choice
    end
    Proxy->>EPP: ext_proc request (FULL_DUPLEX_STREAMED)
    EPP->>EPP: Parse into InferenceRequest
    opt Flow Control enabled
        EPP->>EPP: Enqueue by (FairnessID, Priority)
        EPP->>EPP: Gate dispatch on saturation detector
    end
    EPP->>EPP: Data producers and admitters
    EPP->>Sched: Schedule(request)
    Sched->>Sched: Filters → weighted Scorers → Picker
    Sched-->>EPP: Selected endpoint(s)
    EPP-->>Proxy: Endpoint address
    Proxy->>EP: Forward original request
    EP-->>Proxy: Streamed response
    Proxy-->>Client: Streamed response
    Note over EPP,EP: Response hooks observe headers and body for metrics and training
```

*[Editable Mermaid source](assets/llm-d-router-request-path.mmd). This diagram
is an orientation layer synthesized from the pinned documentation.*

### Documented round trip

1. **Entry and pool selection.** The proxy accepts the request. If IPP is
   configured, it may mutate headers or the body and choose the
   `InferencePool`; the EPP then works only within that pool.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/ipp.md#L18" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/ipp.md" data-code-line="18" data-code-end-line="24"><code>IPP vs EPP scope</code></a>
2. **Admission and queuing.** With Flow Control enabled, the EPP classifies the
   request by `FlowKey = (FairnessID, Priority)` and parks it in a centralized
   queue until the saturation detector opens the gate.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/flow-control.md#L256" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/flow-control.md" data-code-line="256" data-code-end-line="295"><code>Dispatch lifecycle</code></a>
3. **Parsing and preparation.** A parser converts the wire payload into an
   internal `InferenceRequest`. Data producers then add per-request context such
   as tokenization, prefix-cache matches, in-flight load, or predicted latency,
   and admitters may reject the request before scheduling.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/request-handling.md#L48" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/request-handling.md" data-code-line="48" data-code-end-line="64"><code>Parser, DataProducer, Admitter</code></a>
4. **Endpoint selection.** The scheduler runs the configured profile: filters
   remove ineligible endpoints, weighted scorers rank the rest, and a picker
   chooses the target.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/scheduling.md#L9" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/scheduling.md" data-code-line="9" data-code-end-line="42"><code>Filter-Score-Pick</code></a>
5. **Forwarding and return.** The EPP returns the endpoint address to the proxy,
   which forwards the original request and streams the response back. Response
   hooks observe headers and body for metrics and training.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/proxy.md#L16" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/proxy.md" data-code-line="16" data-code-end-line="26"><code>Proxy request flow</code></a>
6. **Asynchronous state.** Throughout, the data layer polls model-server metrics
   and watches Kubernetes objects, writing endpoint attributes that steps 2–4
   read.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/datalayer.md#L38" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/datalayer.md" data-code-line="38" data-code-end-line="75"><code>Source-extract-attribute</code></a>
7. **Optional latency signal.** If the Latency Predictor is deployed, the
   `predicted-latency-producer` supplies per-endpoint TTFT/TPOT predictions that
   filters and scorers consume.
   <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/latency-predictor.md#L18" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/latency-predictor.md" data-code-line="18" data-code-end-line="49"><code>Predictor architecture</code></a>

## The Scheduling Pipeline

Scheduling is a **Filter → Score → Pick** cycle, orchestrated by a
`ProfileHandler`. Each `SchedulingProfile` owns its own filter list, weighted
scorer list, and exactly one picker. The final score is the weighted sum of
per-scorer scores, each bounded in `[0, 1]`.

| Stage | Question | Representative plugins |
|---|---|---|
| Filter | Which endpoints are eligible at all? | `prefix-cache-affinity-filter`, `slo-headroom-tier-filter`, `label-selector-filter`, `prefill-filter`, `decode-filter` |
| Score | How good is each survivor? | `prefix-cache-scorer`, `kv-cache-utilization-scorer`, `queue-scorer`, `token-load-scorer`, `latency-scorer`, `session-affinity-scorer` |
| Pick | Which one wins? | `max-score-picker` (default), `random-picker`, `weighted-random-picker` |

Profiles exist because one request type is not enough. Prefill/decode
disaggregation uses `disagg-profile-handler` to run a prefill profile and a
decode profile concurrently. The decode endpoint becomes the proxy's primary
destination, while the prefill endpoint is injected as a header; the decode
sidecar reads that header and coordinates the remote prefill.

> **Intuition:** the scheduler answers *where* a request should run. It does not
> run the model, own a KV cache, or move KV blocks itself.

## Flow Control: Protecting the Pool

Flow Control addresses the fact that LLM requests have wildly different costs.
RPS limits cannot express "this 100k-token prompt is a thousand short chats."
The EPP therefore queues centrally, where it can enforce policy, instead of
letting requests pile up in per-endpoint queues that cannot be reordered.

Dispatch is a strict three-tier traversal:

1. **Priority band** — highest external priority first; hardcoded.
2. **Fairness policy** — which tenant/flow gets the next turn within the band.
3. **Ordering policy** — which request in that flow goes next.

A **saturation detector** gates the final release. When the pool is saturated,
dispatch pauses and requests wait in the EPP rather than context-thrashing the
GPU. This is explicitly a trade: it protects TPOT at the cost of queue time, and
it moves TTFT into a place the operator can observe and prioritize.

| Concern | Mechanism |
|---|---|
| Gateway memory exhaustion | Global and per-band `maxBytes` / `maxRequests`, HTTP 429 |
| GPU overload | Saturation detector (`utilization-detector` or `concurrency-detector`) |
| Noisy neighbor | Fairness policy over `x-llm-d-inference-fairness-id` flows |
| Priority inversion | `InferenceObjective` priority bands |
| Stale queued work | Per-request TTL |
| Reclaiming capacity | Optional in-flight eviction of negative-priority requests |

> **Warning:** fairness and priority headers are client-supplied in the
> examples. In production they must be stripped and re-injected by a trusted
> upstream gateway or authz layer, or they become an abuse vector.

## The Data Layer

The data layer follows a **Source → Extract → Attribute** lifecycle. Sources
poll model-server metrics, watch Kubernetes resources, or react to endpoint
lifecycle events. Extractors convert raw results into typed endpoint attributes
such as KV-cache usage and waiting-queue size. Other EPP components read those
attributes during flow control and scheduling.

This separation matters for extensibility: a new telemetry source does not need
to change the scheduler, and a new scorer does not need to know how the metric
was collected.

## Configuration as a Plugin Graph

`EndpointPickerConfig` is a YAML document, not a Kubernetes CRD. It is read once
at startup; changing it requires an EPP restart. The document is a graph:

- **Nodes:** plugin instances declared under `plugins`, optionally named and
  parameterized.
- **Edges:** references from `schedulingProfiles`, `flowControl`, and
  `dataLayer` to those plugin names.
- **Static limits:** flat fields such as queue capacity and request TTL.

Some plugins auto-wire by implemented interface: admitters, data producers, and
advanced hooks such as `PreRequest`, `ResponseHeaderProcessor`, and
`ResponseBodyProcessor` bind without an explicit edge. Validation checks that
references resolve, names are unique, and extractor dependencies form a DAG.

<a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/configuration.md#L39" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/configuration.md" data-code-line="39" data-code-end-line="57"><code>Plugin graph</code></a>

## Latency Prediction

The optional Latency Predictor is a set of sidecars in the EPP pod. A training
server retrains XGBoost regressors on completed requests; prediction servers
download the models and answer per-endpoint TTFT/TPOT queries on the hot path.
The EPP then scores endpoints by predicted latency or by SLO headroom.

Two properties deserve emphasis:

- The predictor assumes a **homogeneous pool**; features describe pod state
  without encoding hardware or serving shape.
- If the predictor is unreachable, scoring falls back to KV-cache utilization,
  queue depth, and prefix match, so an outage degrades to heuristic routing
  rather than dropping traffic.

## IPP: Pool-Level Payload Processing

IPP and EPP divide responsibility cleanly:

| Component | Scope | Decision |
|---|---|---|
| IPP | Pool-level | Which `InferencePool`? |
| EPP | Endpoint-level | Which pod within the pool? |

IPP runs a profile-based pipeline around the model-server call:
`PreProcessing → ProfilePicker → Profile Request Plugins → Model Server →
Profile Response Plugins → PostProcessing`. Typical uses are model-aware
routing, guardrails, payload transformation, and observability.

## Where the Design Can Break

| Boundary | Consequence | Evidence type |
|---|---|---|
| EPP unreachable under `FailOpen` | Requests bypass all routing intelligence and can hit saturated backends | Documented contract |
| Flow Control queues are in-memory | EPP crash loses queued requests; graceful drain returns retryable 503 | Documented contract |
| Saturation signal lags | Closed-loop detectors can overshoot or under-dispatch | Documented limitation |
| Heterogeneous pool with latency predictor | Predictions conflate hardware regimes | Documented limitation |
| In-flight eviction | Reclaimed capacity depends on the engine actually aborting and freeing KV | Documented assumption |
| Header trust | Self-asserted fairness/priority enables abuse | Documented warning |
| Implementation drift | This page describes the umbrella repo's docs, not the current `llm-d-router` code | Verification boundary |

## Relationship to vLLM Router

[vLLM Router](../vllm-router/index.md) is a different project with a different
split: it is itself a Rust request control plane that dispatches directly to
workers over HTTP or gRPC and owns P/D handoff inside the router process. llm-d
instead keeps a general-purpose proxy on the data plane and puts the
inference-specific decision in the EPP behind `ext-proc`.

The shared idea is the same: separate *where a request runs* from *how the model
executes*. The difference is where that separation is enforced.

## Recommended Reading Order

1. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/README.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/README.md" data-code-line="1"><code>README.md</code></a> for composition and terminology.
2. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/proxy.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/proxy.md" data-code-line="1"><code>proxy.md</code></a> and <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/inferencepool.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/inferencepool.md" data-code-line="1"><code>inferencepool.md</code></a> for the deployment and discovery contract.
3. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/epp.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/epp.md" data-code-line="1"><code>epp.md</code></a> and <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/request-handling.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/request-handling.md" data-code-line="1"><code>request-handling.md</code></a> for the request lifecycle.
4. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/scheduling.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/scheduling.md" data-code-line="1"><code>scheduling.md</code></a> for Filter → Score → Pick.
5. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/flow-control.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/flow-control.md" data-code-line="1"><code>flow-control.md</code></a> for admission and queuing.
6. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/configuration.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/configuration.md" data-code-line="1"><code>configuration.md</code></a> to see how the graph is wired.
7. <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/datalayer.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/datalayer.md" data-code-line="1"><code>datalayer.md</code></a>, <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/latency-predictor.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/latency-predictor.md" data-code-line="1"><code>latency-predictor.md</code></a>, and <a class="code-link" href="../../../../external-repos/llm-d/docs/architecture/router/ipp.md#L1" data-code-repo="llm-d-490eca156700" data-code-path="docs/architecture/router/ipp.md" data-code-line="1"><code>ipp.md</code></a> for the optional signal and payload layers.
8. Only then read the `llm-d-router` implementation repository.

**One thing to remember:** llm-d's router is a *split control plane* — a
production proxy moves bytes, while the EPP decides which endpoint and which
request should go next.
