---
title: "vLLM Router: Consistent Hash Routing"
summary: "How vLLM Router maps request identities onto worker URLs and how chat inputs, failures, and replica changes affect affinity."
layout: default
confidence: medium
sources:
  - raw/frameworks/serving/vllm-router/router-codebase--github-aaad26899d00.md
  - derived/repo-analysis/frameworks/serving/vllm-router/router/aaad26899d0052cb62c0998346380db80d54d24a/consistent-hash.md
updated: 2026-12-01
code_links: strict
code_evidence: strict
---

# vLLM Router: Consistent Hash Routing

**Evidence** [vllm-project/router](https://github.com/vllm-project/router)
at `aaad26899d0052cb62c0998346380db80d54d24a`. This is a static reading of the regular
HTTP path, with a comparison to prefill/decode routing. No router, worker,
accelerator, or deployment was run. The repository refresh found scoped
upstream changes, so this page uses the existing snapshot under the wiki's
14-day revision interval.

## What stays sticky

With `--policy consistent_hash`, a stable routing key and the same candidate
ring give repeated requests the same worker URL. This can save prefill work
when consecutive turns share a prefix and the selected vLLM worker still
holds its key-value (KV) cache blocks. The selector uses a request key and
worker URLs. Cache residency and queue depth play no part in its decision,
so distinct keys can spread across workers while one busy key stays on one
worker. The client continues to send the conversation history.

## One HTTP chat request

The [regular request sequence](index.md#one-request-end-to-end) shows the
client, router, and worker round trip. Here the selected branch is a
non-streaming `POST /v1/chat/completions` against regular HTTP workers with
`X-Session-ID: conv-42`, program scheduling disabled, and ordinary
non-data-parallel dispatch.

![Four lanes for the client, HTTP router, consistent hash policy, and worker. The policy returns an index inside the router process before the HTTP POST.](assets/consistent-hash-request-path.png){:src="../assets/consistent-hash-request-path.png"}

*Figure 1. Regular HTTP chat flow synthesized from Router `aaad26899d00`.
Read from top to bottom. Step 3 returns an index within the router process.
Step 4 sends the request across the network. A retry starts selection again
with the current available pool.* [Editable Draw.io source](assets/consistent-hash-request-path.drawio){:href="../assets/consistent-hash-request-path.drawio"}

1. <a class="code-link" href="../../../../external-repos/router/src/server.rs#L260" data-code-repo="router-aaad26899d00" data-code-path="src/server.rs" data-code-line="260" data-code-end-line="270"><code>v1_chat_completions</code></a>
   authorizes the typed request and passes the body and headers to
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2849" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2849" data-code-end-line="2857"><code>Router::route_chat</code></a>.
2. The router's <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1561" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1561" data-code-end-line="1568"><code>Routing text preparation</code></a>
   uses the typed chat routing text. On each attempt it
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1599" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1599" data-code-end-line="1618"><code>Retry attempt candidate selection</code></a>
   reads the available pool. Its
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1360" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1360" data-code-end-line="1373"><code>headers_to_request_headers</code></a>
   lowercases header names and keeps values convertible to strings.
3. The hash policy selects the successor for `header:x-session-id:conv-42`.
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1435" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1435" data-code-end-line="1448"><code>Worker index to worker handle</code></a>
   resolves the returned index against the same candidate slice. The
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1715" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1715" data-code-end-line="1771"><code>Selection to dispatch</code></a>
   passes the selected worker URL to HTTP dispatch. An empty selection
   returns HTTP 503 for that attempt.
4. The HTTP path <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2026" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2026" data-code-end-line="2037"><code>HTTP JSON request construction</code></a>
   appends the chat route to the worker URL and
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2065" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2065" data-code-end-line="2094"><code>Worker HTTP call</code></a>
   sends the JSON request. The worker returns an HTTP response.
5. The router <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2097" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2097" data-code-end-line="2127"><code>Buffered HTTP response</code></a>
   buffers the response bytes and returns them with the upstream status and
   preserved headers. The <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1773" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1773" data-code-end-line="1788"><code>Worker outcome and retry predicate</code></a>
   records the worker outcome and allows retryable responses to trigger a
   fresh attempt. The same worker can win again while it remains available.
   <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1796" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1796" data-code-end-line="1808"><code>Final response</code></a>
   returns the final attempt's response to the chat handler.

The [selection](#inside-step-3-worker-selection) and
[HTTP dispatch](#inside-step-4-http-dispatch) diagrams expand steps 3 and 4.

## Inside step 3: Worker selection

The hash policy takes the ordered candidate slice, normalized headers, and
typed chat routing text. The ring and request hash determine a worker URL.
Resolving that URL against the supplied slice gives the index the HTTP
router can use.

![Worker selection flow. Candidate URLs feed the ring while request inputs feed the key hash. The successor lookup returns a worker URL, which resolves to an eligible index.](assets/consistent-hash-worker-selection.png){:src="../assets/consistent-hash-worker-selection.png"}

*Figure 2. Worker selection synthesized from Router `aaad26899d00`.
Follow both inputs into the successor lookup. The example uses made-up
ring coordinates to show lookup and wraparound.*
[Editable Draw.io source](assets/consistent-hash-worker-selection.drawio){:href="../assets/consistent-hash-worker-selection.drawio"}

### Which key reaches the ring?

| Priority | Input to the policy | Key |
|---|---|---|
| 1 | First nonempty header in this order: `x-session-id`, `x-user-id`, `x-tenant-id`, `x-correlation-id`, `x-request-id`, `x-trace-id` | `header:<name>:<value>` |
| 2 | If the supplied text contains a recognized body field, try `session_params.session_id`, `user`, `session_id`, then `user_id` | `session:<value>` or `user:<value>` |
| 3 | Otherwise use the supplied routing text, or an empty string when absent | `request:<text>` up to 100 UTF-8 bytes, otherwise `request_hash:<16-digit hex hash>` |

The precedence comes from <a class="code-link" href="../../../../external-repos/router/src/policies/hash_key.rs#L12" data-code-repo="router-aaad26899d00" data-code-path="src/policies/hash_key.rs" data-code-line="12" data-code-end-line="20"><code>SESSION_HEADER_NAMES</code></a>,
<a class="code-link" href="../../../../external-repos/router/src/policies/hash_key.rs#L31" data-code-repo="router-aaad26899d00" data-code-path="src/policies/hash_key.rs" data-code-line="31" data-code-end-line="54"><code>extract_hash_key</code></a>,
<a class="code-link" href="../../../../external-repos/router/src/policies/hash_key.rs#L121" data-code-repo="router-aaad26899d00" data-code-path="src/policies/hash_key.rs" data-code-line="121" data-code-end-line="135"><code>extract_hash_key_from_headers</code></a>, and
<a class="code-link" href="../../../../external-repos/router/src/policies/hash_key.rs#L137" data-code-repo="router-aaad26899d00" data-code-path="src/policies/hash_key.rs" data-code-line="137" data-code-end-line="172"><code>extract_hash_key_from_body</code></a>.
The body helper uses <a class="code-link" href="../../../../external-repos/router/src/policies/hash_key.rs#L243" data-code-repo="router-aaad26899d00" data-code-path="src/policies/hash_key.rs" data-code-line="243" data-code-end-line="288"><code>extract_field_value</code></a>
to scan JSON-like text. Reusing the same value under a different header name
changes the key. A caller-supplied per-request ID also wins over body fields
when higher-priority headers are absent. The router's
<a class="code-link" href="../../../../external-repos/router/src/middleware.rs#L101" data-code-repo="router-aaad26899d00" data-code-path="src/middleware.rs" data-code-line="101" data-code-end-line="134"><code>RequestIdLayer request handling</code></a>
stores its generated ID in request extensions and sets a response header,
leaving the inbound headers used for hashing intact.

The regular typed chat path supplies the result of
<a class="code-link" href="../../../../external-repos/router/src/protocols/spec.rs#L676" data-code-repo="router-aaad26899d00" data-code-path="src/protocols/spec.rs" data-code-line="676" data-code-end-line="684"><code>ChatCompletionRequest::extract_text_for_routing</code></a>.
For an ordinary identifier such as `conv-42`, a body-only
`session_params.session_id` becomes `request:conv-42`, whereas the same
value in `X-Session-ID` becomes `header:x-session-id:conv-42`.
With neither an eligible header nor a usable nested session ID, typed chat
passes empty text and hashes the literal key `request:`. Different prompts
and top-level `user` values therefore converge on one worker in a stable
pool. The table's body-field rules apply when the caller supplies
JSON-like text containing those fields.

### How membership changes placement

The <a class="code-link" href="../../../../external-repos/router/src/policies/factory.rs#L68" data-code-repo="router-aaad26899d00" data-code-path="src/policies/factory.rs" data-code-line="68" data-code-end-line="72"><code>PolicyFactory::create_from_config</code></a>
constructs an empty policy and ignores the configured `virtual_nodes` value.
The implementation has <a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L20" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="20" data-code-end-line="40"><code>ConsistentHashPolicy</code></a>
with a fixed 160 virtual points attempted per worker URL. The policy
<a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L245" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="245" data-code-end-line="277"><code>update_hash_ring</code></a>
compares the ordered list of candidate URLs with the previous list. On a
change it rebuilds the sorted map, hashing `<worker-url>:<point-index>`
for indices 0 through 159. A hash collision replaces the earlier map entry.
The point and request-key hash,
<a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L229" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="229" data-code-end-line="243"><code>fbi_hash</code></a>,
runs FurcHash at a fixed modulus of 2²³ − 1 and hashes that result's
little-endian bytes into a 64-bit coordinate with MurmurHash64A.

The lookup <a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L286" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="286" data-code-end-line="311"><code>find_worker_by_hash</code></a>
chooses the first point at or above the request hash, wrapping to the smallest
point if necessary. For example, with illustrative points 20 for A, 60 for B,
and 90 for A, key 45 goes to B and key 95 wraps to A. If C adds point 50,
key 45 moves to C and key 95 stays on A. In the absence of collisions, adding
or removing a worker changes ownership only over the intervals captured or
released by that worker's points. A URL replacement acts as removal plus
addition. The policy stores ring topology per instance, so routers need an
equivalent candidate ring to route the same key to the same URL.

The regular router <a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L1382" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="1382" data-code-end-line="1391"><code>available_workers</code></a>
filters candidates before the policy runs. When a worker becomes unavailable,
the next selection that sees the changed list rebuilds the ring without that
URL. Inside the policy, <a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L327" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="327" data-code-end-line="379"><code>select_worker_with_headers</code></a>
returns no index when there are no healthy, circuit-eligible workers and
uses the first eligible index if the ring lookup returns no URL.
<a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L381" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="381" data-code-end-line="394"><code>URL-to-index resolution</code></a>
matches a data-parallel pseudo-worker by its full `base@rank` URL.
<a class="code-link" href="../../../../external-repos/router/src/policies/consistent_hash.rs#L401" data-code-repo="router-aaad26899d00" data-code-path="src/policies/consistent_hash.rs" data-code-line="401" data-code-end-line="451"><code>Final worker eligibility and fallback</code></a>
checks the chosen worker again and falls back to the first eligible index
when the target is missing or unavailable at that point. That fallback
uses candidate order. The ring and its last URL list are published under
separate locks, so concurrent calls with differing candidate lists can
observe a ring built for a different list before URL resolution.

## Inside step 4: HTTP dispatch

The router resolves `available[idx]` to a worker handle and passes its URL
to `send_typed_request`. For this chat request, the builder appends
`/v1/chat/completions` to the worker URL and serializes the typed body as
JSON. It then attaches
<a class="code-link" href="../../../../external-repos/router/src/routers/http/router.rs#L2040" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/router.rs" data-code-line="2040" data-code-end-line="2052"><code>sanitized request headers</code></a>.

![HTTP dispatch flow from the selected index to the worker handle, JSON POST builder, trace preparation, and the reqwest send call that reaches the worker.](assets/consistent-hash-http-dispatch.png){:src="../assets/consistent-hash-http-dispatch.png"}

*Figure 3. HTTP dispatch synthesized from Router `aaad26899d00`. Follow
the upper row left to right, then the lower row right to left. The worker
URL becomes the outbound endpoint and the typed chat body becomes JSON.*
[Editable Draw.io source](assets/consistent-hash-http-dispatch.drawio){:href="../assets/consistent-hash-http-dispatch.drawio"}

<a class="code-link" href="../../../../external-repos/router/src/otel_http.rs#L106" data-code-repo="router-aaad26899d00" data-code-path="src/otel_http.rs" data-code-line="106" data-code-end-line="114"><code>send_client_request</code></a>
prepares tracing and calls
<a class="code-link" href="../../../../external-repos/router/src/otel_http.rs#L21" data-code-repo="router-aaad26899d00" data-code-path="src/otel_http.rs" data-code-line="21" data-code-end-line="29"><code>PreparedClientRequest::send</code></a>.
Its `request.send().await` is where reqwest executes the outbound HTTP
request.

## Prefill/decode routing

The vLLM prefill/decode (P/D) router
<a class="code-link" href="../../../../external-repos/router/src/routers/factory.rs#L69" data-code-repo="router-aaad26899d00" data-code-path="src/routers/factory.rs" data-code-line="69" data-code-end-line="84"><code>RouterFactory::create_vllm_pd_router</code></a>
creates separate policy objects for the two stages. Each inherits the main
policy unless its own flag overrides it.
<a class="code-link" href="../../../../external-repos/router/src/routers/http/vllm_pd_router.rs#L1138" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/vllm_pd_router.rs" data-code-line="1138" data-code-end-line="1147"><code>VllmPDRouter::admit_pair_with_tokens</code></a>
can serialize the request body for text-reading policies and passes policy
headers on paths that enable forwarding. This gives body-field extraction
different inputs from regular typed chat.
<a class="code-link" href="../../../../external-repos/router/src/routers/http/pd_router.rs#L118" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/pd_router.rs" data-code-line="118" data-code-end-line="151"><code>Independent stage selection</code></a>
selects from the eligible pool for each stage. The
<a class="code-link" href="../../../../external-repos/router/src/routers/http/pd_router.rs#L365" data-code-repo="router-aaad26899d00" data-code-path="src/routers/http/pd_router.rs" data-code-line="365" data-code-end-line="369"><code>Projected stage policy call</code></a>
passes that stage's candidates and routing inputs to the policy. A session
can therefore have separate prefill and decode owners, with a ring membership
change affecting either stage independently. The
[router overview](index.md#prefilldecode-round-trip) covers the subsequent KV
handoff, and [data-parallel-aware routing](dp-aware-routing.md) covers rank
identity and dispatch.
