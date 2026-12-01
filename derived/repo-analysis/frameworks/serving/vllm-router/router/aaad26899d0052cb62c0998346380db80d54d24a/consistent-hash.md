---
kind: repository-analysis
repository_id: github:vllm-project/router@aaad26899d0052cb62c0998346380db80d54d24a
commit: aaad26899d0052cb62c0998346380db80d54d24a
source_record: raw/frameworks/serving/vllm-router/router-codebase--github-aaad26899d00.md
generated: 2026-11-30
---

# vLLM Router Consistent Hash Evidence

## Reader Contract

Serving engineers familiar with HTTP inference can use this note to find
where a session identifier becomes a worker URL and when it moves. A key
selects the next worker point on a ring. Startup creates the policy,
requests construct or reuse the ring from current candidates, and the worker
owns inference and KV state. The worked example uses regular buffered HTTP
chat with no program scheduling or data-parallel dispatch. Evidence is static
and independent of accelerator type.

## Required Code Evidence

| Docs page | Finding | File | Symbol | Start | End |
|---|---|---|---|---:|---:|
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | header-order | `src/policies/hash_key.rs` | `SESSION_HEADER_NAMES` | 12 | 20 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | key-precedence | `src/policies/hash_key.rs` | `extract_hash_key` | 31 | 54 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | header-key | `src/policies/hash_key.rs` | `extract_hash_key_from_headers` | 121 | 135 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | body-key | `src/policies/hash_key.rs` | `extract_hash_key_from_body` | 137 | 172 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | text-scan | `src/policies/hash_key.rs` | `extract_field_value` | 243 | 288 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | request-id | `src/middleware.rs` | `RequestIdLayer request handling` | 101 | 134 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | chat-text | `src/protocols/spec.rs` | `ChatCompletionRequest::extract_text_for_routing` | 676 | 684 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | policy-factory | `src/policies/factory.rs` | `PolicyFactory::create_from_config` | 68 | 72 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | ring-state | `src/policies/consistent_hash.rs` | `ConsistentHashPolicy` | 20 | 40 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | ring-build | `src/policies/consistent_hash.rs` | `update_hash_ring` | 245 | 277 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | ring-hash | `src/policies/consistent_hash.rs` | `fbi_hash` | 229 | 243 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | ring-lookup | `src/policies/consistent_hash.rs` | `find_worker_by_hash` | 286 | 311 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | available-pool | `src/routers/http/router.rs` | `available_workers` | 1382 | 1391 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | policy-selection | `src/policies/consistent_hash.rs` | `select_worker_with_headers` | 327 | 379 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | resolve-url | `src/policies/consistent_hash.rs` | `URL-to-index resolution` | 381 | 394 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | healthy-fallback | `src/policies/consistent_hash.rs` | `Final worker eligibility and fallback` | 401 | 451 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | chat-entry | `src/server.rs` | `v1_chat_completions` | 260 | 270 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | chat-route | `src/routers/http/router.rs` | `Router::route_chat` | 2849 | 2857 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | routing-text | `src/routers/http/router.rs` | `Routing text preparation` | 1561 | 1568 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | fresh-attempt | `src/routers/http/router.rs` | `Retry attempt candidate selection` | 1599 | 1618 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | policy-headers | `src/routers/http/router.rs` | `headers_to_request_headers` | 1360 | 1373 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | selected-worker | `src/routers/http/router.rs` | `Worker index to worker handle` | 1435 | 1448 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | typed-dispatch | `src/routers/http/router.rs` | `Selection to dispatch` | 1715 | 1771 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-target | `src/routers/http/router.rs` | `HTTP JSON request construction` | 2026 | 2037 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-send | `src/routers/http/router.rs` | `Worker HTTP call` | 2065 | 2094 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-forward-headers | `src/routers/http/router.rs` | `sanitized request headers` | 2040 | 2052 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-client-prepare | `src/otel_http.rs` | `send_client_request` | 106 | 114 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-client-send | `src/otel_http.rs` | `PreparedClientRequest::send` | 21 | 29 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | http-return | `src/routers/http/router.rs` | `Buffered HTTP response` | 2097 | 2127 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | worker-outcome | `src/routers/http/router.rs` | `Worker outcome and retry predicate` | 1773 | 1788 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | client-return | `src/routers/http/router.rs` | `Final response` | 1796 | 1808 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | stage-policies | `src/routers/factory.rs` | `RouterFactory::create_vllm_pd_router` | 69 | 84 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | pd-inputs | `src/routers/http/vllm_pd_router.rs` | `VllmPDRouter::admit_pair_with_tokens` | 1138 | 1147 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | pd-admission | `src/routers/http/pd_router.rs` | `Independent stage selection` | 118 | 151 |
| `docs/frameworks/serving/vllm-router/consistent-hash.md` | pd-policy | `src/routers/http/pd_router.rs` | `Projected stage policy call` | 365 | 369 |

## Request Round-Trip Evidence

1. The handler authorizes typed chat and invokes the regular route
   (chat-entry, chat-route).
2. The attempt resolves available workers and converts inputs for the policy
   (routing-text, fresh-attempt, available-pool, policy-headers).
3. The policy derives the header key, refreshes membership, finds the next
   virtual point, and resolves its owner (key-precedence, header-key,
   policy-selection, ring-build, ring-lookup, resolve-url, healthy-fallback).
4. The router maps the returned index to a worker and sends its JSON request
   (selected-worker, typed-dispatch, http-target, http-forward-headers,
   http-send, http-client-prepare, http-client-send).
5. The worker response becomes a buffered router response and feeds worker
   outcome tracking before the final result is returned
   (http-return, worker-outcome, client-return).
