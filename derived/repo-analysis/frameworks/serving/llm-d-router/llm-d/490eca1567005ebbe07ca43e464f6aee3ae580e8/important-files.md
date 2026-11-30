---
kind: repository-analysis
repository_id: github:llm-d/llm-d@490eca1567005ebbe07ca43e464f6aee3ae580e8
commit: 490eca1567005ebbe07ca43e464f6aee3ae580e8
source_record: raw/frameworks/serving/llm-d-router/llm-d-codebase--github-490eca156700.md
generated: 2026-11-27
---

# llm-d Codebase Important Files

## Evidence Map

| Docs page | Finding | File | Symbol | Start | End |
|---|---|---|---:|---:|---:|
| `docs/frameworks/serving/llm-d-router/index.md` | router-composition | `docs/architecture/router/README.md` | Router composition | 14 | 42 |
| `docs/frameworks/serving/llm-d-router/index.md` | epp-request-flow | `docs/architecture/router/epp.md` | EPP request flow | 33 | 42 |
| `docs/frameworks/serving/llm-d-router/index.md` | inferencepool-discovery | `docs/architecture/router/inferencepool.md` | Endpoint discovery | 23 | 37 |
| `docs/frameworks/serving/llm-d-router/index.md` | request-handling-pipeline | `docs/architecture/router/request-handling.md` | Parser, DataProducer, Admitter | 48 | 64 |
| `docs/frameworks/serving/llm-d-router/index.md` | flow-control-dispatch | `docs/architecture/router/flow-control.md` | Dispatch lifecycle | 256 | 295 |
| `docs/frameworks/serving/llm-d-router/index.md` | scheduling-pipeline | `docs/architecture/router/scheduling.md` | Filter-Score-Pick | 9 | 42 |
| `docs/frameworks/serving/llm-d-router/index.md` | configuration-graph | `docs/architecture/router/configuration.md` | Plugin graph | 39 | 57 |
| `docs/frameworks/serving/llm-d-router/index.md` | data-layer-lifecycle | `docs/architecture/router/datalayer.md` | Source-extract-attribute | 38 | 75 |
| `docs/frameworks/serving/llm-d-router/index.md` | latency-predictor-architecture | `docs/architecture/router/latency-predictor.md` | Predictor architecture | 18 | 49 |
| `docs/frameworks/serving/llm-d-router/index.md` | proxy-modes | `docs/architecture/router/proxy.md` | Standalone and Gateway | 16 | 26 |
| `docs/frameworks/serving/llm-d-router/index.md` | ipp-pool-routing | `docs/architecture/router/ipp.md` | IPP vs EPP scope | 18 | 24 |

## Request Round-Trip Evidence

The documented round trip follows one OpenAI-compatible request through the
Gateway Mode path:

1. Entry and pool selection — `ipp-pool-routing`.
2. Admission and queuing — `flow-control-dispatch`.
3. Parsing and per-request preparation — `request-handling-pipeline`.
4. Endpoint selection — `scheduling-pipeline`.
5. Proxy forwarding and response return — `proxy-modes`.
6. Asynchronous state used by selection — `data-layer-lifecycle`.
7. Optional latency-aware filtering and scoring — `latency-predictor-architecture`.

## Reproduction Commands

Record exact read-only search or counting commands here when the docs make
quantitative codebase claims.
