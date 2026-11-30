---
kind: repository-source
provider: github
clone_url: https://github.com/llm-d/llm-d.git
repository_url: https://github.com/llm-d/llm-d
local_checkout: external-repos/llm-d/
commit: 490eca1567005ebbe07ca43e464f6aee3ae580e8
ref: main
inspected: 2026-11-27
checkout_state: clean
---

# llm-d Codebase Source Record

## Reading Scope

- llm-d Router architecture as documented in the umbrella repository: proxy, EPP, InferencePool, request handling, flow control, scheduling, data layer, configuration, latency predictor, and IPP.

## Important Entry Files

- `docs/architecture/router/README.md` — Router composition and terminology
- `docs/architecture/router/epp.md` — EPP request flow and pluggable components
- `docs/architecture/router/scheduling.md` — Filter-Score-Pick scheduler and disaggregation profiles
- `docs/architecture/router/flow-control.md` — Priority-fairness-ordering dispatch and saturation gating
- `docs/architecture/router/request-handling.md` — Parser, data producer, admitter lifecycle
- `docs/architecture/router/inferencepool.md` — Selector-based endpoint discovery and gateway wiring
- `docs/architecture/router/proxy.md` — Standalone and Gateway deployment modes
- `docs/architecture/router/configuration.md` — EndpointPickerConfig plugin graph
- `docs/architecture/router/datalayer.md` — Source-extract-attribute telemetry lifecycle
- `docs/architecture/router/latency-predictor.md` — Predicted TTFT/TPOT scheduling sidecar
- `docs/architecture/router/ipp.md` — Pool-level payload processing

## Limitations

- The llm-d/llm-d umbrella repository documents the router architecture; the EPP implementation code lives in the separate llm-d-router repository and was not read here.
