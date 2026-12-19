# 0014. Share a Rust engine between the library and server

Accepted

## Context

A Rust host needs local decisions without an HTTP or Python dependency.
Native model failures must remain isolated from the host. Repeated requests
can have a constant question and varying state. ADR 0002 shares only state
within a request.

## Decision

Keep one supervised JSONL worker per engine. The library owns validation,
compilation, admission, worker lifetime, mapping and diagnostics. HTTP is
an optional adapter. Retain Python as an independent contract oracle.

Keep ordinary v1 prompts unchanged. Offer a separate, versioned rubric-first
compiler to callers who explicitly prepare one question. Only a worker
advertising rubric-prefix-v1 may retain a prefix across calls. Check the
token boundary against every rendered prompt, isolate the slot by owner
and handle, trim all suffix tokens and discard the child on ambiguity.
Bind handles to one engine generation. Disable the extension with a v1
calibration table because changing prompt order can change probabilities.

## Consequences

Users can keep existing bundles for ordinary requests. Prepared execution
requires a compatible worker and separate validation of the new prompt.
Eviction costs another prefill. No GPU or model is needed to build the crate.
