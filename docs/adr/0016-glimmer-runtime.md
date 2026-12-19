# 0016. Separate the stock worker runtime from the snapshot base

- Status: accepted
- Date: 2026-12-19
- Supersedes the shared default in [ADR 0003](0003-tested-default-revision-instead-of-a-hard-pin.md)

## Context

The v0.6.0 worker recognizes the Muse Glimmer architecture. Loading the
Glimmer 1.5 30B NVFP4 file fails on llama.cpp v0.4.1 with
`unknown pre-tokenizer type: 'inkling2'`. The common worker tests, bundle
hashes and fake transports can all pass without exercising that path.
The Gemma snapshot patch and the historical benchmarks depend on v0.4.1.

## Decision

Stock Linux and Metal builds use upstream llama.cpp tag `b13102`, commit
`7ec7912a93d09252f9ff24029c2a17e41201384a`. Builds with `--patch` keep
`v0.4.1`, commit `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`.
The base builder verifies both tags. An explicit `--revision` takes priority.

Run a vocabulary-only test against the actual linked libraries in CPU and
Metal release builds. Its six-token fixture exercises the architecture,
pre-tokenizer and whole-piece lookup without downloading weights. CUDA
release builders have link stubs only. Check CUDA on a driver-equipped host
with `--check-glimmer` and an actual model before a local rollout.

## Consequences

`tested_revision` still identifies the historical measurement base.
The stock worker warns that old numbers can move. Changing the runtime
invalidates runtime-bound calibration and prepared caches. Regenerate
calibration for a new runtime. The snapshot patch, zero-output contract,
model-specific readout and API schema are unchanged.

A vocabulary check cannot establish full-model numerical parity, GPU
compatibility, latency or accuracy. Full-model runs remain separate.
