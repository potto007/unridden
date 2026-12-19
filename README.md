# Unridden

![Unridden: a free elephant stepping forward, drawn from flowing cyan decision signals. Intelligence in Motion.](docs/images/unridden-intelligence-in-motion.png)

**Rapid, System One-inspired decisions from local models, with zero generated
tokens.** Unridden reads final-position logits to answer structured questions.
You supply a `state` and a named map of questions; the service returns one
typed answer per question: a Choice, a Score, or a Noul (true/false
probability). In the corrected 26B Tetris simulation, single-move controller
decisions had 46–49 ms median compute time across four games on an RTX 5090.
That includes controller work and is not a general API latency claim. See the
[measured results](#measured-results) for outcomes and limits.

**Watch the Tetris demo:** [recorded simulator runs on YouTube](https://youtu.be/2_xU7iGI7xI). [Explore all twelve corrected games](https://ottoops.com/unridden/).

It is not a chat model, not a text generator, and not a drop-in replacement for
a hosted service. It runs one llama.cpp child process on your own machine,
answers one request at a time, and never samples or appends a token.

**Rust integration.** [Link the library or run the standalone server](docs/rust.md).
The same Rust engine serves embedded callers and HTTP. The guide covers
prepared rubrics, snapshot profiles, the context gateway and migration
checks against Python.

## Why Unridden

Jonathan Haidt describes the mind as a rider on an elephant: the elephant is the
fast, automatic part that actually moves, and the rider is the conscious
narrator who explains afterwards where they were going (The Happiness
Hypothesis, 2006, reused in The Righteous Mind). The elephant is roughly what
Kahneman calls System 1. This API reads the decision straight off the model's
final-position logits and never lets it narrate: no explanation, no
after-the-fact story, zero generated tokens. The name is a label for that design
choice, not a claim about how the model works inside.

## The three question types

A request names the model, one state (a string or any JSON value), and up to 32
questions. Question ids are yours; they are correlation metadata and never reach
the prompt.

```json
{
  "model": "local-gemma-unridden-v1",
  "state": {"message": "The card was charged twice"},
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Choose the best route",
      "criteria": {"billing": null, "technical": "A software defect"}
    },
    "severity": {
      "type": "score",
      "instructions": null,
      "criteria": ["low", "medium", "high"]
    },
    "duplicate": {
      "type": "noul",
      "instructions": "The state describes a duplicate charge"
    }
  }
}
```

The response carries one answer per question id. Choice returns the argmax
option and the full distribution. Score returns the zero-based expected value
`sum(i * p_i)`, so label probabilities `[0.2, 0.3, 0.5]` give `1.3`. Noul returns
only `P(true)`.

```json
{
  "model": "local-gemma-unridden-v1",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.8, "technical": 0.2},
      "confidence": 0.8
    },
    "severity": {
      "type": "score",
      "score": 1.3,
      "legend": {"0": "low", "1": "medium", "2": "high"},
      "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
      "confidence": 0.5
    },
    "duplicate": {"type": "noul", "noul": 0.9}
  },
  "usage": {"input_tokens": 384, "output_tokens": 0}
}
```

Limits: Choice takes 2 to 255 options at the wire boundary and is then rejected
above the backend's validated label capacity (26); Score takes 2 to 10 levels;
Noul needs instructions or a true/false rubric. `output_tokens` is always 0.

## How it works

![A request is compiled into one prompt per question, the worker prefills it and reads the last-position logits at the A, B, C label tokens only, and a softmax over those labels becomes a Choice, Score or Noul answer](docs/images/decision-readout.svg)

Each question is compiled into its own prompt from the state plus that
question's own instructions and criteria, with its options labelled `A`, `B`,
`C` and so on. The worker prefills that prompt and reads the final-position
logits at the validated single-token label ids, then softmaxes over those labels
only. There is no sampler, no answer token, no autoregressive loop. The label
alphabet is A to Z, which caps a question at 26 options, and the default context
is 2048 tokens (`--context`).

A question never sees its siblings, so anything a question depends on must be in
the state or in that question's own instructions. Within one request the text
every question shares (the system instruction and the state) is prefilled once:
the first question prefills its whole prompt, and each later question trims the
context back to the shared prefix and prefills only its own remainder. The split
point is computed from the question's own prompt alone and the prefix is reused
only on exact token equality, so a question is computed identically alone,
reordered, or beside any siblings. The ordinary worker does not cache between
requests; the experimental application gateway manages cross-request snapshots.

Questions are still evaluated one at a time by default; the request is not a
single combined forward pass. See
[docs/adr/0002](docs/adr/0002-share-state-prefix-within-a-request.md)
for why, and for the cost of the alternative. An opt-in worker mode
(`--batched`) does evaluate a request's questions in one batched decode, which
is faster and gives up that sibling independence:
[docs/adr/0004](docs/adr/0004-optional-batched-question-evaluation.md)
and [docs/results/batched-mode.md](docs/results/batched-mode.md).

Unridden always reads the full depth of the model. An earlier proof of concept
exited at block 18 of 30 with a head trained for one three-class task, and fell
back to a full pass below a confidence threshold. It was set aside for the
general API ([ADR 0001](docs/adr/0001-full-depth-label-readout-in-an-owned-child.md));
the [whitepaper](docs/whitepaper.md) has the numbers.

![Early-exit cascade from the earlier proof of concept, not part of unridden: blocks 1 to 18 and a trained head answer when the top probability is at least 0.71, otherwise a full-depth pass reads the label logits](docs/images/early-exit-cascade.svg)

## Requirements

- An NVIDIA GPU, an Apple Silicon Mac, or CPU if you are patient. The quick
  start uses the smaller **Gemma 4 E4B** (5.13 GB download). GPU memory also
  needs room for KV and compute buffers; a minimum E4B GPU size has not been
  qualified. The larger **26B-A4B** needs about 18 GiB free at the default
  2048-token context.
- Linux on x86_64, glibc 2.39 or newer (Ubuntu 24.04 and later), or macOS 14.0
  or newer on Apple Silicon. WSL2 counts; native Windows, Intel Macs and
  Rosetta do not. The Linux bundles are built on Ubuntu 24.04, so glibc 2.39 is
  the floor for them; a source build only needs a toolchain that can compile
  llama.cpp.
- On a Mac, the model shares unified memory with everything else. With
  `--gpu` at the default 2048-token context, the worker's resident memory was
  about 5.5 GB for E4B and 17.7 GB for 26B-A4B on a 48 GB M4 Pro, so leave
  roughly 6 GiB and 18 GiB free. Those are estimates from one machine, not
  tested minimums
  ([ADR 0013](docs/adr/0013-macos-arm64-metal-worker-bundle.md),
  [results](docs/results/macos-arm64-metal.md)). The `/v2` snapshot worker
  runs on Linux only; a gateway on a Mac needs a snapshot backend on a Linux
  machine.
- Python 3.12 or newer, Git, and uv for the commands below. A source build also
  needs CMake, a C++ toolchain
  and, for an NVIDIA GPU, the CUDA toolkit; on a Mac it builds with `--metal`
  instead of `--cuda` and needs no CUDA toolkit.
  The build script fetches llama.cpp `b13102` for the stock worker and
  `v0.4.1` for the patched snapshot worker.
- For the prebuilt `cuda13` bundle, an NVIDIA driver of 580.65 or newer; for
  `cuda12`, 525.60 or newer. The bundle carries its own `libcudart`,
  `libcublas` and `libcublasLt`, so no CUDA toolkit is needed to run it. The
  one system library every Linux bundle needs is OpenMP's `libgomp.so.1`
  (`libgomp1` on Debian and Ubuntu, `libgomp` on Fedora), which a desktop
  install already has and a minimal container may not. The `metal` bundle
  needs nothing outside itself and macOS.
- About 5.13 GB of disk for the E4B GGUF, or 17 GB for 26B-A4B, downloaded
  separately under the model's licence terms. The v0.5.0 worker download is a
  further ~630 MB for `cuda13`, ~790 MB for `cuda12`, and under 5 MB for `cpu`
  or `metal`; leave additional room for the unpacked runtime.

## Quick start

Start with **Gemma 4 E4B**: a 5.13 GB download and the released v0.5.0 worker,
with no compiler needed. See the [matched model comparison](docs/results/gemma4-e4b-vs-26b-usecases.md)
for the measured speed and accuracy tradeoff. These commands run from the
repository root:

```bash
git clone https://github.com/OttoOps/unridden.git
cd unridden
```

```bash
# 1. Install. Needs Python 3.12+ and uv.
uv sync

# 2. Download a prebuilt worker. Picks metal on an Apple Silicon Mac, and
#    cuda13, cuda12 or cpu from your NVIDIA driver on Linux, and says which;
#    --flavor overrides it. Checks SHA256SUMS and, when gh is installed, build
#    provenance (--require-attestation requires both).
uv run python -m unridden.api.cli worker fetch --version 0.5.0 --output build/api-worker

# 3. Download E4B into models/ (5.13 GB, Apache-2.0, not gated).
uv run --with huggingface_hub hf download unsloth/gemma-4-E4B-it-GGUF \
  gemma-4-E4B-it-UD-Q4_K_XL.gguf --local-dir models

# 4. Answer the bundled hello request.
uv run python -m unridden.api.cli run \
  --model-path models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  --input unridden/examples/hello.json --output hello-answers.jsonl --gpu
```

For CPU, remove `--gpu` from `run` and `serve`; the worker download chooses a
CPU bundle when no compatible NVIDIA driver is detected. On a Mac, keep
`--gpu`: the `metal` bundle runs on the GPU only with that flag, and without it
the measured E4B requests took about three times as long. If the output file
already exists, choose a new name. The worker download and build commands also
need an output directory that does not already exist.

`hello.json` is a customer message ("I was charged twice for the same order")
with one question of each type: which team should handle it, how urgent it is,
and whether it reports a duplicate charge. `hello-answers.jsonl` contains the
three typed answers and `usage.output_tokens: 0`. Probabilities vary with the
model and build and are not calibrated; see [Limitations](#limitations).

To serve it over HTTP instead:

```bash
uv run python -m unridden.api.cli serve --gpu \
  --model-path models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  --host 127.0.0.1 --port 8090
```

In another terminal, after the server reports that startup is complete:

```bash
curl -s http://127.0.0.1:8090/health
curl -s -X POST http://127.0.0.1:8090/v1/decisions \
  -H 'content-type: application/json' --data @unridden/examples/hello.json
```

This is the `/v1` decision API: E4B needs only `--model-path`, with no snapshot
profile. For E4B's experimental `/v2` snapshots, use the
[E4B snapshot setup](docs/e4b-snapshots.md), which fetches the v0.5.0 snapshot
bundle. **Snapshots need Linux and an NVIDIA GPU; there is no snapshot worker
for macOS.** The `run` command evaluates `/v1` requests only.

### Automatic snapshots for applications

The experimental [application gateway](docs/context-harness.md) lets a client
send state and questions while it handles capture, reuse, expiry and safe
recovery. Use a persistent HTTP client with its normal cookie jar; no snapshot
bookkeeping is required. Advanced callers can capture, resume and release
contexts explicitly. Both policies use snapshots.

Once a compatible snapshot backend is healthy on the loopback model endpoint:

```bash
uv run python -m unridden.harness --backend-url http://127.0.0.1:8091 --port 8092
```

Applications then call the gateway on port 8092. The backend stays available on
its own loopback port. [Deployment and rollback](docs/gateway-deployment.md)
also cover remote HTTP and optional Unix sockets. There is no snapshot worker
for macOS, so a gateway on a Mac needs its backend on a Linux machine. See
[measured gateway overhead](docs/results/context-harness.md) and the
[Tetris integration](docs/results/tetris-demo.md#current-gateway-path).

### Use the larger 26B-A4B model

26B-A4B scored higher in the [matched use-case comparison](docs/results/gemma4-e4b-vs-26b-usecases.md).
To run it with the same prebuilt worker, download its GGUF and omit `--model-path`
(the API's default still points to 26B-A4B):

```bash
uv run --with huggingface_hub hf download unsloth/gemma-4-26B-A4B-it-GGUF \
  gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --local-dir models
uv run python -m unridden.api.cli run \
  --input unridden/examples/hello.json --output hello-26b-answers.jsonl --gpu
```

The recorded 26B-A4B hello run on an RTX 5090 takes about 11 seconds, nearly
all of it loading the model; this is not an E4B timing claim.

The container also defaults to **26B-A4B**. It carries the cuda13 worker and
expects that GGUF mounted at `/models`, plus the NVIDIA container toolkit and
a CUDA 13 driver:

```bash
docker run --gpus all -p 8090:8090 -v "$PWD/models:/models:ro" \
  ghcr.io/ottoops/unridden:latest-cuda13
```

The E4B commands override the model path. Both models use `ApiConfig`'s
worker (`build/api-worker/build/unridden-worker`) and manifest
(`build/api-worker/build.json`) defaults; the default model remains
`models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`. Pass `--worker`, `--manifest`
and `--model-path` to use another layout. `run` accepts one JSON object, a JSON
array, or JSONL, and `--diagnostics` adds the per-question readout described
below. The request's `model` field stays `local-gemma-unridden-v1` on either
GGUF; it names the API contract, not a model-selection switch.

A downloaded worker is verified exactly as a compiled one is. Startup re-hashes
the executable and each runtime file listed in its manifest, and refuses to
start on any mismatch. It also hashes the model, and refuses a different model
when you pin the hash with `--model-sha256` or load a `--calibration-table`,
which records the model it was fitted on. The download adds the `SHA256SUMS` check, and the
attestation check when `gh` is installed; a failed attestation is a warning
unless you pass `--require-attestation`. The download removes the compiler,
not a check. See
[ADR 0005](docs/adr/0005-relocatable-prebuilt-worker-bundles.md).

One caveat on the published binaries: apart from the
[macOS measurements](docs/results/macos-arm64-metal.md), which used the v0.5.0
`metal` and `cuda13` bundles, every Unridden GPU number in `docs/results/` was
measured on a native build for one GPU architecture; other systems' numbers
come from their own servers. The release bundles are built with
`GGML_NATIVE=OFF`, and the CUDA ones with
`CMAKE_CUDA_ARCHITECTURES=80;86;89;90;120`, a different compile, so a prebuilt
worker is not promised to reproduce those runs bit for bit. Measured for the 0.2.0 `cuda13` bundle on an RTX 5090: 10 of
1,286 suite answers differ from the native reference run and overall accuracy
is 0.928 against 0.931, which is the same band the batch-size and
llama.cpp-revision controls already showed. Answers stay deterministic per
configuration; they are not identical across configurations. Build from source
if you need the exact configuration the results pages describe.

### Build details

Building from source replaces step 2 and takes about ten minutes. It needs
Git, CMake, a C++ toolchain and, for `--cuda`, the CUDA toolkit.

```bash
# Replace 120 with your GPU's compute capability (120 is an RTX 5090; 89 is a
# 4090). Drop --cuda for CPU only.
uv run python scripts/unridden/build_base_runtime.py \
  --out build/llama-base --cuda --cuda-architectures 120
uv run python -m unridden.api.native.build \
  --base build/llama-base --output build/api-worker
```

`build_base_runtime.py` verifies the tag against its recorded commit and
writes the revision and library hashes to `build.json`. Stock builds use
`b13102` for the `inkling2` tokenizer in Muse Glimmer 1.5 GGUFs. The
`v0.6.0` worker bundles lack this tokenizer. Rebuild both stages above for
these files. Add `--check-glimmer` to the second command to exercise the
linked tokenizer without weights on a machine with the runtime dependencies.

Patched builds keep `v0.4.1`. The published Gemma measurements are tied to
that revision, so the stock worker reports `tested_revision: false` and
warns that the numbers may differ ([ADR 0016](docs/adr/0016-glimmer-runtime.md)).
`--revision <tag-or-sha>` overrides either default, `--llama-source <clone>`
reuses a local clone, and `--jobs` caps the compile. Without `--cuda-architectures`
llama.cpp builds every architecture it knows, which costs time and memory you
do not need to spend. `--no-native` drops `-march=native`, which is what the
published builds use and what you want if the result has to run anywhere but
this machine. A CUDA build also copies `libcudart`, `libcublas` and
`libcublasLt` in beside the backend so the result needs only a driver;
`--no-cuda-redist` skips that.

`unridden.api.native.build` compiles the worker against that runtime, runs the
worker's CPU unit test, copies the runtime libraries in beside the executable,
and records every input hash in its own `build.json`. The output directory must
not already exist; delete it to rebuild. No model is loaded and no GPU work
happens in either build step. At startup the service re-hashes the worker and
the runtime files listed in the manifest, and refuses to start if any differ.
It hashes the model too, and refuses a different model only when
`--model-sha256` pins it or a loaded calibration table was fitted on another.

Either route produces the same bundle, and it names no path outside itself:

```
build/api-worker/build.json                the manifest, schema 2
build/api-worker/build/unridden-worker    the executable
build/api-worker/runtime/*.so*             the libraries it links and dlopens
```

`python -m unridden.api.native.bundle pack|unpack` moves one between machines,
and that is what the release workflow publishes. A worker directory built
before 0.2.0 recorded absolute paths (manifest schema 1); it still starts, but
it cannot be moved or packed, so rebuild it if you want either.

Routes: `POST /v1/decisions`, `GET /v1/models`, `GET /health`, plus FastAPI's
`/openapi.json`. Add `?diagnostics=true` to a request for a per-question readout
(raw label logits, token mapping, allowed-label coverage, full-vocabulary
argmax, prompt hash and version, prompt/processed/reused token counts, timing,
model and runtime hashes, and the `generated_tokens: 0` and
`callbacks_enabled: false` invariants, and, when a calibration table is loaded,
the calibrated readout and gate verdict; `?probe=true` adds an option-reversed
re-ask of borderline questions). `GET /v1/models` reports the live limits
and capabilities. A copy of the validated schema is at
[docs/openapi.json](docs/openapi.json). `POST /v1/systemone` is a compatibility
alias that behaves identically to `POST /v1/decisions`, offered as an
interoperability path for clients written against that request shape.

The batch CLI creates its output file only if the path does not exist, and
starts one backend for the whole batch. A JSONL adapter for SemIf-style rows
(`python -m unridden.api.semif to-api|from-api`) preserves row ids and option
order.

## Errors

Errors are `{"error": {"code", "message", "field?", "retryable"}}`. Native
stderr is never copied into an HTTP body.

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `malformed_json`, `invalid_content_length` | The body is not valid JSON, or the length header is unusable. |
| 404 | `unknown_model` | `model` is not `local-gemma-unridden-v1`. |
| 408 | `timeout` | The request exceeded the configured timeout. Retryable. The child is reaped. |
| 413 | `request_too_large` | Body over the configured limit (1 MiB by default). |
| 415 | `unsupported_media_type` | Content type is not `application/json`. |
| 422 | `invalid_request` | The request does not match the schema. Names the field. |
| 422 | `budget_error` | The compiled request exceeds a model limit, such as the context or option capacity. |
| 422 | `unsupported_content` | Caller text spells a model control token, which could forge a turn boundary. Ordinary markup and angle brackets are fine. |
| 429 | `busy` | One inference request runs at a time. Retryable. |
| 500 | `internal_error` | The worker or the protocol failed. Not retryable. |
| 529 | `unavailable` | No usable backend. Retryable, but there is no automatic restart: the app must be restarted. |

A batch never returns a partial success. Any ambiguous transport failure,
timeout, or cancellation reaps the owned child, and the service then answers 529
until it is restarted.

## Limitations

Read these before trusting an answer.

- **Confidence is not calibrated.** It is `max_probability_v1`, the winning
  label's conditional probability. Across the 1,286 use-case questions of the
  first frozen run, 94.7% of answers exceed 0.99, the mean is 0.995 when right
  and 0.945 when wrong, and only 18 answers fall below 0.8. It must not gate
  decisions without task-specific calibration. A server started with
  `--calibration-table` adds a temperature-scaled readout and an escalation
  gate verdict to `?diagnostics=true` ([ADR 0012](docs/adr/0012-calibrated-confidence-on-the-wire.md));
  the table is fitted per model, runtime and prompt version, and a freshly
  fitted one says `fitted_requires_held_out_validation` on every answer.
- **Probabilities are conditional on the options you supplied.** High coverage of
  the full-vocabulary mass does not certify a correct answer.
- **Deterministic per configuration, not across configurations.** With a fixed
  build, batch size, and prefix-reuse setting, repeats are bit-identical and a
  question is unaffected by its siblings (72 isolation comparisons differ by
  exactly 0.0). Change the prefill batch shape and about 1% of borderline
  questions move: 4 of 1,286 answers changed when reuse was turned on, and 6 of
  1,286 when only the batch size changed with reuse off.
- **One request at a time.** Concurrency is 1 and a second request gets 429.
  Question count costs time: prefix reuse makes each extra question over a long
  state cost about 35 ms rather than a full reprefill.
- **Local deployment, not a hardened public service.** Example systemd units
  supervise the gateway and native backend on loopback. They do not add
  authentication or a public-facing rate limit; remote exposure needs an
  appropriate access layer.
- **The quality evidence is synthetic.** The seven use-case suites are original
  hand-authored cases with gold labels frozen before inference, not an
  established public benchmark. One suite is saturated and another sits close to
  ceiling.
- **A question cannot see its siblings.** Shared policy text must live in the
  state or be repeated per question. This trap cost real accuracy in the
  guardrail suite.

## Measured results

**Corrected Tetris simulation (26B gateway):** in four single-move Choice games
on an RTX 5090, median controller compute time was **46.1–49.2 ms per move**.
Both level-18 seeds reached the 300-piece cap; the level-29 seeds reached 171
and 300 pieces. Lookahead decisions took **92.0–102.6 ms median**, and its
level-29 runs ended at 39 and 64 pieces. These are simulated falling-block
games, not a live NES demonstration. The times include controller work and
moves requiring no model call, so they are not API request latencies. See the
[correction and limited rerun](docs/results/tetris-information-correction.md).

**Apple Silicon (`/v1`):** on an M4 Pro MacBook Pro with the v0.5.0 `metal`
bundle, a warm one-question request took a median of 233–288 ms on E4B and
331–348 ms on 26B-A4B, 10.6 to 14.9 times the RTX 5090's time for the same
requests with the v0.5.0 `cuda13` bundle. A 1,400-token prompt took 13.8 to
18.5 times as long. After the first start, startup to the first answer took
3.4 s for E4B and 7.8 s for 26B-A4B with the model file cached; the first start
on the Mac took 18.2 s. Use-case accuracy came within one question of the RTX
5090. See the [macOS measurements](docs/results/macos-arm64-metal.md)
for memory, method and limits.

Earlier E4B snapshot request timings remain in the
[historical detailed report](docs/results/full-depth-snapshots.md#e4b-checkpoint-42).
Its pipelined gameplay outcomes require a rerun under the corrected
information rules.

**Current seven-suite comparison (`/v1`):** a separate workload, with both
models using the same current decision worker and RTX 5090 on 1,286 authored
questions:

| Model | Median request latency | Question accuracy |
| --- | ---: | ---: |
| E4B UD-Q4_K_XL | 141.7 ms | 87.9% |
| 26B-A4B UD-Q4_K_XL | 201.7 ms | 92.8% |

E4B's median was about 30% lower on these suites, with a 70% smaller GGUF.
This was one run per model; the authored suites are not an established public
benchmark, and repeated runs are needed for a tighter latency estimate.
The Tetris controller times and these suite medians do not establish general
throughput. See the [matched model comparison](docs/results/gemma4-e4b-vs-26b-usecases.md)
for the method, per-suite results, and limitations.

Detailed validation reports and earlier benchmark records remain in
[docs/results/](docs/results/), with their original build and measurement context.

Further reading: [docs/whitepaper.md](docs/whitepaper.md) for the whole
story in one place, [docs/architecture.md](docs/architecture.md) for the process
model and protocol, [docs/usecase-suites.md](docs/usecase-suites.md) for the
suites and how to run them, and [docs/adr/](docs/adr/) for the five
decision records that shape v1.

## Licence and attribution

Apache-2.0. See [LICENSE](LICENSE).

The request and response shape follows TypeSafe's publicly documented Jev
interface so that callers can reuse a familiar payload. This project is
independent, and is not affiliated with, endorsed by, or certified by TypeSafe.
No parity with any hosted service is claimed or measured here.

llama.cpp is MIT licensed and is built by you; no
llama.cpp source is vendored in this repository. Model weights are not included:
you download Gemma 4 yourself and use it under its own terms.
