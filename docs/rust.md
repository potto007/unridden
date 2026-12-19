# Embedding Unridden and migrating the server

The [Rust crate](../Cargo.toml) owns prompt compilation, validation,
probability mapping, served calibration, snapshot orchestration and worker
supervision. The standalone binary enables the optional `server` feature.
Both paths use an owned, resident C++ process per enabled backend. No Python
interpreter, GGUF, llama.cpp checkout or GPU is required to compile the crate.
The [architecture decision](adr/0014-embedded-rust-decisions.md) describes
the process boundary.

## Link the library

Use Rust 1.95 or later. The crate is not on crates.io. Depend on a release
tag, or on a path to a checkout you control. Its version matches the
Unridden release and the worker bundles published with it.

```toml
[dependencies]
unridden = { git = "https://github.com/OttoOps/unridden", tag = "v0.6.0" }
serde_json = { version = "1", features = ["preserve_order"] }
tokio = { version = "1", features = ["rt", "macros"] }
```

Pass the bundle manifest and local GGUF to `Engine::start` inside a Tokio
runtime. Keep the engine alive for subsequent calls. It is safe to share
through `Arc`. The default configuration uses CPU. Set `model_sha256` to the
trusted digest of the primary GGUF to enforce a pin. For a separate Qwen4
shard, set `shard` and verify that file separately. The advertised model
digest covers the primary file.

```rust
use serde_json::json;
use unridden::{Engine, NativeConfig, Options};

async fn classify(config: NativeConfig) -> unridden::Result<()> {
    let engine = Engine::start(config).await?;
    let result = engine.decide(json!({
        "state": "Please replace my damaged card",
        "questions": {
            "route": {"type": "choice", "criteria": {
                "cards": "Card services", "billing": "Charges"
            }}
        }
    }), Options::default()).await?;
    println!("{}", result["answers"]["route"]["choice"]);
    engine.close().await;
    Ok(())
}
```

The public JSON values have the same shape as the HTTP bodies. Preserve
insertion order for options and questions. Pass state as a string, array or
object. Omitting `model` selects the active v1 model. A choice is limited by
the worker's verified alphabet. A score is a zero-based expected level.
Noul returns only the probability of true. Set `Options.diagnostics` to
request raw logits and provenance. Set `probe` only with diagnostics and a
bound calibration table. The gate can add one reversed pass to usage while
the primary answer stays unchanged.

`Engine::profile()` exposes the verified handshake. `health()` and `models()`
provide discovery. `Error` exposes `status`, `code`, `field`, `retryable` and
`body()`. One call at a time owns the worker, including any probe. A busy
response means admission failed. A timeout, cancellation during I/O,
malformed reply or provenance violation discards the v1 worker. Start a
fresh engine and reprepare handles before accepting new work. An interrupted
call can have run already. The engine never retries it automatically.

## Opt in to a prepared question

See the [complete embedded example](../rust/examples/embedded.rs). Run it
with a CPU-compatible bundle and model.

```sh
cargo run --release --example embedded -- \
  "$BUNDLE/build.json" "$MODEL"
```

1. Check `engine.prepared_capability() == Some(unridden::CAPABILITY)`.
   Only sequential Muse Glimmer with the matching manifest and handshake
   offers `rubric-prefix-v1`. Rebuild the v1 bundle with the existing
   [native build tooling](../unridden/api/README.md) to obtain it. Older
   workers remain usable through `decide`. To build just the worker against
   an existing compatible base, run the following from the repository root
   with a new output directory.

   ```sh
   uv run python -m unridden.api.native.build --base build/llama-base \
     --output build/prepared-worker
   export BUNDLE=build/prepared-worker
   ```
2. Call `engine.prepare(owner, question)?` once per ordered rubric. Keep this
   opaque handle private to the owner. It contains compiled text, model and
   worker generation identity, and no caller state, question ID or answer.
3. Call `engine.decide_prepared(&handle, id, state, options).await?`.
   The first call populates a single native slot. On subsequent calls the
   worker renders the complete prompt again and checks the actual tokens.
   It excludes the boundary token, trims the state suffix after scoring,
   and verifies the retained length. Template changes, including a changed
   date, can cause a cold call. The diagnostics report actual reused and
   processed tokens.
4. Call `engine.invalidate(&handle).await?` when retiring a rubric. A
   different handle or ordinary request evicts the slot. Eviction allows
   another cold evaluation. Explicit invalidation and engine replacement
   make the old handle stale. Dropping the handle alone does not synchronously
   erase worker memory. Close the engine to release the entire process.

The ordinary compiler remains `unridden-gemma-choice-v1`. Prepared calls
use `unridden-rubric-first-v1`, which puts the question before the state.
This changes the input and can change probabilities. Compare warm calls to
cold calls of **that same prompt**. Validate application thresholds again
before adoption. A v1 calibration table disables preparation. Keep the
ordinary path for calibrated traffic and for unsupported workers. Select the
fallback before inference. Do not replay failed calls through another path.

For prepared Glimmer questions the native worker also verifies the label
mapping after the last `<|message|>` marker at startup. It can reuse that
mapping when the tokenizer splits BPE text at the marker, appending a
single label cannot complete a special token, and the rendered input ends
in the exact verified token sequence. Otherwise it checks each extension
against the entire prompt. Both paths validate caller text, render the
template, tokenize the full input, and enforce the same context budget.
The mapping contains no caller data. It does not affect KV reuse counts.

`handle.identity()` is a unique, generation-local identifier. It does not
identify an answer. If storing decisions, include the actual prompt
semantics, ordered rubric, rendered template inputs, model, runtime, worker
and numeric settings in the cache policy. Avoid durable answer reuse when
those inputs cannot be established.

## Run the standalone server

Build once from the repository root. The server uses the same verified
worker bundle as the library. It accepts schema 1 absolute and schema 2
relocatable manifests. A supplied `--worker` must resolve to the manifest
executable. The default log for native stderr is `/tmp/llama-server.log`.

```sh
cargo build --locked --release --features server
target/release/unridden-server --manifest "$BUNDLE/build.json" \
  --model-path "$MODEL" --model-sha256 "$MODEL_SHA256" --port 8090
```

The binary takes flags directly. Python's `serve` subcommand, ASGI-specific
logging and generated OpenAPI pages remain in the Python application. Use `--uds` with an unused Unix socket path
in a private directory, or use the loopback TCP default. After a UDS host
exits, remove its inactive socket before reusing that path. Use one supervisor
per deployment. Do not start a second copy of a resident model when switching
hosts. The servers have no built-in authentication. Check `--help` for model,
shard, batching, request and startup timeout options. GPU use requires
explicit `--gpu` and a compatible runtime.

| Mode | Flags | Public routes |
| --- | --- | --- |
| v1 | default | Health, v1 models, decisions and systemone |
| Snapshots only | `--snapshots --no-v1` | Health, v2 models, snapshot create, metadata, delete, vectors, decisions, state evaluations and rider. v1 discovery is empty and decisions unavailable |
| Both engines | `--snapshots` | v1 and v2. Loads two independent workers |
| Context gateway | `--snapshots --no-v1 --gateway` | Health, v1 models, contexts and decisions only |

For snapshot modes pass `--snapshot-manifest`, `--snapshot-store-dir` and
`--snapshot-profile split18-30-v1` or `full-v1`. The library equivalent is
`Snapshots::start(SnapshotConfig)` in `unridden::snapshots`. Use `create`,
`metadata`, `decide`, `state_eval`, `vectors`, `delete` and `close`. Only
`ride` can generate and requires an advertised rider worker. Readout depth
comes from `profile()["n_layer"]`. A dead snapshot worker makes health
checks return 529 during recovery. The replacement must match the original
handshake and reloads durable state on demand. Split parents promote without steering.
Branches can steer only on an advertising split worker. The Rust service
refuses early readout and tuned-lens workers. Keep research and qualification
tools on Python.

The gateway links a dedicated snapshot engine. It implements explicit
contexts, cookie-scoped automatic reuse, a bounded queue and 32-question
batches up to 64 questions. Its fingerprint uses the embedded backend
identity, and backend HTTP time is zero. Gateway handles are process-local.
Keep the Python harness for a separate HTTP or UDS upstream and configurable
queue or session policies. To mount routes in another Axum 0.8 host, enable
`server` and choose `router(Arc<Engine>)`, `snapshot_router(Option<Arc<Engine>>,
Arc<Snapshots>)` or `gateway_router(Arc<Snapshots>)`. Keep the public
gateway separate from raw v2 routes.

## Cutover and rollback

1. Keep the Python installation for comparison, bundle fetch/build,
   offline calibration fitting, qualification and rollback. Keep the same
   trusted manifest, weights, execution settings and prompt version. If
   using calibration, supply `--calibration-table` and optionally
   `--gate-config`. A missing or mismatched model, runtime or prompt binding
   prevents startup.
2. Quiesce the old server. Back up a durable snapshot directory before
   transferring it. Use a single writer. The store reads schema 2 manifests
   and validates identity and file integrity. Memory snapshots and gateway
   cookies must be recreated. Test a copy before switching a live store.
3. Compare discovery, prompt hashes, logits, answer order, usage, gate
   results and failure bodies on representative inputs. Check saved branches
   in A, B, A order. Compare timings separately. Test each deployed worker
   build and profile with the actual weights before retiring Python.
4. To roll back, stop the Rust host and restart Python with the previous
   configuration and saved store. Discard prepared handles.

## Verification

Run the CPU suite from the repository root.

```sh
uv sync --frozen --dev
cargo test --locked --all-features
cargo build --locked --features server --bins --examples
uv run --no-sync python -m pytest -q rust/tests
uv run --no-sync python -m scripts.unridden.rust_parity --fixture
```

The differential suite starts the Rust binary on a private Unix socket and
runs the Python API in process. Both use deterministic JSONL fixtures.
Set `UNRIDDEN_TEST_SERVER` if Cargo uses a different target directory.
The [no-listener check](../scripts/unridden/rust_parity.py) also supports
a separately authorized real Glimmer run. Use a release build for large
GGUF files. The check loads one worker at a time and compares raw logits
exactly.

```sh
cargo build --locked --release --example parity
uv run --no-sync python -m scripts.unridden.rust_parity --allow-gpu \
  --binary target/release/examples/parity \
  --manifest "$BUNDLE/build.json" --model "$MODEL"
```

CPU fixtures check protocol and orchestration. Hardware equivalence and
task accuracy require separate validation with the deployed weights.
