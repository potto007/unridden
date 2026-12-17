# 0013. A macOS arm64 Metal worker bundle

- Status: accepted
- Date: 2026-12-17

## Context

Every published worker bundle is `linux-x64`: `cuda13`, `cuda12` and `cpu`
([ADR 0005](0005-relocatable-prebuilt-worker-bundles.md)). A Mac user had no
fetchable worker and no supported build. Apple Silicon is a reasonable target
for the v1 worker: unified memory holds the E4B model comfortably, and
llama.cpp's Metal backend is one of its most exercised.

Nothing in the worker's protocol is Linux-specific. What was Linux-specific
was everything around it:

- the base runtime build hashed `lib<name>.so` links and knew only the CPU
  and CUDA backends;
- the worker's run path was `$ORIGIN/../runtime`, linked with
  `--disable-new-dtags`, which Apple's `ld64` does not accept;
- the API backend exported `LD_LIBRARY_PATH`, which `dyld` does not read;
- asset names hard-coded `linux-x64`, and `worker fetch` chose a flavor from
  `nvidia-smi` on any host.

## Decision

Publish one more v1 worker flavor, `metal`, for one more platform,
`macos-arm64`, built from the same pinned llama.cpp release as the Linux
bundles and laid out the same way.

```
<dir>/build.json                the manifest
<dir>/build/unridden-worker    the executable
<dir>/runtime/*.dylib           the libraries it links
```

- **Base runtime.** `build_base_runtime.py --metal` builds `libggml-metal`
  and `libggml-blas` (Accelerate) beside the CPU libraries. The Metal shader
  source is embedded in `libggml-metal` (`GGML_METAL_EMBED_LIBRARY=ON`) and
  compiled by the Metal driver at load, so the bundle carries no `.metal` or
  `.metallib` file and the build needs no Metal compiler. `GGML_OPENMP=OFF`:
  Apple clang has no OpenMP runtime, and a Homebrew `libomp` found on the
  build machine would otherwise become a dependency every user must install.
  `GGML_NATIVE` defaults to off with `--metal`, since `-mcpu=native` on an M3
  builder emits instructions an M1 cannot run. The deployment target is macOS
  14.0, recorded in the manifest and passed on to the worker build so the two
  agree.
- **No dependency outside the bundle.** After the build, `otool -L` on every
  library must name only `/usr/lib/`, `/System/Library/`, or an `@rpath/` or
  `@loader_path/` name with a file behind it in the runtime directory.
  Anything else fails the build, not a user's first run.
- **Inventory by `.dylib`.** The base hashes the real file behind each
  unversioned `lib<name>.dylib` link (`libggml.0.24.0.dylib`), exactly as it
  hashes `libggml.so.0.24.0` on Linux, and the worker build copies the links
  along with them.
- **Run path `@loader_path/../runtime`**, dyld's `$ORIGIN`, set on the worker
  and the so1 probe with `BUILD_WITH_INSTALL_RPATH` as on Linux, with no
  dtags flag. llama.cpp names its libraries `@rpath/lib<name>.0.dylib`, so
  the executable's run path resolves them.
- **`DYLD_LIBRARY_PATH` where Linux has `LD_LIBRARY_PATH`.** The libraries
  carry `LC_RPATH` entries into the build tree, as their ELF counterparts
  carry `DT_RUNPATH`, and dyld tries a library's own run paths before the
  executable's. `DYLD_LIBRARY_PATH` is searched before either, so the API
  exports it for the same reason it exports `LD_LIBRARY_PATH` on Linux.
  System Integrity Protection strips `DYLD_*` only when exec passes through a
  protected binary; the API starts the worker directly.
- **Names and fetch.** A flavor belongs to exactly one platform, so the
  flavor names the asset: `unridden-worker-<v>-macos-arm64-metal.tar.gz`.
  `worker fetch` picks `metal` on Darwin arm64 without asking `nvidia-smi`,
  refuses Intel macOS (and an x86_64 Python under Rosetta, which reports the
  same), macOS older than 14.0, and any other unpublished host before
  downloading anything, and refuses a flavor built for another platform. The
  manifest gains `platform`, `backend` and `macos_deployment_target`; a
  manifest without them reads as the Linux build it was. Fetch unpacks into
  a private directory beside the output and refuses a bundle whose manifest
  names another platform, backend, executable or CUDA major than its asset
  name. Only then does it publish the bundle with one rename that never
  replaces anything at the output (`renameat2` with `RENAME_NOREPLACE` on
  Linux, `renamex_np` with `RENAME_EXCL` on macOS), so the output is either
  absent or a complete, checked bundle. A filesystem without either, such
  as some network mounts, is refused with a message to fetch to a local
  disk, rather than published by a check and a rename that could race.
- **Snapshot worker stays Linux-only.** It links the layer-range patched
  runtime and was only ever qualified on CUDA
  ([ADR 0006](0006-split-execution-for-state-snapshots.md)). Asking for a
  `snapshot-worker` on macOS is refused by name.
- **CI proves the bundle on a real Mac.** A job on GitHub's arm64 macOS
  runner builds the Metal base and worker at the pinned release, packs the
  bundle, unpacks it elsewhere with the build tree deleted, re-hashes it
  (`bundle verify`), checks the load commands, and starts the worker without
  a model under `DYLD_PRINT_LIBRARIES` to show every llama.cpp library
  loaded from inside the bundle.

Every startup check from ADR 0005 applies unchanged: the API re-hashes the
executable, every runtime library and the model before the worker starts.

## Alternatives rejected

- **Rewrite the libraries' install names and run paths with
  `install_name_tool`.** Would make `DYLD_LIBRARY_PATH` unnecessary. It edits
  the files whose sha256 the base recorded and invalidates their code
  signatures, which on Apple Silicon stops them loading until re-signed. The
  same reasoning that rejected patchelf in ADR 0005, with a signature on top.
- **Ship a `.metallib` beside the libraries.** Needs the Metal toolchain from
  a full Xcode on the builder and one more file to hash and locate at run
  time. Embedding costs a short shader compile at first load and nothing else.
- **A universal (arm64 + x86_64) bundle.** Apple stopped selling Intel Macs
  in 2023, and a fat binary doubles every library for a platform no one has
  asked for.
- **Keep OpenMP through Homebrew's `libomp`.** A faster CPU path for a
  bundle whose point is the GPU, paid for with a dependency outside it.

## Consequences

- A Metal bundle is not bit-identical to the CUDA numbers in `docs/results/`;
  the determinism claim stays per configuration, as ADR 0005 put it.
- Metal kernels compile on the worker's first start on each machine, which
  adds to that start, not to any request.
- Like the startup check since ADR 0005, `bundle verify` hashes the versioned
  library files, not the `lib<name>.0.dylib` links dyld loads through. A lost
  link fails loudly at worker start (`Library not loaded`), not silently.
- Publishing the bundle (release leg, `SHA256SUMS`, attestation) and measuring
  it on a real Mac are separate changes. Until the release builds it, `worker
  fetch` on a Mac names the asset and reports that the release does not list
  it.

## What would reverse this

- llama.cpp moving the Metal backend to a dlopened module only
  (`GGML_BACKEND_DL`) would need the backend loader to find `.so` modules on
  macOS, and the inventory to follow.
- Apple restricting `DYLD_LIBRARY_PATH` for unsigned or ad-hoc signed
  executables would force the install-name rewrite above, with re-signing,
  and a manifest that hashes the signed files.
