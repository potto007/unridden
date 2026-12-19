# 0015. Release with release-plz from one Cargo version

- Status: accepted
- Date: 2026-12-19

## Context

Releases were cut by hand. A release commit bumped the version in
`pyproject.toml`, `uv.lock` and `docker/Dockerfile`, a hand-written
`CHANGELOG.md` section supplied the notes, and a pushed `v*` tag ran
`release.yml`, which published the C++ worker bundles. The Rust crate
([ADR 0014](0014-embedded-rust-decisions.md)) carried its own `0.1.0` and was
not built or published by any release.

Inspan and opendyv release with release-plz. On every push to `main`,
release-plz opens or updates a release PR that bumps the version and writes
the changelog from Conventional Commits. When that PR merges, it pushes the
`v*` tag and the tag's release workflow builds, signs and publishes.

## Decision

- `Cargo.toml` holds the only version. Python reads it through hatchling's
  regex version source (`dynamic = ["version"]`), so the wheel, `uv.lock` and
  the crate can no longer disagree.
- The crate's manifest lives at the repository root, with its sources still
  under `rust/`. release-plz attributes a commit to a package by the package's
  files, and a root package covers the Python, C++ and documentation commits
  too. `publish = false`: the crate is consumed by Git tag, not crates.io.
- `release-plz.toml` and `.github/workflows/release-plz.yml` match Inspan's:
  `git_only` versions from `v{{ version }}` tags, a `feat` raises the minor
  version, the release PR is labelled `release`, and release-plz creates the
  tag but not the GitHub release.
- `CHANGELOG.md` takes release-plz's generated entries under
  `## [Unreleased]`. Measurement provenance that a commit subject cannot carry
  is added to the release PR by hand before it merges.
- `release.yml` checks that the tag matches the `Cargo.toml` version and
  builds `unridden-server` for `x86_64-unknown-linux-gnu` and
  `aarch64-apple-darwin`, the platforms the worker bundles cover. It signs and
  notarizes the macOS binary in the `release` environment, adds the server
  archives to `SHA256SUMS` and the build provenance attestation, and takes the
  release notes from the version's `CHANGELOG.md` section. On a pull request
  that touches the release path it builds the server binaries only.
- A `dco` workflow checks sign-off, skipping GitHub App bot commits such as
  release-plz's own.

## Consequences

- release-plz reads the previous version from the crate at the latest tag, and
  `v0.5.0` holds no crate. `v0.6.0` is cut once by hand in release-plz's
  changelog format. release-plz takes over from there.
- The workflows run only when the repository owner is OttoOps and the
  `RELEASE_APP_CLIENT_ID` variable and `RELEASE_APP_PRIVATE_KEY` secret are
  available. A release also needs the six Apple signing secrets in the
  `release` environment.
- The `unridden` Python version and the crate version always move together,
  including for changes that touch only one of them.
