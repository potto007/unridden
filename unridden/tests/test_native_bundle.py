"""The bundle's shape: what a tarball holds and where a manifest points."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from unridden.api.app import ApiConfig
from unridden.api.native.bundle import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA_VERSION,
    RUNTIME_RELATIVE,
    SNAPSHOT_WORKER_RELATIVE,
    WORKER_RELATIVE,
    asset_name,
    bundle_digest,
    digest,
    flavor_platform,
    host_platform,
    library_path_variable,
    pack,
    resolve_manifest_paths,
    runtime_environment,
    unpack,
    verify,
)


def _bundle(directory: Path, binary: Path = WORKER_RELATIVE, **overrides: Any) -> Path:
    worker = directory / binary
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"#!/bin/false\n")
    worker.chmod(0o755)
    runtime = directory / RUNTIME_RELATIVE
    runtime.mkdir()
    (runtime / "libggml-cuda.so.0.24.0").write_bytes(b"backend")
    # The unversioned link is how `ggml_backend_load_best` finds a backend, so
    # a bundle that loses it loads no GPU support at all.
    (runtime / "libggml-cuda.so").symlink_to("libggml-cuda.so.0.24.0")
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": "0" * 40,
        "executable": str(binary),
        "runtime_dir": str(RUNTIME_RELATIVE),
    }
    manifest.update(overrides)
    path = directory / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2))
    return path


def test_relative_members_resolve_against_the_manifest(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    manifest_path = _bundle(directory)

    executable, runtime = resolve_manifest_paths(
        json.loads(manifest_path.read_text()), manifest_path
    )

    assert executable == directory / WORKER_RELATIVE
    assert runtime == directory / RUNTIME_RELATIVE


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("/somewhere/unridden-worker", "relative"),
        ("../outside/unridden-worker", "escapes"),
        ("", "does not name"),
    ],
)
def test_a_relocatable_manifest_may_not_point_outside_itself(
    tmp_path: Path, value: str, message: str
) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    manifest_path = _bundle(directory, executable=value)

    with pytest.raises(ValueError, match=message):
        resolve_manifest_paths(json.loads(manifest_path.read_text()), manifest_path)


def test_a_schema_1_manifest_keeps_its_absolute_paths(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    manifest_path = _bundle(
        directory,
        schema_version=1,
        executable=str(directory / WORKER_RELATIVE),
        runtime_dir=str(directory / RUNTIME_RELATIVE),
    )

    executable, runtime = resolve_manifest_paths(
        json.loads(manifest_path.read_text()), manifest_path
    )

    assert executable == directory / WORKER_RELATIVE
    assert runtime == directory / RUNTIME_RELATIVE


def test_an_unknown_schema_version_is_named_in_the_error(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    manifest_path = _bundle(directory, schema_version=99)

    with pytest.raises(ValueError, match="schema_version 99"):
        resolve_manifest_paths(json.loads(manifest_path.read_text()), manifest_path)


def test_the_default_layout_is_what_apiconfig_already_looks_for() -> None:
    defaults = ApiConfig()

    assert defaults.worker_path == Path("build/api-worker") / WORKER_RELATIVE
    assert defaults.manifest_path == Path("build/api-worker") / MANIFEST_NAME


def test_a_packed_bundle_unpacks_to_the_same_layout(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    _bundle(directory)

    archive = pack(directory, tmp_path / "worker.tar.gz")
    with tarfile.open(archive) as tar:
        names = sorted(tar.getnames())
        link = tar.getmember(str(RUNTIME_RELATIVE / "libggml-cuda.so"))
    restored = unpack(archive, tmp_path / "elsewhere")

    # No leading component: extracting into build/api-worker is the install.
    assert not any(name.startswith(("/", "..")) for name in names)
    assert str(WORKER_RELATIVE) in names
    assert MANIFEST_NAME in names
    assert link.issym() and link.linkname == "libggml-cuda.so.0.24.0"
    assert (restored / WORKER_RELATIVE).is_file()
    assert (restored / RUNTIME_RELATIVE / "libggml-cuda.so").is_symlink()
    assert (restored / MANIFEST_NAME).read_text() == (
        directory / MANIFEST_NAME
    ).read_text()


def test_packing_refuses_anything_that_is_not_the_bundle_layout(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    _bundle(directory, executable="somewhere-else/unridden-worker")

    with pytest.raises(ValueError, match="executable"):
        pack(directory, tmp_path / "worker.tar.gz")


def test_packing_refuses_an_absolute_schema_1_manifest(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    _bundle(
        directory,
        schema_version=1,
        executable=str(directory / WORKER_RELATIVE),
        runtime_dir=str(directory / RUNTIME_RELATIVE),
    )

    with pytest.raises(ValueError, match="relocatable"):
        pack(directory, tmp_path / "worker.tar.gz")


def test_unpacking_never_overwrites_an_existing_install(tmp_path: Path) -> None:
    directory = tmp_path / "api-worker"
    directory.mkdir()
    _bundle(directory)
    archive = pack(directory, tmp_path / "worker.tar.gz")
    (tmp_path / "taken").mkdir()

    with pytest.raises(ValueError, match="exists"):
        unpack(archive, tmp_path / "taken")


def test_asset_names_carry_the_version_platform_and_flavor() -> None:
    assert (
        asset_name("0.2.0", "cuda13") == "unridden-worker-0.2.0-linux-x64-cuda13.tar.gz"
    )
    with pytest.raises(ValueError, match="flavor"):
        asset_name("0.2.0", "cuda11")


def test_asset_names_carry_the_bundle_kind() -> None:
    assert (
        asset_name("0.4.0", "cuda13", "snapshot-worker")
        == "unridden-snapshot-worker-0.4.0-linux-x64-cuda13.tar.gz"
    )
    with pytest.raises(ValueError, match="kind"):
        asset_name("0.4.0", "cuda13", "server")


def test_a_snapshot_bundle_packs_and_unpacks_with_its_own_executable(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "api-snapshot-worker"
    directory.mkdir()
    _bundle(directory, SNAPSHOT_WORKER_RELATIVE)

    archive = pack(directory, tmp_path / "snapshot.tar.gz")
    restored = unpack(archive, tmp_path / "elsewhere")

    assert (restored / SNAPSHOT_WORKER_RELATIVE).is_file()
    assert (restored / SNAPSHOT_WORKER_RELATIVE).stat().st_mode & 0o111
    assert not (restored / WORKER_RELATIVE).exists()


def test_unpacking_checks_the_executable_the_manifest_names(
    tmp_path: Path,
) -> None:
    # A snapshot manifest shipped next to the v1 binary is not an install.
    directory = tmp_path / "api-snapshot-worker"
    directory.mkdir()
    _bundle(directory, SNAPSHOT_WORKER_RELATIVE)
    archive = pack(directory, tmp_path / "snapshot.tar.gz")
    (directory / SNAPSHOT_WORKER_RELATIVE).unlink()
    broken = tmp_path / "broken.tar.gz"
    with tarfile.open(archive) as source, tarfile.open(broken, "w:gz") as tar:
        for member in source.getmembers():
            if member.name == str(SNAPSHOT_WORKER_RELATIVE):
                continue
            tar.addfile(member, source.extractfile(member) if member.isfile() else None)

    with pytest.raises(ValueError, match="unridden-snapshot-worker"):
        unpack(broken, tmp_path / "restored")


def test_the_metal_flavor_names_a_macos_arm64_asset() -> None:
    assert (
        asset_name("0.5.0", "metal") == "unridden-worker-0.5.0-macos-arm64-metal.tar.gz"
    )
    assert flavor_platform("metal") == "macos-arm64"
    assert flavor_platform("cpu") == "linux-x64"


def test_the_snapshot_worker_has_no_macos_asset() -> None:
    with pytest.raises(ValueError, match="not built for macos-arm64"):
        asset_name("0.5.0", "metal", "snapshot-worker")


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("Darwin", "arm64", "macos-arm64"),
        ("Darwin", "x86_64", "macos-x64"),
        ("Linux", "x86_64", "linux-x64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Windows", "AMD64", "windows-x64"),
    ],
)
def test_the_host_is_named_the_way_assets_are(
    system: str, machine: str, expected: str
) -> None:
    assert host_platform(system, machine) == expected


@pytest.mark.parametrize(
    ("system", "variable"),
    [("darwin", "DYLD_LIBRARY_PATH"), ("linux", "LD_LIBRARY_PATH")],
)
def test_the_runtime_directory_goes_first_on_the_loader_path(
    tmp_path: Path, system: str, variable: str
) -> None:
    runtime = tmp_path / "runtime"

    fresh = runtime_environment({"HOME": "/h"}, runtime, system)
    prepended = runtime_environment({variable: "/opt/lib"}, runtime, system)

    assert library_path_variable(system) == variable
    assert fresh == {"HOME": "/h", variable: str(runtime)}
    assert prepended[variable] == f"{runtime}:/opt/lib"
    other = "LD_LIBRARY_PATH" if system == "darwin" else "DYLD_LIBRARY_PATH"
    assert other not in prepended


def _verifiable_bundle(directory: Path) -> Path:
    worker = directory / WORKER_RELATIVE
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"worker")
    runtime = directory / RUNTIME_RELATIVE
    runtime.mkdir()
    (runtime / "libggml-metal.0.24.0.dylib").write_bytes(b"metal")
    (runtime / "libggml-metal.0.dylib").symlink_to("libggml-metal.0.24.0.dylib")
    (runtime / "libggml-metal.dylib").symlink_to("libggml-metal.0.dylib")
    checksums = {
        "libggml-metal.0.24.0.dylib": digest(runtime / "libggml-metal.0.24.0.dylib")
    }
    (directory / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "llama_revision": "0" * 40,
                "platform": "macos-arm64",
                "backend": "metal",
                "executable": str(WORKER_RELATIVE),
                "executable_sha256": digest(worker),
                "runtime_dir": str(RUNTIME_RELATIVE),
                "runtime_sha256": checksums,
                "runtime_bundle_sha256": bundle_digest(checksums),
            }
        )
    )
    return directory


def test_a_dylib_bundle_verifies_after_it_moves(tmp_path: Path) -> None:
    directory = _verifiable_bundle(tmp_path / "api-worker")
    archive = pack(directory, tmp_path / "worker.tar.gz")

    restored = unpack(archive, tmp_path / "elsewhere" / "api-worker")
    manifest = verify(restored)

    assert manifest["backend"] == "metal"
    runtime = restored / RUNTIME_RELATIVE
    assert (runtime / "libggml-metal.dylib").resolve() == (
        runtime / "libggml-metal.0.24.0.dylib"
    ).resolve()


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (
            lambda d: (d / RUNTIME_RELATIVE / "libggml-metal.0.24.0.dylib").write_bytes(
                b"x"
            ),
            "runtime hash differs",
        ),
        (lambda d: (d / WORKER_RELATIVE).write_bytes(b"x"), "executable hash"),
        (
            lambda d: (d / RUNTIME_RELATIVE / "libggml-metal.0.24.0.dylib").unlink(),
            "runtime is missing",
        ),
    ],
)
def test_verify_names_what_changed(tmp_path: Path, tamper: Any, message: str) -> None:
    directory = _verifiable_bundle(tmp_path / "api-worker")
    tamper(directory)

    with pytest.raises(ValueError, match=message):
        verify(directory)


def test_verify_checks_the_inventory_digest(tmp_path: Path) -> None:
    directory = _verifiable_bundle(tmp_path / "api-worker")
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    manifest["runtime_bundle_sha256"] = "0" * 64
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="runtime bundle hash"):
        verify(directory)
