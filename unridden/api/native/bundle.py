"""The on-disk shape of a worker install, and how a manifest names its files.

A worker install is one directory, and everything the API needs is inside it:

    <dir>/build.json                the build manifest
    <dir>/build/unridden-worker    the executable (a snapshot bundle carries
                                    build/unridden-snapshot-worker instead)
    <dir>/runtime/                  the shared libraries it links and dlopens
                                    (*.so* on Linux, *.dylib on macOS)

That directory is the unit that moves. A local build writes it, `pack` turns it
into a tarball, `unpack` puts it back somewhere else, and nothing in it names
the machine that produced it: schema 2 manifests record `executable` and
`runtime_dir` relative to the manifest, so the same bytes verify wherever they
land. `ApiConfig`'s defaults point at `build/api-worker`, so a bundle unpacked
there needs no flags at all.

Schema 1 manifests recorded absolute paths and are still read, unchanged, so an
install built before 0.2.0 keeps starting. They are simply not relocatable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tarfile
from pathlib import Path
from typing import Any

# Bumped from 1 when `executable` and `runtime_dir` became bundle-relative.
MANIFEST_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (1, 2)

MANIFEST_NAME = "build.json"
WORKER_RELATIVE = Path("build/unridden-worker")
SNAPSHOT_WORKER_RELATIVE = Path("build/unridden-snapshot-worker")
RUNTIME_RELATIVE = Path("runtime")
# The bundle kinds a release publishes, by the executable each one carries. The
# snapshot worker links the layer-range patched runtime (ADR 0006), so it is a
# separate bundle and never shares a runtime directory with the v1 worker.
KINDS = {"worker": WORKER_RELATIVE, "snapshot-worker": SNAPSHOT_WORKER_RELATIVE}
# Exactly what a bundle contains; `pack` refuses to ship anything else, so
# CMake scratch or a stray log can never ride along into a release asset.
BUNDLE_MEMBERS = (Path(MANIFEST_NAME), WORKER_RELATIVE.parent, RUNTIME_RELATIVE)

LINUX_PLATFORM = "linux-x64"
MACOS_PLATFORM = "macos-arm64"
# Each flavor is built for exactly one platform (ADR 0013), so the flavor alone
# names the asset's platform.
PLATFORM_FLAVORS = {
    LINUX_PLATFORM: ("cuda13", "cuda12", "cpu"),
    MACOS_PLATFORM: ("metal",),
}
FLAVORS = tuple(flavor for flavors in PLATFORM_FLAVORS.values() for flavor in flavors)
FLAVOR_BACKENDS = {"cuda13": "cuda", "cuda12": "cuda", "cpu": "cpu", "metal": "metal"}
# The oldest macOS a Metal bundle is built to load on (its deployment target).
MACOS_MINIMUM = "14.0"
# The snapshot worker links the layer-range patched runtime and was only ever
# qualified on CUDA, so it is published for Linux alone.
KIND_PLATFORMS = {
    "worker": tuple(PLATFORM_FLAVORS),
    "snapshot-worker": (LINUX_PLATFORM,),
}


_SYSTEMS = {"linux": "linux", "darwin": "macos"}
_MACHINES = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}


def host_platform(system: str | None = None, machine: str | None = None) -> str:
    """This machine in the asset naming scheme, published or not.

    `linux-x64` and `macos-arm64` are the platforms a release builds for; any
    other host still gets a name, such as `macos-x64` for Intel macOS, so a
    refusal can say what it saw.
    """
    raw_system = (platform.system() if system is None else system).lower()
    raw_machine = (platform.machine() if machine is None else machine).lower()
    return (
        f"{_SYSTEMS.get(raw_system, raw_system)}-"
        f"{_MACHINES.get(raw_machine, raw_machine)}"
    )


def flavor_platform(flavor: str) -> str:
    """The platform a flavor is built for."""
    for name, flavors in PLATFORM_FLAVORS.items():
        if flavor in flavors:
            return name
    raise ValueError(f"unknown flavor {flavor}")


def asset_name(version: str, flavor: str, kind: str = "worker") -> str:
    """The release asset for one version, flavor and bundle kind."""
    platform = flavor_platform(flavor)
    if kind not in KINDS:
        raise ValueError(f"unknown bundle kind {kind}")
    if platform not in KIND_PLATFORMS[kind]:
        raise ValueError(f"{kind} bundles are not built for {platform}")
    return f"unridden-{kind}-{version}-{platform}-{flavor}.tar.gz"


def library_path_variable(system: str | None = None) -> str:
    """The loader variable that puts a directory ahead of the binary's run path.

    dyld reads `DYLD_LIBRARY_PATH` where ld.so reads `LD_LIBRARY_PATH`; both
    are searched before the stale build-tree run paths the llama.cpp libraries
    carry, which is what keeps their transitive loads inside the bundle.
    """
    return (
        "DYLD_LIBRARY_PATH"
        if (sys.platform if system is None else system) == "darwin"
        else "LD_LIBRARY_PATH"
    )


def runtime_environment(
    environment: dict[str, str], runtime_dir: Path, system: str | None = None
) -> dict[str, str]:
    """A copy of `environment` that resolves libraries from `runtime_dir` first."""
    variable = library_path_variable(system)
    current = environment.get(variable)
    updated = dict(environment)
    updated[variable] = f"{runtime_dir}:{current}" if current else str(runtime_dir)
    return updated


def bundle_executable(directory: Path, executable: Path) -> Path:
    """The kind-specific executable path, or an error naming what is allowed."""
    for relative in KINDS.values():
        if executable == directory / relative:
            return relative
    allowed = " or ".join(str(relative) for relative in KINDS.values())
    raise ValueError(f"bundle executable is not {allowed}")


def _resolve_member(root: Path, raw: Any, field: str, schema: int) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"manifest does not name {field}")
    path = Path(raw)
    if schema == 1:
        # The old form was written with str(Path.resolve()) and is absolute.
        if not path.is_absolute():
            raise ValueError(f"schema 1 manifest {field} is not an absolute path")
        return path.resolve()
    if path.is_absolute():
        raise ValueError(f"manifest {field} must be relative to the manifest directory")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"manifest {field} escapes the bundle directory")
    return resolved


def manifest_schema_version(manifest: dict[str, Any]) -> int:
    version = manifest.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"manifest schema_version {version!r} is not supported; this build "
            f"reads {', '.join(str(item) for item in SUPPORTED_SCHEMA_VERSIONS)}"
        )
    return int(version)


def resolve_manifest_paths(
    manifest: dict[str, Any], manifest_path: Path
) -> tuple[Path, Path]:
    """The executable and runtime directory a manifest points at.

    Schema 2 resolves both against the manifest's own directory, which is what
    makes an unpacked bundle verify the same wherever it was unpacked.
    """
    schema = manifest_schema_version(manifest)
    root = manifest_path.resolve().parent
    executable = _resolve_member(root, manifest.get("executable"), "executable", schema)
    runtime_dir = _resolve_member(
        root, manifest.get("runtime_dir"), "runtime_dir", schema
    )
    return executable, runtime_dir


def read_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest: Any = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be an object")
    return manifest


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bundle_digest(checksums: dict[str, str]) -> str:
    """One digest over the whole runtime inventory, as the manifest records it."""
    encoded = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def verify(directory: Path) -> dict[str, Any]:
    """Re-hash a bundle against its own manifest, without a model or a worker.

    The same file checks the API runs at startup, minus the model: the
    executable, every runtime library and the inventory digest over them.
    """
    directory = directory.resolve()
    manifest_path = directory / MANIFEST_NAME
    manifest = read_manifest(manifest_path)
    if manifest_schema_version(manifest) != MANIFEST_SCHEMA_VERSION:
        raise ValueError("only a relocatable manifest can be verified")
    executable, runtime_dir = resolve_manifest_paths(manifest, manifest_path)
    bundle_executable(directory, executable)
    if not executable.is_file():
        raise ValueError(f"bundle is missing {executable.relative_to(directory)}")
    if digest(executable) != manifest.get("executable_sha256"):
        raise ValueError("executable hash differs from manifest")
    checksums = manifest.get("runtime_sha256")
    if not runtime_dir.is_dir() or not isinstance(checksums, dict) or not checksums:
        raise ValueError("manifest runtime inventory is incomplete")
    typed: dict[str, str] = {}
    for name, checksum in checksums.items():
        if not isinstance(name, str) or not isinstance(checksum, str):
            raise TypeError("manifest runtime checksum is invalid")
        typed[name] = checksum
        library = runtime_dir / name
        if not library.is_file():
            raise ValueError(f"runtime is missing {name}")
        if digest(library) != checksum:
            raise ValueError(f"runtime hash differs for {name}")
    if bundle_digest(typed) != manifest.get("runtime_bundle_sha256"):
        raise ValueError("runtime bundle hash differs from manifest")
    return manifest


def pack(directory: Path, archive: Path) -> Path:
    """Archive a bundle so that extracting it recreates the same directory.

    Members are stored without a leading component, so `tar -xzf` into
    `build/api-worker` lands `build.json` exactly where `ApiConfig` expects it.
    """
    directory = directory.resolve()
    manifest_path = directory / MANIFEST_NAME
    manifest = read_manifest(manifest_path)
    if manifest_schema_version(manifest) != MANIFEST_SCHEMA_VERSION:
        raise ValueError("only a relocatable manifest can be packed")
    executable, runtime_dir = resolve_manifest_paths(manifest, manifest_path)
    bundle_executable(directory, executable)
    if runtime_dir != directory / RUNTIME_RELATIVE:
        raise ValueError(f"bundle runtime_dir is not {RUNTIME_RELATIVE}")
    if archive.exists():
        raise ValueError("archive exists; choose a new file")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for member in BUNDLE_MEMBERS:
            source = directory / member
            if not source.exists():
                raise ValueError(f"bundle is missing {member}")
            # Symlinks are stored as symlinks: the ggml backend loader finds a
            # backend through its unversioned `libggml-cuda.so` link.
            tar.add(source, arcname=str(member), recursive=True)
    return archive


def unpack(archive: Path, directory: Path) -> Path:
    """Extract a bundle into a directory that must not already exist."""
    if directory.exists():
        raise ValueError("output exists; choose a new directory")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        # `data` refuses absolute members, `..` escapes and device nodes.
        tar.extractall(directory, filter="data")
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"archive has no {MANIFEST_NAME} at its root")
    executable, _ = resolve_manifest_paths(read_manifest(manifest_path), manifest_path)
    relative = bundle_executable(directory.resolve(), executable)
    if not (directory / relative).is_file():
        raise ValueError(f"archive has no {relative}")
    (directory / relative).chmod(0o755)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packer = commands.add_parser("pack", help="archive a built bundle")
    packer.add_argument("--directory", type=Path, required=True)
    packer.add_argument("--output", type=Path, required=True)
    unpacker = commands.add_parser("unpack", help="extract a bundle archive")
    unpacker.add_argument("--archive", type=Path, required=True)
    unpacker.add_argument("--output", type=Path, required=True)
    verifier = commands.add_parser(
        "verify", help="re-hash a bundle against its manifest"
    )
    verifier.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "pack":
            print(pack(args.directory, args.output))
        elif args.command == "unpack":
            print(unpack(args.archive, args.output))
        else:
            manifest = verify(args.directory)
            print(
                json.dumps(
                    {
                        "directory": str(args.directory),
                        "backend": manifest.get("backend"),
                        "platform": manifest.get("platform"),
                        "llama_revision": manifest.get("llama_revision"),
                        "runtime_bundle_sha256": manifest.get("runtime_bundle_sha256"),
                    },
                    indent=2,
                )
            )
    except (OSError, TypeError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
