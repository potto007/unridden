"""Install a published worker bundle instead of compiling one.

`unridden-api worker fetch` downloads the release asset built for the
installed unridden version, checks it against the release's `SHA256SUMS`,
asks `gh attestation verify` whether GitHub actually built it, and unpacks it
into `build/api-worker`, where `ApiConfig`'s defaults already look.

Nothing here weakens the startup checks. A fetched bundle carries the same
manifest a local build writes, and the API still re-hashes the executable,
every runtime library and the model before the worker is allowed to start.
What this replaces is the compiler, not the verification.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any

from unridden.api.native.build import TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG
from unridden.api.native.bundle import (
    FLAVOR_BACKENDS,
    FLAVORS,
    KIND_PLATFORMS,
    KINDS,
    LINUX_PLATFORM,
    MACOS_MINIMUM,
    MACOS_PLATFORM,
    MANIFEST_NAME,
    PLATFORM_FLAVORS,
    asset_name,
    flavor_platform,
    host_platform,
    read_manifest,
    unpack,
)

LOGGER = logging.getLogger("unridden.api.native.fetch")

RELEASE_REPOSITORY = "potto007/unridden"
CHECKSUM_FILE = "SHA256SUMS"
# Where each kind lands by default: the paths `ApiConfig` already looks in.
DEFAULT_OUTPUTS = {
    "worker": Path("build/api-worker"),
    "snapshot-worker": Path("build/api-snapshot-worker"),
}
DOWNLOAD_TIMEOUT = 120.0

# The driver each CUDA flavor needs, from NVIDIA's own minimum-driver table.
# CUDA 13.x wants 580.65.06 or newer on Linux x86_64; CUDA 12.x runs on
# 525.60.13 or newer through minor version compatibility.
CUDA13_MINIMUM_DRIVER = (580, 65)
CUDA12_MINIMUM_DRIVER = (525, 60)


class FetchError(ValueError):
    """The bundle could not be installed. Nothing was left behind."""


def _driver_version() -> tuple[int, ...] | None:
    """The NVIDIA driver version, or None when there is no usable nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        report = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if report.returncode != 0:
        return None
    first = report.stdout.strip().splitlines()
    if not first:
        return None
    parts = first[0].strip().split(".")
    if not parts or not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _version(text: str) -> tuple[int, ...]:
    parts = text.split(".")
    return tuple(int(part) for part in parts) if all(p.isdigit() for p in parts) else ()


def _macos_version() -> tuple[int, ...]:
    return _version(platform.mac_ver()[0])


def supported_platform(host: str | None = None) -> str:
    """This machine's release platform, or a refusal that says what it saw."""
    name = host_platform() if host is None else host
    if name == MACOS_PLATFORM:
        running = _macos_version()
        if running and running < _version(MACOS_MINIMUM):
            raise FetchError(
                f"the Metal bundle needs macOS {MACOS_MINIMUM} or newer; this Mac "
                f"runs {'.'.join(str(part) for part in running)}"
            )
    if name in PLATFORM_FLAVORS:
        return name
    if name == "macos-x64":
        raise FetchError(
            "Intel macOS is not supported: the macOS bundle is built for Apple "
            f"Silicon ({MACOS_PLATFORM}) only. Under Rosetta, run an arm64 Python"
        )
    published = ", ".join(PLATFORM_FLAVORS)
    raise FetchError(
        f"no worker bundle is published for {name}; releases cover "
        f"{published}. Build the worker from source instead"
    )


def detect_flavor(host: str = LINUX_PLATFORM) -> tuple[str, str]:
    """Pick a flavor for this platform, from the installed driver on Linux."""
    if host == MACOS_PLATFORM:
        return "metal", "Apple Silicon macOS runs the Metal build"
    driver = _driver_version()
    if driver is None:
        return "cpu", "no usable nvidia-smi, so no GPU is assumed"
    printed = ".".join(str(part) for part in driver)
    if driver[:2] >= CUDA13_MINIMUM_DRIVER:
        return "cuda13", f"driver {printed} supports CUDA 13"
    if driver[:2] >= CUDA12_MINIMUM_DRIVER:
        return "cuda12", f"driver {printed} supports CUDA 12 but not CUDA 13"
    return "cpu", f"driver {printed} is older than CUDA 12 requires"


def release_tag(requested: str | None) -> str:
    if requested is None:
        try:
            requested = installed_version("unridden")
        except PackageNotFoundError as error:  # pragma: no cover - install shape
            raise FetchError(
                "unridden is not installed, so its version is unknown; pass --version"
            ) from error
    return requested if requested.startswith("v") else f"v{requested}"


def download(url: str, destination: Path) -> Path:
    request = urllib.request.Request(url, headers={"User-Agent": "unridden-fetch"})
    try:
        with (
            urllib.request.urlopen(  # noqa: S310 - https URL built from constants
                request, timeout=DOWNLOAD_TIMEOUT
            ) as response,
            destination.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
    except urllib.error.HTTPError as error:
        raise FetchError(f"{url} returned HTTP {error.code}") from error
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        raise FetchError(f"could not download {url}: {error}") from error
    return destination


def parse_checksums(text: str) -> dict[str, str]:
    """Read `sha256sum` output: a hex digest, separator, then a file name."""
    checksums: dict[str, str] = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(\S+)", line.strip())
        if match:
            checksums[match.group(2)] = match.group(1).lower()
    if not checksums:
        raise FetchError(f"{CHECKSUM_FILE} lists no checksums")
    return checksums


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_attestation(archive: Path, repository: str, *, required: bool) -> bool:
    """Ask GitHub whether it built this file. Absent `gh` is a warning."""
    if shutil.which("gh") is None:
        message = (
            "gh is not installed, so the GitHub build attestation for "
            f"{archive.name} was not checked"
        )
        if required:
            raise FetchError(message)
        LOGGER.warning("%s", message)
        return False
    report = subprocess.run(
        ["gh", "attestation", "verify", str(archive), "--repo", repository],
        capture_output=True,
        text=True,
        check=False,
    )
    if report.returncode == 0:
        return True
    detail = (report.stderr or report.stdout).strip().splitlines()
    message = (
        f"gh attestation verify failed for {archive.name}: "
        f"{detail[-1] if detail else 'no output'}"
    )
    if required:
        raise FetchError(message)
    LOGGER.warning("%s", message)
    return False


def check_bundle(
    manifest: dict[str, Any], *, name: str, kind: str, flavor: str
) -> None:
    """The unpacked manifest describes the bundle its asset name promised.

    A manifest from before macOS bundles names no platform or backend and is
    a Linux CUDA or CPU build, which is how it is read here.
    """
    expected = {
        "platform": flavor_platform(flavor),
        "backend": FLAVOR_BACKENDS[flavor],
        "executable": str(KINDS[kind]),
    }
    found = {
        "platform": manifest.get("platform", LINUX_PLATFORM),
        "backend": manifest.get(
            "backend", "cuda" if manifest.get("cuda", False) else "cpu"
        ),
        "executable": manifest.get("executable"),
    }
    for field, value in expected.items():
        if found[field] != value:
            raise FetchError(
                f"{name} holds a bundle with {field} {found[field]!r}, not {value!r}"
            )
    if flavor.startswith("cuda"):
        wanted = flavor.removeprefix("cuda")
        libraries = manifest.get("runtime_sha256")
        majors = {
            library.removeprefix("libcudart.so.").split(".")[0]
            for library in (libraries if isinstance(libraries, dict) else {})
            if library.startswith("libcudart.so.")
        }
        if majors != {wanted}:
            found_majors = ", ".join(sorted(majors)) or "none"
            raise FetchError(
                f"{name} must carry libcudart.so.{wanted} and no other CUDA "
                f"runtime; it carries major {found_majors}"
            )


AT_FDCWD = -100
RENAME_NOREPLACE = 1
RENAME_EXCL = 0x4
NOT_SUPPORTED = {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}


def _rename_noreplace(source: Path, target: Path) -> None:
    """Rename `source` to `target` in one step that never replaces `target`.

    `renameat2(RENAME_NOREPLACE)` on Linux and `renamex_np(RENAME_EXCL)` on
    macOS make the existence check and the rename one kernel operation, so
    the target is either absent and then complete, or left as it was. Where
    neither is available, `mkdir` claims the target and the rename replaces
    only that empty directory this call just made; a rename that finds it no
    longer empty fails rather than replace it.
    """
    old, new = os.fsencode(source), os.fsencode(target)
    if b"\0" in old or b"\0" in new:
        raise ValueError("embedded null byte")
    libc = ctypes.CDLL(None, use_errno=True)
    result: int | None = None
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(old, new, RENAME_EXCL)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(AT_FDCWD, old, AT_FDCWD, new, RENAME_NOREPLACE)
    if result == 0:
        return
    code = errno.ENOSYS if result is None else ctypes.get_errno()
    if code not in NOT_SUPPORTED:
        raise OSError(code, os.strerror(code), str(target))
    target.mkdir()
    try:
        source.rename(target)
    except OSError:
        with contextlib.suppress(OSError):
            target.rmdir()
        raise


def install(archive: Path, output: Path, *, name: str, kind: str, flavor: str) -> None:
    """Unpack beside `output`, check it, then move it into place.

    The bundle is staged in a private sibling directory and published with
    one rename that refuses to replace anything at `output`, so `output` is
    either absent or a complete, checked bundle. A failure removes only the
    staging directory.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".unridden-fetch-", dir=output.parent))
    try:
        staged = unpack(archive, staging / "bundle")
        check_bundle(
            read_manifest(staged / MANIFEST_NAME), name=name, kind=kind, flavor=flavor
        )
        try:
            _rename_noreplace(staged, output)
        except FileExistsError as error:
            raise FetchError("output exists; choose a new directory") from error
        except OSError as error:
            raise FetchError(
                f"could not move the bundle to {output}: {error}"
            ) from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def fetch(
    *,
    output: Path,
    kind: str = "worker",
    flavor: str | None,
    requested_version: str | None,
    repository: str,
    require_attestation: bool,
) -> dict[str, object]:
    if output.exists():
        raise FetchError("output exists; choose a new directory")
    if kind not in KINDS:
        raise FetchError(f"unknown bundle kind {kind}")
    host = supported_platform()
    if host not in KIND_PLATFORMS[kind]:
        raise FetchError(
            f"{kind} bundles are published for "
            f"{', '.join(KIND_PLATFORMS[kind])} only; this machine is {host}"
        )
    if flavor is None:
        flavor, reason = detect_flavor(host)
        print(f"flavor: {flavor} ({reason})")
    elif flavor not in FLAVORS:
        raise FetchError(f"unknown flavor {flavor}")
    elif flavor_platform(flavor) != host:
        raise FetchError(
            f"flavor {flavor} is built for {flavor_platform(flavor)}; "
            f"this machine is {host}"
        )
    tag = release_tag(requested_version)
    name = asset_name(tag.removeprefix("v"), flavor, kind)
    base = f"https://github.com/{repository}/releases/download/{tag}"

    with tempfile.TemporaryDirectory(prefix="unridden-fetch-") as scratch:
        staging = Path(scratch)
        sums = download(f"{base}/{CHECKSUM_FILE}", staging / CHECKSUM_FILE)
        checksums = parse_checksums(sums.read_text())
        expected = checksums.get(name)
        if expected is None:
            raise FetchError(
                f"{CHECKSUM_FILE} for {tag} does not list {name}; "
                f"the release publishes: {', '.join(sorted(checksums))}"
            )
        archive = download(f"{base}/{name}", staging / name)
        actual = digest(archive)
        if actual != expected:
            raise FetchError(
                f"{name} hashes to {actual}, not the {expected} {CHECKSUM_FILE} records"
            )
        attested = verify_attestation(archive, repository, required=require_attestation)
        install(archive, output, name=name, kind=kind, flavor=flavor)

    manifest = read_manifest(output / MANIFEST_NAME)
    revision = str(manifest.get("llama_revision", ""))
    tested = revision == TESTED_LLAMA_REVISION
    return {
        "output": str(output),
        "tag": tag,
        "kind": kind,
        "flavor": flavor,
        "asset": name,
        "sha256": actual,
        "attested": attested,
        "llama_revision": revision,
        "tested_revision": tested,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="unridden-api worker fetch")
    add_arguments(parser)
    return run(parser, parser.parse_args(argv))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory to unpack into; must not exist. Default "
        f"{DEFAULT_OUTPUTS['worker']} (snapshot-worker: "
        f"{DEFAULT_OUTPUTS['snapshot-worker']}), which is where the API already looks",
    )
    parser.add_argument(
        "--kind",
        choices=tuple(KINDS),
        default="worker",
        help="which bundle to install. snapshot-worker serves the experimental /v2 "
        "snapshot routes and links a patched llama.cpp (ADR 0006); it is "
        "published for Linux only. Default worker",
    )
    parser.add_argument(
        "--flavor",
        choices=FLAVORS,
        default=None,
        help="which build to install. Default: metal on Apple Silicon macOS; "
        "on Linux, chosen from the NVIDIA driver nvidia-smi reports, or cpu when "
        "there is none",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="release tag to install, with or without the leading v. "
        "Default: the installed unridden version",
    )
    parser.add_argument(
        "--repository",
        default=RELEASE_REPOSITORY,
        help=f"GitHub repository publishing the release. Default {RELEASE_REPOSITORY}",
    )
    parser.add_argument(
        "--require-attestation",
        action="store_true",
        help="fail instead of warning when the GitHub build attestation cannot "
        "be verified, including when gh is not installed",
    )


def run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    try:
        result = fetch(
            output=args.output or DEFAULT_OUTPUTS[args.kind],
            kind=args.kind,
            flavor=args.flavor,
            requested_version=args.version,
            repository=args.repository,
            require_attestation=args.require_attestation,
        )
    except (FetchError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    if result["tested_revision"]:
        print(
            f"llama.cpp {result['llama_revision']} is the tested revision "
            f"({TESTED_LLAMA_TAG}); the published measurements were taken on it."
        )
    else:
        print(
            f"llama.cpp {result['llama_revision']} is NOT the tested revision "
            f"{TESTED_LLAMA_REVISION} ({TESTED_LLAMA_TAG}); the published "
            "measurements may not reproduce."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
