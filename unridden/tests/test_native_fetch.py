"""Fetching a worker bundle: flavor choice, checksums, attestation, unpacking.

No network. `download` is replaced by a copy out of a directory that stands in
for the release's asset list, so every path through the verification runs
against real bytes on disk.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from unridden.api.native import fetch as fetch_module
from unridden.api.native.bundle import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA_VERSION,
    RUNTIME_RELATIVE,
    SNAPSHOT_WORKER_RELATIVE,
    WORKER_RELATIVE,
    asset_name,
    pack,
)
from unridden.api.native.fetch import (
    CHECKSUM_FILE,
    DEFAULT_OUTPUTS,
    FetchError,
    detect_flavor,
    fetch,
    parse_checksums,
    release_tag,
    supported_platform,
)

VERSION = "0.2.0"
TAG = f"v{VERSION}"
REVISION = "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4"


def _release(tmp_path: Path, *, corrupt: bool = False) -> Path:
    """A directory of files named exactly as the release publishes them."""
    source = tmp_path / "built"
    worker = source / WORKER_RELATIVE
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"#!/bin/false\n")
    runtime = source / RUNTIME_RELATIVE
    runtime.mkdir()
    (runtime / "libggml-base.so.0.24.0").write_bytes(b"base")
    assets = tmp_path / "assets"
    assets.mkdir()
    lines = []
    # The Linux manifests are in the pre-macOS shape, naming no platform or
    # backend, which is what every Linux release so far has published.
    described: dict[str, dict[str, Any]] = {
        "cuda13": {"cuda": True, "runtime_sha256": {"libcudart.so.13": "0" * 64}},
        "cuda12": {"cuda": True, "runtime_sha256": {"libcudart.so.12": "0" * 64}},
        "cpu": {},
        "metal": {"platform": "macos-arm64", "backend": "metal", "cuda": False},
    }
    for flavor, fields in described.items():
        (source / MANIFEST_NAME).write_text(
            json.dumps(
                {
                    "schema_version": MANIFEST_SCHEMA_VERSION,
                    "llama_revision": REVISION,
                    "executable": str(WORKER_RELATIVE),
                    "runtime_dir": str(RUNTIME_RELATIVE),
                    **fields,
                }
            )
        )
        name = asset_name(VERSION, flavor)
        pack(source, assets / name)
        recorded = hashlib.sha256((assets / name).read_bytes()).hexdigest()
        if corrupt and flavor == "cuda13":
            recorded = "0" * 64
        lines.append(f"{recorded}  {name}")
    (assets / CHECKSUM_FILE).write_text("\n".join(lines) + "\n")
    return assets


def _host(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(fetch_module, "host_platform", lambda: platform)


@pytest.fixture(autouse=True)
def linux_host(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, "linux-x64")


@pytest.fixture
def offline_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    assets = _release(tmp_path)
    _serve(assets, monkeypatch)
    return assets


def _serve(assets: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def copy(url: str, destination: Path) -> Path:
        source = assets / url.rsplit("/", 1)[-1]
        if not source.is_file():
            raise FetchError(f"{url} returned HTTP 404")
        shutil.copyfile(source, destination)
        return destination

    monkeypatch.setattr(fetch_module, "download", copy)


def _no_gh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)


def _gh(monkeypatch: pytest.MonkeyPatch, returncode: int) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    def verify(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, returncode, "", "no attestation")

    monkeypatch.setattr(subprocess, "run", verify)


def test_a_verified_bundle_lands_where_the_api_looks(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)
    output = tmp_path / "build" / "api-worker"

    result = fetch(
        output=output,
        flavor="cuda13",
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )

    assert (output / WORKER_RELATIVE).is_file()
    assert (output / MANIFEST_NAME).is_file()
    assert result["tag"] == TAG
    assert result["asset"] == asset_name(VERSION, "cuda13")
    assert result["llama_revision"] == REVISION
    assert result["tested_revision"] is True
    assert result["attested"] is False


def test_a_checksum_that_does_not_match_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(_release(tmp_path, corrupt=True), monkeypatch)
    _no_gh(monkeypatch)
    output = tmp_path / "api-worker"

    with pytest.raises(FetchError, match="hashes to"):
        fetch(
            output=output,
            flavor="cuda13",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )

    assert not output.exists()


def test_a_flavor_the_release_does_not_publish_is_named(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)
    (offline_release / CHECKSUM_FILE).write_text(
        f"{'1' * 64}  {asset_name(VERSION, 'cpu')}\n"
    )

    with pytest.raises(FetchError, match="does not list"):
        fetch(
            output=tmp_path / "api-worker",
            flavor="cuda13",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )


def test_a_missing_gh_warns_but_requiring_attestation_refuses(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)

    with pytest.raises(FetchError, match="gh is not installed"):
        fetch(
            output=tmp_path / "strict",
            flavor="cpu",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=True,
        )
    assert not (tmp_path / "strict").exists()

    result = fetch(
        output=tmp_path / "lenient",
        flavor="cpu",
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )
    assert result["attested"] is False


def test_a_failing_attestation_is_a_warning_unless_it_was_required(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gh(monkeypatch, returncode=1)

    with pytest.raises(FetchError, match="attestation verify failed"):
        fetch(
            output=tmp_path / "strict",
            flavor="cpu",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=True,
        )

    _gh(monkeypatch, returncode=0)
    result = fetch(
        output=tmp_path / "attested",
        flavor="cpu",
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )
    assert result["attested"] is True


def test_an_existing_output_is_never_written_over(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)
    taken = tmp_path / "api-worker"
    taken.mkdir()

    with pytest.raises(FetchError, match="exists"):
        fetch(
            output=taken,
            flavor="cpu",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )


@pytest.mark.parametrize(
    ("driver", "expected"),
    [
        (None, "cpu"),
        ("581.15", "cuda13"),
        ("580.65.06", "cuda13"),
        ("580.64.99", "cuda12"),
        ("550.144.03", "cuda12"),
        ("525.60.13", "cuda12"),
        ("470.256.02", "cpu"),
    ],
)
def test_the_flavor_follows_the_installed_driver(
    monkeypatch: pytest.MonkeyPatch, driver: str | None, expected: str
) -> None:
    monkeypatch.setattr(
        fetch_module,
        "_driver_version",
        lambda: (
            None if driver is None else tuple(int(part) for part in driver.split("."))
        ),
    )

    flavor, reason = detect_flavor()

    assert flavor == expected
    assert reason


def test_the_release_tag_defaults_to_the_installed_version() -> None:
    assert release_tag("0.2.0") == "v0.2.0"
    assert release_tag("v0.2.0") == "v0.2.0"
    assert release_tag(None).startswith("v")


def test_checksum_lines_are_read_the_way_sha256sum_writes_them() -> None:
    parsed = parse_checksums(
        f"{'a' * 64}  first.tar.gz\n{'B' * 64} *second.tar.gz\njunk\n"
    )

    assert parsed == {"first.tar.gz": "a" * 64, "second.tar.gz": "b" * 64}
    with pytest.raises(FetchError, match="no checksums"):
        parse_checksums("nothing here\n")


def test_a_snapshot_bundle_is_fetched_by_kind(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)
    source = tmp_path / "snapshot-built"
    worker = source / SNAPSHOT_WORKER_RELATIVE
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"#!/bin/false\n")
    (source / RUNTIME_RELATIVE).mkdir()
    (source / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "llama_revision": REVISION,
                "executable": str(SNAPSHOT_WORKER_RELATIVE),
                "runtime_dir": str(RUNTIME_RELATIVE),
                "cuda": True,
                "runtime_sha256": {"libcudart.so.13": "0" * 64},
            }
        )
    )
    name = asset_name(VERSION, "cuda13", "snapshot-worker")
    pack(source, offline_release / name)
    digest = hashlib.sha256((offline_release / name).read_bytes()).hexdigest()
    with (offline_release / CHECKSUM_FILE).open("a") as sums:
        sums.write(f"{digest}  {name}\n")
    output = tmp_path / "build" / "api-snapshot-worker"

    result = fetch(
        output=output,
        kind="snapshot-worker",
        flavor="cuda13",
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )

    assert (output / SNAPSHOT_WORKER_RELATIVE).is_file()
    assert result["kind"] == "snapshot-worker"
    assert result["asset"] == name


def test_the_default_outputs_are_where_apiconfig_looks() -> None:
    from unridden.api.app import ApiConfig

    defaults = ApiConfig()
    assert defaults.manifest_path == DEFAULT_OUTPUTS["worker"] / MANIFEST_NAME
    assert defaults.snapshot_manifest_path == (
        DEFAULT_OUTPUTS["snapshot-worker"] / MANIFEST_NAME
    )
    assert defaults.snapshot_worker_path == (
        DEFAULT_OUTPUTS["snapshot-worker"] / SNAPSHOT_WORKER_RELATIVE
    )


def test_apple_silicon_installs_the_metal_bundle(
    tmp_path: Path,
    offline_release: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _no_gh(monkeypatch)
    _host(monkeypatch, "macos-arm64")
    monkeypatch.setattr(
        fetch_module,
        "_driver_version",
        lambda: pytest.fail("macOS has no NVIDIA driver to ask"),
    )
    output = tmp_path / "build" / "api-worker"

    result = fetch(
        output=output,
        flavor=None,
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )

    assert result["flavor"] == "metal"
    assert result["asset"] == f"unridden-worker-{VERSION}-macos-arm64-metal.tar.gz"
    assert (output / WORKER_RELATIVE).is_file()
    assert "flavor: metal" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("platform", "message"),
    [
        ("macos-x64", "Intel macOS is not supported"),
        ("linux-arm64", "no worker bundle is published for linux-arm64"),
        ("windows-x64", "no worker bundle is published for windows-x64"),
    ],
)
def test_an_unsupported_host_is_refused_before_any_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    message: str,
) -> None:
    _host(monkeypatch, platform)
    monkeypatch.setattr(
        fetch_module, "download", lambda url, destination: pytest.fail(url)
    )

    with pytest.raises(FetchError, match=message):
        fetch(
            output=tmp_path / "api-worker",
            flavor=None,
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )
    assert not (tmp_path / "api-worker").exists()


def test_the_snapshot_worker_stays_linux_only(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, "macos-arm64")

    with pytest.raises(FetchError, match="linux-x64 only; this machine is macos"):
        fetch(
            output=tmp_path / "api-snapshot-worker",
            kind="snapshot-worker",
            flavor=None,
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )


@pytest.mark.parametrize(
    ("platform", "flavor"),
    [("linux-x64", "metal"), ("macos-arm64", "cuda13"), ("macos-arm64", "cpu")],
)
def test_a_flavor_for_another_platform_is_refused(
    tmp_path: Path,
    offline_release: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    flavor: str,
) -> None:
    _host(monkeypatch, platform)

    with pytest.raises(FetchError, match=f"flavor {flavor} is built for"):
        fetch(
            output=tmp_path / "api-worker",
            flavor=flavor,
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )


def test_the_published_platforms_pass_through() -> None:
    assert supported_platform("linux-x64") == "linux-x64"
    assert supported_platform("macos-arm64") == "macos-arm64"


@pytest.mark.parametrize(
    ("flavor", "fields", "message"),
    [
        ("metal", {}, "platform 'linux-x64', not 'macos-arm64'"),
        ("metal", {"platform": "macos-arm64"}, "backend 'cpu', not 'metal'"),
        ("cuda13", {}, "backend 'cpu', not 'cuda'"),
        (
            "cuda12",
            {"cuda": True, "runtime_sha256": {"libcudart.so.13": "0" * 64}},
            "carries major 13",
        ),
        (
            "cuda12",
            {
                "cuda": True,
                "runtime_sha256": {
                    "libcudart.so.12": "0" * 64,
                    "libcudart.so.13": "1" * 64,
                },
            },
            "carries major 12, 13",
        ),
        ("cpu", {"executable": str(SNAPSHOT_WORKER_RELATIVE)}, "executable"),
    ],
)
def test_a_bundle_that_is_not_what_its_name_says_is_not_installed(
    tmp_path: Path,
    offline_release: Path,
    monkeypatch: pytest.MonkeyPatch,
    flavor: str,
    fields: dict[str, Any],
    message: str,
) -> None:
    _no_gh(monkeypatch)
    _host(monkeypatch, "macos-arm64" if flavor == "metal" else "linux-x64")
    source = tmp_path / "mislabelled"
    executable = Path(fields.get("executable", str(WORKER_RELATIVE)))
    (source / executable).parent.mkdir(parents=True)
    (source / executable).write_bytes(b"#!/bin/false\n")
    (source / RUNTIME_RELATIVE).mkdir()
    (source / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "llama_revision": REVISION,
                "executable": str(WORKER_RELATIVE),
                "runtime_dir": str(RUNTIME_RELATIVE),
                **fields,
            }
        )
    )
    name = asset_name(VERSION, flavor)
    (offline_release / name).unlink()
    pack(source, offline_release / name)
    digest = hashlib.sha256((offline_release / name).read_bytes()).hexdigest()
    (offline_release / CHECKSUM_FILE).write_text(f"{digest}  {name}\n")
    output = tmp_path / "build" / "api-worker"

    with pytest.raises(FetchError, match=message):
        fetch(
            output=output,
            flavor=flavor,
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )

    assert not output.exists()
    assert list(output.parent.iterdir()) == []


@pytest.mark.parametrize("contents", [True, False])
def test_a_directory_that_appears_during_the_fetch_is_left_alone(
    tmp_path: Path,
    offline_release: Path,
    monkeypatch: pytest.MonkeyPatch,
    contents: bool,
) -> None:
    output = tmp_path / "build" / "api-worker"
    real_check = fetch_module.check_bundle

    def someone_else(manifest: dict[str, Any], **kwargs: Any) -> None:
        real_check(manifest, **kwargs)
        output.mkdir()
        if contents:
            (output / "theirs.txt").write_text("keep me")

    monkeypatch.setattr(fetch_module, "check_bundle", someone_else)
    _no_gh(monkeypatch)

    with pytest.raises(FetchError, match="output exists"):
        fetch(
            output=output,
            flavor="cpu",
            requested_version=VERSION,
            repository="potto007/unridden",
            require_attestation=False,
        )

    assert [path.name for path in output.iterdir()] == (
        ["theirs.txt"] if contents else []
    )
    assert sorted(path.name for path in output.parent.iterdir()) == ["api-worker"]


def test_an_output_name_at_the_filename_limit_still_installs(
    tmp_path: Path, offline_release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_gh(monkeypatch)
    output = tmp_path / ("w" * 255)

    fetch(
        output=output,
        flavor="cpu",
        requested_version=VERSION,
        repository="potto007/unridden",
        require_attestation=False,
    )

    assert (output / WORKER_RELATIVE).is_file()


@pytest.mark.parametrize(
    ("version", "refused"), [((13, 6, 1), True), ((14, 0), False), ((26, 1), False)]
)
def test_the_metal_bundle_needs_its_deployment_target(
    monkeypatch: pytest.MonkeyPatch, version: tuple[int, ...], refused: bool
) -> None:
    monkeypatch.setattr(fetch_module, "_macos_version", lambda: version)

    if refused:
        with pytest.raises(
            FetchError, match="needs macOS 14.0 or newer; this Mac runs 13.6.1"
        ):
            supported_platform("macos-arm64")
    else:
        assert supported_platform("macos-arm64") == "macos-arm64"


@pytest.mark.parametrize("platform_name", [sys.platform, "plan9"])
def test_publishing_never_replaces_what_is_at_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "build.json").write_text("ours")
    empty = tmp_path / "empty"
    empty.mkdir()
    marker = empty.stat().st_ino

    with pytest.raises(FileExistsError):
        fetch_module._rename_noreplace(staged, empty)

    assert empty.stat().st_ino == marker
    assert list(empty.iterdir()) == []
    assert (staged / "build.json").read_text() == "ours"

    fetch_module._rename_noreplace(staged, tmp_path / "fresh")
    assert (tmp_path / "fresh" / "build.json").read_text() == "ours"
    assert not staged.exists()


def test_the_fallback_never_replaces_a_directory_filled_after_its_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "plan9")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "build.json").write_text("ours")
    target = tmp_path / "api-worker"
    real_rename = Path.rename

    def someone_writes_first(self: Path, destination: Path) -> Path:
        (target / "theirs.txt").write_text("keep me")
        return real_rename(self, destination)

    monkeypatch.setattr(Path, "rename", someone_writes_first)

    with pytest.raises(OSError):
        fetch_module._rename_noreplace(staged, target)

    assert (target / "theirs.txt").read_text() == "keep me"
    assert (staged / "build.json").read_text() == "ours"


def test_a_nul_in_the_output_is_refused_before_libc_sees_it(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()

    with pytest.raises(ValueError, match="null byte"):
        fetch_module._rename_noreplace(staged, tmp_path / "api\0worker")

    assert staged.is_dir()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["staged"]
