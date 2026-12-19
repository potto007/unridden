"""Building the base runtime and the worker bundle for each platform.

Nothing compiles here. CMake, git and otool are replaced by fakes that lay out
the files a real build would, so every path through the inventory, the
manifest and the dependency check runs on CPU against real bytes on disk.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.unridden import build_base_runtime as base_module
from unridden.api.native import build as worker_module
from unridden.api.native.build import TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG
from unridden.api.native.bundle import WORKER_RELATIVE, verify

VERSIONS = {"llama": "0.4.1", "llama-common": "0.4.1"}


def _library_files(bin_dir: Path, name: str, suffix: str) -> None:
    version = VERSIONS.get(name, "0.24.0")
    major = version.split(".")[0]
    if suffix == ".dylib":
        real = f"lib{name}.{version}.dylib"
        middle = f"lib{name}.{major}.dylib"
    else:
        real = f"lib{name}.so.{version}"
        middle = f"lib{name}.so.{major}"
    (bin_dir / real).write_bytes(f"{name}{suffix}".encode())
    (bin_dir / middle).symlink_to(real)
    (bin_dir / f"lib{name}{suffix}").symlink_to(middle)


class FakeBase:
    """Stands in for git, CMake and otool around `build_base_runtime.build`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
        self.configured: list[str] = []
        self.targets: tuple[str, ...] = ()
        self.dependencies: dict[str, list[str]] = {}
        self.suffix = suffix
        monkeypatch.setattr(base_module, "fetch_revision", self.fetch)
        monkeypatch.setattr(
            base_module, "resolve_commit", lambda source, name: TESTED_LLAMA_REVISION
        )
        monkeypatch.setattr(base_module, "export_headers", self.export)
        monkeypatch.setattr(base_module, "run", self.run)
        monkeypatch.setattr(base_module, "macos_dependencies", self.otool)

    def fetch(self, destination: Path, repository: str, revision: str) -> str:
        destination.mkdir(parents=True)
        return "FETCH_HEAD"

    def export(self, source: Path, name: str, headers: Path) -> None:
        (headers / "include").mkdir(parents=True)

    def run(self, command: list[str]) -> None:
        if "--build" in command:
            runtime = Path(command[command.index("--build") + 1])
            self.targets = tuple(command[command.index("--target") + 1 : -2])
            bin_dir = runtime / "bin"
            bin_dir.mkdir(parents=True)
            for name in self.targets:
                _library_files(bin_dir, name, self.suffix)
        else:
            self.configured = command

    def otool(self, library: Path) -> list[str]:
        return self.dependencies.get(
            library.name, ["@rpath/libggml-base.0.dylib", "/usr/lib/libc++.1.dylib"]
        )


def _build_base(out: Path, **overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "revision": TESTED_LLAMA_TAG,
        "llama_source": None,
        "repository": "https://example.invalid/llama.cpp.git",
        "cuda": False,
        "cuda_architectures": None,
        "native": None,
        "cuda_redistributables": False,
        "jobs": 4,
        "keep_checkout": False,
        "metal": True,
        "host": "macos-arm64",
    }
    arguments.update(overrides)
    return base_module.build(out, **arguments)


def test_a_metal_base_embeds_the_shaders_and_drops_openmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBase(monkeypatch, ".dylib")

    manifest = _build_base(tmp_path / "base")

    options = fake.configured
    for option in (
        "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON",
        "-DGGML_BLAS=ON",
        "-DGGML_BLAS_VENDOR=Apple",
        "-DGGML_OPENMP=OFF",
        "-DGGML_NATIVE=OFF",
        "-DGGML_CUDA=OFF",
        "-DCMAKE_OSX_ARCHITECTURES=arm64",
        f"-DCMAKE_OSX_DEPLOYMENT_TARGET={base_module.MACOS_DEPLOYMENT_TARGET}",
    ):
        assert option in options
    assert set(fake.targets) >= {"ggml-metal", "ggml-blas", "llama", "llama-common"}
    assert manifest["platform"] == "macos-arm64"
    assert manifest["backend"] == "metal"
    assert manifest["ggml_native"] is False
    assert manifest["cuda"] is False
    assert manifest["cpu_only"] is False
    assert manifest["macos_deployment_target"] == "14.0"
    assert sorted(manifest["runtime_sha256"]) == [
        "libggml-base.0.24.0.dylib",
        "libggml-blas.0.24.0.dylib",
        "libggml-cpu.0.24.0.dylib",
        "libggml-metal.0.24.0.dylib",
        "libggml.0.24.0.dylib",
        "libllama-common.0.4.1.dylib",
        "libllama.0.4.1.dylib",
    ]


def test_native_can_still_be_asked_for_on_metal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBase(monkeypatch, ".dylib")

    manifest = _build_base(tmp_path / "base", native=True)

    assert "-DGGML_NATIVE=OFF" not in fake.configured
    assert manifest["ggml_native"] is True


def test_a_library_outside_the_runtime_fails_the_macos_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBase(monkeypatch, ".dylib")
    fake.dependencies["libggml-cpu.0.24.0.dylib"] = [
        "/opt/homebrew/opt/libomp/lib/libomp.dylib"
    ]

    with pytest.raises(ValueError, match="libomp.dylib, outside the runtime"):
        _build_base(tmp_path / "base")


@pytest.mark.parametrize(
    "dependency",
    ["@rpath/libggml-vulkan.0.dylib", "@rpath/../../../escape/libggml-base.0.dylib"],
)
def test_an_rpath_name_the_runtime_cannot_satisfy_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: str
) -> None:
    fake = FakeBase(monkeypatch, ".dylib")
    escaped = tmp_path / "escape"
    escaped.mkdir()
    (escaped / "libggml-base.0.dylib").write_bytes(b"outside")
    fake.dependencies["libggml.0.24.0.dylib"] = [dependency]

    with pytest.raises(ValueError, match="which is not in the runtime"):
        _build_base(tmp_path / "base")


def test_a_linux_base_keeps_its_options_and_so_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBase(monkeypatch, ".so")
    fake.otool = lambda library: pytest.fail("otool is macOS only")  # type: ignore[method-assign]
    monkeypatch.setattr(base_module, "macos_dependencies", fake.otool)

    manifest = _build_base(tmp_path / "base", metal=False, host="linux-x64")

    assert not any("METAL" in option or "OSX" in option for option in fake.configured)
    assert not any("OPENMP" in option for option in fake.configured)
    assert manifest["platform"] == "linux-x64"
    assert manifest["backend"] == "cpu"
    assert manifest["cpu_only"] is True
    assert manifest["macos_deployment_target"] is None
    assert manifest["ggml_native"] is True
    assert "libggml-cpu.so.0.24.0" in manifest["runtime_sha256"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"host": "linux-x64"}, "Apple Silicon macOS"),
        ({"host": "macos-x64"}, "this machine is macos-x64"),
        ({"metal": False, "cuda": True}, "does not build on macOS"),
        ({"cuda": True}, "pick one"),
    ],
)
def test_a_backend_this_host_cannot_build_is_refused_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    message: str,
) -> None:
    fake = FakeBase(monkeypatch, ".dylib")
    monkeypatch.setattr(
        base_module, "fetch_revision", lambda *a: pytest.fail("fetched")
    )

    with pytest.raises(ValueError, match=message):
        _build_base(tmp_path / "base", **overrides)
    assert fake.configured == []


def test_otool_output_is_read_as_install_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = (
        "/tmp/libggml.0.24.0.dylib:\n"
        "\t@rpath/libggml.0.dylib (compatibility version 0.0.0, current 0.24.0)\n"
        "\t@rpath/libggml-base.0.dylib (compatibility version 0.0.0)\n"
        "\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
    )

    def otool(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[:2] == ["otool", "-L"]
        return subprocess.CompletedProcess(command, 0, report, "")

    monkeypatch.setattr(subprocess, "run", otool)

    assert base_module.macos_dependencies(Path("/tmp/libggml.0.24.0.dylib")) == [
        "@rpath/libggml.0.dylib",
        "@rpath/libggml-base.0.dylib",
        "/usr/lib/libc++.1.dylib",
    ]


def _worker_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> Path:
    FakeBase(monkeypatch, kw.pop("suffix", ".dylib"))
    base = tmp_path / "base"
    _build_base(base, **kw)
    headers = base / "headers"
    (headers / "include" / "llama.h").write_text("")
    helper = headers / "vendor" / "hash" / "sha256"
    helper.mkdir(parents=True)
    (helper / "sha256.c").write_text("")
    (helper / "sha256.h").write_text("")
    return base


class FakeCMake:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.configured: list[str] = []
        monkeypatch.setattr(subprocess, "run", self.run)

    def run(self, command: list[str], **kwargs: Any) -> None:
        if command[0] == "cmake" and "-S" in command:
            self.configured = command
        elif command[0] == "cmake":
            scratch = Path(command[command.index("--build") + 1])
            scratch.mkdir(parents=True, exist_ok=True)
            (scratch / "unridden-worker").write_bytes(b"worker")


def test_a_metal_worker_bundle_targets_the_base_macos_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _worker_base(tmp_path, monkeypatch)
    cmake = FakeCMake(monkeypatch)
    output = tmp_path / "api-worker"

    manifest = worker_module.build(base, output)

    assert "-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0" in cmake.configured
    assert manifest["platform"] == "macos-arm64"
    assert manifest["backend"] == "metal"
    assert manifest["macos_deployment_target"] == "14.0"
    assert (output / WORKER_RELATIVE).is_file()
    assert (output / "runtime" / "libggml-metal.dylib").is_symlink()
    assert verify(output)["backend"] == "metal"


def test_a_base_from_before_macos_reads_as_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _worker_base(
        tmp_path, monkeypatch, suffix=".so", metal=False, host="linux-x64"
    )
    legacy = json.loads((base / "build.json").read_text())
    for field in ("platform", "backend", "macos_deployment_target"):
        del legacy[field]
    (base / "build.json").write_text(json.dumps(legacy))
    cmake = FakeCMake(monkeypatch)

    manifest = worker_module.build(base, tmp_path / "api-worker")

    assert not any("OSX" in option for option in cmake.configured)
    assert manifest["platform"] == "linux-x64"
    assert manifest["backend"] == "cpu"
    assert manifest["macos_deployment_target"] is None


@pytest.mark.parametrize(
    ("patches", "tag", "commit", "measured"),
    [
        ([], "b13102", "7ec7912a93d09252f9ff24029c2a17e41201384a", False),
        (
            [Path("gemma4-layer-range.patch")],
            TESTED_LLAMA_TAG,
            TESTED_LLAMA_REVISION,
            True,
        ),
    ],
)
def test_base_default_pins_the_correct_tree(
    patches: list[Path], tag: str, commit: str, measured: bool
) -> None:
    assert base_module.default_revision(patches) == tag
    assert base_module.check_tested_ref(tag, commit) is measured
    assert base_module.check_tested_ref(commit, commit) is measured
    for ref in (tag, commit):
        with pytest.raises(ValueError, match="resolves to"):
            base_module.check_tested_ref(ref, "0" * 40)


def test_glimmer_vocab_gate_is_opt_in_for_custom_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _worker_base(tmp_path, monkeypatch)
    cmake = FakeCMake(monkeypatch)
    worker_module.build(base, tmp_path / "regular")
    assert "-DUNRIDDEN_CHECK_GLIMMER=ON" not in cmake.configured
    manifest = worker_module.build(base, tmp_path / "release", check_glimmer=True)
    assert "-DUNRIDDEN_CHECK_GLIMMER=ON" in cmake.configured
    assert "glimmer-vocab-test.cpp" in manifest["source_sha256"]
    assert "worker-tokenizer.h" in manifest["source_sha256"]
