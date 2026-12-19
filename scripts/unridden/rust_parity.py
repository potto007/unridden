"""Compare Python and Rust sequentially with a single local worker at a time."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from unridden.api.app import ApiConfig, ApiService, _default_backend
from unridden.api.native.bundle import read_manifest, resolve_manifest_paths
from unridden.api.schema import MUSE_GLIMMER_MODEL_ID, DecisionRequest

ROOT = Path(__file__).resolve().parents[2]
Row = dict[str, Any]
QUESTION = {
    "type": "choice",
    "instructions": "Select the closest subject of the "
    "observation. Prefer a specific subject to other. "
    "When two topics overlap, use the main action.",
    "criteria": {
        "outdoors": "Hiking, visiting natural places, walking a "
        "trail, or observing wild animals and plants in their habitat.",
        "gardening": "Growing plants, transplanting seedlings, "
        "managing a garden, dealing with pests, or tending indoor plants.",
        "cooking": "Preparing a meal, following a recipe, "
        "buying ingredients, or choosing equipment for use in a kitchen.",
        "transport": "Planning a route, taking a train, cycling "
        "to a destination, or repairing a vehicle.",
        "music": "Learning an instrument, attending a concert, "
        "or preparing for a performance.",
        "other": "The observation is too short to classify or "
        "belongs to a different subject.",
    },
}
STATES = [
    "Planted two rows of squash.",
    "Rehearsing a violin duet.",
    "Café stop on a bike ride.",
]
QUESTIONS = {
    "topic": QUESTION,
    "outdoors": {"type": "noul", "instructions": "Is this outdoors?"},
    "level": {"type": "score", "criteria": ["brief", "moderate", "detailed"]},
}
REQUESTS = [
    {"state": STATES[0], "questions": QUESTIONS},
    {"state": {"z": STATES[1], "a": ["é", 1e-6]}, "questions": {"topic": QUESTION}},
    {"state": STATES[0], "questions": dict(reversed(QUESTIONS.items()))},
]


def compare(a: Any, b: Any, path: str = "result") -> None:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k, v in a.items():
            if k != "timing_ms":
                compare(v, b[k], f"{path}.{k}")
        return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}.{i}")
        return
    if (
        isinstance(a, float)
        and isinstance(b, float)
        and "raw_label_logits" not in path
        and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    ):
        return
    if a != b:
        raise RuntimeError(f"{path} differs")


async def run(manifest: Path, model: Path, binary: Path, gpu: bool) -> None:
    worker, _ = resolve_manifest_paths(read_manifest(manifest), manifest)
    cfg = ApiConfig(
        model_path=model, worker_path=worker, manifest_path=manifest, gpu=gpu
    )
    service = ApiService(_default_backend(cfg), cfg)
    try:
        await service.start()
        if service.profile is None or service.profile.model_id != MUSE_GLIMMER_MODEL_ID:
            raise RuntimeError("This check requires a Muse Glimmer worker")
        pin = service.profile.model_sha256
        oracle = [
            (
                await service.evaluate(
                    DecisionRequest.model_validate(body), diagnostics=True
                )
            ).model_dump(exclude_none=True)
            for body in REQUESTS
        ]
    finally:
        await service.close()
    payload = dict(
        manifest=str(manifest),
        model=str(model),
        model_sha256=pin,
        question=QUESTION,
        states=STATES,
        requests=REQUESTS,
    )
    command = [str(binary)] + (["--allow-gpu"] if gpu else [])
    proc = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    output, _ = await proc.communicate(json.dumps(payload).encode())
    if proc.returncode:
        raise RuntimeError(f"Rust parity binary exited {proc.returncode}")
    results = json.loads(output)
    compare(oracle, results["ordinary"])
    cold = results["cold"]
    for i, (ref, got) in enumerate(
        zip(cold + cold[::-1], results["warm"], strict=True)
    ):
        d = got["diagnostics"]["topic"]
        expected = ref["diagnostics"]["topic"]
        compare(ref["answers"], got["answers"])
        for key in [
            "prompt_sha256",
            "raw_label_logits",
            "prompt_tokens",
            "token_mapping",
            "model_sha256",
            "runtime_sha256",
        ]:
            compare(expected[key], d[key], key)
        if expected["reused_tokens"] or bool(d["reused_tokens"]) != (i > 0):
            raise RuntimeError("Unexpected prefix reuse")
        if (
            got["usage"]["output_tokens"]
            or d["generated_tokens"]
            or d["callbacks_enabled"]
            or d["prompt_version"] != "unridden-rubric-first-v1"
        ):
            raise RuntimeError("Invalid prepared decision diagnostics")
    print(
        f"PASS ordinary={len(oracle)} cold={len(cold)} "
        f"prepared={len(results['warm'])} reversed=yes"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=ROOT / "rust/target/debug/examples/parity"
    )
    args = parser.parse_args()
    if not args.binary.is_file():
        parser.error("Build the Rust parity example first")
    if args.fixture:
        from rust.tests.test_parity import fixture

        with tempfile.TemporaryDirectory(dir=ROOT / "rust/target") as tmp:
            path = Path(tmp)
            m = fixture(path, MUSE_GLIMMER_MODEL_ID, False)
            m["prepared_capability"] = "rubric-prefix-v1"
            (path / "build.json").write_text(json.dumps(m))
            asyncio.run(run(path / "build.json", path / "model", args.binary, False))
    else:
        if args.model is None or args.manifest is None:
            parser.error("--model and --manifest are required with --allow-gpu")
        subprocess.run(
            [
                "systemctl",
                "--user",
                "list-units",
                "--state=running",
                "unridden-*.service",
            ],
            check=True,
        )
        subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv"], check=True
        )
        logging.basicConfig(filename="/tmp/llama-server.log", level=logging.DEBUG)
        asyncio.run(
            run(args.manifest.resolve(), args.model.resolve(), args.binary, True)
        )


if __name__ == "__main__":
    main()
