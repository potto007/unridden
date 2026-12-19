#!/usr/bin/env python3
"""CPU-only JSONL fixture for the Rust supervisor and Python parity tests."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def arg(name: str) -> str:
    return sys.argv[sys.argv.index(name) + 1]


def output(data: Row) -> None:
    print(json.dumps(data), flush=True)


def sha(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def v1() -> None:
    model = Path(arg("--model")).read_text().strip()
    batched = "--batched" in sys.argv
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    ids = list(range(10, 36))
    provenance = dict(
        model_sha256=arg("--model-sha256"),
        runtime_sha256=arg("--runtime-sha256"),
        generated_tokens=0,
        callbacks_enabled=False,
        execution_mode="full",
    )
    hello = dict(
        type="hello",
        protocol_version=3,
        model_id=model,
        model_name="fixture",
        labels=labels,
        label_token_ids=ids,
        context_size=int(arg("--context")),
        batch_size=int(arg("--batch")),
        ubatch_size=int(arg("--ubatch")),
        threads=int(arg("--threads")),
        max_questions=int(arg("--max-questions")),
        batched_mode=batched,
        batched_context=int(arg("--batched-context")) if batched else 0,
        **provenance,
    )
    if "--prepared-rubric" in sys.argv and model == "local-muse-glimmer-unridden-v1":
        hello["prepared_capability"] = "rubric-prefix-v1"
    output(hello)
    resident = None
    for line in sys.stdin:
        req = json.loads(line)
        pid = req.get("prepared_id")
        if req["type"] == "invalidate":
            assert resident is not None and pid == resident[0]
            resident = None
            output(dict(type="invalidated", id=req["id"], prepared_id=pid))
            continue
        qs = req["questions"]
        first = qs[0]["id"]
        if first == "hang":
            time.sleep(30)
        if first == "crash":
            sys.exit(1)
        if first == "junk":
            print("{", flush=True)
            continue
        if first == "overflow":
            print("x" * 10000, flush=True)
            continue
        if first == "budget" or any(
            token in q["messages"][0]["content"]
            for q in qs
            for token in (
                "<|turn>",
                "<turn|>",
                "<|channel>",
                "<channel|>",
                "<|thought>",
                "<thought|>",
            )
        ):
            output(
                dict(
                    type="error",
                    id=req["id"],
                    code="invalid_request",
                    reason="budget" if first == "budget" else "control_tokens",
                )
            )
            continue
        fallback = "context" if first == "fallback" and batched else None
        batch = batched and not fallback
        result = dict(
            type="result",
            id=req["id"],
            batched_fallback=fallback,
            questions=[],
            **provenance,
        )
        if pid is None:
            resident = None
        for q in qs:
            text = q["messages"][0]["content"].encode()
            prefix = text[: q["shared_prefix_bytes"]]
            if pid:
                assert (
                    len(qs) == 1 and q["prompt_version"] == "unridden-rubric-first-v1"
                )
                assert prefix.endswith(b"\n\nSTATE:")
                result.update(prepared_id=pid, prefix_tokens=len(prefix))
            else:
                assert q["prompt_version"] == "unridden-gemma-choice-v1"
            n = len(q["labels"])
            assert q["labels"] == labels[:n] and q["answer_prefix"] == "Answer:\n"
            reused = len(prefix) if resident == (pid, prefix) else 0
            resident = (pid, prefix)
            digest = sha(text)
            logits = [float(int(digest[j], 16) % 4) for j in range(n)]
            result["questions"].append(
                dict(
                    id=q["id"],
                    label_logits=logits,
                    label_token_ids=ids[:n],
                    allowed_label_mass=0.75,
                    full_vocabulary_argmax=dict(token_id=3, logit=4.0),
                    prompt_sha256=digest,
                    prompt_tokens=len(text),
                    processed_tokens=len(text) - reused,
                    reused_tokens=reused,
                    cache_cleared=not reused,
                    evaluation_mode="batched" if batch else "sequential",
                    batch_sequences=len(qs) if batch else 1,
                    timing_ms=0.5,
                )
            )
        if first == "wrong-rubric":
            result["prepared_id"] = "f" * 64
        if first == "corrupt":
            result["generated_tokens"] = 1
        if first == "wrong":
            result["id"] = "wrong"
        if first == "mixed":
            result["questions"][0]["label_token_ids"][0] = 100
        if first == "leak":
            result["questions"][0].update(reused_tokens=1, cache_cleared=False)
            result["questions"][0]["processed_tokens"] -= 1
        output(result)


async def snapshots() -> None:
    from unridden.tests.test_snapshots_app import HELLO, DiskBackedFakeSnapshotBackend
    from unridden.tests.test_snapshots_full_profile import FULL_HELLO

    fake = DiskBackedFakeSnapshotBackend()
    fake.hello = FULL_HELLO if "--profile" in sys.argv else HELLO
    p = (await fake.start()).model_dump()
    p.update(model_sha256=arg("--model-sha256"), runtime_sha256=arg("--runtime-sha256"))
    if p["profile"] == "full-v1":
        p["steering_mode"] = False
    output(p)
    for line in sys.stdin:
        req = json.loads(line)
        op = req.pop("type")
        cid = req.pop("id")
        sid = req.get("snapshot_id")
        if op == "drop":
            data = dict(
                type="dropped", snapshot_id=sid, freed_bytes=await fake.drop(sid)
            )
        elif op == "save":
            directory = Path(req["directory"])
            assert directory.is_absolute()
            files = await fake.save(sid, directory)
            data = dict(
                type="saved",
                snapshot_id=sid,
                files={k: v.model_dump() for k, v in files.items()},
            )
        elif op == "load":
            directory = Path(req["directory"])
            assert directory.is_absolute()
            if (
                sha((directory / "state.json").read_bytes())
                != req["files"]["state.json"]
            ):
                output(
                    dict(
                        id=cid,
                        type="error",
                        code="integrity_error",
                        reason=None,
                        message="checksum mismatch",
                    )
                )
                continue
            await fake.load(sid, directory, req["files"])
            manifest = json.loads((directory / "manifest.json").read_bytes())
            data = dict(
                type="loaded",
                snapshot_id=sid,
                completed_blocks=manifest["completed_blocks"],
                kind=manifest["boundary"],
                tokens=manifest["tokens"],
                parent=manifest["parent"],
                prompt_sha256=manifest["prompt_sha256"],
                bytes=dict(lower_kv=0, h18=0, upper_kv=0, h30=0),
            )
        else:
            req.pop("mode", None)
            assert op in {
                "create",
                "evaluate",
                "promote",
                "ride",
                "state_eval",
                "vectors",
            }
            if op == "promote":
                assert req["steering"] is None
            if op == "evaluate" and req["questions"][0]["id"] == "crash":
                sys.exit(1)
            data = (await getattr(fake, op)(**req)).model_dump()
            if op == "evaluate" and req["questions"][0]["id"] == "wrong-parent":
                data["questions"][0]["snapshot"]["parent"] = "different"
            if op == "evaluate":
                data.update(
                    model_sha256=p["model_sha256"], runtime_sha256=p["runtime_sha256"]
                )
                if p["profile"] == "full-v1":
                    for row in data["questions"]:
                        row["snapshot"]["readout_source"] = "full"
        output(data | {"id": cid})


if __name__ == "__main__":
    if "--max-questions" in sys.argv:
        v1()
    else:
        import asyncio

        asyncio.run(snapshots())
