"""Run the Python API and compiled standalone Rust server against identical fakes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from unridden.api.app import ApiConfig, create_app
from unridden.api.compiler import PROMPT_VERSION
from unridden.api.native.bundle import bundle_digest, digest
from unridden.api.schema import MODEL_ID, MUSE_GLIMMER_MODEL_ID, QWEN4_MODEL_ID

ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(
    os.getenv("UNRIDDEN_TEST_SERVER", ROOT / "rust/target/debug/unridden-server")
).resolve()
Row = dict[str, Any]
CHOICE = {
    "type": "choice",
    "instructions": "Choose",
    "criteria": {"z": "first", "a": None, "b": {"é": [2, 1]}},
}
SCORE = {"type": "score", "criteria": ["bad", "fine", "great"]}
NOUL = {"type": "noul", "criteria": {"true": "yes", "false": "no"}}
BODY = {
    "state": {"β": [1e-6, 1e20, None, False], "a": "café\n東京"},
    "questions": {"hidden-id": CHOICE, "score": SCORE, "binary": NOUL},
}


def fixture(path: Path, model: str, snapshot: bool) -> Row:
    worker = path / "worker"
    worker.write_text(
        f"#!{sys.executable}\n" + Path(__file__).with_name("worker.py").read_text()
    )
    worker.chmod(0o700)
    (path / "model").write_text(model)
    runtime = path / "runtime"
    runtime.mkdir(exist_ok=True)
    lib = runtime / "lib"
    lib.write_text("fixture")
    checksums = {"lib": digest(lib)}
    manifest = dict(
        schema_version=2,
        executable="worker",
        executable_sha256=digest(worker),
        runtime_dir="runtime",
        runtime_sha256=checksums,
        runtime_bundle_sha256=bundle_digest(checksums),
        llama_revision="fixture",
        execution_mode="full",
        generated_tokens=0,
        callbacks_enabled=False,
    )
    if snapshot:
        manifest.update(
            protocol="unridden-snapshot-v1",
            profiles={"split18-30-v1": "split18-30", "full-v1": "full"},
        )
    (path / "build.json").write_text(json.dumps(manifest))
    return manifest


@asynccontextmanager
async def pair(
    path: Path,
    model: str = MODEL_ID,
    profile: str = "",
    calibrate: bool = False,
    batched: bool = False,
    host_bytes: int = 2**31,
    gateway: bool = False,
    combined: bool = False,
) -> AsyncIterator[tuple[httpx.AsyncClient, httpx.AsyncClient]]:
    m = fixture(path, model, bool(profile))
    sock = path / "s"
    sock.unlink(missing_ok=True)
    manifest = path / "build.json"
    worker = path / "worker"
    model_path = path / "model"
    table = path / "table.json"
    gate = path / "gate.json"
    args = [
        str(SERVER),
        "--uds",
        str(sock),
        "--model-path",
        str(model_path),
        "--manifest",
        str(manifest),
    ]
    if batched:
        args += ["--batched"]
    if calibrate:
        table.write_text(
            json.dumps(
                dict(
                    model_sha256=digest(model_path),
                    runtime_sha256=m["runtime_bundle_sha256"],
                    prompt_version=PROMPT_VERSION,
                    type_fallbacks={"choice": 1.25},
                    buckets={
                        "score:3": dict(
                            question_type="score",
                            option_count=3,
                            sample_count=10,
                            raw_temperature=1.5,
                            temperature=1.5,
                            clamped=False,
                            raw_nll=1.2,
                            calibrated_nll=1.1,
                        )
                    },
                )
            )
        )
        gate.write_text(
            json.dumps(dict(high_margin_threshold=1.0, low_margin_threshold=0.0))
        )
        args += ["--calibration-table", str(table), "--gate-config", str(gate)]
    if profile:
        if not combined:
            args += ["--no-v1"]
        args += [
            "--snapshots",
            "--snapshot-profile",
            profile,
            "--snapshot-manifest",
            str(manifest),
            "--snapshot-store-dir",
            "rust-store",
            "--snapshot-host-bytes",
            str(host_bytes),
        ]
    if gateway:
        args += ["--gateway"]
    cfg = ApiConfig(
        model_path=model_path,
        worker_path=worker,
        manifest_path=manifest,
        batched=batched,
        calibration_table_path=table if calibrate else None,
        gate_config_path=gate if calibrate else None,
        v1_enabled=not profile or combined,
        snapshots_enabled=bool(profile),
        snapshot_worker_path=worker,
        snapshot_manifest_path=manifest,
        snapshot_store_dir=path / "python-store",
        snapshot_profile="full-v1" if profile == "full-v1" else "split18-30-v1",
        snapshot_host_bytes=host_bytes,
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        proc = await asyncio.create_subprocess_exec(*args, cwd=path)
        try:
            async with asyncio.timeout(12):
                while not sock.exists():
                    assert proc.returncode is None
                    await asyncio.sleep(0.02)
            async with (
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://local"
                ) as py,
                httpx.AsyncClient(
                    transport=httpx.AsyncHTTPTransport(uds=str(sock)),
                    base_url="http://local",
                ) as rs,
            ):
                if gateway:
                    from unridden.harness.app import create_app as make_gateway

                    front = make_gateway(transport=httpx.ASGITransport(app=app))
                    async with (
                        front.router.lifespan_context(front),
                        httpx.AsyncClient(
                            transport=httpx.ASGITransport(app=front),
                            base_url="http://local",
                        ) as harness,
                    ):
                        yield harness, rs
                else:
                    yield py, rs
        finally:
            if proc.returncode is None:
                proc.terminate()
            await asyncio.wait_for(proc.wait(), 5)


@pytest.fixture(autouse=True)
def local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def equal(a: Any, b: Any) -> None:
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a, b)
        for k, v in a.items():
            if k not in {"created_at", "expires_at"}:
                equal(v, b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif isinstance(a, float):
        assert b == pytest.approx(a, abs=1e-12, rel=1e-12)
    else:
        assert a == b


@pytest.mark.parametrize(
    ("model", "batched", "calibrate"),
    [
        (MODEL_ID, False, False),
        (MUSE_GLIMMER_MODEL_ID, False, True),
        (QWEN4_MODEL_ID, False, False),
        (MODEL_ID, True, False),
    ],
)
async def test_v1(tmp_path: Path, model: str, batched: bool, calibrate: bool) -> None:
    async with pair(tmp_path, model, batched=batched, calibrate=calibrate) as clients:
        for path in ["/health", "/v1/models"]:
            equal(*[(await c.get(path)).json() for c in clients])
        cases: list[tuple[str, Row, int]] = [
            ("", BODY, 200),
            ("?diagnostics=true", BODY, 200),
            ("?diagnostics=true&probe=true", BODY, 200 if calibrate else 422),
            ("?probe=true", BODY, 422),
            ("", BODY | {"model": "unknown"}, 404),
            ("", BODY | {"extra": False}, 422),
            ("", BODY | {"questions": {}}, 422),
            ("", BODY | {"state": None}, 422),
            ("", BODY | {"state": 1}, 422),
            ("", BODY | {"questions": {"q": SCORE | {"criteria": [None, "ok"]}}}, 422),
            ("", BODY | {"questions": {"q": CHOICE | {"instructions": False}}}, 422),
            (
                "",
                BODY
                | {
                    "questions": {
                        "q": CHOICE | {"instructions": {"text": "<|thought>"}}
                    }
                },
                422,
            ),
            ("", BODY | {"state": "<|turn>"}, 422),
            ("", BODY | {"questions": {"n": {"type": "noul"}}}, 422),
            (
                "",
                BODY | {"questions": {"q": {"type": "choice", "criteria": {"a": "x"}}}},
                422,
            ),
            (
                "",
                BODY
                | {
                    "questions": {
                        "a": {
                            "type": "choice",
                            "criteria": {str(i): None for i in range(27)},
                        }
                    }
                },
                422,
            ),
            ("", BODY | {"questions": {"budget": SCORE}}, 422),
            (
                "?diagnostics=1",
                BODY | {"questions": {"fallback": CHOICE, "q": SCORE}},
                200,
            ),
            ("?diagnostics=1", BODY | {"questions": {"x": NOUL, "y": CHOICE}}, 200),
            ("?diagnostics=1", BODY | {"questions": {"x": CHOICE}}, 200),
            ("", BODY | {"questions": {"corrupt": CHOICE}}, 500),
        ]
        for i, (query, body, status) in enumerate(cases):
            path = ("/v1/decisions" if i % 2 else "/v1/systemone") + query
            answers = [await c.post(path, json=body) for c in clients]
            assert all(r.status_code == status for r in answers), [
                r.text for r in answers
            ]
            equal(*[r.json() for r in answers])
            if status == 200:
                assert list(answers[1].json()["answers"]) == list(body["questions"])
                if "diagnostics" in answers[1].json():
                    assert (
                        answers[1].json()["diagnostics"][next(iter(body["questions"]))][
                            "reused_tokens"
                        ]
                        == 0
                    )


async def sequence(c: httpx.AsyncClient, depth: int, disk: bool = False) -> list[Row]:
    items = []

    async def post(route: str, body: Row, status: int = 200) -> Row:
        resp = await c.post("/v2/" + route, json=body)
        assert resp.status_code == status, resp.text
        data: Row = resp.json()
        items.append(data)
        return data

    items.append((await c.get("/v2/models")).json())
    cfg = dict(
        input={"kind": "context", "state": BODY["state"]},
        ttl_seconds=600,
        checkpoints=[18 if depth == 30 else depth],
        persistence="disk" if disk else "memory",
    )
    await post("snapshots", cfg | {"checkpoints": [12]}, 422)
    created = await post("snapshots", cfg)
    sid = created["snapshots"][0]["id"]
    parent = "/v2/snapshots/" + sid
    ref = {"id": sid, "relationship": "followup"}
    req = dict(
        snapshot=ref, questions=BODY["questions"], readout={"completed_blocks": depth}
    )
    await post("decisions", req | {"readout": {"completed_blocks": 18}}, 422)
    meta = (await c.get(parent)).json()
    first = await post("decisions", req)
    await post("decisions", req | {"questions": {"another": SCORE}})
    again = await post("decisions", req)
    assert first["answers"] == again["answers"]
    assert meta == (await c.get(parent)).json()
    assert again["snapshot_usage"]["promotion"] == ("reused" if depth == 30 else "none")
    saved = await post(
        "decisions", req | {"questions": {"x": CHOICE}, "save_result_snapshot": True}
    )
    child = saved["snapshot_usage"]["child"]["x"]
    for relationship in ["followup", "replace_question"]:
        await post(
            "decisions", req | {"snapshot": {"id": child, "relationship": relationship}}
        )
    await post(
        "decisions",
        req | {"snapshot": {"id": sid, "relationship": "replace_question"}},
        409,
    )
    await post(
        "decisions",
        req | {"snapshot": {"id": "missing", "relationship": "followup"}},
        404,
    )
    await post(
        "state-evaluations",
        dict(
            snapshot=ref,
            prompt="read",
            readout={
                "completed_blocks": depth,
                "export": ["last_residual", "top_logits"],
                "top_logits": 2,
            },
            save_result_snapshot=True,
        ),
    )
    await post("rider", dict(snapshot=ref, prompt="read", max_tokens=2, top_logits=1))
    k = "h18" if depth == 30 else "final"
    v = await c.get(parent + f"/vectors?which={k}&row_end=2")
    assert v.status_code == 200
    items.append(v.json())
    assert (await c.delete(parent)).status_code == 409
    assert (await c.delete("/v2/snapshots/" + child)).status_code == 200
    assert (await c.get("/v2/snapshots/" + child)).status_code == 404
    return items


def normalize(v: Any) -> Any:
    mapping: dict[str, str] = {}
    return json.loads(
        re.sub(
            r"snap_[a-f0-9]{32}",
            lambda m: mapping.setdefault(m[0], f"id{len(mapping)}"),
            json.dumps(v, sort_keys=True),
        )
    )


@pytest.mark.parametrize(("profile", "depth"), [("split18-30-v1", 30), ("full-v1", 42)])
async def test_snapshots(tmp_path: Path, profile: str, depth: int) -> None:
    async with pair(tmp_path, profile=profile) as clients:
        equal(*[normalize(await sequence(c, depth, True)) for c in clients])
    async with pair(tmp_path, profile=profile) as clients:
        for c, store in zip(clients, ["python-store", "rust-store"], strict=True):
            entries = [
                json.loads(p.read_bytes())
                for p in (tmp_path / store).glob("snap_*/manifest.json")
            ]
            sid = next(r["snapshot_id"] for r in entries if not r["parent"])
            resp = await c.post(
                "/v2/decisions",
                json={
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": BODY["questions"],
                    "readout": {"completed_blocks": depth},
                },
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["snapshot_usage"]["promotion"] == (
                "reused" if depth == 30 else "none"
            )


async def test_store_full(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="split18-30-v1", host_bytes=1) as clients:
        responses = [
            await c.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "state"},
                    "checkpoints": [18, 30],
                    "ttl_seconds": 5,
                },
            )
            for c in clients
        ]
        assert [r.status_code for r in responses] == [507, 507]
        equal(*[r.json() for r in responses])


async def test_gateway(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1", gateway=True) as clients:
        equal(*[(await c.get("/v1/models")).json() for c in clients])
        results = []
        for client in clients:
            assert (await client.get("/health")).json() == {
                "status": "ok",
                "backend": "ok",
            }
            for route in [
                "/v2/snapshots",
                "/v2/rider",
                "/v2/state-evaluations",
                "/v1/systemone",
            ]:
                assert (await client.post(route, json={})).status_code == 404
            created = await client.post("/v1/contexts", json={"state": BODY["state"]})
            assert created.status_code == 201, created.text
            cid = created.json()["context_id"]
            assert (await client.get(f"/v1/contexts/{cid}")).json()[
                "completed_blocks"
            ] == 42
            qs = {str(i): CHOICE for i in range(33)}
            manual = await client.post(
                "/v1/decisions", json={"questions": qs, "context_id": cid}
            )
            assert manual.status_code == 200, manual.text
            result = manual.json()
            assert result["execution"]["decision_batches"] == 2 and list(
                result["answers"]
            ) == list(qs)
            assert (await client.delete(f"/v1/contexts/{cid}")).json() == {
                "deleted": cid
            }
            assert (await client.get(f"/v1/contexts/{cid}")).status_code == 404
            events = []
            for body in [
                BODY,
                BODY | {"questions": {"x": SCORE}},
                BODY | {"state": "changed"},
                BODY,
            ]:
                reply = await client.post("/v1/decisions", json=body)
                assert reply.status_code == 200, reply.text
                assert reply.headers["cache-control"] == "no-store"
                assert "httponly" in reply.headers["set-cookie"].lower()
                data = reply.json()
                assert data["usage"]["output_tokens"] == 0
                usage = data["context_usage"]
                assert "context_id" not in usage
                events.append(
                    [
                        usage["cache"],
                        usage["capture_reason"],
                        data["answers"],
                        data["usage"],
                    ]
                )
            assert [e[0] for e in events] == ["miss", "hit", "miss", "miss"]
            results.append([result["answers"], result["usage"], events])
        equal(*results)


@pytest.mark.parametrize("profile", ["split18-30-v1", "full-v1"])
async def test_steering_and_bounds(tmp_path: Path, profile: str) -> None:
    import base64
    import struct

    depth, width = (30, 2816) if profile == "split18-30-v1" else (42, 2560)
    vector = {
        "dtype": "f32",
        "shape": [width],
        "base64": base64.b64encode(struct.pack("<f", 1.0) * width).decode(),
    }
    steering = {"alpha": -0.5, "scope": "last", "vector": vector}
    async with pair(tmp_path, profile=profile) as clients:
        outputs = []
        for c in clients:
            created = await c.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "x"},
                    "checkpoints": [18, 30] if depth == 30 else [42],
                    "ttl_seconds": 300,
                },
            )
            assert created.status_code == 200, created.text
            sid = created.json()["snapshots"][0]["id"]
            request = {
                "snapshot": {"id": sid, "relationship": "followup"},
                "questions": {"n": NOUL},
                "readout": {"completed_blocks": depth},
            }
            results = []
            for extra in [
                {},
                {"steering": steering},
                {},
                {"steering": steering | {"vector": vector | {"shape": [width - 1]}}},
            ]:
                response = await c.post("/v2/decisions", json=request | extra)
                results.append([response.status_code, normalize(response.json())])
            assert [r[0] for r in results] == [
                200,
                200 if depth == 30 else 422,
                200,
                422,
            ]
            assert results[0][1]["answers"] == results[2][1]["answers"]
            outputs.append(results)
        equal(*outputs)


async def test_transport(tmp_path: Path) -> None:
    async with pair(tmp_path) as clients:
        for data, media, status in [
            (b"bad", "text/plain", 415),
            (b"{", "application/json", 400),
            (b"{}", "application/json", 422),
            (b'{"state": [NaN]}', "application/json", 422),
            (b'{"state": [-Infinity]}', "application/json", 422),
            (b'{"state": [Infinity]}', "application/json", 422),
            (b'{"state": [1e999]}', "application/json", 422),
            (b'{"state": "NaN", "questions":', "application/json", 400),
            (b" " * 1048577, "application/json", 413),
        ]:
            replies = [
                await c.post(
                    "/v1/decisions", content=data, headers={"content-type": media}
                )
                for c in clients
            ]
            assert [r.status_code for r in replies] == [status, status]
            equal(*[r.json() for r in replies])


async def test_uncertain_parent_and_recovery(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1") as clients:
        for client in clients:
            made = await client.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "immutable"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                },
            )
            sid = made.json()["snapshots"][0]["id"]
            req = {
                "snapshot": {"id": sid, "relationship": "followup"},
                "readout": {"completed_blocks": 42},
                "questions": {"topic": CHOICE},
            }
            initial = await client.post("/v2/decisions", json=req)
            bad = await client.post(
                "/v2/decisions", json=req | {"questions": {"wrong-parent": CHOICE}}
            )
            assert bad.status_code == 500
            assert bad.json()["error"]["code"] == "internal_error"
            recovered = await client.post("/v2/decisions", json=req)
            assert initial.status_code == recovered.status_code == 200
            assert initial.json()["answers"] == recovered.json()["answers"]


async def test_shared_store_migration(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1") as clients:
        ids = []
        for client in clients:
            made = await client.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "immutable"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                },
            )
            ids.append(made.json()["snapshots"][0]["id"])
    (tmp_path / "python-store").rename(tmp_path / "other")
    (tmp_path / "rust-store").rename(tmp_path / "python-store")
    (tmp_path / "other").rename(tmp_path / "rust-store")
    async with pair(tmp_path, profile="full-v1") as clients:
        answers = []
        for sid, c in zip(reversed(ids), clients, strict=True):
            got = await c.post(
                "/v2/decisions",
                json={
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": {"q": CHOICE},
                    "readout": {"completed_blocks": 42},
                },
            )
            assert got.status_code == 200, got.text
            answers.append(got.json()["answers"])
        equal(*answers)


async def test_expiry(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1") as clients:
        paths = []
        for client in clients:
            created = await client.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "brief"},
                    "checkpoints": [42],
                    "ttl_seconds": 1,
                    "persistence": "disk",
                },
            )
            assert created.status_code == 200
            paths.append("/v2/snapshots/" + created.json()["snapshots"][0]["id"])
        await asyncio.sleep(1.1)
        results = [
            await client.get(path) for client, path in zip(clients, paths, strict=True)
        ]
        assert [res.status_code for res in results] == [404, 404]
        equal(*[res.json() for res in results])
        assert not list(tmp_path.glob("*-store/snap_*"))


async def test_disk_integrity(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1") as clients:
        ids = []
        for client in clients:
            made = await client.post(
                "/v2/snapshots",
                json={
                    "input": {"kind": "context", "state": "immutable"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                },
            )
            ids.append(made.json()["snapshots"][0]["id"])
    async with pair(tmp_path, profile="full-v1") as clients:
        for file in tmp_path.glob("*-store/snap_*/state.json"):
            file.write_bytes(b"x" * file.stat().st_size)
        results = []
        for sid, client in zip(ids, clients, strict=True):
            resp = await client.post(
                "/v2/decisions",
                json={
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": {"q": CHOICE},
                    "readout": {"completed_blocks": 42},
                },
            )
            assert resp.status_code == 500, resp.text
            results.append(resp.json())
        equal(*results)


async def test_snapshot_crash(tmp_path: Path) -> None:
    async with pair(tmp_path, profile="full-v1") as clients:
        failures = []
        for client in clients:
            ids = []
            for policy in ["memory", "disk"]:
                made = await client.post(
                    "/v2/snapshots",
                    json={
                        "input": {"kind": "context", "state": "durable"},
                        "checkpoints": [42],
                        "ttl_seconds": 600,
                        "persistence": policy,
                    },
                )
                ids.append(made.json()["snapshots"][0]["id"])
            req = {
                "snapshot": {"id": ids[1], "relationship": "followup"},
                "readout": {"completed_blocks": 42},
                "questions": {"q": CHOICE},
            }
            baseline = await client.post("/v2/decisions", json=req)
            crash = await client.post(
                "/v2/decisions", json=req | {"questions": {"crash": CHOICE}}
            )
            assert crash.status_code == 529
            health = await client.get("/health")
            assert health.status_code == 529
            async with asyncio.timeout(8):
                while (await client.get("/health")).status_code == 529:
                    await asyncio.sleep(0.03)
            assert (await client.get("/v2/snapshots/" + ids[0])).status_code == 404
            recovered = await client.post("/v2/decisions", json=req)
            assert baseline.json()["answers"] == recovered.json()["answers"]
            failures.append([crash.json(), health.json()])
        equal(*failures)


@pytest.mark.parametrize("combined", [True, False])
async def test_modes(tmp_path: Path, combined: bool) -> None:
    async with pair(tmp_path, profile="full-v1", combined=combined) as clients:
        for path in ["/health", "/v1/models", "/v2/models"]:
            equal(*[(await c.get(path)).json() for c in clients])
        for path in ["/v1/decisions", "/v1/systemone"]:
            for payload, expected in [(BODY, 200 if combined else 529), ({}, 422)]:
                replies = [await c.post(path, json=payload) for c in clients]
                assert [r.status_code for r in replies] == [expected, expected]
                equal(*[r.json() for r in replies])


@pytest.mark.parametrize("fault", ["crash", "junk", "wrong"])
async def test_v1_worker_loss(tmp_path: Path, fault: str) -> None:
    async with pair(tmp_path) as clients:
        for path, status in [
            ("/v1/decisions", 500),
            ("/health", 529),
            ("/v1/systemone", 529),
        ]:
            responses = [
                await c.get(path)
                if path == "/health"
                else await c.post(path, json=BODY | {"questions": {fault: CHOICE}})
                for c in clients
            ]
            assert [r.status_code for r in responses] == [status, status]
            equal(*[r.json() for r in responses])
