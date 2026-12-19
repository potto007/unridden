"""ASGI contract tests using a deterministic lifecycle-aware backend."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from unridden.api.app import ApiConfig, ApiService, create_app
from unridden.api.backend import BackendRequestError
from unridden.api.compiler import CompiledBatch
from unridden.api.native.build import TESTED_LLAMA_REVISION
from unridden.api.schema import (
    MUSE_GLIMMER_MODEL_ID,
    QWEN4_MODEL_ID,
    BackendProfile,
    DecisionRequest,
    WorkerBatchResult,
)

PROFILE = BackendProfile(
    model_id="local-gemma-unridden-v1",
    model_name="fixture",
    model_sha256="a" * 64,
    runtime_sha256="b" * 64,
    llama_revision=TESTED_LLAMA_REVISION,
    tested_revision=True,
    labels=["A", "B", "C"],
    label_token_ids=[11, 12, 13],
    context_size=2048,
    batch_size=256,
    ubatch_size=256,
    threads=8,
    max_questions=32,
    batched_mode=False,
    batched_context=0,
    generated_tokens=0,
    callbacks_enabled=False,
    execution_mode="full",
)


class DeterministicBackend:
    def __init__(self, profile: BackendProfile = PROFILE) -> None:
        self._start_profile = profile
        self.profile: BackendProfile | None = None
        self.ready = False
        self.started = 0
        self.closed = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.corrupt_id = False
        self.failure: Exception | None = None

    async def start(self) -> BackendProfile:
        self.started += 1
        self.profile = self._start_profile
        self.ready = True
        return self._start_profile

    async def close(self) -> None:
        self.closed += 1
        self.ready = False

    async def evaluate(
        self, batch: CompiledBatch, *, timeout: float
    ) -> WorkerBatchResult:
        del timeout
        if self.failure is not None:
            raise self.failure
        self.entered.set()
        if self.block:
            await self.release.wait()
        rows = []
        for index, question in enumerate(batch.questions):
            count = len(question.labels)
            if question.kind == "score" and count == 3:
                logits = [math.log(0.2), math.log(0.3), math.log(0.5)]
            else:
                logits = [float(item) for item in range(count)]
            rows.append(
                {
                    "id": "wrong" if self.corrupt_id else question.id,
                    "label_logits": logits,
                    "label_token_ids": PROFILE.label_token_ids[:count],
                    "allowed_label_mass": 0.75,
                    "full_vocabulary_argmax": {"token_id": 12, "logit": 4.0},
                    "prompt_sha256": f"{index + 1:064x}",
                    "prompt_tokens": 10 + index,
                    "processed_tokens": 10 + index,
                    "reused_tokens": 0,
                    "cache_cleared": True,
                    "evaluation_mode": "sequential",
                    "batch_sequences": 1,
                    "timing_ms": 1.0,
                }
            )
        return WorkerBatchResult.model_validate(
            {
                "type": "result",
                "id": "fixture",
                "model_sha256": PROFILE.model_sha256,
                "runtime_sha256": PROFILE.runtime_sha256,
                "generated_tokens": 0,
                "callbacks_enabled": False,
                "execution_mode": "full",
                "batched_fallback": None,
                "questions": rows,
            }
        )


BATCHED_PROFILE = PROFILE.model_copy(
    update={"batched_mode": True, "batched_context": 8192}
)


class BatchedBackend(DeterministicBackend):
    """A batched worker that may be told to decline a request."""

    def __init__(
        self,
        profile: BackendProfile = BATCHED_PROFILE,
        *,
        fallback: bool = False,
    ) -> None:
        super().__init__(profile)
        self.fallback = fallback

    async def evaluate(
        self, batch: CompiledBatch, *, timeout: float
    ) -> WorkerBatchResult:
        result = await super().evaluate(batch, timeout=timeout)
        payload = result.model_dump()
        payload["batched_fallback"] = "context" if self.fallback else None
        if not self.fallback:
            for row in payload["questions"]:
                row["evaluation_mode"] = "batched"
                row["batch_sequences"] = len(payload["questions"])
        return WorkerBatchResult.model_validate(payload)


class FailingStartupBackend(DeterministicBackend):
    async def start(self) -> BackendProfile:
        self.started += 1
        raise RuntimeError("fixture startup failure")


@asynccontextmanager
async def client_for(
    backend: DeterministicBackend, **overrides: Any
) -> AsyncIterator[httpx.AsyncClient]:
    config = ApiConfig(**overrides)
    app = create_app(config, backend_factory=lambda _: backend)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        yield client


REQUEST = {
    "state": "payment duplicated",
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "pick",
            "criteria": {"refund": None, "duplicate": None},
        },
        "severity": {
            "type": "score",
            "instructions": None,
            "criteria": ["low", "medium", "high"],
        },
        "true_check": {"type": "noul", "instructions": "A duplicate exists"},
    },
}


@pytest.mark.asyncio
async def test_routes_return_typed_results_profile_and_readiness() -> None:
    backend = DeterministicBackend()
    async with client_for(backend) as client:
        health = await client.get("/health")
        models = await client.get("/v1/models")
        response = await client.post("/v1/decisions?diagnostics=true", json=REQUEST)

    assert backend.started == 1 and backend.closed == 1
    assert health.json() == {
        "status": "ok",
        "model": "local-gemma-unridden-v1",
    }
    profile = models.json()["models"][0]
    assert profile["id"] == "local-gemma-unridden-v1"
    assert profile["limits"] == {
        "protocol_choice_options": 255,
        "backend_options": 3,
        "score_levels": 10,
        "context_tokens": 2048,
        "questions": 32,
        "request_bytes": 1048576,
        "concurrency": 1,
    }
    assert profile["capabilities"]["execution"] == "full_only"
    assert profile["capabilities"]["confidence"] == "max_probability_v1"
    assert profile["capabilities"]["score"] == "zero_based_expected_value"
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answers"]["route"]["choice"] == "duplicate"
    assert body["answers"]["severity"]["score"] == pytest.approx(1.3)
    assert body["answers"]["true_check"] == {
        "type": "noul",
        "noul": pytest.approx(0.26894142137),
    }
    assert body["usage"] == {"input_tokens": 33, "output_tokens": 0}
    assert list(body["diagnostics"]) == ["route", "severity", "true_check"]


@pytest.mark.asyncio
async def test_compatibility_alias_answers_exactly_like_the_primary_route() -> None:
    backend = DeterministicBackend()
    async with client_for(backend) as client:
        primary = await client.post("/v1/decisions?diagnostics=true", json=REQUEST)
        alias = await client.post("/v1/systemone?diagnostics=true", json=REQUEST)

    assert primary.status_code == 200, primary.text
    assert alias.status_code == 200, alias.text
    assert alias.json() == primary.json()


@pytest.mark.asyncio
async def test_compatibility_alias_enforces_the_same_request_bounds() -> None:
    backend = DeterministicBackend()
    async with client_for(backend, max_request_bytes=200) as client:
        media = await client.post(
            "/v1/systemone", content=b"x", headers={"content-type": "text/plain"}
        )
        oversized = await client.post(
            "/v1/systemone",
            content=b"{" + b" " * 201,
            headers={"content-type": "application/json"},
        )
        unknown = await client.post(
            "/v1/systemone",
            json={
                "model": "some-other-model",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            },
        )

    assert media.status_code == 415
    assert oversized.status_code == 413
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_request_and_transport_errors_are_structured() -> None:
    backend = DeterministicBackend()
    async with client_for(backend, max_request_bytes=200) as client:
        malformed = await client.post(
            "/v1/decisions",
            content=b"{",
            headers={"content-type": "application/json"},
        )
        media = await client.post(
            "/v1/decisions", content=b"x", headers={"content-type": "text/plain"}
        )
        invalid = await client.post(
            "/v1/decisions",
            json={"state": "x", "questions": {}},
        )
        unknown = await client.post(
            "/v1/decisions",
            json={
                "model": "some-other-model",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            },
        )
        oversized = await client.post(
            "/v1/decisions",
            content=b"{" + b" " * 201,
            headers={"content-type": "application/json"},
        )

    assert malformed.status_code == 400
    assert malformed.json()["error"]["code"] == "malformed_json"
    assert media.status_code == 415
    assert media.json()["error"]["retryable"] is False
    assert invalid.status_code == 422
    assert invalid.json()["error"]["field"] == "body.questions"
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "unknown_model"
    assert oversized.status_code == 413


@pytest.mark.asyncio
async def test_concurrency_limit_rejects_busy_without_partial_work() -> None:
    backend = DeterministicBackend()
    backend.block = True
    async with client_for(backend) as client:
        first = asyncio.create_task(client.post("/v1/decisions", json=REQUEST))
        await backend.entered.wait()
        second = await client.post("/v1/decisions", json=REQUEST)
        backend.release.set()
        completed = await first

    assert second.status_code == 429
    assert second.json()["error"] == {
        "code": "busy",
        "message": "the model is serving another request",
        "retryable": True,
    }
    assert completed.status_code == 200


@pytest.mark.asyncio
async def test_startup_failure_still_closes_owned_backend() -> None:
    backend = FailingStartupBackend()
    app = create_app(ApiConfig(), backend_factory=lambda _: backend)

    with pytest.raises(RuntimeError, match="startup failure"):
        async with app.router.lifespan_context(app):
            pass

    assert backend.started == 1
    assert backend.closed == 1


@pytest.mark.asyncio
async def test_chunked_body_stops_reading_at_size_limit() -> None:
    backend = DeterministicBackend()

    async def chunks() -> AsyncIterator[bytes]:
        yield b"{" + b" " * 149
        yield b" " * 100
        raise AssertionError("body reader consumed beyond the size limit")

    async with client_for(backend, max_request_bytes=200) as client:
        response = await client.post(
            "/v1/decisions",
            content=chunks(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupt", [False, True])
async def test_internal_failures_are_structured_and_corruption_closes_backend(
    corrupt: bool,
) -> None:
    backend = DeterministicBackend()
    backend.corrupt_id = corrupt
    if not corrupt:
        backend.failure = RuntimeError("private fixture detail")

    async with client_for(backend) as client:
        response = await client.post("/v1/decisions", json=REQUEST)
        health = await client.get("/health")

    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "request failed internally",
        "retryable": False,
    }
    assert "private fixture detail" not in response.text
    if corrupt:
        assert health.status_code == 529


@pytest.mark.asyncio
async def test_control_token_content_is_a_distinct_client_error() -> None:
    backend = DeterministicBackend()
    backend.failure = BackendRequestError("preflight", reason="control_tokens")

    async with client_for(backend) as client:
        response = await client.post("/v1/decisions", json=REQUEST)
        health = await client.get("/health")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_content"
    assert health.status_code == 200


@pytest.mark.asyncio
async def test_batched_opt_in_is_reported_and_off_by_default() -> None:
    backend = DeterministicBackend()
    async with client_for(backend) as client:
        models = await client.get("/v1/models")

    runtime = models.json()["models"][0]["runtime"]
    assert (runtime["batched"], runtime["batched_context"]) == (False, 0)
    assert ApiConfig().batched is False

    config = ApiConfig(batched=True, batched_context=4096)
    assert (config.batched, config.batched_context) == (True, 4096)
    with pytest.raises(ValueError, match="below context_size"):
        ApiConfig(batched=True, batched_context=1024)
    # A typo must not be able to reserve the whole card: the largest request
    # that could ever need cells is max_questions full contexts.
    ApiConfig(batched=True, batched_context=32 * 2048)
    with pytest.raises(ValueError, match="max_questions"):
        ApiConfig(batched=True, batched_context=32 * 2048 + 1)


def test_the_batched_cache_bounds_do_not_constrain_a_sequential_worker() -> None:
    # A sequential worker allocates no batched cache, so the unused default
    # batched_context must not refuse a small context or question limit.
    assert ApiConfig(context_size=128).batched is False
    assert ApiConfig(max_questions=3).batched is False
    # The same two settings still trip the cap once batching is on.
    with pytest.raises(ValueError, match="max_questions"):
        ApiConfig(batched=True, context_size=128)
    with pytest.raises(ValueError, match="max_questions"):
        ApiConfig(batched=True, max_questions=3)


@pytest.mark.asyncio
async def test_a_batched_worker_names_its_regime_in_the_public_body() -> None:
    async with client_for(DeterministicBackend()) as client:
        sequential = await client.post("/v1/decisions", json=REQUEST)
    async with client_for(BatchedBackend()) as client:
        batched = await client.post("/v1/decisions", json=REQUEST)
    async with client_for(BatchedBackend(fallback=True)) as client:
        declined = await client.post("/v1/decisions", json=REQUEST)

    # A sequential worker has one regime and reports it in the handshake only.
    assert "evaluation" not in sequential.json()
    assert batched.json()["evaluation"] == {"mode": "batched"}
    # Without diagnostics this is the caller's only signal that the request was
    # answered in the other numeric regime.
    assert declined.json()["evaluation"] == {
        "mode": "sequential",
        "fallback": "context",
    }


@pytest.mark.asyncio
async def test_media_type_matching_ignores_case() -> None:
    async with client_for(DeterministicBackend()) as client:
        response = await client.post(
            "/v1/decisions",
            content=json.dumps(REQUEST),
            headers={"content-type": "Application/JSON; charset=utf-8"},
        )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_qwen4_routes_health_models_and_decisions_use_active_model_id() -> None:
    qwen4_profile = PROFILE.model_copy(update={"model_id": QWEN4_MODEL_ID})
    async with client_for(DeterministicBackend(qwen4_profile)) as client:
        health = await client.get("/health")
        models = await client.get("/v1/models")
        explicit_decisions = await client.post(
            "/v1/decisions", json=REQUEST | {"model": QWEN4_MODEL_ID}
        )
        explicit_alias = await client.post(
            "/v1/systemone", json=REQUEST | {"model": QWEN4_MODEL_ID}
        )
        omitted_decisions = await client.post("/v1/decisions", json=REQUEST)
        omitted_alias = await client.post("/v1/systemone", json=REQUEST)
        wrong_gemma = await client.post(
            "/v1/decisions", json=REQUEST | {"model": "local-gemma-unridden-v1"}
        )
        wrong_alias = await client.post(
            "/v1/systemone", json=REQUEST | {"model": "local-gemma-unridden-v1"}
        )

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model": QWEN4_MODEL_ID}
    assert models.json()["models"][0]["id"] == QWEN4_MODEL_ID
    assert explicit_decisions.status_code == 200, explicit_decisions.text
    assert explicit_decisions.json()["model"] == QWEN4_MODEL_ID
    assert explicit_alias.status_code == 200, explicit_alias.text
    assert explicit_alias.json() == explicit_decisions.json()
    assert omitted_decisions.status_code == 200, omitted_decisions.text
    assert omitted_decisions.json() == explicit_decisions.json()
    assert omitted_alias.status_code == 200, omitted_alias.text
    assert omitted_alias.json() == explicit_decisions.json()
    assert wrong_gemma.status_code == 404
    assert wrong_gemma.json()["error"]["code"] == "unknown_model"
    assert wrong_alias.status_code == 404
    assert wrong_alias.json()["error"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_gemma_routes_reject_explicit_qwen4_model_id() -> None:
    async with client_for(DeterministicBackend()) as client:
        decisions = await client.post(
            "/v1/decisions", json=REQUEST | {"model": QWEN4_MODEL_ID}
        )
        alias = await client.post(
            "/v1/systemone", json=REQUEST | {"model": QWEN4_MODEL_ID}
        )

    assert decisions.status_code == 404
    assert decisions.json()["error"]["code"] == "unknown_model"
    assert alias.status_code == 404
    assert alias.json()["error"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_api_service_resolves_omitted_model_for_active_backend() -> None:
    qwen4_profile = PROFILE.model_copy(update={"model_id": QWEN4_MODEL_ID})
    service = ApiService(DeterministicBackend(qwen4_profile), ApiConfig())
    await service.start()
    try:
        omitted = DecisionRequest.model_validate(REQUEST)
        response = await service.evaluate(omitted, diagnostics=False)
        assert response.model == QWEN4_MODEL_ID

        wrong = DecisionRequest.model_validate(
            REQUEST | {"model": "local-gemma-unridden-v1"}
        )
        with pytest.raises(ValueError, match="unknown model"):
            await service.evaluate(wrong, diagnostics=False)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_muse_glimmer_routes_use_active_model_id() -> None:
    muse_profile = PROFILE.model_copy(update={"model_id": MUSE_GLIMMER_MODEL_ID})
    async with client_for(DeterministicBackend(muse_profile)) as client:
        health = await client.get("/health")
        models = await client.get("/v1/models")
        explicit_decisions = await client.post(
            "/v1/decisions", json=REQUEST | {"model": MUSE_GLIMMER_MODEL_ID}
        )
        explicit_alias = await client.post(
            "/v1/systemone", json=REQUEST | {"model": MUSE_GLIMMER_MODEL_ID}
        )
        omitted_decisions = await client.post("/v1/decisions", json=REQUEST)
        omitted_alias = await client.post("/v1/systemone", json=REQUEST)
        wrong_gemma = await client.post(
            "/v1/decisions", json=REQUEST | {"model": "local-gemma-unridden-v1"}
        )
        wrong_qwen4 = await client.post(
            "/v1/systemone", json=REQUEST | {"model": QWEN4_MODEL_ID}
        )

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model": MUSE_GLIMMER_MODEL_ID}
    assert models.json()["models"][0]["id"] == MUSE_GLIMMER_MODEL_ID
    assert explicit_decisions.status_code == 200, explicit_decisions.text
    assert explicit_decisions.json()["model"] == MUSE_GLIMMER_MODEL_ID
    assert explicit_alias.status_code == 200, explicit_alias.text
    assert explicit_alias.json() == explicit_decisions.json()
    assert omitted_decisions.status_code == 200, omitted_decisions.text
    assert omitted_decisions.json() == explicit_decisions.json()
    assert omitted_alias.status_code == 200, omitted_alias.text
    assert omitted_alias.json() == explicit_decisions.json()
    assert wrong_gemma.status_code == 404
    assert wrong_gemma.json()["error"]["code"] == "unknown_model"
    assert wrong_qwen4.status_code == 404
    assert wrong_qwen4.json()["error"]["code"] == "unknown_model"


@pytest.mark.asyncio
async def test_muse_glimmer_batched_routes_report_evaluation_and_model_id() -> None:
    muse_batched_profile = BATCHED_PROFILE.model_copy(
        update={"model_id": MUSE_GLIMMER_MODEL_ID}
    )
    async with client_for(BatchedBackend(muse_batched_profile)) as client:
        models = await client.get("/v1/models")
        batched = await client.post("/v1/decisions", json=REQUEST)
    async with client_for(
        BatchedBackend(muse_batched_profile, fallback=True)
    ) as client:
        declined = await client.post(
            "/v1/systemone", json=REQUEST | {"model": MUSE_GLIMMER_MODEL_ID}
        )

    profile = models.json()["models"][0]
    assert profile["id"] == MUSE_GLIMMER_MODEL_ID
    assert profile["runtime"]["batched"] is True
    assert batched.status_code == 200, batched.text
    assert batched.json()["model"] == MUSE_GLIMMER_MODEL_ID
    assert batched.json()["evaluation"] == {"mode": "batched"}
    assert declined.status_code == 200, declined.text
    assert declined.json()["model"] == MUSE_GLIMMER_MODEL_ID
    assert declined.json()["evaluation"] == {
        "mode": "sequential",
        "fallback": "context",
    }


@pytest.mark.asyncio
async def test_gemma_routes_reject_explicit_muse_glimmer_model_id() -> None:
    async with client_for(DeterministicBackend()) as client:
        decisions = await client.post(
            "/v1/decisions", json=REQUEST | {"model": MUSE_GLIMMER_MODEL_ID}
        )
        alias = await client.post(
            "/v1/systemone", json=REQUEST | {"model": MUSE_GLIMMER_MODEL_ID}
        )

    assert decisions.status_code == 404
    assert decisions.json()["error"]["code"] == "unknown_model"
    assert alias.status_code == 404
    assert alias.json()["error"]["code"] == "unknown_model"
