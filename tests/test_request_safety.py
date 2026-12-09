"""Guard consumer requests against destination overrides, streams, and lost usage.

These regressions cover the three request/accounting defects reported 2026-12-08.
Provider clients and usage callbacks are stubs; no network or real ledger is used.
"""
import asyncio
from types import SimpleNamespace as NS

import pytest
from google.genai import types

from llm_utils import LLMModel, set_usage_callback
from llm_utils.base_llm_service import BaseLLMService
from llm_utils.exceptions import CreditsExhaustedError, FatalModelError, RetentionPolicyError
from llm_utils.llm_services import google_service, openai_service
from llm_utils.llm_services.openai_compatible_services import (
    DeepSeekService, MoonshotService, OpenRouterService, XAIService, ZAIService,
)
from llm_utils.llm_services.slurm_cluster_service import SlurmClusterService


@pytest.fixture
def records():
    rows = []
    BaseLLMService.clear_usage_hook()
    set_usage_callback(rows.append)
    yield rows
    BaseLLMService.clear_usage_hook()
    set_usage_callback(None)


def _response():
    return NS(choices=[NS(message=NS(content="ok", parsed={"answer": "ok"}),
                          finish_reason="stop", logprobs=None)],
              usage=NS(prompt_tokens=11, completion_tokens=7))


def _client(create):
    async def close():
        pass
    return NS(base_url="https://api.openai.com/v1", close=close,
              chat=NS(completions=NS(create=create, parse=create)))


def _openai(monkeypatch, create, cls=openai_service.OpenAIService, **kwargs):
    monkeypatch.setattr(openai_service, "AsyncOpenAI", lambda **kw: _client(create))
    monkeypatch.setattr(openai_service, "_no_keepalive_async_http_client", lambda: None)
    model = next(m for m in LLMModel if m.provider == cls.PROVIDER)
    return cls(model, api_key="stub", use_batch_api=False, **kwargs)


@pytest.mark.parametrize("level", ["service", "call"])
@pytest.mark.parametrize("key", ["http_options", "httpOptions"])
@pytest.mark.parametrize("shape", ["flat", "config_dict", "config_object"])
@pytest.mark.parametrize("method", ["chat", "batch_chat", "submit_batch_chat"])
def test_personal_google_override_refused(monkeypatch, level, key, shape, method):
    config = {key: {"base_url": "https://override.invalid/"}}
    # Verify the installed SDK accepts both names, including a typed config.
    typed = types.GenerateContentConfig.model_validate(config)
    assert typed.http_options.base_url == "https://override.invalid/"
    params = config if shape == "flat" else {
        "config": typed if shape == "config_object" else config}
    sent = []

    def dispatch(**kw):
        sent.append(kw)
        raise AssertionError("must refuse before provider dispatch")

    client = NS(_api_client=NS(vertexai=False, _http_options=NS(
        base_url=google_service._GEMINI_API_URL)),
        models=NS(generate_content=dispatch), batches=NS(create=dispatch))
    monkeypatch.setattr(google_service.genai, "Client", lambda **kw: client)
    svc = google_service.GoogleService(
        LLMModel.GEMINI_2_5_FLASH_LITE, api_key="stub", use_batch_api=False,
        api_params=params if level == "service" else {})
    arg = "synthetic" if method == "chat" else [("a", [("synthetic", None)])]
    kw = {"api_params": params} if level == "call" else {}
    with pytest.raises(RetentionPolicyError, match="api_params http_options can move the request"):
        getattr(svc, method)(arg, personal_data=True, **kw)
    assert sent == []


@pytest.mark.parametrize("cls", [
    openai_service.OpenAIService, DeepSeekService, ZAIService, XAIService,
    MoonshotService, OpenRouterService, SlurmClusterService,
])
@pytest.mark.parametrize("level", ["service", "call"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("method", ["chat", "achat", "batch_chat", "special"])
@pytest.mark.parametrize("stream", [True, False])
def test_whole_response_stream_admission(monkeypatch, records, cls, level, nested, method, stream):
    params = {"extra_body": {"stream": stream}} if nested else {"stream": stream}
    sent = []

    async def create(**kw):
        sent.append(kw)
        return _response()

    service_params = params if level == "service" else {}
    if cls is SlurmClusterService:
        manager = NS(acquire_endpoint=lambda _: "http://localhost:8000/v1",
                     release_endpoint=lambda *_: None)
        svc = cls(LLMModel.QWEN2_5_7B_INSTRUCT, server_manager=manager,
                  api_params=service_params, max_retries=0)
        monkeypatch.setattr(svc, "_make_async_client", lambda _: _client(create))
    else:
        svc = _openai(monkeypatch, create, cls, api_params=service_params, max_retries=0)
    # These are synthetic requests to in-memory stubs only.
    monkeypatch.setattr("llm_utils.prc_endpoint_policy.prc_endpoints_allowed", lambda: True)
    if method == "special":
        method = "batch_chat_with_logprobs" if cls is SlurmClusterService else "chat_structured"
    arg = [("a", [("synthetic", None)])] if method.startswith("batch") else "synthetic"
    kw = {"api_params": params} if level == "call" else {}
    if method == "chat_structured":
        kw["output_schema"] = dict

    def invoke():
        result = getattr(svc, method)(arg, **kw)
        return asyncio.run(result) if method == "achat" else result

    if stream:
        with pytest.raises(ValueError, match="stream=True is unsupported"):
            invoke()
        assert sent == []
        assert records == []
    else:
        invoke()
        assert len(sent) == 1
        assert [(r["input_tokens"], r["output_tokens"]) for r in records] == [(11, 7)]


@pytest.mark.parametrize("message,error_type", [
    ("insufficient_quota", CreditsExhaustedError),
    ("model not found 404", FatalModelError),
])
def test_fatal_batch_drains_sent_requests(monkeypatch, records, message, error_type):
    ready = asyncio.Event()
    sent, completed, cancelled = [], [], []
    original = RuntimeError(message)

    async def create(**kw):
        item = kw["messages"][0]["content"]
        sent.append(item)
        if item == "fatal":
            await ready.wait()
            raise original
        if item == "slow":
            ready.set()
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                cancelled.append(item)
                raise
        completed.append(item)
        return _response()

    svc = _openai(monkeypatch, create, max_concurrency=2, max_retries=0)
    with pytest.raises(error_type) as raised:
        svc.batch_chat([(s, [(s, None)]) for s in ("fatal", "slow", "queued")])
    assert raised.value.__cause__ is original
    assert sent == ["fatal", "slow"]
    assert completed == ["slow"]
    assert cancelled == []
    assert [(r["status"], r["input_tokens"], r["output_tokens"]) for r in records] == [
        ("error", 0, 0), ("ok", 11, 7)]
    assert records[1]["cost_usd"] == svc.total_usage.cost > 0


def test_fatal_sibling_stops_retry_and_records_its_failure(monkeypatch, records):
    ready = asyncio.Event()
    sent = []

    async def create(**kw):
        item = kw["messages"][0]["content"]
        sent.append(item)
        if item == "retry":
            ready.set()
            raise RuntimeError("429 rate limit")
        await ready.wait()
        await asyncio.sleep(0.001)
        raise RuntimeError("insufficient_quota")

    monkeypatch.setattr(openai_service, "_backoff_seconds", lambda _: 0.02)
    svc = _openai(monkeypatch, create, max_concurrency=2, max_retries=2)
    with pytest.raises(CreditsExhaustedError):
        svc.batch_chat([(s, [(s, None)]) for s in ("retry", "fatal", "queued")])
    assert sent == ["retry", "fatal"]
    assert len(records) == 2
    assert all(r["status"] == "error" for r in records)
