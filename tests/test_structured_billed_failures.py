"""Guards the usage record of a structured call that was answered and billed but
failed inside the SDK's parser: an OpenAI length cut keeps its tokens and cost
(and the spend cap counts it); a failure whose usage the exception does not
carry is recorded with tokens and cost None, never zero.

The stub clients run the installed SDKs' own parsers on built replies, so each
exception is the SDK's own; no network, no key."""

from types import SimpleNamespace

import httpx
import pydantic
import pytest
from anthropic import APIConnectionError as AnthropicConnectionError
from anthropic.lib._parse._response import parse_response
from anthropic.types import Message
from openai import APIConnectionError as OpenAIConnectionError
from openai._types import omit
from openai.lib._parsing._completions import parse_chat_completion
from openai.types.chat import ChatCompletion

from llm_utils import LLMModel, set_usage_callback, spend
from llm_utils.base_llm_service import BaseLLMService
from llm_utils.llm_services import ClaudeService, OpenAIService

KEY = {"api_key": "dummy"}
CUT = '{"label": "a", "sco'


class Verdict(pydantic.BaseModel):
    label: str
    score: float


@pytest.fixture()
def rows(monkeypatch):
    out = []
    monkeypatch.setenv(spend.MAX_USD_ENV, "100")
    spend.reset_run_spend()
    set_usage_callback(out.append)
    BaseLLMService.clear_usage_hook()
    yield out
    set_usage_callback(None)
    spend.reset_run_spend()


def _completion(finish, content):
    return ChatCompletion.model_validate({
        "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-5-nano",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 4000,
                  "total_tokens": 6000}})


def _message(stop, text):
    return Message.model_validate({
        "id": "m1", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": text}], "stop_reason": stop,
        "stop_sequence": None, "usage": {"input_tokens": 2000, "output_tokens": 4000}})


def _openai(finish=None, content=None, error=None):
    svc = OpenAIService(LLMModel.GPT_5_NANO, max_retries=0, **KEY)

    async def parse(**params):
        if error is not None:
            raise error
        return parse_chat_completion(response_format=params["response_format"],
                                     input_tools=omit,
                                     chat_completion=_completion(finish, content))

    svc.async_client.chat.completions.parse = parse
    return svc


def _claude(stop=None, text=None, error=None):
    svc = ClaudeService(LLMModel.CLAUDE_SONNET_5, max_retries=0, **KEY)

    def parse(**params):
        if error is not None:
            raise error
        return parse_response(output_format=params["output_format"],
                              response=_message(stop, text))

    svc.client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    return svc


def _record(row):
    return (row["input_tokens"], row["output_tokens"], row["cost_usd"],
            row["status"], row["error_class"])


def test_openai_length_cut_records_billed_usage(rows):
    svc = _openai("length", CUT)
    with pytest.raises(Exception, match="length limit"):
        svc.chat_structured("q", output_schema=Verdict)
    cost = svc._call_cost(2000, 4000)
    assert [_record(r) for r in rows] == [
        (2000, 4000, cost, "error", "LengthFinishReasonError")]
    assert svc.total_usage.cost == pytest.approx(cost)
    assert spend.spend_status().spent == pytest.approx(cost)


@pytest.mark.parametrize("make, error_class", [
    (lambda: _openai("content_filter", None), "ContentFilterFinishReasonError"),
    (lambda: _openai("stop", "not json"), "ValidationError"),
    (lambda: _claude("refusal", "I can't help with that."), "ValidationError"),
    (lambda: _claude("max_tokens", CUT), "ValidationError"),
])
def test_answered_failure_without_usage_records_cost_unknown(rows, make, error_class):
    svc = make()
    with pytest.raises(Exception):
        svc.chat_structured("q", output_schema=Verdict)
    assert [_record(r) for r in rows] == [(None, None, None, "error", error_class)]
    assert svc.total_usage.cost == 0
    assert spend.spend_status().spent == 0


@pytest.mark.parametrize("make", [
    lambda: _openai(error=OpenAIConnectionError(
        request=httpx.Request("POST", "https://api.invalid/v1/chat/completions"))),
    lambda: _claude(error=AnthropicConnectionError(
        request=httpx.Request("POST", "https://api.invalid/v1/messages"))),
])
def test_error_before_any_reply_records_zero(rows, make):
    svc = make()
    with pytest.raises(Exception):
        svc.chat_structured("q", output_schema=Verdict)
    assert [_record(r) for r in rows] == [(0, 0, 0.0, "error", "APIConnectionError")]
    assert svc.total_usage.cost == 0
