"""Unit tests for the OpenAI-compatible client."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI, BadRequestError, OpenAIError
from pydantic import BaseModel, ValidationError

from clear_head.llm import (
    LLMError,
    LLMRefusalError,
    LLMStructuredOutputError,
)
from clear_head.llm.openai import OpenAILLMClient


class Answer(BaseModel):
    name: str


class FakeCompletions:
    def __init__(self) -> None:
        self.parse_results: list[object] = []
        self.create_results: list[object] = []
        self.parse_calls: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []
        self.closed: bool = False

    async def parse(self, **kwargs: Any) -> object:
        self.parse_calls.append(kwargs)
        return self._pop(self.parse_results)

    async def create(self, **kwargs: Any) -> object:
        self.create_calls.append(kwargs)
        return self._pop(self.create_results)

    @staticmethod
    def _pop(results: list[object]) -> object:
        if not results:
            raise AssertionError("unexpected LLM SDK call")
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _response(
    *,
    content: str | None = None,
    refusal: str | None = None,
    parsed: object = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    refusal=refusal,
                    parsed=parsed,
                )
            )
        ]
    )


def _bad_request(message: str) -> BadRequestError:
    request = SimpleNamespace(
        method="POST",
        url="https://example.test/v1/chat/completions",
        headers={},
    )
    response = SimpleNamespace(
        status_code=400,
        request=request,
        headers={},
        history=[],
        next_request=None,
    )
    return BadRequestError(
        message,
        response=cast(Any, response),
        body={"message": message},
    )


def _validation_error() -> ValidationError:
    try:
        Answer.model_validate({"name": 1})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected ValidationError")


@pytest.fixture
def make_openai_client(monkeypatch: pytest.MonkeyPatch):
    created: list[FakeCompletions] = []

    class _SDK:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            completions = FakeCompletions()
            self._completions = completions
            self.chat = SimpleNamespace(completions=completions)
            created.append(completions)

        async def close(self) -> None:
            self._completions.closed = True

    monkeypatch.setattr("clear_head.llm.openai.AsyncOpenAI", _SDK)

    def factory(**kwargs: Any) -> tuple[OpenAILLMClient, FakeCompletions]:
        client = OpenAILLMClient(model="test-model", **kwargs)
        return client, created[-1]

    return factory


def test_generate_text_returns_model_content(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.create_results.append(_response(content="Hi there"))
    completions.create_results.append(_response(content="Second"))

    async def scenario() -> None:
        text = await client.generate_text(
            system_prompt="sys",
            user_prompt="next",
        )
        assert text == "Hi there"
        assert completions.create_calls[0]["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "next"},
        ]
        assert completions.create_calls[0]["model"] == "test-model"

        empty_user = await client.generate_text(
            system_prompt="sys",
            user_prompt="",
        )
        assert empty_user == "Second"
        assert completions.create_calls[1]["messages"] == [
            {"role": "system", "content": "sys"},
        ]

    asyncio.run(scenario())


def test_generate_text_rejects_empty_or_refused_output(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.create_results.extend(
        [
            _response(content="   "),
            _response(refusal="no thanks"),
            OpenAIError("network down"),
        ]
    )

    async def scenario() -> None:
        with pytest.raises(LLMError, match="empty text"):
            await client.generate_text(system_prompt="s", user_prompt="u")
        with pytest.raises(LLMRefusalError, match="no thanks"):
            await client.generate_text(system_prompt="s", user_prompt="u")
        with pytest.raises(LLMError, match="network down") as caught:
            await client.generate_text(system_prompt="s", user_prompt="u")
        assert type(caught.value) is LLMError

    asyncio.run(scenario())


def test_generate_structured_returns_parsed_model(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(_response(parsed=Answer(name="ok")))

    async def scenario() -> Answer:
        return await client.generate_structured(
            system_prompt="extract",
            user_prompt="now",
            schema=Answer,
        )

    result = asyncio.run(scenario())
    assert result.name == "ok"
    assert completions.create_calls == []
    assert completions.parse_calls[0]["response_format"] is Answer
    assert completions.parse_calls[0]["extra_body"] is None
    assert completions.parse_calls[0]["messages"] == [
        {"role": "system", "content": "extract"},
        {"role": "user", "content": "now"},
    ]


def test_generate_structured_passes_extra_body_when_configured(
    make_openai_client,
) -> None:
    extra = {"provider": {"require_parameters": True}}
    client, completions = make_openai_client(extra_body=extra)
    completions.parse_results.append(_response(parsed=Answer(name="ok")))

    result = asyncio.run(
        client.generate_structured(
            system_prompt="extract",
            user_prompt="now",
            schema=Answer,
        )
    )
    assert result.name == "ok"
    assert completions.parse_calls[0]["extra_body"] == extra


def test_context_manager_closes_owned_client_only(make_openai_client) -> None:
    client, completions = make_openai_client()

    async def run_owned() -> None:
        async with client:
            pass

    asyncio.run(run_owned())
    assert completions.closed is True

    closed_external: list[str] = []

    class _ExternalSDK:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self) -> None:
            closed_external.append("closed")

    external_sdk = _ExternalSDK()
    wrapped = OpenAILLMClient(
        model="test-model",
        client=cast(AsyncOpenAI, external_sdk),
    )

    async def run_external() -> None:
        async with wrapped:
            pass

    asyncio.run(run_external())
    assert closed_external == []


def test_unsupported_json_schema_raises_llm_error(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(
        _bad_request("response_format json_schema is not supported")
    )

    async def scenario() -> None:
        with pytest.raises(LLMError, match="json_schema") as caught:
            await client.generate_structured(
                system_prompt="s",
                user_prompt="u",
                schema=Answer,
            )
        assert type(caught.value) is LLMError

    asyncio.run(scenario())
    assert completions.create_calls == []


def test_generate_structured_raises_on_validation_error(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(_validation_error())

    async def scenario() -> None:
        with pytest.raises(LLMStructuredOutputError, match="valid string") as caught:
            await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )
        assert isinstance(caught.value.__cause__, ValidationError)
        assert str(caught.value) == str(caught.value.__cause__)

    asyncio.run(scenario())
    assert len(completions.parse_calls) == 1


def test_generate_structured_raises_when_parsed_is_missing(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(_response(content=None, parsed=None))

    async def scenario() -> None:
        with pytest.raises(LLMStructuredOutputError, match="no structured output"):
            await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )

    asyncio.run(scenario())
    assert len(completions.parse_calls) == 1


def test_structured_refusal_raises(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(_response(refusal="cannot do that"))

    async def scenario() -> None:
        with pytest.raises(LLMRefusalError, match="cannot do that"):
            await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )

    asyncio.run(scenario())
    assert len(completions.parse_calls) == 1
