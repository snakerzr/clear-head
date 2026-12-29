"""Unit tests for the OpenAI-compatible client."""

import asyncio
import json
import traceback
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from openai import AsyncOpenAI, BadRequestError, OpenAIError
from pydantic import BaseModel, ValidationError

from clear_head.cbt.dot import DistortionId, DoTResult
from clear_head.cbt.dot import Technique as DoTTechnique
from clear_head.llm import (
    LLMError,
    LLMRefusalError,
    LLMStructuredOutputError,
)
from clear_head.llm.openai import OpenAILLMClient

_SECRET = "SECRET_LOOKING_VALUE_DO_NOT_LOG"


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
    finish_reason: str = "stop",
    choices: list[object] | None = None,
) -> SimpleNamespace:
    if choices is None:
        choices = [
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(
                    content=content,
                    refusal=refusal,
                    parsed=parsed,
                ),
            )
        ]
    return SimpleNamespace(choices=choices)


def _bad_request(message: str, *, code: str | None = None) -> BadRequestError:
    request = SimpleNamespace(
        method="POST",
        url="https://example.test/v1/chat/completions",
        headers={},
    )
    response = SimpleNamespace(
        status_code=400,
        request=request,
        headers={"x-request-id": "req_test"},
        history=[],
        next_request=None,
    )
    body: dict[str, object] = {"message": message}
    if code is not None:
        body["code"] = code
    return BadRequestError(
        message,
        response=cast(Any, response),
        body=body,
    )


def _validation_error() -> ValidationError:
    try:
        Answer.model_validate({"name": 1})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected ValidationError")


def _assert_safe(error: BaseException, secret: str = _SECRET) -> None:
    formatted = "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )
    assert secret not in str(error)
    assert secret not in formatted
    assert error.__cause__ is None


@pytest.fixture
def make_openai_client():
    def factory(**kwargs: Any) -> tuple[OpenAILLMClient, FakeCompletions]:
        completions = FakeCompletions()
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        client = OpenAILLMClient(
            client=cast(AsyncOpenAI, sdk),
            model="test-model",
            **kwargs,
        )
        return client, completions

    return factory


def _completion_payload(
    *,
    content: str | None,
    finish_reason: str = "stop",
    refusal: str | None = None,
    choices: list[dict[str, Any]] | None = None,
    completion_id: str = "chatcmpl-test",
    model: str = "test-model",
) -> dict[str, Any]:
    if choices is None:
        choices = [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "refusal": refusal,
                },
                "finish_reason": finish_reason,
            }
        ]
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": choices,
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }


@asynccontextmanager
async def _mocked_openai_client(
    content: str | None = None,
    *,
    completion_id: str = "chatcmpl-test",
    model: str = "test-model",
    finish_reason: str = "stop",
    refusal: str | None = None,
    choices: list[dict[str, Any]] | None = None,
    status_code: int = 200,
    error_message: str = "provider failed",
    error_code: str = "server_error",
    request_id: str = "req_test",
    handler: Callable[[httpx2.Request], httpx2.Response] | None = None,
) -> AsyncGenerator[tuple[OpenAILLMClient, list[dict[str, Any]]]]:
    captured: list[dict[str, Any]] = []

    def default_handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(json.loads(request.content))
        if status_code != 200:
            return httpx2.Response(
                status_code,
                json={
                    "error": {
                        "message": error_message,
                        "type": error_code,
                        "code": error_code,
                    }
                },
                headers={"x-request-id": request_id},
                request=request,
            )
        return httpx2.Response(
            200,
            json=_completion_payload(
                content=content,
                finish_reason=finish_reason,
                refusal=refusal,
                choices=choices,
                completion_id=completion_id,
                model=model,
            ),
            headers={"x-request-id": request_id},
            request=request,
        )

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(handler or default_handler)
    ) as http:
        sdk = AsyncOpenAI(
            api_key="test-key",
            http_client=http,
            max_retries=0,
        )
        yield OpenAILLMClient(client=sdk, model=model), captured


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
        with pytest.raises(LLMRefusalError, match="Model refused the request"):
            await client.generate_text(system_prompt="s", user_prompt="u")
        with pytest.raises(LLMError, match="LLM request failed") as caught:
            await client.generate_text(system_prompt="s", user_prompt="u")
        assert type(caught.value) is LLMError
        _assert_safe(caught.value, "network down")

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


def test_unsupported_json_schema_raises_llm_error(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(
        _bad_request("response_format json_schema is not supported")
    )

    async def scenario() -> None:
        with pytest.raises(LLMError, match="LLM request failed") as caught:
            await client.generate_structured(
                system_prompt="s",
                user_prompt="u",
                schema=Answer,
            )
        assert type(caught.value) is LLMError
        assert caught.value.status_code == 400
        assert caught.value.request_id == "req_test"
        _assert_safe(caught.value, "json_schema")

    asyncio.run(scenario())
    assert completions.create_calls == []


def test_generate_structured_raises_on_validation_error(make_openai_client) -> None:
    client, completions = make_openai_client()
    completions.parse_results.append(_validation_error())

    async def scenario() -> None:
        with pytest.raises(
            LLMStructuredOutputError, match="Structured output failed validation"
        ) as caught:
            await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )
        assert caught.value.__cause__ is None
        assert "input_value" not in str(caught.value)
        assert "valid string" not in str(caught.value)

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
        with pytest.raises(
            LLMRefusalError, match="Model refused the request"
        ) as caught:
            await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )
        _assert_safe(caught.value, "cannot do that")

    asyncio.run(scenario())
    assert len(completions.parse_calls) == 1


def test_generate_structured_sends_schema_through_real_openai_client() -> None:
    async def scenario() -> tuple[Answer, dict[str, Any]]:
        async with _mocked_openai_client('{"name": "ok"}') as (client, captured):
            result = await client.generate_structured(
                system_prompt="extract",
                user_prompt="now",
                schema=Answer,
            )
            assert len(captured) == 1
            return result, captured[0]

    result, body = asyncio.run(scenario())
    assert result.name == "ok"
    assert body["model"] == "test-model"
    assert body["messages"] == [
        {"role": "system", "content": "extract"},
        {"role": "user", "content": "now"},
    ]
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "Answer"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["properties"]["name"]["type"] == "string"
    assert "name" in schema["required"]


def test_dot_technique_runs_through_real_openai_client() -> None:
    case = "My manager did not reply for two hours, so I'm definitely getting fired."
    expected = DoTResult(
        subjectivity_assessment=(
            "Fact: the manager has not replied for two hours. "
            "Thought: the user is definitely getting fired."
        ),
        contrastive_reasoning=(
            "A short silence can feel threatening. "
            "The same facts also fit a busy manager or a delayed reply."
        ),
        schema_analysis="Silence is treated as proof of rejection or punishment.",
        has_distortion=True,
        distortions=[DistortionId.MDR, DistortionId.FTL],
    )

    async def scenario() -> tuple[DoTTechnique, DoTResult, dict[str, Any]]:
        async with _mocked_openai_client(
            expected.model_dump_json(),
            completion_id="chatcmpl-dot",
        ) as (llm, captured):
            technique = DoTTechnique(llm)
            result = await technique(case)
            assert len(captured) == 1
            return technique, result, captured[0]

    technique, result, body = asyncio.run(scenario())
    assert type(result) is DoTResult
    assert result == expected
    assert body["messages"] == [
        {"role": "system", "content": technique.system_prompt},
        {"role": "user", "content": case},
    ]
    descriptions = DoTTechnique.default_schema_description
    assert descriptions is not None
    schema = body["response_format"]["json_schema"]["schema"]
    for field, description in descriptions.items():
        assert schema["properties"][field]["description"] == description


@pytest.mark.parametrize(
    ("status_code", "error_code"),
    [
        (401, "invalid_api_key"),
        (403, "permission_denied"),
        (429, "rate_limit_exceeded"),
        (500, "server_error"),
    ],
)
def test_provider_status_errors_are_mapped(
    status_code: int,
    error_code: str,
) -> None:
    async def scenario() -> LLMError:
        async with _mocked_openai_client(
            status_code=status_code,
            error_code=error_code,
            error_message=f"provider said {_SECRET}",
            request_id="req_mapped",
        ) as (client, _captured):
            with pytest.raises(LLMError, match="LLM request failed") as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    error = asyncio.run(scenario())
    assert type(error) is LLMError
    assert error.status_code == status_code
    assert error.request_id == "req_mapped"
    _assert_safe(error)


def test_truncated_and_filtered_structured_output_are_mapped() -> None:
    async def truncated() -> LLMError:
        async with _mocked_openai_client(
            '{"name": "' + _SECRET,
            finish_reason="length",
        ) as (client, _captured):
            with pytest.raises(
                LLMStructuredOutputError, match="Model output was truncated"
            ) as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    async def filtered() -> LLMError:
        async with _mocked_openai_client(
            None,
            finish_reason="content_filter",
        ) as (client, _captured):
            with pytest.raises(
                LLMRefusalError, match="Model refused the request"
            ) as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    truncated_error = asyncio.run(truncated())
    filtered_error = asyncio.run(filtered())
    _assert_safe(truncated_error)
    _assert_safe(filtered_error)


def test_empty_choices_raise_llm_error() -> None:
    async def structured() -> None:
        async with _mocked_openai_client(choices=[]) as (client, _captured):
            with pytest.raises(LLMError, match="no choices") as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt="now",
                    schema=Answer,
                )
            assert type(caught.value) is LLMError

    async def text() -> None:
        async with _mocked_openai_client(choices=[]) as (client, _captured):
            with pytest.raises(LLMError, match="no choices") as caught:
                await client.generate_text(system_prompt="s", user_prompt="u")
            assert type(caught.value) is LLMError

    asyncio.run(structured())
    asyncio.run(text())


def test_generate_text_returns_truncated_content_and_maps_content_filter() -> None:
    async def truncated() -> str:
        async with _mocked_openai_client(
            "partial " + _SECRET,
            finish_reason="length",
        ) as (client, _captured):
            return await client.generate_text(
                system_prompt="s",
                user_prompt=_SECRET,
            )

    async def filtered() -> LLMError:
        async with _mocked_openai_client(
            None,
            finish_reason="content_filter",
        ) as (client, _captured):
            with pytest.raises(
                LLMRefusalError, match="Model refused the request"
            ) as caught:
                await client.generate_text(
                    system_prompt="s",
                    user_prompt=_SECRET,
                )
            return caught.value

    assert asyncio.run(truncated()) == "partial " + _SECRET
    _assert_safe(asyncio.run(filtered()))


def test_secret_strings_are_absent_from_error_text_and_traceback() -> None:
    async def invalid_output() -> LLMError:
        async with _mocked_openai_client(
            json.dumps({"name": {"secret": _SECRET}}),
        ) as (client, _captured):
            with pytest.raises(LLMStructuredOutputError) as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    async def refusal() -> LLMError:
        async with _mocked_openai_client(
            None,
            refusal=f"cannot help with {_SECRET}",
        ) as (client, _captured):
            with pytest.raises(LLMRefusalError) as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    async def provider() -> LLMError:
        async with _mocked_openai_client(
            status_code=500,
            error_message=f"upstream failed for {_SECRET}",
        ) as (client, _captured):
            with pytest.raises(LLMError) as caught:
                await client.generate_structured(
                    system_prompt="extract",
                    user_prompt=_SECRET,
                    schema=Answer,
                )
            return caught.value

    for factory in (invalid_output, refusal, provider):
        _assert_safe(asyncio.run(factory()))
