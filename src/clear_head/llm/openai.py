from __future__ import annotations

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from clear_head.llm.base import (
    LLMClient,
    LLMError,
    LLMRefusalError,
    LLMStructuredOutputError,
)


def _chat_messages(
    *,
    system_prompt: str,
    user_prompt: str,
) -> list[ChatCompletionMessageParam]:
    built: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
    ]
    if user_prompt:
        built.append({"role": "user", "content": user_prompt})
    return built


class OpenAILLMClient(LLMClient):
    """OpenAI-compatible client for structured and plain-text generation."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        extra_body: dict[str, object] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._extra_body = dict(extra_body) if extra_body is not None else None

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        """Generate a response validated against ``schema``."""
        try:
            response = await self._client.chat.completions.parse(
                model=self._model,
                messages=_chat_messages(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                ),
                response_format=schema,
                extra_body=self._extra_body,
            )
        except ValidationError as exc:
            raise LLMStructuredOutputError(str(exc)) from exc
        except OpenAIError as exc:
            raise LLMError(str(exc)) from exc

        message = response.choices[0].message
        if message.refusal:
            raise LLMRefusalError(message.refusal)
        if message.parsed is None:
            raise LLMStructuredOutputError("Model returned no structured output")
        return message.parsed

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a plain-text response."""
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=_chat_messages(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                ),
                extra_body=self._extra_body,
            )
        except OpenAIError as exc:
            raise LLMError(str(exc)) from exc
        message = response.choices[0].message
        if message.refusal:
            raise LLMRefusalError(message.refusal)
        if not message.content or not message.content.strip():
            raise LLMError("Model returned empty text response")
        return message.content


__all__ = [
    "OpenAILLMClient",
]
