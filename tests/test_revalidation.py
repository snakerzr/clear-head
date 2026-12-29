"""Tests for technique revalidation."""

import asyncio
import traceback
from typing import cast

import pytest
from pydantic import BaseModel

from clear_head.cbt.thought_record import Technique as ThoughtRecordTechnique
from clear_head.llm import LLMClient, LLMStructuredOutputError

_SECRET = "SECRET_LOOKING_VALUE_DO_NOT_LOG"


class _InvalidStructuredOutput:
    def model_dump(self) -> dict[str, object]:
        return {
            "situation": [_SECRET],
            "thought": _SECRET,
            "emotion": _SECRET,
        }


class InvalidThoughtRecordLLM(LLMClient):
    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        del system_prompt, user_prompt, schema
        return cast(T, _InvalidStructuredOutput())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        del system_prompt, user_prompt
        raise AssertionError("Thought record should not call generate_text")


def test_technique_revalidation_hides_invalid_model_output() -> None:
    technique = ThoughtRecordTechnique(InvalidThoughtRecordLLM())

    with pytest.raises(
        LLMStructuredOutputError, match="Structured output failed validation"
    ) as caught:
        asyncio.run(technique("A short note."))

    formatted = "".join(
        traceback.format_exception(
            type(caught.value), caught.value, caught.value.__traceback__
        )
    )
    assert _SECRET not in str(caught.value)
    assert _SECRET not in formatted
    assert caught.value.__cause__ is None
