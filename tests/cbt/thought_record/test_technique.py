"""Tests for the thought record technique."""

import asyncio

import pytest
from pydantic import BaseModel

from clear_head.cbt.thought_record import Technique, ThoughtRecordResult
from clear_head.llm import LLMClient


class FakeThoughtRecordLLM(LLMClient):
    def __init__(self, result: ThoughtRecordResult) -> None:
        super().__init__()
        self._result = result
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        assert issubclass(schema, ThoughtRecordResult)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("Thought record should not call generate_text")


def test_thought_record_technique_rejects_empty_input() -> None:
    technique = Technique(
        FakeThoughtRecordLLM(
            ThoughtRecordResult(situation=None, thought=None, emotion=None)
        )
    )

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))


def test_thought_record_technique_runs_text() -> None:
    expected = ThoughtRecordResult(
        situation="manager did not reply for two hours",
        thought="I am getting fired",
        emotion="anxious",
    )
    llm = FakeThoughtRecordLLM(expected)
    technique = Technique(llm)

    result = asyncio.run(technique("  My manager did not reply for two hours.  "))

    assert result == expected
    assert type(result) is ThoughtRecordResult
    assert llm.last_user_prompt == "My manager did not reply for two hours."
    assert "thought record" in llm.last_system_prompt
