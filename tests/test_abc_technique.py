"""Tests for the ABC extraction technique."""

import asyncio

import pytest
from pydantic import BaseModel

from clear_head.cbt.abc import ABCData, Case, Dataset, Technique
from clear_head.llm import LLMClient


class FakeABCLLM(LLMClient):
    def __init__(self, result: ABCData) -> None:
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
        assert issubclass(schema, ABCData)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("ABC should not call generate_text")


def test_abc_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[-1].id == "walked-past"


def test_abc_technique_rejects_empty_input() -> None:
    technique = Technique(
        FakeABCLLM(ABCData(situation=None, thought=None, emotion=None))
    )

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))


def test_abc_technique_runs_text() -> None:
    expected = ABCData(
        situation="manager did not reply for two hours",
        thought="I am getting fired",
        emotion="anxious",
    )
    llm = FakeABCLLM(expected)
    technique = Technique(llm)

    result = asyncio.run(technique("  My manager did not reply for two hours.  "))

    assert result == expected
    assert type(result) is ABCData
    assert llm.last_user_prompt == "My manager did not reply for two hours."
    assert "ABC record" in llm.last_system_prompt
