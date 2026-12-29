"""Tests for the Diagnosis of Thought technique."""

import asyncio

import pytest
from pydantic import BaseModel

from clear_head.cbt.dot import DistortionId, DoTResult, Technique
from clear_head.llm import LLMClient


class FakeDoTLLM(LLMClient):
    def __init__(self, result: DoTResult) -> None:
        super().__init__()
        self._result = result
        self.last_system_prompt: str = ""
        self.last_user_prompt: str = ""

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        assert issubclass(schema, DoTResult)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("DoT should not call generate_text")


def test_dot_technique_rejects_empty_input() -> None:
    dummy = DoTResult(
        subjectivity_assessment="s1",
        contrastive_reasoning="s2",
        schema_analysis="s3",
        has_distortion=False,
        distortions=[],
    )
    technique = Technique(FakeDoTLLM(dummy))

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))


def test_dot_technique_runs_text() -> None:
    expected = DoTResult(
        subjectivity_assessment="Fact: manager hasn't replied. Thought: I'm getting fired.",
        contrastive_reasoning="Supports: silence feels tense. Against: busy schedule.",
        schema_analysis="Core belief: silence equals rejection.",
        has_distortion=True,
        distortions=[DistortionId.MDR, DistortionId.FTL],
    )
    llm = FakeDoTLLM(expected)
    technique = Technique(llm)

    result = asyncio.run(
        technique("My manager didn't reply for two hours, I'm getting fired.")
    )

    assert result == expected
    assert type(result) is DoTResult
    assert (
        llm.last_user_prompt
        == "My manager didn't reply for two hours, I'm getting fired."
    )
    assert "Diagnosis of Thought" in llm.last_system_prompt
    assert "Example:" in llm.last_system_prompt
