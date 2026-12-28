"""Tests for the evidence for and against extraction technique."""

import asyncio

import pytest
from pydantic import BaseModel

from clear_head.cbt.evidence import Case, Dataset, EvidenceData, Technique
from clear_head.llm import LLMClient


class FakeEvidenceLLM(LLMClient):
    def __init__(self, result: EvidenceData) -> None:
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
        assert issubclass(schema, EvidenceData)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("Evidence extraction should not call generate_text")


def test_evidence_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[0].evidence_for
    assert cases[0].evidence_against
    assert any(not case.evidence_for and not case.evidence_against for case in cases)


def test_evidence_technique_rejects_empty_input() -> None:
    technique = Technique(
        FakeEvidenceLLM(EvidenceData(evidence_for=[], evidence_against=[]))
    )

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))


def test_evidence_technique_runs_text() -> None:
    expected = EvidenceData(
        evidence_for=["manager did not reply for two hours"],
        evidence_against=["manager was in back-to-back meetings yesterday"],
    )
    llm = FakeEvidenceLLM(expected)
    technique = Technique(llm)

    result = asyncio.run(technique("  My manager did not reply for two hours.  "))

    assert result == expected
    assert type(result) is EvidenceData
    assert llm.last_user_prompt == "My manager did not reply for two hours."
    assert "evidence for and against" in llm.last_system_prompt


def test_evidence_card_points_to_dot() -> None:
    from importlib.resources import files

    text = (
        files("clear_head.cbt.evidence").joinpath("card.md").read_text(encoding="utf-8")
    )

    assert "clear_head.cbt.dot" in text
    assert "contrastive reasoning" in text
