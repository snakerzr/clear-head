"""Tests for the Diagnosis of Thought technique."""

import asyncio
import json

import pytest
from pydantic import BaseModel

from clear_head.cbt.dot import Case, Dataset, DistortionId, DoTResult, Technique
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


def test_dot_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[0].text
    assert any(not case.has_distortion for case in cases)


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


def test_dot_result_clears_distortions_when_flag_is_false() -> None:
    cleared = DoTResult(
        subjectivity_assessment="s1",
        contrastive_reasoning="s2",
        schema_analysis="s3",
        has_distortion=False,
        distortions=[DistortionId.CAT, DistortionId.FTL],
    )
    assert cleared.has_distortion is False
    assert cleared.distortions == []


def test_dot_result_caps_and_deduplicates_distortions_to_top_2() -> None:
    capped = DoTResult(
        subjectivity_assessment="s1",
        contrastive_reasoning="s2",
        schema_analysis="s3",
        has_distortion=True,
        distortions=[
            DistortionId.MDR,
            DistortionId.MDR,
            DistortionId.FTL,
            DistortionId.CAT,
        ],
    )
    assert capped.distortions == [DistortionId.MDR, DistortionId.FTL]


def test_dot_external_dataset_thinking_traps(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "prompt": "I'm late. Everyone will look down on me ->",
                    "completion": " Mind reading",
                }
            ),
            json.dumps(
                {
                    "prompt": "I'm late. Everyone will look down on me ->",
                    "completion": " Fortune telling",
                }
            ),
            json.dumps(
                {"prompt": "I walked to the store ->", "completion": " Not distorted"}
            ),
            json.dumps({"prompt": "It's all your fault ->", "completion": " Blaming"}),
        ]
    )
    monkeypatch.setattr(
        Dataset, "_fetch_text", classmethod(lambda cls, url: sample_jsonl)
    )

    cases = Dataset.load("thinking-traps")

    assert len(cases) == 2
    assert cases[0].text == "I'm late. Everyone will look down on me"
    assert cases[0].has_distortion is True
    assert cases[0].distortions == [DistortionId.MDR, DistortionId.FTL]
    assert cases[0].subjectivity_assessment is None
    assert cases[1].text == "I walked to the store"
    assert cases[1].has_distortion is False
    assert cases[1].distortions == []


def test_dot_external_dataset_cbt_cd(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_json = json.dumps(
        [
            {
                "id": "42",
                "situation": "My boss asked to talk.",
                "thoughts": "I am getting fired for sure.",
                "distortions": ["fortune-telling", "magnification"],
            }
        ]
    )
    monkeypatch.setattr(
        Dataset, "_fetch_text", classmethod(lambda cls, url: sample_json)
    )

    cases = Dataset.load("cbt-cd")

    assert len(cases) == 1
    assert cases[0].id == "cbt-cd-42"
    assert "Situation: My boss asked to talk." in cases[0].text
    assert "Thoughts: I am getting fired for sure." in cases[0].text
    assert cases[0].has_distortion is True
    assert cases[0].distortions == [DistortionId.FTL, DistortionId.CAT]


def test_dot_external_dataset_errors() -> None:
    with pytest.raises(NotImplementedError, match="Kaggle"):
        Dataset.load("therapistqa")

    with pytest.raises(NotImplementedError, match="ParlAI"):
        Dataset.load("patternreframe")

    with pytest.raises(ValueError, match="Unknown dataset"):
        Dataset.load("missing")
