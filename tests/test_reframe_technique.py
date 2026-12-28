"""Tests for the cognitive reframing technique."""

import asyncio
from importlib.resources import files

import pytest
from pydantic import BaseModel

from clear_head.cbt.reframe import Case, Dataset, ReframeData, Technique
from clear_head.llm import LLMClient


class FakeReframeLLM(LLMClient):
    def __init__(self, result: ReframeData) -> None:
        super().__init__()
        self._result = result
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.user_prompts: list[str] = []

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        self.user_prompts.append(user_prompt)
        assert issubclass(schema, ReframeData)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("Cognitive reframing should not call generate_text")


def test_reframe_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "hackathon-loss"
    assert cases[0].situation
    assert cases[0].thought
    assert cases[0].reframe
    assert any(case.situation is None and case.thought is not None for case in cases)
    assert any(case.thought is None and case.reframe is None for case in cases)
    assert any("grief" in case.id for case in cases)


def test_reframe_technique_rejects_empty_input() -> None:
    technique = Technique(
        FakeReframeLLM(ReframeData(situation=None, thought=None, reframe=None))
    )

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique([]))


def test_reframe_technique_accepts_schema_description_override() -> None:
    technique = Technique(
        FakeReframeLLM(ReframeData(situation=None, thought=None, reframe=None)),
        schema_description={"reframe": "A short hopeful rewrite."},
    )

    assert technique.schema_description is not None
    assert technique.default_schema_description is not None
    assert technique.schema_description["reframe"] == "A short hopeful rewrite."
    assert (
        technique.schema_description["situation"]
        == technique.default_schema_description["situation"]
    )
    assert (
        technique.llm_schema.model_json_schema()["properties"]["reframe"]["description"]
        == "A short hopeful rewrite."
    )


def test_reframe_technique_rejects_negative_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        Technique(
            FakeReframeLLM(ReframeData(situation=None, thought=None, reframe=None)),
            top_k=-1,
        )


def test_reframe_technique_runs_with_top_5_retrieval() -> None:
    expected = ReframeData(
        situation="I participated in a hackathon and I lost.",
        thought="I'll never become a successful programmer.",
        reframe="It is okay to feel disappointed after losing one hackathon, and it does not define my future as a programmer.",
    )
    llm = FakeReframeLLM(expected)
    technique = Technique(llm)

    result = asyncio.run(
        technique(
            "  Situation: I participated in a hackathon and I lost.\n"
            "Thought: I'll never become a successful programmer.  "
        )
    )

    assert result == expected
    assert type(result) is ReframeData
    assert "Retrieved reference examples" in llm.last_user_prompt
    assert "Example 5:" in llm.last_user_prompt
    assert "Example 6:" not in llm.last_user_prompt
    assert (
        "User text:\nSituation: I participated in a hackathon" in llm.last_user_prompt
    )
    assert "Addressing Thinking Traps" in llm.last_system_prompt
    assert "Empathy" in llm.last_system_prompt
    assert "Specificity" in llm.last_system_prompt


def test_reframe_retrieval_uses_multiplicative_situation_and_thought_similarity() -> (
    None
):
    custom_examples = [
        Case(
            id="both-match",
            text="Situation: alpha\nThought: beta",
            situation="alpha",
            thought="beta",
            reframe="I can handle alpha and beta.",
        ),
        Case(
            id="situation-only",
            text="Situation: alpha\nThought: gamma",
            situation="alpha",
            thought="gamma",
            reframe="I can handle alpha.",
        ),
        Case(
            id="thought-only",
            text="Situation: delta\nThought: beta",
            situation="delta",
            thought="beta",
            reframe="I can handle beta.",
        ),
    ]
    vectors = {
        "alpha": [1.0, 0.0, 0.0, 0.0],
        "beta": [0.0, 1.0, 0.0, 0.0],
        "gamma": [0.0, 0.0, 1.0, 0.0],
        "delta": [0.0, 0.0, 0.0, 1.0],
    }

    technique = Technique(
        FakeReframeLLM(ReframeData(situation=None, thought=None, reframe=None)),
        examples=custom_examples,
        top_k=2,
        embedder=lambda text: vectors[text],
    )

    retrieved = technique.retrieve_examples("Situation: alpha\nThought: beta")

    assert [item.id for item in retrieved] == ["both-match", "situation-only"]


def test_reframe_technique_can_disable_retrieval_and_run_batches() -> None:
    expected = ReframeData(
        situation="I missed a deadline.",
        thought="Everything is ruined.",
        reframe="Missing one deadline is stressful, but I can send an update and recover.",
    )
    llm = FakeReframeLLM(expected)
    technique = Technique(llm, top_k=0)

    results = asyncio.run(technique(["First input", "Second input"]))

    assert len(results) == 2
    assert sorted(llm.user_prompts) == ["First input", "Second input"]


def test_reframe_external_dataset_loader_maps_csv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_csv = (
        "situation,thought,reframe,thinking_traps_addressed\n"
        '"I lost a hackathon","I will never succeed","One hackathon does not decide my future.",fortune telling\n'
        '"I missed a call","They hate me","They may just be busy right now.",mind reading\n'
    )
    monkeypatch.setattr(
        Dataset, "_fetch_text", classmethod(lambda cls, url: sample_csv)
    )

    cases = Dataset.load("cognitive-reframing")

    assert len(cases) == 2
    assert cases[0].id == "cognitive-reframing-1"
    assert cases[0].situation == "I lost a hackathon"
    assert cases[0].thought == "I will never succeed"
    assert cases[0].reframe == "One hackathon does not decide my future."
    assert (
        cases[0].text == "Situation: I lost a hackathon\nThought: I will never succeed"
    )


def test_reframe_external_dataset_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        Dataset.load("unknown-name")


def test_reframe_card_references_paper_and_license() -> None:
    text = (
        files("clear_head.cbt.reframe").joinpath("card.md").read_text(encoding="utf-8")
    )

    assert "Sharma" in text
    assert "CC BY-NC-ND 4.0" in text
    assert "NoDerivatives" in text
    assert "clear_head.cbt.abc" in text
    assert "dot/card.md" in text
