"""Tests for the cognitive reframing technique."""

import asyncio

import pytest
from pydantic import BaseModel

from clear_head.cbt.reframe import Case, DefaultRetriever, ReframeResult, Technique
from clear_head.llm import LLMClient


class FakeReframeLLM(LLMClient):
    def __init__(self, result: ReframeResult) -> None:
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
        assert issubclass(schema, ReframeResult)
        return schema.model_validate(self._result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        raise AssertionError("Cognitive reframing should not call generate_text")


def test_reframe_technique_rejects_empty_input() -> None:
    technique = Technique(
        FakeReframeLLM(ReframeResult(situation=None, thought=None, reframe=None))
    )

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("   "))

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique([]))


def test_reframe_technique_accepts_schema_description_override() -> None:
    technique = Technique(
        FakeReframeLLM(ReframeResult(situation=None, thought=None, reframe=None)),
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


def test_default_retriever_rejects_negative_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        DefaultRetriever(top_k=-1)


def test_default_retriever_loads_cognitive_reframing_dataset() -> None:
    retrieved = DefaultRetriever()(
        "Situation: I participated in a hackathon and I lost.\n"
        "Thought: I'll never become a successful programmer."
    )

    assert len(retrieved) == 5
    assert all(case.id.startswith("cognitive-reframing-") for case in retrieved)


def test_reframe_technique_runs_with_top_5_retrieval() -> None:
    expected = ReframeResult(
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
    assert type(result) is ReframeResult
    assert "Retrieved reference examples" in llm.last_user_prompt
    assert "Example 5:" in llm.last_user_prompt
    assert "Example 6:" not in llm.last_user_prompt
    assert (
        "User text:\nSituation: I participated in a hackathon" in llm.last_user_prompt
    )
    assert "Addressing Thinking Traps" in llm.last_system_prompt
    assert "Empathy" in llm.last_system_prompt
    assert "Specificity" in llm.last_system_prompt


def test_reframe_retrieval_uses_multiplicative_jaccard_sum_situation_and_thought() -> (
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
    technique = Technique(
        FakeReframeLLM(ReframeResult(situation=None, thought=None, reframe=None)),
        retriever=DefaultRetriever(custom_examples, top_k=2),
    )

    retrieved = technique.retrieve_examples("Situation: alpha\nThought: beta")

    assert [item.id for item in retrieved] == ["both-match", "situation-only"]


def test_reframe_technique_can_disable_retrieval_and_run_batches() -> None:
    expected = ReframeResult(
        situation="I missed a deadline.",
        thought="Everything is ruined.",
        reframe="Missing one deadline is stressful, but I can send an update and recover.",
    )
    llm = FakeReframeLLM(expected)
    technique = Technique(llm, retriever=lambda _text: [])

    results = asyncio.run(technique(["First input", "Second input"]))

    assert len(results) == 2
    assert sorted(llm.user_prompts) == ["First input", "Second input"]


def test_reframe_technique_uses_injected_retriever() -> None:
    example = Case(
        id="injected",
        text="Situation: injected situation\nThought: injected thought",
        situation="injected situation",
        thought="injected thought",
        reframe="I can use the injected example.",
    )
    llm = FakeReframeLLM(ReframeResult(situation=None, thought=None, reframe=None))
    technique = Technique(llm, retriever=lambda _text: [example])

    asyncio.run(technique("Any user text"))

    assert "Example 1:" in llm.last_user_prompt
    assert "Situation: injected situation" in llm.last_user_prompt
    assert "Thought: injected thought" in llm.last_user_prompt
    assert "Reframe: I can use the injected example." in llm.last_user_prompt
    assert "User text:\nAny user text" in llm.last_user_prompt
