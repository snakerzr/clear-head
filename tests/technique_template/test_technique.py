"""Tests for the technique template."""

import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from clear_head.llm import LLMClient
from clear_head.technique_template import Result, Technique


class _FakeLLM(LLMClient):
    def __init__(self, result: Result | None = None) -> None:
        super().__init__()
        self.result = result or Result(summary="ok")
        self.system_prompt = ""
        self.user_prompt = ""
        self.user_prompts: list[str] = []
        self.schema: type[BaseModel] | None = None

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.user_prompts.append(user_prompt)
        self.schema = schema
        return schema.model_validate(self.result.model_dump())

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        del system_prompt, user_prompt
        return ""


def test_template_technique_uses_default_prompt() -> None:
    llm = _FakeLLM(Result(summary="waiting"))
    technique = Technique(llm)

    assert "template technique" in technique.system_prompt

    result = asyncio.run(technique("  My manager is silent  "))

    assert result.summary == "waiting"
    assert type(result) is Result
    assert llm.schema is not None
    assert issubclass(llm.schema, Result)
    assert "template technique" in llm.system_prompt
    assert llm.user_prompt == "My manager is silent"
    assert "template technique" in technique.default_prompt
    assert Technique.default_prompt == technique.default_prompt
    assert Technique.default_schema_description == technique.default_schema_description


def test_template_technique_accepts_prompt_override() -> None:
    llm = _FakeLLM()
    technique = Technique(llm, system_prompt="custom")

    assert technique.system_prompt == "custom"

    asyncio.run(technique("hello"))
    assert llm.system_prompt == "custom"


def test_template_technique_rejects_empty_system_prompt() -> None:
    with pytest.raises(ValueError, match="system_prompt"):
        Technique(_FakeLLM(), system_prompt="")


def test_template_technique_sends_default_schema_description() -> None:
    technique = Technique(_FakeLLM())

    assert technique.default_schema_description is not None
    assert (
        technique.llm_schema.model_json_schema()["properties"]["summary"]["description"]
        == technique.default_schema_description["summary"]
    )


def test_template_technique_rejects_extra_schema_description_key() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Technique(
            _FakeLLM(),
            schema_description={"summary": "A short summary.", "other": "no"},
        )


def test_template_technique_rejects_empty_schema_description() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        Technique(_FakeLLM(), schema_description={"summary": "  "})


def test_schema_description_requires_every_field() -> None:
    with pytest.raises(ValidationError, match="missing"):
        Technique._check_schema_description({})


def test_template_technique_runs_a_list_of_strings() -> None:
    llm = _FakeLLM(Result(summary="waiting"))
    technique = Technique(llm)

    results = asyncio.run(technique(["first case", "second case"]))

    assert [item.summary for item in results] == ["waiting", "waiting"]
    assert sorted(llm.user_prompts) == ["first case", "second case"]


def test_template_technique_rejects_empty_input() -> None:
    technique = Technique(_FakeLLM())

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique("  "))

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(technique([]))
