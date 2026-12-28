"""Tests for the base classes and technique template."""

import asyncio
from importlib.resources import files

import pytest
from pydantic import BaseModel, ValidationError

from clear_head.base import BaseDataset, BaseTechnique
from clear_head.llm import LLMClient
from clear_head.technique_template import Case, Dataset, Result, Technique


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


_ALLOWED_SOURCE_EVIDENCE = {
    "Established clinical technique",
    "Peer-reviewed AI/NLP adaptation",
    "Experimental / Heuristic",
}
_ALLOWED_STATUSES = {
    "Draft",
    "Benchmarked",
    "Clinician-Reviewed",
}
_REQUIRED_FRONTMATTER_KEYS = {
    "name",
    "school",
    "task",
    "source_evidence",
    "status",
    "schema",
    "language",
}


def _parse_card_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", (
        "card.md must start with YAML frontmatter"
    )
    end = lines.index("---", 1)
    fields: dict[str, str] = {}
    for raw in lines[1:end]:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


@pytest.mark.parametrize(
    "package",
    [
        "clear_head.technique_template",
        "clear_head.cbt.dot",
        "clear_head.cbt.abc",
        "clear_head.cbt.evidence",
        "clear_head.cbt.reframe",
    ],
)
def test_technique_card_format(package: str) -> None:
    card = files(package).joinpath("card.md")
    text = card.read_text(encoding="utf-8")
    frontmatter = _parse_card_frontmatter(text)

    assert card.is_file()
    assert _REQUIRED_FRONTMATTER_KEYS <= frontmatter.keys()
    assert all(frontmatter[key] for key in _REQUIRED_FRONTMATTER_KEYS)
    assert frontmatter["source_evidence"] in _ALLOWED_SOURCE_EVIDENCE
    assert frontmatter["status"] in _ALLOWED_STATUSES
    assert "## Evidence & adaptation" in text
    assert "## Failure modes & prompt overrides" in text
    assert "## Evaluation & datasets" in text
    assert "clinically valid" in text
    assert "synthetic_cases.jsonl" in text


def test_template_card_includes_external_dataset_table() -> None:
    card = files("clear_head.technique_template").joinpath("card.md")
    text = card.read_text(encoding="utf-8")

    assert "### External datasets" in text
    assert "`Dataset.load`" in text
    assert "License" in text


def test_load_synthetic_reads_synthetic_cases() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "template-en"
    assert cases[0].text
    assert cases[0].summary


def test_load_reads_named_dataset() -> None:
    class NamedDataset(BaseDataset[Case]):
        schema = Case

        @classmethod
        def load_external(cls, name: str) -> list[dict[str, object]]:
            if name != "demo":
                raise ValueError(f"Unknown dataset: {name}")
            return [{"id": "demo-1", "text": "hello", "summary": "hi"}]

    cases = NamedDataset.load("demo")

    assert cases == [Case(id="demo-1", text="hello", summary="hi")]


def test_load_rejects_unimplemented_external_dataset() -> None:
    with pytest.raises(NotImplementedError, match="load_external"):
        BaseDataset.load("missing")


def test_named_dataset_rejects_unknown_name() -> None:
    class NamedDataset(BaseDataset[Case]):
        schema = Case

        @classmethod
        def load_external(cls, name: str) -> list[dict[str, object]]:
            if name != "demo":
                raise ValueError(f"Unknown dataset: {name}")
            return [{"id": "demo-1", "text": "hello", "summary": "hi"}]

    with pytest.raises(ValueError, match="Unknown dataset"):
        NamedDataset.load("missing")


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


def test_technique_subclass_requires_prompt_toml() -> None:
    with pytest.raises(FileNotFoundError):

        class _Local(BaseTechnique[Result]):
            schema = Result
