"""Tests for the shared base classes and technique card format."""

from importlib.resources import files

import pytest

from clear_head.base import BaseDataset, BaseTechnique
from clear_head.technique_template import Case, Result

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
        "clear_head.cbt.thought_record",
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


def test_technique_subclass_requires_prompt_toml() -> None:
    with pytest.raises(FileNotFoundError):

        class _Local(BaseTechnique[Result]):
            schema = Result
