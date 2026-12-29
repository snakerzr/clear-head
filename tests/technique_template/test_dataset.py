"""Tests for the technique template synthetic dataset."""

from clear_head.technique_template import Case, Dataset


def test_load_synthetic_reads_synthetic_cases() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "template-en"
    assert cases[0].text
    assert cases[0].summary
