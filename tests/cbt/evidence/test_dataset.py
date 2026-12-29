"""Tests for the evidence synthetic dataset."""

from clear_head.cbt.evidence import Case, Dataset


def test_evidence_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 10
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[0].evidence_for
    assert cases[0].evidence_against
    assert any(not case.evidence_for and not case.evidence_against for case in cases)
