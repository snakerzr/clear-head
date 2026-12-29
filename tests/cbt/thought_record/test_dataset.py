"""Tests for the thought record synthetic dataset."""

from clear_head.cbt.thought_record import Case, Dataset


def test_thought_record_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 14
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[9].id == "walked-past"
    partial = {case.id: case for case in cases[10:]}
    assert partial["no-thought"].thought is None
    assert partial["no-emotion"].emotion is None
    assert partial["no-situation"].situation is None
    assert partial["feel-like-failure"].thought == "I feel like a failure"
    assert partial["feel-like-failure"].emotion is None
