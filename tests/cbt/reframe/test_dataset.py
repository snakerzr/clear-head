"""Tests for the cognitive reframing datasets."""

import csv
import io
from importlib.resources import files
from urllib.request import urlopen

import pytest

from clear_head.cbt.reframe import Case, Dataset
from clear_head.cbt.reframe.dataset import COGNITIVE_REFRAMING_DATASET_URL


def test_reframe_retrieval_cases_are_valid_and_separate_from_synthetic() -> None:
    text = (
        files("clear_head.cbt.reframe")
        .joinpath("retrieval_cases.jsonl")
        .read_text(encoding="utf-8")
    )
    retrieval_cases = [Case.model_validate(row) for row in Dataset.parse_jsonl(text)]
    synthetic_cases = Dataset.load()

    assert len(retrieval_cases) == 25
    assert len({case.id for case in retrieval_cases}) == 25
    assert all(
        case.situation and case.thought and case.reframe for case in retrieval_cases
    )
    retrieval_situations = {case.situation for case in retrieval_cases}
    synthetic_situations = {
        case.situation for case in synthetic_cases if case.situation
    }
    retrieval_texts = {case.text for case in retrieval_cases}
    synthetic_texts = {case.text for case in synthetic_cases}
    assert retrieval_situations.isdisjoint(synthetic_situations)
    assert retrieval_texts.isdisjoint(synthetic_texts)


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


def test_cognitive_reframing_downloads_and_maps_every_row() -> None:
    with urlopen(COGNITIVE_REFRAMING_DATASET_URL, timeout=30) as response:
        raw_csv = response.read().decode("utf-8")
    source_rows = list(csv.DictReader(io.StringIO(raw_csv)))
    cases = Dataset.load("cognitive-reframing")

    assert len(source_rows) == len(cases) == 600
    assert len({case.id for case in cases}) == 600
    for idx, (row, case) in enumerate(zip(source_rows, cases, strict=True), start=1):
        situation = row["situation"].strip()
        thought = row["thought"].strip()
        reframe = row["reframe"].strip()
        assert case.id == f"cognitive-reframing-{idx}"
        assert case.situation == situation
        assert case.thought == thought
        assert case.reframe == reframe
        assert case.text == f"Situation: {situation}\nThought: {thought}"
