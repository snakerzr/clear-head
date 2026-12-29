"""Tests for the Diagnosis of Thought datasets."""

import json
from collections import defaultdict
from urllib.request import urlopen

import pytest

from clear_head.cbt.dot import Case, Dataset, DistortionId

THINKING_TRAPS_URL = (
    "https://raw.githubusercontent.com/behavioral-data/Cognitive-Reframing/"
    "main/data/thinking_traps.jsonl"
)
CBT_BENCH_DISTORTIONS_URL = (
    "https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench/"
    "resolve/main/distortions_test.json"
)

_THINKING_TRAPS_LABEL_TO_CODE = {
    "all-or-nothing thinking": DistortionId.AON,
    "catastrophizing": DistortionId.CAT,
    "disqualifying the positive": DistortionId.DQP,
    "emotional reasoning": DistortionId.EMR,
    "fortune telling": DistortionId.FTL,
    "labeling": DistortionId.LBL,
    "mind reading": DistortionId.MDR,
    "overgeneralization": DistortionId.OVG,
    "overgeneralizing": DistortionId.OVG,
    "personalization": DistortionId.PRS,
    "personalizing": DistortionId.PRS,
    "should statements": DistortionId.SHD,
    "blaming": "OTH",
    "comparing": "OTH",
    "comparing and despairing": "OTH",
    "negative feeling or emotion": "OTH",
}
_CBT_CD_LABEL_TO_CODE = {
    "all-or-nothing thinking": DistortionId.AON,
    "emotional reasoning": DistortionId.EMR,
    "fortune-telling": DistortionId.FTL,
    "labeling": DistortionId.LBL,
    "magnification": DistortionId.CAT,
    "mental filter": DistortionId.MFL,
    "mind reading": DistortionId.MDR,
    "overgeneralization": DistortionId.OVG,
    "personalization": DistortionId.PRS,
    "should statements": DistortionId.SHD,
}


def _fetch_text(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def test_dot_synthetic_cases_match_case_model() -> None:
    cases = Dataset.load()

    assert len(cases) == 12
    assert isinstance(cases[0], Case)
    assert cases[0].id == "manager-silence"
    assert cases[0].text
    assert any(not case.has_distortion for case in cases)
    covered = {code for case in cases for code in case.distortions}
    assert covered == set(DistortionId)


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

    assert len(cases) == 3
    assert cases[0].text == "I'm late. Everyone will look down on me"
    assert cases[0].has_distortion is True
    assert cases[0].distortions == [DistortionId.MDR, DistortionId.FTL]
    assert cases[0].subjectivity_assessment is None
    assert cases[1].text == "I walked to the store"
    assert cases[1].has_distortion is False
    assert cases[1].distortions == []
    assert cases[2].text == "It's all your fault"
    assert cases[2].has_distortion is True
    assert cases[2].distortions == ["OTH"]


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


def test_thinking_traps_downloads_and_maps_every_row() -> None:
    raw_rows = [
        json.loads(line)
        for line in _fetch_text(THINKING_TRAPS_URL).splitlines()
        if line.strip()
    ]
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in raw_rows:
        prompt = str(row["prompt"]).strip()
        if prompt.endswith("->"):
            prompt = prompt[:-2].strip()
        grouped[prompt].append(str(row["completion"]).strip().lower())

    expected: dict[str, tuple[bool, list[DistortionId | str]]] = {}
    for prompt, labels in grouped.items():
        codes: list[DistortionId | str] = []
        for label in labels:
            if label == "not distorted":
                continue
            code = _THINKING_TRAPS_LABEL_TO_CODE[label]
            if code not in codes:
                codes.append(code)
        expected[prompt] = (bool(codes), codes)

    cases = Dataset.load("thinking-traps")
    loaded = {case.text: case for case in cases}

    assert len(raw_rows) == 1077
    assert len(grouped) == 698
    assert len(cases) == len(expected) == 698
    assert set(loaded) == set(expected)
    assert len({case.id for case in cases}) == 698
    assert any("OTH" in case.distortions for case in cases)
    for prompt, (has_distortion, codes) in expected.items():
        case = loaded[prompt]
        assert case.has_distortion is has_distortion
        assert case.distortions == codes
        assert case.subjectivity_assessment is None
        assert case.contrastive_reasoning is None
        assert case.schema_analysis is None


def test_cbt_cd_downloads_and_maps_every_row() -> None:
    items = json.loads(_fetch_text(CBT_BENCH_DISTORTIONS_URL))
    cases = Dataset.load("cbt-cd")

    assert isinstance(items, list)
    assert len(items) == len(cases) == 146
    assert len({case.id for case in cases}) == 146
    for item, case in zip(items, cases, strict=True):
        situation = str(item["situation"]).strip()
        thoughts = str(item["thoughts"]).strip()
        codes: list[DistortionId] = []
        for label in item["distortions"]:
            code = _CBT_CD_LABEL_TO_CODE[str(label).strip().lower()]
            if code not in codes:
                codes.append(code)

        assert case.id == f"cbt-cd-{item['id']}"
        assert case.text == f"Situation: {situation}\nThoughts: {thoughts}"
        assert case.has_distortion is True
        assert case.distortions == codes
        assert case.subjectivity_assessment is None
        assert case.contrastive_reasoning is None
        assert case.schema_analysis is None
