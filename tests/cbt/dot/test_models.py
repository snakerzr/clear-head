"""Tests for the Diagnosis of Thought result schema."""

import pytest
from pydantic import ValidationError

from clear_head.cbt.dot import DistortionId, DoTResult


def test_dot_result_clears_distortions_when_flag_is_false() -> None:
    cleared = DoTResult(
        subjectivity_assessment="s1",
        contrastive_reasoning="s2",
        schema_analysis="s3",
        has_distortion=False,
        distortions=[DistortionId.CAT, DistortionId.FTL],
    )
    assert cleared.has_distortion is False
    assert cleared.distortions == []


def test_dot_result_caps_and_deduplicates_distortions_to_top_2() -> None:
    capped = DoTResult(
        subjectivity_assessment="s1",
        contrastive_reasoning="s2",
        schema_analysis="s3",
        has_distortion=True,
        distortions=[
            DistortionId.MDR,
            DistortionId.MDR,
            DistortionId.FTL,
            DistortionId.CAT,
        ],
    )
    assert capped.distortions == [DistortionId.MDR, DistortionId.FTL]


def test_dot_result_rejects_dataset_only_oth_label() -> None:
    with pytest.raises(ValidationError):
        DoTResult(
            subjectivity_assessment="s1",
            contrastive_reasoning="s2",
            schema_analysis="s3",
            has_distortion=True,
            distortions=["OTH"],
        )
