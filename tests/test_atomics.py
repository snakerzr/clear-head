"""Tests for the public package API."""

import clear_head
from clear_head.base import BaseDataset, BaseTechnique
from clear_head.cbt.abc import ABCData
from clear_head.cbt.abc import Technique as ABCTechnique
from clear_head.cbt.dot import DistortionId, DoTResult
from clear_head.cbt.dot import Technique as DoTTechnique
from clear_head.cbt.evidence import EvidenceData
from clear_head.cbt.evidence import Technique as EvidenceTechnique
from clear_head.cbt.reframe import ReframeData
from clear_head.cbt.reframe import Technique as ReframeTechnique
from clear_head.llm import (
    LLMClient,
    LLMError,
    LLMRefusalError,
    LLMStructuredOutputError,
    RetryPolicy,
)


def test_root_package_exports_nothing() -> None:
    assert getattr(clear_head, "__all__", []) == []
    assert not hasattr(clear_head, "BaseTechnique")
    assert not hasattr(clear_head, "BaseDataset")
    assert not hasattr(clear_head, "diagnose_thought")
    assert not hasattr(clear_head, "DoTResult")
    assert not hasattr(clear_head, "DistortionId")
    assert not hasattr(clear_head, "ABCData")
    assert not hasattr(clear_head, "EvidenceData")
    assert not hasattr(clear_head, "ReframeData")
    assert not hasattr(clear_head, "LLMClient")
    assert not hasattr(clear_head, "invoke")


def test_subpackages_export_current_public_names() -> None:
    assert BaseTechnique is not None
    assert BaseDataset is not None
    assert LLMClient is not None
    assert LLMError is not None
    assert LLMRefusalError is not None
    assert LLMStructuredOutputError is not None
    assert RetryPolicy is not None
    assert ABCData is not None
    assert ABCTechnique is not None
    assert DistortionId is not None
    assert DoTResult is not None
    assert DoTTechnique is not None
    assert EvidenceData is not None
    assert EvidenceTechnique is not None
    assert ReframeData is not None
    assert ReframeTechnique is not None
