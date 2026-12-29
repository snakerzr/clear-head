from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class DistortionId(StrEnum):
    """Eleven widely adopted cognitive distortion codes from Sage, Keppens, and Yannakoudakis (EMNLP 2025)."""

    OVG = "OVG"  # Overgeneralisation
    SHD = "SHD"  # Should Statements
    LBL = "LBL"  # Labelling
    AON = "AON"  # All or Nothing Thinking
    EMR = "EMR"  # Emotional Reasoning
    PRS = "PRS"  # Personalisation
    MFL = "MFL"  # Mental Filter
    MDR = "MDR"  # Mind Reading
    FTL = "FTL"  # Fortune Telling
    CAT = "CAT"  # Catastrophising
    DQP = "DQP"  # Disqualifying the Positive


class DoTResult(BaseModel):
    """Diagnosis of Thought (Chen et al., EMNLP 2023) structured analysis output.

    Field order enforces the 5-step DoT protocol: S1 -> S2 -> S3 reasoning
    before binary distortion assessment and top-2 multi-label classification.
    """

    subjectivity_assessment: str
    contrastive_reasoning: str
    schema_analysis: str
    has_distortion: bool
    distortions: list[DistortionId]

    @model_validator(mode="after")
    def _normalize_distortions(self) -> Self:
        if not self.has_distortion:
            self.distortions = []
        else:
            self.distortions = list(dict.fromkeys(self.distortions))[:2]
        return self


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected DoT result."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    subjectivity_assessment: str | None = None
    contrastive_reasoning: str | None = None
    schema_analysis: str | None = None
    has_distortion: bool
    # Some datasets label distortions differently from this package's 11 codes,
    # so those labels are stored as OTH (other).
    distortions: list[DistortionId | Literal["OTH"]]
