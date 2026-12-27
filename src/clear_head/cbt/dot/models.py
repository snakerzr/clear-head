from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class DistortionId(StrEnum):
    """Eleven widely-adopted cognitive distortion codes (Burns, 1999; Sage et al., EMNLP 2025)."""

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

    subjectivity_assessment: str = Field(
        description="S1 (Subjectivity Assessment): Separate objective observable facts (the situation) from subjective thoughts, assumptions, and interpretations."
    )
    contrastive_reasoning: str = Field(
        description="S2 (Contrastive Reasoning): Elicit the reasoning processes that support the thought and those that contradict or soften it based on the same facts."
    )
    schema_analysis: str = Field(
        description="S3 (Schema Analysis): Identify the underlying cognitive schema, rule, or core belief driving the reasoning."
    )
    has_distortion: bool = Field(
        description="Binary distortion assessment: true only when the thought contains a clear cognitive distortion; false for realistic distress, grief, or grounded concerns."
    )
    distortions: list[DistortionId] = Field(
        description="Up to 2 dominant DistortionId codes present in the thought. Must be an empty list when has_distortion is false."
    )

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
    distortions: list[DistortionId]
