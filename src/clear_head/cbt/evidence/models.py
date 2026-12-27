from pydantic import BaseModel, Field


class EvidenceData(BaseModel):
    """Evidence for and against a hot automatic thought."""

    evidence_for: list[str] = Field(
        default_factory=list,
        description="Short points supporting the thought, taken only from what the user said: facts, past experience, or observations.",
    )
    evidence_against: list[str] = Field(
        default_factory=list,
        description="Short points that contradict or soften the thought, taken only from what the user said: alternative explanations, exceptions, or missing evidence.",
    )


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected evidence lists."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    evidence_for: list[str]
    evidence_against: list[str]
