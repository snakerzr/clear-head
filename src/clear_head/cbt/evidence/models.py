from pydantic import BaseModel, Field


class EvidenceResult(BaseModel):
    """Evidence for and against a hot automatic thought."""

    evidence_for: list[str]
    evidence_against: list[str]


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected evidence lists."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    evidence_for: list[str]
    evidence_against: list[str]
