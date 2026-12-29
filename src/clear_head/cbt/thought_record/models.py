from pydantic import BaseModel, Field


class ThoughtRecordResult(BaseModel):
    """Situation, automatic thought, and emotion from a thought record."""

    situation: str | None
    thought: str | None
    emotion: str | None


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected thought-record fields."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    situation: str | None
    thought: str | None
    emotion: str | None
