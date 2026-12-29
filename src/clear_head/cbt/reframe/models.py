from pydantic import BaseModel, Field


class ReframeResult(BaseModel):
    """Extracted situation, negative thought, and a first-person reframed thought."""

    situation: str | None
    thought: str | None
    reframe: str | None


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected reframe fields."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    situation: str | None
    thought: str | None
    reframe: str | None
