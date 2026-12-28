from pydantic import BaseModel, Field


class ABCData(BaseModel):
    """Observable situation (A), hot thought (B), and emotion (C)."""

    situation: str | None
    thought: str | None
    emotion: str | None


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected ABC fields."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    situation: str | None
    thought: str | None
    emotion: str | None
