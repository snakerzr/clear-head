"""Template result and case schemas. A real technique replaces these with its own models."""

from pydantic import BaseModel, Field


class Result(BaseModel):
    """Minimal result shape for the technique template.

    The OpenAI structured-output rules are a general recommendation
    for this schema. Actual support depends on the model in use.
    See https://developers.openai.com/api/docs/guides/structured-outputs
    """

    summary: str = Field(description="Short structured summary of the input.")


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected result."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    summary: str = Field(description="Expected short summary of the input.")
