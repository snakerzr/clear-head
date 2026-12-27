from pydantic import BaseModel, Field


class ReframeData(BaseModel):
    """Extracted situation, negative thought, and a first-person reframed thought."""

    situation: str | None = Field(
        default=None,
        description="Concrete, observable situation extracted strictly from what the user said, without inventing unstated facts; null if no situation is stated.",
    )
    thought: str | None = Field(
        default=None,
        description="The negative automatic thought extracted from what the user said; null if no negative thought is stated.",
    )
    reframe: str | None = Field(
        default=None,
        description="One realistic, empathic, specific first-person reframed thought offering a more hopeful alternative perspective on the same situation without toxic positivity, generic mantras, advice, or invented facts; null if no negative thought is present to reframe.",
    )


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected reframe fields."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    situation: str | None
    thought: str | None
    reframe: str | None
