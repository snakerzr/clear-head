from pydantic import BaseModel, Field


class ABCData(BaseModel):
    """Observable situation (A), hot thought (B), and emotion (C)."""

    situation: str | None = Field(
        default=None,
        description="Concrete, observable facts strictly from what the user said — no mind-reading, labels, or interpretations; concise and gender-neutral when gender is unknown.",
    )
    thought: str | None = Field(
        default=None,
        description="One specific 'hot' automatic thought as a testable statement in raw concise inner speech (not a question or emotion), tied to situation A, with no surrounding quotes, no trailing period, and no meta-prefixes like 'The thought that...'.",
    )
    emotion: str | None = Field(
        default=None,
        description="Concrete feeling(s) or bodily reaction as concise nouns/phrases (not a disguised thought like 'feeling like a failure'), without redundant prefixes like 'Feeling of...'.",
    )


class Case(BaseModel):
    """One dataset row: case id, technique input, and expected ABC fields."""

    id: str = Field(description="Stable unique case id.")
    text: str = Field(description="Input text passed to the technique.")
    situation: str | None
    thought: str | None
    emotion: str | None
