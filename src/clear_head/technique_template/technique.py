"""Template technique."""

from pydantic import ValidationError

from clear_head.base import BaseTechnique
from clear_head.llm import LLMStructuredOutputError
from clear_head.technique_template.models import Result


class Technique(BaseTechnique[Result]):
    schema = Result

    async def __call__(self, case: str) -> Result:
        """Run the technique on one string."""
        if not isinstance(case, str):
            raise TypeError("Technique input must be a string.")
        text = case.strip()
        if not text:
            raise ValueError("Technique input is empty.")
        raw = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=text,
            schema=self.llm_schema,
        )
        try:
            return self.schema.model_validate(raw.model_dump())
        except ValidationError:
            raise LLMStructuredOutputError(
                "Structured output failed validation"
            ) from None
