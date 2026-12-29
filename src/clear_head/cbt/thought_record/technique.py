"""Thought record technique."""

import asyncio
from typing import overload

from clear_head.base import BaseTechnique
from clear_head.cbt.thought_record.models import ThoughtRecordResult


class Technique(BaseTechnique[ThoughtRecordResult]):
    schema = ThoughtRecordResult

    @overload
    async def __call__(self, case: str) -> ThoughtRecordResult: ...

    @overload
    async def __call__(self, case: list[str]) -> list[ThoughtRecordResult]: ...

    async def __call__(
        self, case: str | list[str]
    ) -> ThoughtRecordResult | list[ThoughtRecordResult]:
        """Run the technique on one string or a list of strings."""
        if isinstance(case, str):
            return await self._run_one(case)
        if not case:
            raise ValueError("Technique input is empty.")
        return list(await asyncio.gather(*(self._run_one(item) for item in case)))

    async def _run_one(self, text: str) -> ThoughtRecordResult:
        user_prompt = text.strip()
        if not user_prompt:
            raise ValueError("Technique input is empty.")
        raw = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema=self.llm_schema,
        )
        return self.schema.model_validate(raw.model_dump())
