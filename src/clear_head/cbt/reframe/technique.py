"""Cognitive reframing technique with retrieval-enhanced in-context learning."""

import asyncio
from collections.abc import Mapping
from typing import Annotated, overload

from pydantic import BaseModel, ConfigDict, StringConstraints

from clear_head.base import BaseTechnique
from clear_head.cbt.reframe.models import Case, ReframeResult
from clear_head.cbt.reframe.retrieval import DefaultRetriever, Retriever
from clear_head.llm import LLMClient

_PromptText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _RetrievalPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    header: _PromptText
    example: _PromptText
    user: _PromptText


class Technique(BaseTechnique[ReframeResult]):
    """Cognitive reframing with retrieval-enhanced in-context learning.

    Follows Sharma et al. (ACL 2023, §5.2): retrieves reference examples and
    includes them in the prompt before generating a ``reframe``. The model still
    reads the original user text.

    Optional ``retriever(text) -> sequence of Case`` returns the examples to put
    in the prompt. If omitted, ``DefaultRetriever`` downloads the paper's 600
    expert reframes and retrieves up to 5 examples by summed per-word Jaccard
    scores. Pass a custom retriever to replace that search entirely.
    """

    schema = ReframeResult

    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str | None = None,
        schema_description: Mapping[str, str] | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        super().__init__(
            llm,
            system_prompt=system_prompt,
            schema_description=schema_description,
        )
        self._retriever = DefaultRetriever() if retriever is None else retriever
        self._retrieval = _RetrievalPrompt.model_validate(
            type(self)._prompt_toml.get("retrieval")
        )

    def retrieve_examples(self, text: str) -> list[Case]:
        """Return the examples chosen by ``retriever`` for ``text``."""
        return list(self._retriever(text))

    def _build_user_prompt(self, text: str) -> str:
        retrieved = self.retrieve_examples(text)
        if not retrieved:
            return text
        blocks = [self._retrieval.header]
        for idx, example in enumerate(retrieved, start=1):
            blocks.append(
                self._retrieval.example.format(
                    idx=idx,
                    situation=example.situation,
                    thought=example.thought,
                    reframe=example.reframe,
                )
            )
        blocks.append(self._retrieval.user.format(text=text))
        return "\n\n".join(blocks)

    @overload
    async def __call__(self, case: str) -> ReframeResult: ...

    @overload
    async def __call__(self, case: list[str]) -> list[ReframeResult]: ...

    async def __call__(
        self, case: str | list[str]
    ) -> ReframeResult | list[ReframeResult]:
        """Run the technique on one string or a list of strings."""
        if isinstance(case, str):
            return await self._run_one(case)
        if not case:
            raise ValueError("Technique input is empty.")
        return list(await asyncio.gather(*(self._run_one(item) for item in case)))

    async def _run_one(self, text: str) -> ReframeResult:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Technique input is empty.")
        raw = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=self._build_user_prompt(cleaned),
            schema=self.llm_schema,
        )
        return self.schema.model_validate(raw.model_dump())
