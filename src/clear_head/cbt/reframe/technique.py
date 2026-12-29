"""Cognitive reframing technique with retrieval-enhanced in-context learning."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from clear_head.base import BaseTechnique
from clear_head.cbt.reframe.models import Case, ReframeResult
from clear_head.cbt.reframe.retrieval import DefaultRetriever, Retriever
from clear_head.llm import LLMClient, LLMStructuredOutputError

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

    ``retriever(text) -> sequence of Case`` returns the examples for the prompt.
    By default, ``DefaultRetriever`` uses the bundled ``retrieval_cases.jsonl``.
    To use the paper's corpus, pass
    ``retriever=DefaultRetriever(examples=Dataset.load("cognitive-reframing"))``.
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

    async def __call__(self, case: str) -> ReframeResult:
        """Run the technique on one string."""
        if not isinstance(case, str):
            raise TypeError("Technique input must be a string.")
        text = case.strip()
        if not text:
            raise ValueError("Technique input is empty.")
        raw = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=self._build_user_prompt(text),
            schema=self.llm_schema,
        )
        try:
            return self.schema.model_validate(raw.model_dump())
        except ValidationError:
            raise LLMStructuredOutputError(
                "Structured output failed validation"
            ) from None
