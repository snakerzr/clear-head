"""Contract for one atomic technique."""

import tomllib
from abc import ABC, abstractmethod
from importlib.resources import files
from typing import overload

from pydantic import BaseModel

from clear_head.llm import LLMClient


class BaseTechnique[T: BaseModel](ABC):
    """One atomic technique: prompt, schema, and a call the subclass implements.

    A subclass provides ``schema`` and implements ``__call__``.
    The default prompt is read from ``prompt.toml`` in the folder of the
    technique class.
    """

    schema: type[T]

    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.system_prompt = system_prompt or self.default_prompt()

    @classmethod
    def default_prompt(cls) -> str:
        """Read ``system_prompt`` from ``prompt.toml`` in the technique class folder."""
        path = files(cls.__module__).joinpath("prompt.toml")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        prompt = data.get("system_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{cls.__module__} prompt.toml needs system_prompt")
        return prompt

    @overload
    async def __call__(self, case: str) -> T: ...

    @overload
    async def __call__(self, case: list[str]) -> list[T]: ...

    @abstractmethod
    async def __call__(self, case: str | list[str]) -> T | list[T]:
        """Run the technique on one string or a list of strings."""
