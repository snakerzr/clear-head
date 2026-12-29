"""Contract for one atomic technique."""

import tomllib
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from importlib.resources import files
from typing import Annotated, ClassVar, cast, overload

from pydantic import BaseModel, ConfigDict, JsonValue, StringConstraints, create_model

from clear_head.llm import LLMClient


class BaseTechnique[T: BaseModel](ABC):
    """One atomic technique: prompt, schema, and a call the subclass implements.

    A subclass provides ``schema`` and implements ``__call__``.
    The default ``system_prompt`` and ``schema_description`` are read from
    ``prompt.toml`` in the folder of the technique class.
    """

    schema: type[T]
    _default_prompt: ClassVar[str]
    _default_schema_description: ClassVar[Mapping[str, str] | None]
    _prompt_toml: ClassVar[Mapping[str, object]]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        path = files(cls.__module__).joinpath("prompt.toml")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{cls.__module__} prompt.toml must be a table")

        prompt = data.get("system_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{cls.__module__} prompt.toml needs system_prompt")

        descriptions = data.get("schema_description")
        if not descriptions:
            warnings.warn(
                f"{cls.__module__} schema_description is empty",
                stacklevel=2,
            )
            descriptions = None
        elif not isinstance(descriptions, Mapping):
            raise ValueError(f"{cls.__module__} prompt.toml needs schema_description")
        else:
            descriptions = cls._check_schema_description(descriptions)

        cls._default_prompt = prompt
        cls._default_schema_description = descriptions
        cls._prompt_toml = data

    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str | None = None,
        schema_description: Mapping[str, str] | None = None,
    ) -> None:
        """Create a technique from ``llm`` and optional prompt overrides.

        ``system_prompt`` and ``schema_description`` replace the defaults from
        ``prompt.toml``. A partial ``schema_description`` keeps the remaining
        default field texts. The keys must still match ``schema``.
        """
        self.llm = llm

        cls_ = type(self)
        if system_prompt is not None and not system_prompt.strip():
            raise ValueError(f"{cls_.__module__} needs system_prompt")
        self.system_prompt = (
            cls_._default_prompt if system_prompt is None else system_prompt
        )

        if schema_description is None:
            self.schema_description = cls_._default_schema_description
        else:
            defaults = cls_._default_schema_description or {}
            self.schema_description = cls_._check_schema_description(
                {**defaults, **schema_description}
            )
        self.llm_schema = self._llm_schema()

    def _llm_schema(self) -> type[T]:
        descriptions = self.schema_description
        if not descriptions:
            return type(self).schema

        def extra(schema: dict[str, JsonValue], model: type[BaseModel]) -> None:
            properties = cast(dict[str, dict[str, JsonValue]], schema["properties"])
            for name, text in descriptions.items():
                properties[name]["description"] = text

        return create_model(
            f"{type(self).schema.__name__}LLM",
            __base__=type(self).schema,
            __config__=ConfigDict(json_schema_extra=extra),
        )

    @classmethod
    def _check_schema_description(
        cls, descriptions: Mapping[str, object]
    ) -> dict[str, str]:
        """Check that descriptions match ``schema`` fields exactly."""
        non_empty_str = Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1)
        ]
        description_model = type(
            f"{cls.schema.__name__}Description",
            (BaseModel,),
            {
                "__annotations__": {
                    name: non_empty_str for name in cls.schema.model_fields
                },
                "model_config": ConfigDict(extra="forbid"),
            },
        )
        return description_model.model_validate(descriptions).model_dump()

    @property
    def default_prompt(self) -> str:
        """Return ``system_prompt`` from the technique ``prompt.toml``."""
        return type(self)._default_prompt

    @property
    def default_schema_description(self) -> Mapping[str, str] | None:
        """Return ``schema_description`` from the technique ``prompt.toml``."""
        return type(self)._default_schema_description

    @overload
    async def __call__(self, case: str) -> T: ...

    @overload
    async def __call__(self, case: list[str]) -> list[T]: ...

    @abstractmethod
    async def __call__(self, case: str | list[str]) -> T | list[T]:
        """Run the technique on one string or a list of strings."""
