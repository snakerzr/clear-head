"""Verify every schema passed to `generate_structured` is valid for OpenAI Strict JSON Schema."""

import ast
import importlib
from pathlib import Path
from typing import Any, cast

import pytest
from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import BaseModel

from clear_head.base import BaseTechnique
from clear_head.llm import LLMClient

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


class _StubLLM(LLMClient):
    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        del system_prompt, user_prompt
        return schema.model_validate({})

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        del system_prompt, user_prompt
        return ""


def _discover_structured_output_schemas() -> list[tuple[str, type[BaseModel]]]:
    """Find every technique `llm_schema` passed to `generate_structured(...)`."""
    found: dict[tuple[str, str], type[BaseModel]] = {}

    for path in sorted((SRC_ROOT / "clear_head").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        uses_structured_output = False

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "generate_structured":
                uses_structured_output = True
                break

        if not uses_structured_output:
            continue

        rel = path.relative_to(SRC_ROOT).with_suffix("")
        module_name = ".".join(rel.parts)
        if module_name.endswith(".__init__"):
            module_name = module_name.removesuffix(".__init__")
        module = importlib.import_module(module_name)
        technique_cls = getattr(module, "Technique", None)
        if not (
            isinstance(technique_cls, type) and issubclass(technique_cls, BaseTechnique)
        ):
            continue

        schema = technique_cls(_StubLLM()).llm_schema
        found[(schema.__module__, schema.__qualname__)] = schema

    return [(f"{mod}.{qual}", cls) for (mod, qual), cls in sorted(found.items())]


DISCOVERED_SCHEMAS = _discover_structured_output_schemas()


def test_at_least_one_schema_discovered() -> None:
    assert DISCOVERED_SCHEMAS, (
        f"Expected at least one schema, found: {DISCOVERED_SCHEMAS}"
    )


@pytest.mark.parametrize(
    ("name", "schema"),
    DISCOVERED_SCHEMAS,
    ids=[name for name, _ in DISCOVERED_SCHEMAS],
)
def test_openai_strict_schema(name: str, schema: type[BaseModel]) -> None:
    param = cast(dict[str, Any], type_to_response_format_param(schema))
    assert param["type"] == "json_schema"
    assert param["json_schema"]["strict"] is True
