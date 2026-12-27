"""Verify every schema passed to `generate_structured` is valid for OpenAI Strict JSON Schema."""

import ast
import importlib
from pathlib import Path
from typing import Any, cast

import pytest
from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import BaseModel

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _discover_structured_output_schemas() -> list[tuple[str, type[BaseModel]]]:
    """Find every `schema=<Model>` passed to `generate_structured(...)` under `src/clear_head`."""
    found: dict[tuple[str, str], type[BaseModel]] = {}

    for path in sorted((SRC_ROOT / "clear_head").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        schema_names: set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute) and func.attr == "generate_structured"
            ):
                continue
            for kw in node.keywords:
                if kw.arg == "schema" and isinstance(kw.value, ast.Name):
                    schema_names.add(kw.value.id)

        if not schema_names:
            continue

        rel = path.relative_to(SRC_ROOT).with_suffix("")
        module_name = ".".join(rel.parts)
        if module_name.endswith(".__init__"):
            module_name = module_name.removesuffix(".__init__")
        module = importlib.import_module(module_name)

        for name in sorted(schema_names):
            cls = getattr(module, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseModel):
                found[(cls.__module__, cls.__qualname__)] = cls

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
