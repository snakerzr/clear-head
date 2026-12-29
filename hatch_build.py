"""Rewrite README relative links to GitHub URLs for the PyPI package metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_GITHUB_BLOB_MAIN = "https://github.com/snakerzr/clear-head/blob/main/"
_MARKDOWN_TARGET = re.compile(r"(!?\[[^\]]*\]\()([^)]+)(\))")


def rewrite_readme_for_pypi(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if _is_external_or_anchor(target):
            return match.group(0)
        path = target.removeprefix("./")
        return f"{prefix}{_GITHUB_BLOB_MAIN}{path}{suffix}"

    return _MARKDOWN_TARGET.sub(replace, text)


def _is_external_or_anchor(target: str) -> bool:
    return target.startswith(("https://", "http://", "mailto:", "#"))


def get_metadata_hook() -> type[Any]:
    from hatchling.metadata.plugin.interface import MetadataHookInterface

    class ReadmeMetadataHook(MetadataHookInterface):
        def update(self, metadata: dict[str, Any]) -> None:
            text = Path(self.root, "README.md").read_text(encoding="utf-8")
            metadata["readme"] = {
                "content-type": "text/markdown",
                "text": rewrite_readme_for_pypi(text),
            }

    return ReadmeMetadataHook
