"""Load the synthetic dataset or a dataset named in the card."""

import json
from importlib.resources import files

from pydantic import BaseModel


class BaseDataset[T: BaseModel]:
    """Load and validate a dataset by name.

    A subclass provides ``schema``.
    ``load()`` reads ``synthetic_cases.jsonl`` from the folder of the
    dataset class and validates each row with ``schema``.
    For an external dataset, find its name in ``card.md`` and call ``load(name)``.
    Implement ``load_external()`` to download that dataset and map its rows.
    Follow the license of each dataset named in the card.
    """

    schema: type[T]

    @classmethod
    def load(cls, name: str = "synthetic") -> list[T]:
        """Return validated rows of ``name``.

        ``synthetic`` loads the local examples used to see how the technique works.
        Any other name is passed to ``load_external()``.
        """
        rows = cls.load_synthetic() if name == "synthetic" else cls.load_external(name)
        return [cls.schema.model_validate(row) for row in rows]

    @classmethod
    def load_synthetic(cls) -> list[dict[str, object]]:
        """Read ``synthetic_cases.jsonl`` from the dataset class folder."""
        text = (
            files(cls.__module__)
            .joinpath("synthetic_cases.jsonl")
            .read_text(encoding="utf-8")
        )
        return cls.parse_jsonl(text)

    @classmethod
    def load_external(cls, name: str) -> list[dict[str, object]]:
        """Download and parse the external dataset named in the card."""
        raise NotImplementedError(
            f"{cls.__name__}.load_external() is not implemented for {name!r}."
        )

    @staticmethod
    def parse_jsonl(text: str) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Each JSONL line must be a JSON object.")
            rows.append(row)
        if not rows:
            raise ValueError("Dataset is empty.")
        return rows
