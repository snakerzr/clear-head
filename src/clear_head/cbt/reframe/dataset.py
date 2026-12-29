"""Cognitive reframing dataset."""

import csv
import io
from urllib.request import urlopen

from clear_head.base import BaseDataset
from clear_head.cbt.reframe.models import Case

COGNITIVE_REFRAMING_DATASET_URL = (
    "https://raw.githubusercontent.com/behavioral-data/Cognitive-Reframing/"
    "4c1d4afdc22bc66136d14d8131ee0aa4a2d1e55d/data/reframing_dataset.csv"
)


class Dataset(BaseDataset[Case]):
    """Load the cognitive reframing synthetic or external dataset as ``Case`` rows.

    External dataset ``cognitive-reframing`` downloads ``data/reframing_dataset.csv``
    from Sharma et al. (ACL 2023) at runtime. That dataset is licensed under
    CC BY-NC-ND 4.0 (NonCommercial, NoDerivatives); do not redistribute adapted
    copies or commit raw rows to this repository.
    """

    schema = Case

    @classmethod
    def _fetch_text(cls, url: str) -> str:
        with urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8")

    @classmethod
    def load_external(cls, name: str) -> list[dict[str, object]]:
        """Download and map the external dataset named in ``card.md``."""
        if name != "cognitive-reframing":
            raise ValueError(f"Unknown dataset: {name}")

        raw_csv = cls._fetch_text(COGNITIVE_REFRAMING_DATASET_URL)
        reader = csv.DictReader(io.StringIO(raw_csv))
        rows: list[dict[str, object]] = []
        for idx, row in enumerate(reader, start=1):
            situation = (row.get("situation") or "").strip() or None
            thought = (row.get("thought") or "").strip() or None
            reframe = (row.get("reframe") or "").strip() or None
            parts: list[str] = []
            if situation:
                parts.append(f"Situation: {situation}")
            if thought:
                parts.append(f"Thought: {thought}")
            text = "\n".join(parts)
            if not text:
                continue
            rows.append(
                {
                    "id": f"cognitive-reframing-{idx}",
                    "text": text,
                    "situation": situation,
                    "thought": thought,
                    "reframe": reframe,
                }
            )
        if not rows:
            raise ValueError("External dataset is empty.")
        return rows
