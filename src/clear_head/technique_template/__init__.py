"""Template package for one technique.

See ``CONTRIBUTING.md`` for full authoring, card, and dataset guidelines.

A technique package has the same files:

- ``technique.py`` — subclass of ``BaseTechnique``
- ``models.py`` — result schema and case schema
- ``prompt.toml``
- ``synthetic_cases.jsonl``
- ``dataset.py``
- ``card.md``
"""

from clear_head.technique_template.dataset import Dataset
from clear_head.technique_template.models import Case, Result
from clear_head.technique_template.technique import Technique

__all__ = [
    "Case",
    "Dataset",
    "Result",
    "Technique",
]
