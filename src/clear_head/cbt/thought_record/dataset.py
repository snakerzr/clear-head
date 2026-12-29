"""Thought record dataset."""

from clear_head.base import BaseDataset
from clear_head.cbt.thought_record.models import Case


class Dataset(BaseDataset[Case]):
    """Load the thought record synthetic dataset as validated ``Case`` instances.

    Implement ``load_external()`` when the card names an external dataset;
    ``load()`` validates mapped rows against ``Case`` automatically.
    """

    schema = Case
