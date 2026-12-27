"""ABC dataset."""

from clear_head.base import BaseDataset
from clear_head.cbt.abc.models import Case


class Dataset(BaseDataset[Case]):
    """Load the ABC synthetic dataset as validated ``Case`` instances.

    Implement ``load_external()`` when the card names an external dataset;
    ``load()`` validates mapped rows against ``Case`` automatically.
    """

    schema = Case
