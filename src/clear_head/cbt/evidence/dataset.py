"""Evidence for and against dataset."""

from clear_head.base import BaseDataset
from clear_head.cbt.evidence.models import Case


class Dataset(BaseDataset[Case]):
    """Load the evidence synthetic dataset as validated ``Case`` instances.

    Implement ``load_external()`` when the card names an external dataset;
    ``load()`` validates mapped rows against ``Case`` automatically.
    """

    schema = Case
