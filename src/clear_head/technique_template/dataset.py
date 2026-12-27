"""Template dataset."""

from clear_head.base import BaseDataset
from clear_head.technique_template.models import Case


class Dataset(BaseDataset[Case]):
    """Load the template synthetic dataset as validated ``Case`` instances.

    Implement ``load_external()`` when the card names an external dataset;
    ``load()`` validates mapped rows against ``Case`` automatically.
    """

    schema = Case
