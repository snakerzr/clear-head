"""Default retriever for cognitive reframing.

``Retriever`` is a function ``retriever(text) -> sequence of Case``.
"""

import re
from collections.abc import Callable, Sequence

from clear_head.cbt.reframe.dataset import Dataset
from clear_head.cbt.reframe.models import Case

Retriever = Callable[[str], Sequence[Case]]

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SITUATION_THOUGHT_RE = re.compile(
    r"^\s*situation\s*:\s*(?P<situation>.+?)\s*(?:\r?\n)+\s*"
    r"(?:negative\s+|distorted\s+)?thought\s*:\s*(?P<thought>.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard_sum(query: str, example: str) -> float:
    query_tokens = _tokens(query)
    example_tokens = _tokens(example)
    if not query_tokens or not example_tokens:
        return 0.0
    return sum(
        1.0 / len(example_tokens) for token in query_tokens if token in example_tokens
    )


def _query_parts(text: str) -> tuple[str, str]:
    match = _SITUATION_THOUGHT_RE.match(text)
    if match is None:
        return text, text
    return match.group("situation").strip(), match.group("thought").strip()


class DefaultRetriever:
    """Default top-k retriever for cognitive reframing.

    Retrieves up to ``top_k`` (default 5) reference examples. Each query word is
    scored by Jaccard against an example, those scores are summed, and situation
    and thought sums are multiplied.
    If the input is formatted as ``Situation: ...`` then ``Thought: ...`` on the
    next line, retrieval splits those two parts; otherwise the full text is used
    for both.

    By default, retrieval downloads the paper's 600 expert reframes with
    ``Dataset.load("cognitive-reframing")`` (CC BY-NC-ND 4.0). Pass ``examples=``
    to search another set of ``Case`` rows. Pass a custom ``retriever`` to
    ``Technique`` to replace this search entirely.
    """

    def __init__(
        self,
        examples: Sequence[Case] | None = None,
        *,
        top_k: int = 5,
    ) -> None:
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")
        self.top_k = top_k
        cases = Dataset.load("cognitive-reframing") if examples is None else examples
        self._cases = [
            case for case in cases if case.situation and case.thought and case.reframe
        ]

    def __call__(self, text: str) -> list[Case]:
        """Return up to ``top_k`` examples ranked by summed per-word Jaccard scores."""
        if self.top_k == 0 or not self._cases:
            return []
        situation, thought = _query_parts(text)
        scored = []
        for idx, case in enumerate(self._cases):
            sim_s = _jaccard_sum(situation, case.situation or "")
            sim_t = _jaccard_sum(thought, case.thought or "")
            scored.append((sim_s * sim_t, 0.5 * (sim_s + sim_t), -idx, case))
        scored.sort(reverse=True)
        return [case for *_, case in scored[: self.top_k]]
