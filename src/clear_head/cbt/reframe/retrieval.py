"""Default retriever for cognitive reframing.

``Retriever`` is a function ``retriever(text) -> sequence of Case``.
"""

import re
from collections.abc import Callable, Sequence
from importlib.resources import files

from clear_head.cbt.reframe.dataset import Dataset
from clear_head.cbt.reframe.models import Case

Retriever = Callable[[str], Sequence[Case]]

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_STOP_WORDS = frozenset(
    """
    a an the and or but so of to in on at for from with by as about into
    i i'm me my we our us you your he him his she her they them their
    it its this that these those there
    am is are was were be been being
    do does did have has had
    will would can could
    """.split()
)
_SITUATION_THOUGHT_RE = re.compile(
    r"^\s*situation\s*:\s*(?P<situation>.+?)\s*(?:\r?\n)+\s*"
    r"(?:negative\s+|distorted\s+)?thought\s*:\s*(?P<thought>.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower())) - _STOP_WORDS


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


def _bundled_examples() -> list[Case]:
    text = (
        files("clear_head.cbt.reframe")
        .joinpath("retrieval_cases.jsonl")
        .read_text(encoding="utf-8")
    )
    return [Case.model_validate(row) for row in Dataset.parse_jsonl(text)]


class DefaultRetriever:
    """Top-k retriever for cognitive reframing.

    Each query word is scored by Jaccard against an example, ignoring common
    stop words. Those scores are summed for ``situation`` and ``thought``, and
    the two sums are multiplied.

    If the input is ``Situation: ...`` followed by ``Thought: ...`` on the next
    line, the two parts are scored separately. Otherwise the full text is used
    for both.

    ``examples`` defaults to the bundled synthetic ``retrieval_cases.jsonl``.
    Pass your own ``Case`` rows, or the paper's 600 expert reframes from
    ``Dataset.load("cognitive-reframing")`` (CC BY-NC-ND 4.0). Rows missing
    ``situation``, ``thought``, or ``reframe`` are skipped.

    Raises ``ValueError`` if ``top_k`` is negative or no usable examples remain.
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
        cases = _bundled_examples() if examples is None else examples
        self._cases = [
            case for case in cases if case.situation and case.thought and case.reframe
        ]
        if not self._cases:
            raise ValueError(
                "examples must contain at least one case with situation, thought, and reframe."
            )

    def __call__(self, text: str) -> list[Case]:
        """Return up to ``top_k`` examples ranked by summed per-word Jaccard scores."""
        if self.top_k == 0:
            return []
        situation, thought = _query_parts(text)
        scored = []
        for idx, case in enumerate(self._cases):
            sim_s = _jaccard_sum(situation, case.situation or "")
            sim_t = _jaccard_sum(thought, case.thought or "")
            scored.append((sim_s * sim_t, 0.5 * (sim_s + sim_t), -idx, case))
        scored.sort(reverse=True)
        return [case for *_, case in scored[: self.top_k]]
