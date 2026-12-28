"""Cognitive reframing technique with retrieval-enhanced in-context learning."""

import asyncio
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import overload

from clear_head.base import BaseTechnique
from clear_head.cbt.reframe.dataset import Dataset
from clear_head.cbt.reframe.models import Case, ReframeData
from clear_head.llm import LLMClient

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SITUATION_THOUGHT_RE = re.compile(
    r"^\s*situation\s*:\s*(?P<situation>.+?)\s*(?:\r?\n)+\s*"
    r"(?:negative\s+|distorted\s+)?thought\s*:\s*(?P<thought>.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _dense_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(token, 0.0) for token, weight in a.items())
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(weight * weight for weight in a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _extract_query_parts(text: str) -> tuple[str, str]:
    match = _SITUATION_THOUGHT_RE.match(text)
    if match:
        return match.group("situation").strip(), match.group("thought").strip()
    return text, text


@dataclass(frozen=True)
class _IndexedExample:
    case: Case
    situation_sparse: dict[str, float]
    thought_sparse: dict[str, float]
    situation_dense: tuple[float, ...] | None = None
    thought_dense: tuple[float, ...] | None = None


class Technique(BaseTechnique[ReframeData]):
    """Cognitive reframing with top-k retrieval-enhanced in-context learning.

    Follows Sharma et al. (ACL 2023, §5.2): retrieves up to ``top_k`` (default 5)
    reference examples ranked by ``cosine_sim(situation) * cosine_sim(thought)``
    and includes them in the prompt before generating a first-person ``reframe``.

    By default, retrieval uses the local synthetic smoke examples with pure-Python
    TF-IDF cosine similarity (no extra ML dependencies and no hidden network
    calls). Pass ``examples=Dataset.load("cognitive-reframing")`` to retrieve from
    the paper's 600 expert reframes (CC BY-NC-ND 4.0), and optionally pass a
    dense ``embedder`` (e.g., RoBERTa or OpenAI embeddings).
    """

    schema = ReframeData

    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str | None = None,
        schema_description: Mapping[str, str] | None = None,
        examples: Sequence[Case] | None = None,
        top_k: int = 5,
        embedder: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        super().__init__(
            llm,
            system_prompt=system_prompt,
            schema_description=schema_description,
        )
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")
        self.top_k = top_k
        self._embedder = embedder

        raw_examples = Dataset.load("synthetic") if examples is None else list(examples)
        usable = [
            item
            for item in raw_examples
            if item.situation and item.thought and item.reframe
        ]
        self._idf: dict[str, float] = {}
        self._default_idf: float = 1.0
        self._index = self._build_index(usable)

    def _build_index(self, cases: list[Case]) -> list[_IndexedExample]:
        if not cases:
            return []

        if self._embedder is not None:
            indexed: list[_IndexedExample] = []
            for item in cases:
                assert item.situation is not None
                assert item.thought is not None
                indexed.append(
                    _IndexedExample(
                        case=item,
                        situation_sparse={},
                        thought_sparse={},
                        situation_dense=tuple(self._embedder(item.situation)),
                        thought_dense=tuple(self._embedder(item.thought)),
                    )
                )
            return indexed

        doc_freq: Counter[str] = Counter()
        docs: list[tuple[Case, list[str], list[str]]] = []
        for item in cases:
            assert item.situation is not None
            assert item.thought is not None
            s_tokens = _tokenize(item.situation)
            t_tokens = _tokenize(item.thought)
            docs.append((item, s_tokens, t_tokens))
            doc_freq.update(set(s_tokens))
            doc_freq.update(set(t_tokens))

        total_docs = 2 * len(docs)
        self._default_idf = math.log(1.0 + total_docs) + 1.0
        self._idf = {
            token: math.log((1.0 + total_docs) / (1.0 + freq)) + 1.0
            for token, freq in doc_freq.items()
        }

        return [
            _IndexedExample(
                case=item,
                situation_sparse=self._tfidf_vector(s_tokens),
                thought_sparse=self._tfidf_vector(t_tokens),
            )
            for item, s_tokens, t_tokens in docs
        ]

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = float(len(tokens))
        return {
            token: (count / total) * self._idf.get(token, self._default_idf)
            for token, count in counts.items()
        }

    def retrieve_examples(self, text: str) -> list[Case]:
        """Return up to ``top_k`` examples ranked by ``cosine_sim(S) * cosine_sim(T)``."""
        if self.top_k == 0 or not self._index:
            return []

        query_s, query_t = _extract_query_parts(text)
        scored: list[tuple[float, float, int, Case]] = []

        if self._embedder is not None:
            q_s_vec = tuple(self._embedder(query_s))
            q_t_vec = tuple(self._embedder(query_t))
            for idx, entry in enumerate(self._index):
                assert entry.situation_dense is not None
                assert entry.thought_dense is not None
                sim_s = _dense_cosine(entry.situation_dense, q_s_vec)
                sim_t = _dense_cosine(entry.thought_dense, q_t_vec)
                scored.append((sim_s * sim_t, 0.5 * (sim_s + sim_t), -idx, entry.case))
        else:
            q_s_sparse = self._tfidf_vector(_tokenize(query_s))
            q_t_sparse = self._tfidf_vector(_tokenize(query_t))
            for idx, entry in enumerate(self._index):
                sim_s = _sparse_cosine(entry.situation_sparse, q_s_sparse)
                sim_t = _sparse_cosine(entry.thought_sparse, q_t_sparse)
                scored.append((sim_s * sim_t, 0.5 * (sim_s + sim_t), -idx, entry.case))

        scored.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
        return [row[3] for row in scored[: self.top_k]]

    def _build_user_prompt(self, text: str) -> str:
        retrieved = self.retrieve_examples(text)
        if not retrieved:
            return text

        blocks = [
            "Retrieved reference examples (use only for style and reasoning guidance; "
            "do not copy their facts into the user's fields):"
        ]
        for idx, example in enumerate(retrieved, start=1):
            blocks.append(
                f"Example {idx}:\n"
                f"Situation: {example.situation}\n"
                f"Thought: {example.thought}\n"
                f"Reframe: {example.reframe}"
            )
        blocks.append(f"User text:\n{text}")
        return "\n\n".join(blocks)

    @overload
    async def __call__(self, case: str) -> ReframeData: ...

    @overload
    async def __call__(self, case: list[str]) -> list[ReframeData]: ...

    async def __call__(self, case: str | list[str]) -> ReframeData | list[ReframeData]:
        """Run the technique on one string or a list of strings."""
        if isinstance(case, str):
            return await self._run_one(case)
        if not case:
            raise ValueError("Technique input is empty.")
        return list(await asyncio.gather(*(self._run_one(item) for item in case)))

    async def _run_one(self, text: str) -> ReframeData:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Technique input is empty.")
        user_prompt = self._build_user_prompt(cleaned)
        raw = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema=self.llm_schema,
        )
        return self.schema.model_validate(raw.model_dump())
