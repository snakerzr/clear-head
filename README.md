# Clear Head

Atomic, evidence-based psychological techniques for Python.

**Clear Head** (`clear-head`) provides structured building blocks — **text in, validated Pydantic model out**. It is not a therapy chatbot and not an agent framework: it runs single, transparent technique calls so you can bring your own UI, workflow, safety layer, and LLM provider.

## Why Clear Head?

- **Atomic & composable:** async single-text and batch calls returning strict Pydantic models.
- **Evidence-tracked:** every technique ships with a `card.md` separating clinical literature, NLP transfer, failure modes, and what is *not* yet benchmarked.
- **Prompt-transparent:** each technique keeps its system prompt and schema field descriptions in `prompt.toml`. You can inspect the defaults or override them at runtime.
- **Provider-agnostic:** works with OpenAI, OpenRouter, local OpenAI-compatible servers (Ollama, vLLM, LM Studio), or any custom `LLMClient`.

## Available techniques

| Technique | Module | Output schema | Source evidence | Status | Card |
| --- | --- | --- | --- | --- | --- |
| Diagnosis of Thought (DoT) | `clear_head.cbt.dot` | `DoTResult` | Peer-reviewed AI/NLP adaptation ([Chen et al., EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.284/)) | Draft | [card.md](https://github.com/snakerzr/clear-head/blob/main/src/clear_head/cbt/dot/card.md) |
| ABC Extraction | `clear_head.cbt.abc` | `ABCData` | Established clinical technique (CBT thought record) | Draft | [card.md](https://github.com/snakerzr/clear-head/blob/main/src/clear_head/cbt/abc/card.md) |
| Evidence for and against | `clear_head.cbt.evidence` | `EvidenceData` | Established clinical technique (CBT thought record) | Draft | [card.md](https://github.com/snakerzr/clear-head/blob/main/src/clear_head/cbt/evidence/card.md) |
| Cognitive Reframing | `clear_head.cbt.reframe` | `ReframeData` | Peer-reviewed AI/NLP adaptation ([Sharma et al., ACL 2023](https://aclanthology.org/2023.acl-long.555/)) | Draft | [card.md](https://github.com/snakerzr/clear-head/blob/main/src/clear_head/cbt/reframe/card.md) |

## Install

Requires Python 3.12+.

```bash
uv add clear-head
```

Or with `pip`:

```bash
pip install clear-head
```

## Quickstart

Set `OPENAI_API_KEY` (or pass `api_key` and `base_url` explicitly for OpenRouter, Ollama, vLLM, etc. — see [docs/integrating.md](https://github.com/snakerzr/clear-head/blob/main/docs/integrating.md)). For interactive Jupyter notebooks (OpenRouter quickstart and a prompt-tuning pipeline), see [examples/](https://github.com/snakerzr/clear-head/tree/main/examples).

### Diagnosis of Thought (`clear_head.cbt.dot`)

Implements Diagnosis of Thought (Chen et al., EMNLP 2023) over 11 Burns cognitive-distortion codes (`OVG`, `SHD`, `LBL`, `AON`, `EMR`, `PRS`, `MFL`, `MDR`, `FTL`, `CAT`, `DQP`).

```python
import asyncio
from openai import AsyncOpenAI
from clear_head.cbt.dot import Technique
from clear_head.llm.openai import OpenAILLMClient


async def main() -> None:
    async with AsyncOpenAI() as client:
        llm = OpenAILLMClient(client=client, model="gpt-6-luna")
        result = await Technique(llm)(
            "My manager didn't reply for two hours, so I'm definitely getting fired."
        )
        print(result.model_dump_json(indent=2))


asyncio.run(main())
```

Example output:

```json
{
  "subjectivity_assessment": "Fact: manager has not replied for two hours. Thought: I am definitely getting fired.",
  "contrastive_reasoning": "Supports: silence feels tense when expecting a reply. Contradicts: managers are often in meetings or busy with other tasks.",
  "schema_analysis": "Delayed responses mean rejection or imminent failure.",
  "has_distortion": true,
  "distortions": ["MDR", "FTL"]
}
```

### ABC Extraction (`clear_head.cbt.abc`)

Extracts observable situation (A), hot automatic thought (B), and emotion (C) without inventing missing fields.

```python
import asyncio
from openai import AsyncOpenAI
from clear_head.cbt.abc import Technique as ABCTechnique
from clear_head.llm.openai import OpenAILLMClient


async def main() -> None:
    async with AsyncOpenAI() as client:
        llm = OpenAILLMClient(client=client, model="gpt-6-luna")
        abc = await ABCTechnique(llm)(
            "My manager did not reply for two hours. I think I am getting fired. I feel anxious."
        )
        print(abc.situation, "|", abc.thought, "|", abc.emotion)


asyncio.run(main())
```

### Evidence for and against (`clear_head.cbt.evidence`)

Extracts points that support a hot thought and points that contradict or soften it, without inventing unstated evidence. For distortion classification rather than evidence lists, see [`clear_head.cbt.dot`](https://github.com/snakerzr/clear-head/blob/main/src/clear_head/cbt/dot/card.md).

```python
import asyncio
from openai import AsyncOpenAI
from clear_head.cbt.evidence import Technique as EvidenceTechnique
from clear_head.llm.openai import OpenAILLMClient


async def main() -> None:
    async with AsyncOpenAI() as client:
        llm = OpenAILLMClient(client=client, model="gpt-6-luna")
        evidence = await EvidenceTechnique(llm)(
            "I think I am getting fired. The only support is two hours of silence. "
            "He was in meetings yesterday, and a late reply last month was fine."
        )
        print(evidence.evidence_for, "|", evidence.evidence_against)


asyncio.run(main())
```

### Cognitive Reframing (`clear_head.cbt.reframe`)

Generates a first-person reframed thought (`ReframeData`) using retrieval-enhanced in-context learning (`top_k=5`) and the seven linguistic attributes from Sharma et al. (ACL 2023).

```python
import asyncio
from openai import AsyncOpenAI
from clear_head.cbt.reframe import Technique as ReframeTechnique
from clear_head.llm.openai import OpenAILLMClient


async def main() -> None:
    async with AsyncOpenAI() as client:
        llm = OpenAILLMClient(client=client, model="gpt-6-luna")
        reframed = await ReframeTechnique(llm)(
            "I participated in a hackathon and I lost. I'll never become a successful programmer."
        )
        print(reframed.reframe)


asyncio.run(main())
```

### Batching & prompt overrides

Every technique accepts either a single `str` or a `list[str]`. Defaults come from the technique `prompt.toml`: `system_prompt` and `[schema_description]`.

```python
technique = ABCTechnique(llm)
print(technique.default_prompt)
print(technique.default_schema_description)

technique = ABCTechnique(
    llm,
    system_prompt="...",
    schema_description={"emotion": "Feelings only, in a few words."},
)
results = await technique(["First entry...", "Second entry..."])
```

A `schema_description` override can replace one field and keep the rest. The keys must still match the result schema. The public result class does not carry these descriptions; they are sent to the model with the JSON schema.

## Safety & scope

Clear Head produces **LLM draft analyses, not clinical diagnoses, therapy, or crisis assessments**. Strong clinical literature behind a technique does not make an LLM implementation clinically valid. If you surface outputs to end users, add your own crisis/safety screening layer and clear disclaimers. See each technique's `card.md` for known failure modes.

## Datasets & extending

Each technique package includes a small synthetic JSONL dataset (`synthetic_cases.jsonl`) for smoke checks and illustrating the expected schema:

```python
from clear_head.cbt.dot import Dataset

cases = Dataset.load()
```

To build a custom technique, subclass `BaseTechnique` (or start from `clear_head.technique_template`), define a Pydantic `schema`, and keep `prompt.toml` alongside the class. The file must contain a non-empty `system_prompt` and a `[schema_description]` table whose keys match the result fields exactly.

```python
from clear_head.base import BaseDataset, BaseTechnique
```

For contributing new techniques, card guidelines, and dataset rules, see [CONTRIBUTING.md](https://github.com/snakerzr/clear-head/blob/main/CONTRIBUTING.md). For OpenRouter, local OpenAI-compatible servers, or custom `LLMClient` implementations, see [docs/integrating.md](https://github.com/snakerzr/clear-head/blob/main/docs/integrating.md).

## Development

```bash
uv sync
uv run pre-commit install
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check
uv run pytest
```

## License

[MIT](https://github.com/snakerzr/clear-head/blob/main/LICENSE)
