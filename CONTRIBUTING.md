# Contributing to Clear Head

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

Thanks for helping expand `clear-head`. Each psychological technique is a self-contained package with a strict Pydantic schema, a transparent prompt and schema field descriptions, a small synthetic smoke dataset, and a short evidence card.

## Local setup

```bash
git clone https://github.com/snakerzr/clear-head.git
cd clear-head
uv sync
uv run pre-commit install
```

## Adding a new technique

Start by copying `src/clear_head/technique_template/` into the appropriate school subpackage (for example `src/clear_head/cbt/<name>/`). Keep these required files; add any other files to the technique folder if needed:

- `technique.py` — subclass of `BaseTechnique`. Set `schema` and implement `async def __call__(self, case: str) -> Result`. Pass `self.llm_schema` to `generate_structured`, return `self.schema.model_validate(...)`, and raise `LLMStructuredOutputError` instead of a raw `ValidationError`.
- `models.py` — Pydantic result schema and `Case`. Result fields are plain types such as `str | None` or `list[str]`. Their descriptions are written in `[schema_description]` in `prompt.toml`.
- `prompt.toml` — default `system_prompt` and a `[schema_description]` table whose keys match the result fields exactly. Extra tables such as `[retrieval]` are allowed when the technique needs them.
- `synthetic_cases.jsonl` — small local smoke dataset
- `dataset.py` — subclass of `BaseDataset`
- `card.md` — concise technique card (see below)
- `__init__.py` — export `Technique`, the result model, `Case`, and `Dataset`. Extra exports are allowed.

```toml
system_prompt = """You are a template technique.

Read the user text and return JSON that matches the schema.
Fill `summary` with one short sentence.
"""

[schema_description]
summary = "Short structured summary of the input."
```

Also add tests under `tests/<school>/<technique>/` (shared tests stay in `tests/`) and list the technique in the `Techniques` list in `README.md`.

If the technique needs optional extra behavior, prefer injection over a new runtime dependency: keep the default path lightweight, and let the caller pass their own object or function. `Technique(llm)` should still run with a minimal default, without extra setup. If the technique has such a hook, document a short usage example in `card.md`.

## Writing `card.md`

Every technique ships with a `card.md`. Keep it concise and honest: **method/source evidence and LLM implementation validity are separate things**. Strong clinical or NLP literature does not make an LLM implementation clinically valid.

### YAML frontmatter

Start `card.md` with a flat YAML frontmatter block:

```yaml
---
name: Technique Name
school: CBT
task: extraction
source_evidence: Established clinical technique
status: Draft
schema: ResultModel
language: en
---
```

Allowed values:

- `source_evidence` (one of):
  - `Established clinical technique`
  - `Peer-reviewed AI/NLP adaptation`
  - `Experimental / Heuristic`
- `status` (one of):
  - `Draft`
  - `Benchmarked`
  - `Clinician-Reviewed`

### Sections & progressive detail

Keep the three core sections from `technique_template/card.md`:

1. **Evidence & adaptation** — clinical origin, optional NLP/LLM transfer paper, honest limits/caveats, and what this package kept vs changed from the source. In **Clinical source**, write what the source actually claims. Keep a paper's own evaluation criteria in the NLP/LLM transfer bullet. Use **Adapted here** for a worksheet adaptation. If the technique transfers a paper, you may split that into **Reproduced closely** and **Adapted / not reproduced here**.
2. **Failure modes & prompt overrides** — errors specific to this technique, safety boundaries, and what is safe vs risky to change in `prompt.toml` (`system_prompt` and `[schema_description]`). Title the overrides block **Overriding `prompt.toml` (maintainer guidance, not clinician)**.
3. **Evaluation & datasets** — one-line summary of `synthetic_cases.jsonl`, live evaluation status, and optional external datasets.

Do not pad unused sections with placeholder lines:

- Omit the `NLP / LLM transfer` bullet (or state in one line that none is mapped) when adapting a clinical worksheet directly.
- Omit `Evidence limits` when there is no scored paper to transfer and `Live evals` already says the package is not benchmarked.
- While `status: Draft`, keep `Live evals` to 1–2 lines describing what is planned. Replace it with a results table once you benchmark live models.
- Omit the `External datasets` list (or write `None mapped yet.`) if no external dataset fits yet.

## Datasets

### Synthetic smoke dataset (`synthetic_cases.jsonl`)

Every technique includes a small synthetic dataset that demonstrates the input, expected output, and edge cases.

- Use JSONL, one JSON object per line, with the same flat fields on every line.
- Give each case a stable unique `id`.
- Match input fields to the technique call and result fields to the output schema.
- Validate every row with the `Case` schema via `Dataset.load()` (`Case.model_validate(row)`).
- Use the same language as the technique.
- Include both ordinary cases and negative or partial cases (for example, no target pattern or `null` fields).
- Keep all synthetic texts safe to store in this repository.

### Sharing your own dataset

If you have created a dataset for `clear-head` (synthetic, curated, or clinician-reviewed) and want to share it with the community, you are very welcome to store it right here in this repository.

- Commit it as a JSONL file in the technique folder (or under a dedicated `datasets/` folder) using the same flat schema validated by `Case`, and wire it up in `Dataset` so users can load it with `Dataset.load(name)`.
- Make sure the data contains no personal or identifiable patient information and is safe to publish publicly.
- By default, contributed files fall under the repository license (`MIT`); if your dataset uses a different open license, state it explicitly alongside the file and in `card.md`.
- Briefly note its size, origin, and balance in the technique's `card.md`.

### External (third-party) datasets

For existing third-party public datasets, list them under `External datasets` in `card.md` (with the `Dataset.load(name)` identifier, source link, license, and schema/mapping gaps). Say once in the intro which names auto-download and which need a manual download. If a dataset uses a different label set, say which labels map, which are missing, and which extra labels are stored separately.

- Implement `load_external(cls, name)` in `dataset.py` to download and map rows to `Case`.
- Keep raw third-party dataset rows out of this repository.
- Respect the license of every third-party dataset when downloading, storing, or redistributing derived data.

## Development checks

Run all checks locally before opening a pull request:

```bash
uv sync
uv run pre-commit install
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check
uv run pytest
```
