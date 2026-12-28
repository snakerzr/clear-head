# Contributing to Clear Head

Thanks for helping expand `clear-head`. Each psychological technique is a self-contained package with a strict Pydantic schema, a transparent prompt and schema field descriptions, a small synthetic smoke dataset, and a short evidence card.

## Adding a new technique

Start by copying `src/clear_head/technique_template/` into the appropriate school subpackage (for example `src/clear_head/cbt/<name>/`). Keep the same file layout:

- `technique.py` — subclass of `BaseTechnique`; pass `self.llm_schema` to `generate_structured` and return `self.schema.model_validate(...)`
- `models.py` — Pydantic result schema and `Case`. Result fields are plain types such as `str | None` or `list[str]`. Their descriptions are written in `[schema_description]` in `prompt.toml`.
- `prompt.toml` — default `system_prompt` and a `[schema_description]` table whose keys match the result fields exactly
- `synthetic_cases.jsonl` — small local smoke dataset
- `dataset.py` — subclass of `BaseDataset`
- `card.md` — concise technique card (see below)
- `__init__.py` — export `Technique`, the result model, `Case`, and `Dataset`

```toml
system_prompt = """You are a template technique.

Read the user text and return JSON that matches the schema.
Fill `summary` with one short sentence.
"""

[schema_description]
summary = "Short structured summary of the input."
```

Also add tests under `tests/` and list the technique in the `Available techniques` table in `README.md`.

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

1. **Evidence & adaptation** — clinical origin, optional NLP/LLM transfer paper, honest limits/caveats, and what this package kept vs changed from the source.
2. **Failure modes & prompt overrides** — errors specific to this technique, safety boundaries, and what is safe vs risky to change in `prompt.toml` (`system_prompt` and `[schema_description]`).
3. **Evaluation & datasets** — one-line summary of `synthetic_cases.jsonl`, live evaluation status, and optional external datasets.

Do not pad unused sections with placeholder lines:

- Omit the `NLP / LLM transfer` bullet (or state in one line that none is mapped) when adapting a clinical worksheet directly.
- While `status: Draft`, keep `Live evals` to 1–2 lines describing what is planned. Replace it with a results table once you benchmark live models.
- Omit the `External datasets` table (or write `None mapped yet.`) if no external dataset fits yet.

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

For existing third-party public datasets, list them in the `External datasets` table of `card.md` (with the `Dataset.load(name)` identifier, source link, license, and schema/mapping gaps).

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
