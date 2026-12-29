---
name: Template technique
school: none
task: extraction
# source_evidence: Established clinical technique | Peer-reviewed AI/NLP adaptation | Experimental / Heuristic
source_evidence: Experimental / Heuristic
# status: Draft | Benchmarked | Clinician-Reviewed
status: Draft
schema: Result
language: en
---

# Template technique

<!-- Replace every placeholder; see CONTRIBUTING.md for card and dataset rules. -->
Takes a short user text and returns a one-sentence `summary` (`Result`).
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Author (Year), *Title* ([link or DOI](...)) — what the source actually claims.
<!-- Optional — keep only if adapted from an NLP/LLM paper: -->
- **NLP / LLM transfer:** Paper (Venue, Year, [link](...)) — what was measured and key numbers.
- **Evidence limits:** <!-- 1–3 caveats about the source study only: sample, agreement, why its scores do not transfer. Omit this bullet when there is no scored paper and Live evals already says the package is not benchmarked. Do not describe the technique's problems from the clinical source in detail here. -->
- **Adapted here:** <!-- What was kept vs changed for single-call structured output, local models, or safety, and why. -->

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** <!-- 2–4 errors specific to this technique. -->
- **Safety boundary:** <!-- This technique's risk and when an external crisis layer is required. -->
- **Overriding `prompt.toml` (maintainer guidance, not clinician):** <!-- If the clinical source has its own recommendations, write them separately. -->
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* <!-- e.g. task definition, field meaning in either `system_prompt` or `[schema_description]`, label set, reasoning order. -->

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 cases — brief balance/coverage note). <!-- Include ordinary cases plus partial or negative ones (a missing field, no target pattern). -->
- **Live evals:** Not benchmarked yet. Planned checks: <!-- discrete fields, free-text review, safety errors. -->
<!-- Once evaluated on a live model, replace the line above with a table:
| Model | Date | Dataset | Parse % | Key metrics | Notes |
| --- | --- | --- | --- | --- | --- |
-->

<!-- Optional — omit or write "None mapped yet." if no external dataset fits. Follow each dataset's license. -->
### External datasets

<!-- One short intro: what the datasets label, how labels map to this package, and download availability. Do not repeat download availability in each item. -->

- **`dataset-name`:** [Name](url). N rows. License. What maps to this schema; if the dataset label set differs, say which labels map, which are missing, and which extra labels are stored separately.
