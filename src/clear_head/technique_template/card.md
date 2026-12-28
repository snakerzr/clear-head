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
- **Evidence limits:** <!-- 1–3 honest caveats: sample size, annotator agreement, label overlap, why paper scores != package scores. -->
- **Adapted here:** <!-- What was kept vs changed for single-call structured output, local models, or safety, and why. -->

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** <!-- 2–4 errors specific to this technique. -->
- **Safety boundary:** <!-- Technique-specific risk and when an external safety/crisis layer is required. -->
- **Overriding `prompt.toml`:**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* <!-- e.g. task definition, field meaning in either `system_prompt` or `[schema_description]`, label set, reasoning order. -->

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 cases — brief balance/coverage note).
- **Live evals:** Not benchmarked yet. Planned checks: <!-- discrete fields, free-text review, safety errors. -->
<!-- Once evaluated on a live model, replace the line above with a table:
| Model | Date | Dataset | Parse % | Key metrics | Notes |
| --- | --- | --- | --- | --- | --- |
-->

<!-- Optional — omit or write "None mapped yet." if no external dataset fits. Follow each dataset's license. -->
### External datasets

| `Dataset.load` name | Source & size | License | Mapping & gaps |
| --- | --- | --- | --- |
| `dataset-name` | [Name](url) (N rows) | License | What maps; what this technique needs that is missing |
