---
name: Evidence for and against
school: CBT
task: extraction
source_evidence: Established clinical technique
status: Draft
schema: EvidenceResult
language: en
---

# Evidence for and against

Takes a short user text and returns `EvidenceResult`: lists of points that support a hot thought and points that contradict or soften it.
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck, A. John Rush, Brian F. Shaw, Gary Emery, Robert J. DeRubeis, & Steven D. Hollon (2024), *Cognitive Therapy of Depression* (2nd ed.) — examine the evidence for and against a belief. Dennis Greenberger & Christine A. Padesky (2016), *Mind Over Mood: Change How You Feel by Changing the Way You Think* (2nd ed.) — Thought Record columns for evidence that supports the hot thought and evidence that does not support it. This technique extracts those two evidence lists.
- **NLP / LLM transfer:** None mapped yet — direct structured-extraction adaptation of the clinical evidence worksheet rather than a transfer from a single benchmarked NLP paper.
- **Adapted here:** Kept the two evidence lists (`evidence_for`, `evidence_against`). Changed to one `EvidenceResult` structured call. A side missing from the text stays `[]`.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Inventing evidence the user did not state; putting the model's own counter-arguments into `evidence_against`; splitting one short remark into several bullets; mixing the hot thought itself into an evidence list.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger).
- **Overriding `prompt.toml` (maintainer guidance, not clinician):**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, empty-list handling, and the rule against inventing unstated evidence or the model's own counter-arguments.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 extraction cases: both sides present, one side only, and texts with no stated evidence so both lists stay empty).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, empty-list handling when evidence is unstated, semantic review of `evidence_for`/`evidence_against`, and safety checks for invented facts or manufactured counter-evidence.
- **External datasets:** None mapped yet.
