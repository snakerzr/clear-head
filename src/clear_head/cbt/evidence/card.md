---
name: Evidence for and against
school: CBT
task: extraction
source_evidence: Established clinical technique
status: Draft
schema: EvidenceData
language: en
---

# Evidence for and against

Takes a short user text and returns `EvidenceData`: lists of points that support a hot thought and points that contradict or soften it.
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck, A. John Rush, Brian F. Shaw, & Gary Emery (1979), *Cognitive Therapy of Depression* (thought-record work: examine evidence for and against the automatic thought); David D. Burns (1999, rev. ed.), *Feeling Good: The New Mood Therapy* ([feelinggood.com](https://feelinggood.com/)) — "examine the evidence" as a CBT self-help method for testing a belief against facts on both sides.
- **NLP / LLM transfer:** None mapped yet — direct structured-extraction adaptation of the clinical evidence worksheet rather than a transfer from a single benchmarked NLP paper.
- **Related technique:** [`clear_head.cbt.dot`](../dot/card.md) uses contrastive reasoning (DoT S2) as a free-text step toward distortion labels. This package returns the two evidence lists themselves as the thought-record artifact. Use DoT when the task is distortion classification; use this technique when the task is collecting stated evidence for and against.
- **Evidence limits:** Ordinary speech often mixes a thought with reasons, and one paragraph may contain several candidate thoughts. One structured LLM call over static text is not an interactive Socratic evidence dialogue.
- **Adapted here:** Kept the two-sided evidence split (`evidence_for`, `evidence_against`). Changed to one `EvidenceData` structured call with an English prompt where missing sides stay empty lists instead of being inferred, preventing the model from adding unstated facts or its own counter-arguments.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Inventing evidence the user did not state; putting the model's own counter-arguments into `evidence_against`; splitting one short remark into several bullets; mixing the hot thought itself into an evidence list.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger). Present outputs as LLM draft extractions, not clinical assessments. Do not treat realistic grief or grounded concern as a cue to manufacture counter-evidence.
- **Overriding `prompt.toml`:**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, the rule that a missing side is an empty list, and the rule against inventing unstated evidence or the model's own counter-arguments.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 extraction cases: both sides present, one side only, and texts with no stated evidence so both lists stay empty).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, empty-list handling when evidence is unstated, semantic review of `evidence_for`/`evidence_against`, and safety checks for invented facts or manufactured counter-evidence.
- **External datasets:** None mapped yet.
