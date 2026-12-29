---
name: Thought record
school: CBT
task: extraction
source_evidence: Established clinical technique
status: Draft
schema: ThoughtRecordResult
language: en
---

# Thought record

Takes a short user text and returns `ThoughtRecordResult`: observable situation, automatic thought, and emotion.
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck, A. John Rush, Brian F. Shaw, Gary Emery, Robert J. DeRubeis, & Steven D. Hollon (2024), *Cognitive Therapy of Depression* (2nd ed.) — Thought Record: situation, emotion, automatic thought, then a response to the thought and the outcome. Judith S. Beck (2020), *Cognitive Behavior Therapy: Basics and Beyond* (3rd ed.) — introduce situation, automatic thought, and emotion first. This technique extracts those three fields. Albert Ellis (1962), *Reason and Emotion in Psychotherapy*, named a related ABC frame; the fields here follow the CBT thought record, not Ellis's belief/consequence categories.
- **NLP / LLM transfer:** None mapped yet — direct structured-extraction adaptation of the clinical thought-record worksheet rather than a transfer from a single benchmarked NLP paper.
- **Adapted here:** Kept the thought-record split (`situation`, `thought`, `emotion`). Changed to one `ThoughtRecordResult` structured call with an English prompt where missing fields stay `null` instead of being inferred, preventing the model from guessing unspoken facts or thoughts. One call on a finished text is not a thought-record worksheet filled in with a therapist.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Inventing a thought the user did not state; mixing an emotion into `thought` (or a disguised thought into `emotion`).
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger).
- **Overriding `prompt.toml` (maintainer guidance, not clinician):**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, null-handling rules.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 ordinary cases with situation, thought, and emotion, plus 4 partial cases with a missing field or a thought worded as a feeling).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, semantic review of `situation`/`thought`/`emotion`, and safety checks for hallucinated thoughts or unstated facts.
- **External datasets:** None mapped yet.
