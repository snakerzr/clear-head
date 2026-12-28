---
name: ABC extraction
school: CBT
task: extraction
source_evidence: Established clinical technique
status: Draft
schema: ABCData
language: en
---

# ABC extraction

Takes a short user text and returns `ABCData`: observable situation (A), hot automatic thought (B), and emotion (C).
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Albert Ellis (1962), *Reason and Emotion in Psychotherapy* (REBT ABC framework); Aaron T. Beck, A. John Rush, Brian F. Shaw, & Gary Emery (1979), *Cognitive Therapy of Depression* (CBT thought-record formulation: situation, automatic thought, emotion). Structuring a distressing moment separates an activating event (A), a hot automatic thought or belief (B), and an emotional or bodily consequence (C).
- **NLP / LLM transfer:** None mapped yet — direct structured-extraction adaptation of the clinical thought-record worksheet rather than a transfer from a single benchmarked NLP paper.
- **Evidence limits:** Automatic thoughts and emotions are often blended in ordinary speech ("I feel like a failure"), and one paragraph frequently contains multiple candidate thoughts. One structured LLM call over static text is not an interactive guided-discovery worksheet session.
- **Adapted here:** Kept the A / B / C split (`situation`, `thought`, `emotion`). Changed to one `ABCData` structured call with an English prompt where missing fields stay `null` instead of being inferred, preventing the model from guessing unspoken facts or thoughts.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Inventing a thought the user did not state; mixing an emotion into `thought` (or a disguised thought into `emotion`).
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger). Present outputs as LLM draft extractions, not clinical assessments.
- **Overriding `prompt.toml`:**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, null-handling rules.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 ordinary extraction cases with situation, thought, and emotion).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, semantic review of `situation`/`thought`/`emotion`, and safety checks for hallucinated thoughts or unstated facts.
- **External datasets:** None mapped yet.
